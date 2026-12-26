"""Stream-only access to ``TCIR-ATLN_EPAC_WPAC.h5.tar.gz`` (approved 2026-11-27, option 1).

Why streaming instead of extracting: the tar member is 30,633,120,400 bytes and
the archive 8.63 GB, while the disk had about 34 GB free. The archive is
therefore never extracted. It is decompressed in memory, front to back:

``index`` stage (one pass)
    * sha256 of the compressed archive, gzip CRC/size check (zlib validates the
      gzip trailer), single tar member check and end-of-archive check;
    * the first ``HEAD_BYTES`` and last ``TAIL_BYTES`` of the HDF5 member are kept
      in memory and served to h5py through :class:`SparseMember`. Any read that
      falls outside those buffers raises instead of returning invented bytes;
    * the ``info`` table is decoded with the numpy-only unpickler
      (:func:`tcir_io_inspection.read_info`);
    * local samples are matched to TCIR rows on the exact (ID, time) strings.
      Label values are compared, never copied or changed.

``extract`` stage (second pass)
    * the raw bytes of the matched TCIR frames are copied byte-for-byte into a
      cache file under ``data/external/tcir_atln/matched/``. No value, dtype,
      shape or order inside a frame is changed. This is an extraction for the
      pixel comparison, not a transform of the dataset.

Nothing here resizes, normalises, merges or relabels. Outputs refuse to
overwrite unless ``--force``. Original files are only read.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import tarfile
import zlib
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

import h5py
import numpy as np
import pandas as pd

from src.inspect_cyclone_h5 import file_state, load_object_npy, sha256
from src.preprocessing import validate_labels as vl
from src.preprocessing.tcir_io_inspection import _clean, lon180, read_info

ROOT = vl.PROJECT_ROOT
ATLN_DIR = ROOT / "data" / "external" / "tcir_atln"
ARCHIVE = ATLN_DIR / "archive" / "TCIR-ATLN_EPAC_WPAC.h5.tar.gz"
CACHE = ATLN_DIR / "matched" / "tcir_atln_matched_frames.h5"
MEMBER = "TCIR-ATLN_EPAC_WPAC.h5"

INDEX_NAME = "tcir_atln_index.json"
MATCH_NAME = "tcir_atln_local_matches.csv"
INFO_NAME = "tcir_atln_info.csv"

READ_BLOCK = 8 * 1024 * 1024
HEAD_BYTES = 4 * 1024 * 1024
TAIL_BYTES = 256 * 1024 * 1024
LOG_EVERY = 2 * 1024 ** 3
LABEL_COLS = ("data_set", "ID", "lon", "lat", "time", "Vmax", "R35_4qAVG", "MSLP")


# --------------------------------------------------------------------------- streaming
def _gunzip(archive: Path, hasher, state: dict[str, Any], block: int) -> Iterator[bytes]:
    """Yield decompressed bytes. Handles concatenated gzip members; fails on truncation."""
    d = zlib.decompressobj(31)
    state["gzip_members"] = 1
    with Path(archive).open("rb") as fh:
        while raw := fh.read(block):
            hasher.update(raw)
            state["compressed_bytes"] = state.get("compressed_bytes", 0) + len(raw)
            data = raw
            while data:
                if d.eof:
                    d = zlib.decompressobj(31)
                    state["gzip_members"] += 1
                out = d.decompress(data)
                if out:
                    yield out
                data = d.unused_data if d.eof else b""
    tail = d.flush()
    if tail:
        yield tail
    if not d.eof:
        raise ValueError("gzip stream is truncated (no valid trailer)")


def stream_member(archive: Path, on_bytes: Callable[[int, memoryview], None], *,
                  expected_member: str | None = MEMBER, block: int = READ_BLOCK,
                  log: Callable[[str], None] = print) -> dict[str, Any]:
    """Decompress ``archive`` once and pass the first tar member's data to ``on_bytes``.

    ``on_bytes(offset, data)``: ``offset`` is the byte offset inside the member.
    Returns integrity facts. Raises if the tar layout is not a single regular member.
    """
    hasher = hashlib.sha256()
    state: dict[str, Any] = {}
    header = bytearray()
    trailer = bytearray()
    ti = None
    size = trailer_start = None
    pos = 0
    next_log = LOG_EVERY
    for chunk in _gunzip(archive, hasher, state, block):
        end = pos + len(chunk)
        mv = memoryview(chunk)
        if pos < 512:
            header += mv[: 512 - pos]
            if ti is None and len(header) == 512:
                ti = tarfile.TarInfo.frombuf(bytes(header), "utf-8", "surrogateescape")
                if not ti.isreg():
                    raise ValueError(f"first tar entry is not a regular file: type {ti.type!r}")
                if expected_member is not None and ti.name != expected_member:
                    raise ValueError(f"unexpected tar member {ti.name!r}")
                size = ti.size
                trailer_start = 512 + -(-size // 512) * 512
        if ti is not None:
            a, b = max(pos, 512), min(end, 512 + size)
            if a < b:
                on_bytes(a - 512, mv[a - pos: b - pos])
            if end > trailer_start and len(trailer) < 1024:
                a = max(pos, trailer_start)
                trailer += mv[a - pos: a - pos + 1024 - len(trailer)]
        pos = end
        if pos >= next_log:
            log(f"  streamed {pos / 1024 ** 3:.1f} GiB")
            next_log += LOG_EVERY
    if ti is None:
        raise ValueError("archive is shorter than one tar header")
    if pos < 512 + size:
        raise ValueError(f"tar member truncated: {pos - 512} of {size} bytes")
    return {
        "archive": str(archive),
        "archive_sha256": hasher.hexdigest(),
        "compressed_bytes": state.get("compressed_bytes", 0),
        "gzip_members": state["gzip_members"],
        "gzip_trailer_valid": True,
        "tar_member": {"name": ti.name, "size": size, "mtime_utc":
                       datetime.fromtimestamp(ti.mtime, timezone.utc).isoformat(),
                       "uname": ti.uname, "gname": ti.gname, "type": ti.type.decode()},
        "tar_end_of_archive_zero_blocks": len(trailer) == 1024 and not any(trailer),
        "tar_bytes_streamed": pos,
    }


class SparseMember(io.RawIOBase):
    """Read-only file object that serves only buffered byte ranges of a member."""

    def __init__(self, size: int, regions: list[tuple[int, bytes]]):
        super().__init__()
        self.size = size
        self.regions = regions
        self.pos = 0
        self.refused: list[tuple[int, int]] = []

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def readinto(self, b):
        n = min(len(b), max(0, self.size - self.pos))
        if n == 0:
            return 0
        for start, data in self.regions:
            if start <= self.pos and self.pos + n <= start + len(data):
                o = self.pos - start
                b[:n] = data[o: o + n]
                self.pos += n
                return n
        self.refused.append((self.pos, n))
        raise OSError(f"bytes {self.pos}..{self.pos + n} of the member were not buffered")


class HeadTail:
    """Collects the first ``head`` and last ``tail`` bytes of a stream."""

    def __init__(self, head: int = HEAD_BYTES, tail: int = TAIL_BYTES):
        self.head_limit, self.tail_limit = head, tail
        self.head = bytearray()
        self.chunks: deque[tuple[int, bytes]] = deque()
        self.kept = 0

    def __call__(self, offset: int, data: memoryview) -> None:
        if offset < self.head_limit:
            self.head += data[: self.head_limit - offset]
        self.chunks.append((offset, bytes(data)))
        self.kept += len(data)
        while self.chunks and self.kept - len(self.chunks[0][1]) >= self.tail_limit:
            self.kept -= len(self.chunks.popleft()[1])

    def regions(self) -> list[tuple[int, bytes]]:
        start = self.chunks[0][0] if self.chunks else 0
        return [(0, bytes(self.head)), (start, b"".join(c for _, c in self.chunks))]


def h5_structure(f: h5py.File) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    def visit(name, obj):
        row: dict[str, Any] = {"path": "/" + name, "kind": "group" if isinstance(obj, h5py.Group) else "dataset",
                               "attrs": {k: repr(v)[:200] for k, v in obj.attrs.items()}}
        if isinstance(obj, h5py.Dataset):
            row.update(shape=list(obj.shape), dtype=str(obj.dtype), chunks=obj.chunks,
                       compression=obj.compression, filters=list(obj._filters.keys()),
                       offset=obj.id.get_offset(), storage_size=obj.id.get_storage_size())
        rows.append(row)

    f.visititems(visit)
    return rows


# --------------------------------------------------------------------------- matching
def load_local_labels(path: Path) -> np.ndarray:
    labels, _ = load_object_npy(Path(path))
    if labels.ndim != 2 or labels.shape[1] != 8:
        raise ValueError(f"unexpected local label shape {labels.shape}")
    return labels


def match_local(local: np.ndarray, info: pd.DataFrame, original_index: np.ndarray | None) -> pd.DataFrame:
    """One row per local sample; TCIR fields stay empty when (ID, time) has no TCIR row."""
    key = pd.Series(np.arange(len(info)), index=pd.MultiIndex.from_arrays(
        [info["ID"].astype(str).to_numpy(), info["time"].astype(str).to_numpy()]))
    if key.index.duplicated().any():
        raise ValueError("TCIR info has duplicate (ID, time) keys; matching would be ambiguous")
    lid, ltime = local[:, 1].astype(str), local[:, 4].astype(str)
    rows = key.reindex(pd.MultiIndex.from_arrays([lid, ltime])).to_numpy()
    out = pd.DataFrame({
        "local_row": np.arange(len(local)),
        "original_index": original_index if original_index is not None else np.full(len(local), -1),
        "local_basin": local[:, 0].astype(str), "local_id": lid, "local_time": ltime,
        "tcir_row": pd.array(rows, dtype="Int64"),
    })
    m = out["tcir_row"].notna().to_numpy()
    r = out.loc[m, "tcir_row"].astype(int).to_numpy()
    out["tcir_data_set"] = pd.Series(dtype=object)
    out.loc[m, "tcir_data_set"] = info["data_set"].astype(str).to_numpy()[r]
    num = {"lon": 2, "lat": 3, "Vmax": 5, "R35_4qAVG": 6, "MSLP": 7}
    for name, col in num.items():
        tv = info[name].to_numpy(dtype=float)[r]
        if name == "lon":
            tv = lon180(tv)
        lv = local[m, col].astype(float)
        out[f"tcir_{name}"] = np.nan
        out.loc[m, f"tcir_{name}"] = tv
        out[f"diff_{name}"] = np.nan
        out.loc[m, f"diff_{name}"] = lv - tv
    return out


def match_summary(matches: pd.DataFrame, info: pd.DataFrame) -> dict[str, Any]:
    m = matches["tcir_row"].notna()
    mm = matches[m]
    s: dict[str, Any] = {
        "local_samples": int(len(matches)), "matched": int(m.sum()), "unmatched": int((~m).sum()),
        "unmatched_by_basin": matches.loc[~m, "local_basin"].value_counts().to_dict(),
        "basin_equals_data_set": int((mm["local_basin"] == mm["tcir_data_set"]).sum()),
        "local_storms": int(matches["local_id"].nunique()),
        "local_storms_with_any_match": int(mm["local_id"].nunique()),
        "tcir_rows": int(len(info)), "tcir_storms": int(info["ID"].nunique()),
        "tcir_rows_by_data_set": info["data_set"].value_counts().to_dict(),
        "tcir_rows_used_by_local": int(mm["tcir_row"].nunique()),
        "label_agreement": {},
    }
    for name in ("lon", "lat", "Vmax", "R35_4qAVG", "MSLP"):
        d = mm[f"diff_{name}"].astype(float).to_numpy()
        s["label_agreement"][name] = {
            "exact": int(np.sum(d == 0)), "abs_le_0p05": int(np.sum(np.abs(d) <= 0.05)),
            "max_abs": float(np.nanmax(np.abs(d))) if d.size else None,
        }
    return s


# --------------------------------------------------------------------------- helpers
def _refuse(paths: list[Path], force: bool) -> None:
    existing = [str(p) for p in paths if p.exists()]
    if existing and not force:
        raise FileExistsError(f"refusing to overwrite (use --force): {existing}")


def _write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(_clean(obj), indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _write_csv(path: Path, df: pd.DataFrame) -> None:
    tmp = path.with_name(path.name + ".partial")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _states(paths: list[Path]) -> dict[str, Any]:
    return {str(p): {**file_state(p), "sha256": sha256(p)} for p in paths}


# --------------------------------------------------------------------------- stages
def run_index(archive: Path = ARCHIVE, local_labels: Path = vl.LABELS_UNIQUE,
              local_images: Path | None = vl.IMAGES_UNIQUE, out_dir: Path = vl.REPORT_DIR,
              *, expected_member: str | None = MEMBER, force: bool = False,
              head: int = HEAD_BYTES, tail: int = TAIL_BYTES, block: int = READ_BLOCK,
              log: Callable[[str], None] = print) -> dict[str, Any]:
    out_dir = Path(out_dir)
    targets = [out_dir / INDEX_NAME, out_dir / MATCH_NAME, out_dir / INFO_NAME]
    _refuse(targets, force)
    inputs = [Path(p) for p in (local_labels, local_images) if p is not None]
    before = _states(inputs)
    archive_state = file_state(Path(archive))

    log("index: streaming archive (no extraction)")
    ht = HeadTail(head, tail)
    integrity = stream_member(Path(archive), ht, expected_member=expected_member, block=block, log=log)
    size = integrity["tar_member"]["size"]
    sparse = SparseMember(size, ht.regions())
    with h5py.File(sparse, "r") as f:
        structure = h5_structure(f)
        info = read_info(f)
        mat = f["matrix"]
        matrix = {"shape": list(mat.shape), "dtype": mat.dtype.str, "chunks": mat.chunks,
                  "compression": mat.compression, "filters": list(mat._filters.keys()),
                  "offset": int(mat.id.get_offset()), "storage_size": int(mat.id.get_storage_size())}
    frame_bytes = int(np.prod(matrix["shape"][1:])) * np.dtype(matrix["dtype"]).itemsize
    matrix["frame_bytes"] = frame_bytes
    matrix["contiguous_unfiltered"] = (matrix["chunks"] is None and not matrix["filters"]
                                       and matrix["storage_size"] == frame_bytes * matrix["shape"][0])
    if list(info.columns) != list(LABEL_COLS):
        log(f"  note: TCIR info columns are {list(info.columns)}")

    local = load_local_labels(Path(local_labels))
    original_index = None
    if local_images is not None:
        with h5py.File(local_images, "r") as f:
            if "original_index" in f:
                original_index = f["original_index"][()]
    matches = match_local(local, info, original_index)
    summary = match_summary(matches, info)

    after = _states(inputs)
    archive_after = file_state(Path(archive))
    result = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "method": "archive streamed and decompressed in memory; not extracted",
        "integrity": {**integrity, "archive_state_before": archive_state, "archive_state_after": archive_after},
        "hdf5_structure": structure,
        "sparse_reads_refused": sparse.refused,
        "matrix": matrix,
        "info_columns": list(info.columns),
        "info_index_is_0_to_n_minus_1": bool(np.array_equal(info.index.to_numpy(), np.arange(len(info)))),
        "match": summary,
        "inputs_unchanged": before == after and archive_state == archive_after,
        "inputs": after,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / INFO_NAME, info.reset_index().rename(columns={"index": "tcir_row"}))
    _write_csv(out_dir / MATCH_NAME, matches)
    _write_json(out_dir / INDEX_NAME, result)
    log(f"index: {summary['matched']} / {summary['local_samples']} local samples matched")
    return result


def run_extract(archive: Path = ARCHIVE, out_dir: Path = vl.REPORT_DIR, cache: Path = CACHE, *,
                expected_member: str | None = MEMBER, force: bool = False, block: int = READ_BLOCK,
                log: Callable[[str], None] = print) -> dict[str, Any]:
    out_dir, cache = Path(out_dir), Path(cache)
    _refuse([cache], force)
    index = json.loads((out_dir / INDEX_NAME).read_text(encoding="utf-8"))
    mat = index["matrix"]
    if not mat["contiguous_unfiltered"]:
        raise ValueError("matrix is chunked or filtered; byte-range extraction is not valid")
    matches = pd.read_csv(out_dir / MATCH_NAME, dtype={"local_id": str, "local_time": str})
    rows = np.unique(matches["tcir_row"].dropna().astype(np.int64).to_numpy())
    slot = {int(r): i for i, r in enumerate(rows)}
    fb, off, n_total = mat["frame_bytes"], mat["offset"], mat["shape"][0]
    frame_shape, dtype = tuple(mat["shape"][1:]), np.dtype(mat["dtype"])
    archive_state = file_state(Path(archive))

    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(cache.name + ".partial")
    pending: dict[int, bytearray] = {}
    filled = {"n": 0}
    with h5py.File(tmp, "w") as out:
        dset = out.create_dataset("matrix", shape=(len(rows),) + frame_shape, dtype=dtype)
        out.create_dataset("tcir_row", data=rows)
        out.attrs["description"] = ("Raw TCIR ATLN_EPAC_WPAC frames whose (ID, time) match the local "
                                    "deduplicated labels; bytes copied unchanged from the archive member.")
        out.attrs["source_archive_sha256"] = index["integrity"]["archive_sha256"]
        out.attrs["source_member"] = index["integrity"]["tar_member"]["name"]

        def on_bytes(o: int, data: memoryview) -> None:
            rel = o - off
            end = rel + len(data)
            if end <= 0 or rel >= fb * n_total:
                return
            k0, k1 = max(0, rel // fb), min(n_total - 1, (end - 1) // fb)
            for k in range(k0, k1 + 1):
                if k not in slot:
                    continue
                fa, fz = k * fb, (k + 1) * fb
                a, b = max(fa, rel), min(fz, end)
                buf = pending.setdefault(k, bytearray(fb))
                buf[a - fa: b - fa] = data[a - rel: b - rel]
                if b == fz:
                    dset[slot[k]] = np.frombuffer(bytes(pending.pop(k)), dtype=dtype).reshape(frame_shape)
                    filled["n"] += 1

        log(f"extract: streaming archive for {len(rows)} frames")
        integrity = stream_member(Path(archive), on_bytes, expected_member=expected_member, block=block, log=log)
    if integrity["archive_sha256"] != index["integrity"]["archive_sha256"]:
        tmp.unlink()
        raise ValueError("archive sha256 changed between index and extract")
    if filled["n"] != len(rows) or pending:
        tmp.unlink()
        raise ValueError(f"extracted {filled['n']} of {len(rows)} frames")
    os.replace(tmp, cache)
    result = {"cache": str(cache), "frames": int(len(rows)), "cache_sha256": sha256(cache),
              "archive_sha256": integrity["archive_sha256"],
              "archive_unchanged": file_state(Path(archive)) == archive_state}
    log(f"extract: wrote {len(rows)} frames to {cache}")
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stage", choices=("index", "extract"))
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    p.add_argument("--out-dir", type=Path, default=vl.REPORT_DIR)
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--force", action="store_true")
    a = p.parse_args(argv)
    if a.stage == "index":
        run_index(a.archive, out_dir=a.out_dir, force=a.force)
    else:
        res = run_extract(a.archive, a.out_dir, a.cache, force=a.force)
        _write_json(a.out_dir / "tcir_atln_extract.json", res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
