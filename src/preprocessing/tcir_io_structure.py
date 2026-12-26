"""Read-only structure dump of an HDF5 file (TCIR IO inspection, step 1).

Walks every group and dataset and prints name, kind, shape, dtype, chunking,
compression and attribute names/values. It never reads dataset contents beyond
attribute values, and never unpickles anything: h5py returns raw bytes for
pickled pandas/PyTables payloads, which are reported only by type and length.

Usage: python -I src/preprocessing/tcir_io_structure.py <file.h5> [--json out.json]
"""
import argparse
import json
import sys

import h5py


def _attr_repr(v, limit=200):
    try:
        if isinstance(v, bytes):
            return f"<bytes len={len(v)}>" if not v.isascii() else v.decode()[:limit]
        r = repr(v)
    except Exception as exc:  # pragma: no cover - defensive
        r = f"<unreadable: {exc}>"
    return r[:limit]


def walk(path):
    out = []
    with h5py.File(path, "r") as f:
        out.append({"name": "/", "kind": "group",
                    "attrs": {k: _attr_repr(f.attrs[k]) for k in f.attrs}})

        def visit(name, obj):
            rec = {"name": "/" + name,
                   "attrs": {k: _attr_repr(obj.attrs[k]) for k in obj.attrs}}
            if isinstance(obj, h5py.Dataset):
                rec.update(kind="dataset", shape=list(obj.shape),
                           dtype=str(obj.dtype), chunks=obj.chunks,
                           compression=obj.compression,
                           nbytes=int(obj.size * obj.dtype.itemsize)
                           if obj.dtype.itemsize else None)
            else:
                rec.update(kind="group", members=len(obj))
            out.append(rec)

        f.visititems(visit)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("h5")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    recs = walk(a.h5)
    for r in recs:
        print(json.dumps(r, default=str))
    if a.json:
        with open(a.json, "x", encoding="utf-8") as fh:  # never overwrite
            json.dump(recs, fh, indent=2, default=str)


if __name__ == "__main__":
    sys.exit(main())
