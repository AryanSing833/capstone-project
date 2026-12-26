"""Verification script for rmps_live (not part of the Flask app).

Checks, with real executed code against real files, each item required by the brief's
"Implementation and verification" section:

1. All three checkpoints load successfully.
2. At least one real held-out test sample runs through each model.
3. A valid custom upload (built from a REAL exported held-out sample, not synthetic data)
   produces the same prediction as the direct dataset path, within tolerance.
4. A set of invalid uploads are each rejected with a specific reason.
5. Hashes of every file under outputs/models/rmps/, configs/, data/ are identical before
   and after the whole run (nothing in this script, or in importing inference.py, writes
   to those trees).

Run with: python rmps_live/verify.py
"""

from __future__ import annotations

import hashlib
import io
import sys
from pathlib import Path

import numpy as np

RMPS_LIVE = Path(__file__).resolve().parent
PROJECT_ROOT = RMPS_LIVE.parent
sys.path.insert(0, str(RMPS_LIVE))
sys.path.insert(0, str(PROJECT_ROOT))

PROTECTED_DIRS = [
    PROJECT_ROOT / "outputs" / "models" / "rmps",
    PROJECT_ROOT / "configs",
    PROJECT_ROOT / "data",
]


def hash_tree(paths: list[Path]) -> dict[str, str]:
    out = {}
    for root in paths:
        if not root.exists():
            continue
        for f in sorted(root.rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts:
                h = hashlib.sha256()
                h.update(f.read_bytes())
                out[str(f)] = h.hexdigest()
    return out


def main() -> int:
    print("=" * 90)
    print("STEP 0: hashing protected directories (outputs/models/rmps, configs, data) BEFORE")
    before = hash_tree(PROTECTED_DIRS)
    print(f"  {len(before)} files hashed.")

    import inference as inf

    failures = []

    print("=" * 90)
    print("STEP 1: load all three checkpoints")
    models = {}
    for model_id in inf.MODELS:
        try:
            model, cfg = inf.load_model(model_id)
            n_params = sum(p.numel() for p in model.parameters())
            print(f"  [OK] {model_id}: loaded, {n_params:,} parameters, encoder={cfg.model.encoder}")
            models[model_id] = (model, cfg)
        except Exception as e:
            print(f"  [FAIL] {model_id}: {e}")
            failures.append(f"load {model_id}: {e}")

    print("=" * 90)
    print("STEP 2: run a real held-out test sample through each model")
    sample_index = 0
    loaded = inf.get_test_sample_batch("test", sample_index)
    print(f"  sample meta: storm={loaded['meta']['storm_id']} time={loaded['meta']['time']} "
          f"gt_now={loaded['meta']['ground_truth_vmax_now_kt']:.2f} kt")
    direct_predictions = {}
    for model_id in models:
        try:
            pred = inf.run_inference(model_id, loaded["batch"])
            direct_predictions[model_id] = pred
            print(f"  [OK] {model_id}: vmax_now={pred.vmax_now_kt:.2f} kt "
                  f"(ground truth {loaded['meta']['ground_truth_vmax_now_kt']:.2f} kt), "
                  f"vmax+24h={pred.vmax_plus24h_kt}")
        except Exception as e:
            print(f"  [FAIL] {model_id}: {e}")
            failures.append(f"inference {model_id}: {e}")

    print("=" * 90)
    print("STEP 3: custom upload path vs. direct dataset path (same real sample, tolerance check)")
    npz_path = RMPS_LIVE / "_verify_sample.npz"
    inf.export_test_sample_to_npz("test", sample_index, npz_path)
    with np.load(npz_path) as npz:
        npz_dict = {k: npz[k] for k in npz.files}
    upload_result = inf.validate_and_preprocess_upload(npz_dict)
    print(f"  upload warnings: {upload_result['warnings']}")
    for model_id in models:
        try:
            direct = direct_predictions[model_id]
            via_upload = inf.run_inference(model_id, upload_result["batch"])
            diff_now = abs(direct.vmax_now_kt - via_upload.vmax_now_kt)
            ok = diff_now < 1e-3
            status = "OK" if ok else "FAIL"
            print(f"  [{status}] {model_id}: direct={direct.vmax_now_kt:.6f} kt, "
                  f"via_upload={via_upload.vmax_now_kt:.6f} kt, |diff|={diff_now:.2e}")
            if not ok:
                failures.append(f"upload-vs-direct mismatch for {model_id}: diff={diff_now}")
        except Exception as e:
            print(f"  [FAIL] {model_id}: {e}")
            failures.append(f"upload path {model_id}: {e}")
    npz_path.unlink(missing_ok=True)

    print("=" * 90)
    print("STEP 4: invalid uploads are rejected with a specific reason")
    bad_cases = {
        "missing_key": {"images": np.zeros((8, 128, 128, 4), np.float32),
                        "valid_mask": np.ones((8, 128, 128, 4), bool)},
        "wrong_shape": {"images": np.zeros((7, 128, 128, 4), np.float32),
                        "valid_mask": np.ones((8, 128, 128, 4), bool),
                        "channel_status": np.zeros((8, 4), np.int64),
                        "valid_fraction_201": np.ones((8, 4), np.float32)},
        "bad_status_value": {"images": np.zeros((8, 128, 128, 4), np.float32),
                             "valid_mask": np.ones((8, 128, 128, 4), bool),
                             "channel_status": np.full((8, 4), 9, np.int64),
                             "valid_fraction_201": np.ones((8, 4), np.float32)},
        "cov_out_of_range": {"images": np.zeros((8, 128, 128, 4), np.float32),
                             "valid_mask": np.ones((8, 128, 128, 4), bool),
                             "channel_status": np.zeros((8, 4), np.int64),
                             "valid_fraction_201": np.full((8, 4), 1.5, np.float32)},
    }
    for name, npz in bad_cases.items():
        try:
            inf.validate_and_preprocess_upload(npz)
            print(f"  [FAIL] {name}: was NOT rejected (should have raised UploadValidationError)")
            failures.append(f"invalid upload '{name}' was accepted")
        except inf.UploadValidationError as e:
            print(f"  [OK] {name}: rejected -- {e}")
        except Exception as e:
            print(f"  [FAIL] {name}: raised wrong exception type {type(e).__name__}: {e}")
            failures.append(f"invalid upload '{name}' raised {type(e).__name__} instead of UploadValidationError")

    print("=" * 90)
    print("STEP 5: degradation stress path runs for at least one model")
    try:
        deg = inf.run_degradation("nio_chrono_v1", loaded["batch"], "remove", "ir", seed=0)
        print(f"  [OK] degradation ran: applied={deg['applied']}, "
              f"clean_vmax_now={deg['clean']['vmax_now_kt']:.2f}, "
              f"degraded_vmax_now={deg['degraded']['vmax_now_kt']:.2f}")
    except Exception as e:
        print(f"  [FAIL] degradation run: {e}")
        failures.append(f"degradation run: {e}")

    print("=" * 90)
    print("STEP 6: hashing protected directories AFTER, comparing to BEFORE")
    after = hash_tree(PROTECTED_DIRS)
    if before != after:
        added = set(after) - set(before)
        removed = set(before) - set(after)
        changed = {k for k in before.keys() & after.keys() if before[k] != after[k]}
        print(f"  [FAIL] protected files changed. added={added} removed={removed} changed={changed}")
        failures.append("protected directory hashes changed")
    else:
        print(f"  [OK] all {len(after)} protected files byte-identical before/after.")

    print("=" * 90)
    if failures:
        print(f"RESULT: {len(failures)} FAILURE(S):")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("RESULT: all verification checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
