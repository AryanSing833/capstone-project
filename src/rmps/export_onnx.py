"""Export the trained RMPS prediction model to ONNX for Netron or inference."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import torch
from torch import nn

from src.rmps.config import PROJECT_ROOT, from_dict
from src.rmps.model import RMPSModel

DEFAULT_RUN = PROJECT_ROOT / "outputs" / "models" / "rmps" / "nio_chrono_v1"


class PredictionExport(nn.Module):
    def __init__(self, model: RMPSModel):
        super().__init__()
        self.model = model

    def forward(self, x, valid, status, cov201, avail):
        out = self.model({"x": x, "valid": valid, "status": status, "cov201": cov201, "avail": avail})
        return out["mu"], out["logvar"], out["ri_logit"]


def export(checkpoint_path: Path, output_path: Path) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    cfg = from_dict(checkpoint["rmps_config"])
    model = RMPSModel(cfg.model, n_horizons=len(cfg.data.horizons_hours))
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    wrapper = PredictionExport(model).eval()

    batch_size, seq_len, modalities, height, width = 1, cfg.data.seq_len, 4, 128, 128
    inputs = (
        torch.zeros(batch_size, seq_len, modalities, height, width),
        torch.ones(batch_size, seq_len, modalities, height, width, dtype=torch.bool),
        torch.zeros(batch_size, seq_len, modalities, dtype=torch.long),
        torch.ones(batch_size, seq_len, modalities),
        torch.ones(batch_size, seq_len, modalities, dtype=torch.bool),
    )
    input_names = ["x", "valid", "status", "cov201", "avail"]
    output_names = ["intensity_standardized", "log_variance", "ri_logit"]
    dynamic_axes = {name: {0: "batch"} for name in input_names + output_names}

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(output_path.stem + ".tmp" + output_path.suffix)
    try:
        with torch.inference_mode():
            expected = wrapper(*inputs)
            inputs_batch2 = tuple(
                value.expand(2, *value.shape[1:]).contiguous() for value in inputs
            )
            expected_batch2 = wrapper(*inputs_batch2)
            torch.onnx.export(
                wrapper,
                inputs,
                temporary_path,
                export_params=True,
                opset_version=17,
                do_constant_folding=True,
                input_names=input_names,
                output_names=output_names,
                dynamic_axes=dynamic_axes,
                dynamo=False,
            )

        graph = onnx.load(temporary_path)
        onnx.checker.check_model(graph)

        import onnxruntime as ort

        session = ort.InferenceSession(str(temporary_path), providers=["CPUExecutionProvider"])
        for run_inputs, torch_outputs in (
            (inputs, expected),
            (inputs_batch2, expected_batch2),
        ):
            actual = session.run(output_names, {
                name: value.numpy() for name, value in zip(input_names, run_inputs)
            })
            for name, torch_output, onnx_output in zip(output_names, torch_outputs, actual):
                np.testing.assert_allclose(
                    onnx_output, torch_output.numpy(), rtol=1e-4, atol=1e-5, err_msg=name
                )
        temporary_path.replace(output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    print(f"Exported and verified {output_path}")
    print(f"Checkpoint epoch: {checkpoint['epoch']}; input: (batch, {seq_len}, 4, 128, 128)")
    print("Outputs: standardized intensity (current + configured horizons), log-variance, RI logit")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the trained RMPS checkpoint to ONNX")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_RUN / "best.pt")
    parser.add_argument("--out", type=Path, default=DEFAULT_RUN / "best.onnx")
    args = parser.parse_args()
    export(args.checkpoint, args.out)


if __name__ == "__main__":
    main()
