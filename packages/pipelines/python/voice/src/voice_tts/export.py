"""Export trained model: PyTorch checkpoint + safetensors weights + optional ONNX."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file


def export(checkpoint: str, out_dir: str = "exports") -> dict:
    """Copy latest.pt, write model.safetensors + model_config.json, try ONNX."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    pt_path = out / "model.pt"
    shutil.copy(checkpoint, pt_path)

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model_state = state["model"]
    cfg = state["config"]

    safetensors_path = out / "model.safetensors"
    save_file(model_state, str(safetensors_path))
    (out / "model_config.json").write_text(json.dumps(cfg, indent=2))

    result = {
        "pytorch": str(pt_path),
        "safetensors": str(safetensors_path),
        "onnx": None,
        "onnx_verified": False,
    }

    try:
        result["onnx"] = _export_onnx(checkpoint, state, cfg, out / "model.onnx")
    except Exception as exc:  # noqa: BLE001 - ONNX is best-effort
        result["onnx_error"] = str(exc)

    result["onnx_verified"] = result["onnx"] is not None

    (out / "export_report.json").write_text(json.dumps(result, indent=2))
    return result


def _export_onnx(ckpt_path: str, state: dict, cfg: dict, path: Path) -> str | None:
    """Export the mel decoder to ONNX and verify the graph.

    Only the decoder is exported: the length regulator's dynamic
    repeat_interleave is fragile under ONNX. onnxruntime has no cp315
    wheels, so verification uses onnx.checker (requires the `onnx` extra).
    """
    import onnx
    from torch import nn

    from .model import MicroTTS
    from .text import CharVocab

    vocab = CharVocab.load(Path(ckpt_path).parent / "vocab.json")

    model = MicroTTS(
        vocab_size=vocab.size,
        d_model=cfg["model"]["d_model"],
        n_mels=cfg["features"]["n_mels"],
        mel_layers=cfg["model"].get("mel_layers", 4),
        dropout=cfg["model"].get("dropout", 0.0),
    )
    model.load_state_dict(state["model"])
    model.eval()

    # The full model isn't ONNX-friendly (repeat_interleave with dynamic
    # counts is fragile). Export decoder alone: (B, d_model, T) -> mel.
    # input (B, d_model, T) -> mel (B, n_mels, T).
    class DecoderOnly(nn.Module):
        def __init__(self, dec: nn.Module) -> None:
            super().__init__()
            self.dec = dec

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.dec(x)

    wrapper = DecoderOnly(model.decoder).eval()
    d = cfg["model"]["d_model"]
    dummy = torch.randn(1, d, 32)
    torch.onnx.export(
        wrapper,
        dummy,
        str(path),
        input_names=["hidden"],
        output_names=["mel"],
        dynamic_axes={"hidden": {2: "frames"}, "mel": {2: "frames"}},
        opset_version=17,
    )

    onnx.checker.check_model(str(path))
    wrapper(dummy)
    return str(path)
