"""固定干净合成评测集：按场景报 F1，并支持峰值解码消融。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from experiments.junction_unet.config import JUNCTION_F1_RADIUS_PX, PEAK_THRESHOLD
from experiments.junction_unet.eval import junction_detection_counts
from experiments.junction_unet.infer import infer_hints
from experiments.junction_unet.model import JunctionUNet
from experiments.junction_unet.relation_scenes import clean_probe_specs, materialize_spec, render_scene
from experiments.junction_unet.train import load_checkpoint, resolve_device


def load_model(checkpoint: Path, device: torch.device) -> tuple[JunctionUNet, dict[str, Any]]:
    assert checkpoint.exists(), checkpoint
    payload = load_checkpoint(checkpoint, device)
    config = payload["config"]
    model = JunctionUNet(
        base_channels=int(config["base_channels"]),
        depth=int(config["depth"]),
        include_overlap_head=bool(config["include_overlap_head"]),
    ).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model, payload


def score_clean_probe(
    model: JunctionUNet,
    device: torch.device,
    *,
    decode_mode: str,
    nms_radius: float | None,
    peak_threshold: float = PEAK_THRESHOLD,
    match_radius_px: float = JUNCTION_F1_RADIUS_PX,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    tp = fp = fn = 0
    for spec in clean_probe_specs():
        scene = materialize_spec(spec)
        image, _primitives = render_scene(scene, antialiased=True)
        _hints, maps, peaks = infer_hints(
            model,
            image,
            device=device,
            stroke_width=spec.stroke_width,
            decode_mode=decode_mode,
            nms_radius=nms_radius,
            threshold=peak_threshold,
        )
        counts = junction_detection_counts(scene.junctions, peaks, radius_px=match_radius_px)
        name = spec.relation if spec.angle_degrees is None else f"{spec.relation}_{int(spec.angle_degrees)}"
        if spec.sample_role == "near_miss":
            name = "near_miss_x"
        row = {
            "scene": name,
            "sample_role": spec.sample_role,
            "n_truth": len(scene.junctions),
            "n_pred": len(peaks),
            "tp": counts.tp,
            "fp": counts.fp,
            "fn": counts.fn,
            "precision": counts.precision(),
            "recall": counts.recall(),
            "f1_2px": counts.f1(),
            "heatmap_max": float(maps["heatmap"].max()),
        }
        rows.append(row)
        tp += counts.tp
        fp += counts.fp
        fn += counts.fn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "decode_mode": decode_mode,
        "nms_radius": nms_radius,
        "peak_threshold": peak_threshold,
        "match_radius_px": match_radius_px,
        "totals": {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1_2px": f1},
        "scenes": rows,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="干净合成集评测交点峰值")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--decode-mode", choices=("centroid", "nms", "centroid_nms"), default="centroid")
    parser.add_argument("--nms-radius", type=float, default=None)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    model, payload = load_model(args.checkpoint, device)
    report = score_clean_probe(
        model,
        device,
        decode_mode=args.decode_mode,
        nms_radius=args.nms_radius,
    )
    report["checkpoint"] = str(args.checkpoint)
    report["ckpt_epoch"] = int(payload.get("epoch", -1))
    text = json.dumps(report, indent=2, ensure_ascii=True)
    print(text)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
