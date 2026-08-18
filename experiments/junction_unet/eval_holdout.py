"""按 split 评测 hold-out：检测 F1、类型、近失配 FP、overlap Dice，并按桶汇总。"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.junction_unet.config import (
    DEFAULT_PATCH_SIZE,
    DEFAULT_SEED,
    JUNCTION_F1_RADIUS_PX,
    PEAK_THRESHOLD,
    TYPE_CLASS_NAMES,
)
from experiments.junction_unet.dataset import record_to_arrays
from experiments.junction_unet.eval import (
    BinaryCounts,
    junction_detection_counts,
    mask_dice_iou,
    near_miss_false_positive_counts,
    type_confusion_and_macro_f1,
)
from experiments.junction_unet.eval_probe import load_model
from experiments.junction_unet.infer import infer_hints
from experiments.junction_unet.manifest import ManifestRecord, build_manifest, load_manifest
from experiments.junction_unet.model import JunctionUNet
from experiments.junction_unet.relation_scenes import RelationSceneSpec, enumerate_base_specs
from experiments.junction_unet.train import resolve_device


def _empty_confusion() -> dict[str, dict[str, int]]:
    return {src: {dst: 0 for dst in TYPE_CLASS_NAMES} for src in TYPE_CLASS_NAMES}


def _add_confusion(acc: dict[str, dict[str, int]], extra: dict[str, dict[str, int]]) -> None:
    for src in TYPE_CLASS_NAMES:
        for dst in TYPE_CLASS_NAMES:
            acc[src][dst] += int(extra.get(src, {}).get(dst, 0))


def type_macro_f1_from_confusion(confusion: dict[str, dict[str, int]]) -> float:
    by_kind: dict[str, BinaryCounts] = {name: BinaryCounts() for name in TYPE_CLASS_NAMES}
    for truth_name, row in confusion.items():
        for pred_name, count in row.items():
            if truth_name == pred_name:
                by_kind[truth_name].tp += int(count)
            else:
                by_kind[truth_name].fn += int(count)
                by_kind[pred_name].fp += int(count)
    return float(np.mean([by_kind[name].f1() for name in TYPE_CLASS_NAMES]))


def _prf(counts: BinaryCounts) -> dict[str, float | int]:
    return {
        "tp": counts.tp,
        "fp": counts.fp,
        "fn": counts.fn,
        "precision": counts.precision(),
        "recall": counts.recall(),
        "f1_2px": counts.f1(),
    }


def load_holdout_records(
    *,
    manifest: Path | None,
    scenes: int | None,
    seed: int,
    include_l3: bool,
    split: str,
    include_gold: bool,
    limit: int | None,
) -> list[ManifestRecord]:
    assert split in {"train", "val", "test"}, split
    if manifest is not None:
        records = load_manifest(manifest)
    else:
        assert scenes is not None and scenes > 0, "需要 --manifest 或 --scenes"
        specs = enumerate_base_specs(scenes, seed=seed)
        records = build_manifest(specs, include_l3=include_l3)
    selected = [
        record
        for record in records
        if record.split == split and (include_gold or not record.is_qualitative_gold)
    ]
    assert selected, f"{split} split 为空"
    if limit is not None:
        assert limit > 0, limit
        selected = selected[:limit]
    return selected


def score_holdout_records(
    model: JunctionUNet,
    device: torch.device,
    records: list[ManifestRecord],
    *,
    peak_threshold: float = PEAK_THRESHOLD,
    match_radius_px: float = JUNCTION_F1_RADIUS_PX,
    patch_size: int = DEFAULT_PATCH_SIZE,
    decode_mode: str = "centroid",
) -> dict[str, Any]:
    assert records, "hold-out 记录为空"
    detection = BinaryCounts()
    confusion = _empty_confusion()
    near_hits = 0
    near_total = 0
    dice_sum = 0.0
    dice_count = 0
    by_bucket: dict[str, dict[str, BinaryCounts]] = defaultdict(lambda: defaultdict(BinaryCounts))
    rows: list[dict[str, Any]] = []
    for record in records:
        sample = record_to_arrays(record)
        spec = RelationSceneSpec(**record.spec)
        _hints, maps, peaks = infer_hints(
            model,
            sample["image"],
            device=device,
            stroke_width=spec.stroke_width,
            patch_size=patch_size,
            decode_mode=decode_mode,
            threshold=peak_threshold,
        )
        counts = junction_detection_counts(sample["junctions"], peaks, radius_px=match_radius_px)
        _macro, case_confusion = type_confusion_and_macro_f1(
            sample["junctions"], peaks, radius_px=match_radius_px
        )
        hits, n_clear = near_miss_false_positive_counts(
            sample["clearances"], peaks, radius_px=match_radius_px
        )
        pred_overlap = maps.get("overlap")
        dice = float("nan")
        if pred_overlap is not None:
            dice, _iou = mask_dice_iou(pred_overlap, sample["overlap"])
            if not math.isnan(dice):
                dice_sum += dice
                dice_count += 1
        detection.tp += counts.tp
        detection.fp += counts.fp
        detection.fn += counts.fn
        _add_confusion(confusion, case_confusion)
        near_hits += hits
        near_total += n_clear
        bucket_values = {
            "relation": spec.relation,
            "variant": record.variant,
            "sample_role": spec.sample_role,
            "n_distractors": str(spec.n_distractors),
            "render_family": "l3" if record.variant.startswith("L3_") else record.variant,
        }
        for bucket_name, bucket_value in bucket_values.items():
            bucket_counts = by_bucket[bucket_name][bucket_value]
            bucket_counts.tp += counts.tp
            bucket_counts.fp += counts.fp
            bucket_counts.fn += counts.fn
        rows.append(
            {
                "base_scene_id": record.base_scene_id,
                "split": record.split,
                "variant": record.variant,
                "relation": spec.relation,
                "sample_role": spec.sample_role,
                "n_distractors": spec.n_distractors,
                "n_truth": len(sample["junctions"]),
                "n_pred": len(peaks),
                "tp": counts.tp,
                "fp": counts.fp,
                "fn": counts.fn,
                "f1_2px": counts.f1(),
                "heatmap_max": float(maps["heatmap"].max()),
                "overlap_dice": dice,
                "near_miss_hits": hits,
                "n_clearances": n_clear,
            }
        )
    buckets = {
        bucket_name: {key: _prf(value) for key, value in sorted(items.items())}
        for bucket_name, items in by_bucket.items()
    }
    return {
        "n_records": len(records),
        "peak_threshold": peak_threshold,
        "match_radius_px": match_radius_px,
        "decode_mode": decode_mode,
        "totals": {
            **_prf(detection),
            "type_macro_f1": type_macro_f1_from_confusion(confusion),
            "near_miss_fp_rate": 0.0 if near_total == 0 else near_hits / near_total,
            "near_miss_hits": near_hits,
            "n_clearances": near_total,
            "overlap_dice": dice_sum / dice_count if dice_count else float("nan"),
        },
        "type_confusion": confusion,
        "buckets": buckets,
        "scenes": rows,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="按 split 评测交点 hold-out")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--scenes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--include-l3", action="store_true")
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--include-gold", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--decode-mode", choices=("centroid", "nms", "centroid_nms"), default="centroid")
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    assert args.manifest is not None or args.scenes is not None, "需要 --manifest 或 --scenes"
    device = resolve_device(args.device)
    model, payload = load_model(args.checkpoint, device)
    config = payload.get("config") or {}
    patch_size = int(config.get("patch_size", DEFAULT_PATCH_SIZE))
    records = load_holdout_records(
        manifest=args.manifest,
        scenes=args.scenes,
        seed=args.seed,
        include_l3=args.include_l3,
        split=args.split,
        include_gold=args.include_gold,
        limit=args.limit,
    )
    report = score_holdout_records(
        model,
        device,
        records,
        patch_size=patch_size,
        decode_mode=args.decode_mode,
    )
    report["checkpoint"] = str(args.checkpoint)
    report["ckpt_epoch"] = int(payload.get("epoch", -1))
    report["split"] = args.split
    report["include_l3"] = any(record.variant.startswith("L3_") for record in records)
    summary = {
        "checkpoint": report["checkpoint"],
        "split": args.split,
        "n_records": report["n_records"],
        "totals": report["totals"],
        "buckets": report["buckets"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=True))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
