"""hold-out 评测：分桶汇总、类型 macro-F1、manifest 过滤。"""

from __future__ import annotations

from pathlib import Path

import torch

from experiments.junction_unet.eval_holdout import (
    load_holdout_records,
    score_holdout_records,
    type_macro_f1_from_confusion,
)
from experiments.junction_unet.manifest import build_manifest
from experiments.junction_unet.model import JunctionUNet
from experiments.junction_unet.relation_scenes import enumerate_base_specs


def test_type_macro_f1_from_confusion_penalizes_mismatch() -> None:
    perfect = {
        "X": {"X": 4, "T": 0, "L": 0, "tangent": 0},
        "T": {"X": 0, "T": 1, "L": 0, "tangent": 0},
        "L": {"X": 0, "T": 0, "L": 1, "tangent": 0},
        "tangent": {"X": 0, "T": 0, "L": 0, "tangent": 1},
    }
    mismatched = {
        "X": {"X": 4, "T": 0, "L": 0, "tangent": 0},
        "T": {"X": 1, "T": 0, "L": 0, "tangent": 0},
        "L": {"X": 1, "T": 0, "L": 0, "tangent": 0},
        "tangent": {"X": 0, "T": 0, "L": 0, "tangent": 0},
    }
    assert type_macro_f1_from_confusion(perfect) > type_macro_f1_from_confusion(mismatched)


def test_load_holdout_records_skips_gold_and_respects_limit(tmp_path: Path) -> None:
    specs = enumerate_base_specs(8, seed=0, canvas_size=32)
    records = build_manifest(specs, include_l3=False)
    manifest = tmp_path / "split_manifest.json"
    from experiments.junction_unet.manifest import save_manifest

    save_manifest(records, manifest)
    train = load_holdout_records(
        manifest=manifest,
        scenes=None,
        seed=0,
        include_l3=False,
        split="train",
        include_gold=False,
        limit=2,
    )
    assert len(train) == 2
    assert all(not record.is_qualitative_gold for record in train)
    assert all(record.split == "train" for record in train)


def test_score_holdout_records_has_bucket_totals() -> None:
    specs = enumerate_base_specs(8, seed=0, canvas_size=32)
    records = [
        record
        for record in build_manifest(specs, include_l3=False)
        if record.split == "train" and not record.is_qualitative_gold
    ][:2]
    assert records
    device = torch.device("cpu")
    model = JunctionUNet(base_channels=8, depth=2).to(device)
    model.eval()
    report = score_holdout_records(
        model,
        device,
        records,
        patch_size=32,
    )
    assert report["n_records"] == len(records)
    for key in ("tp", "fp", "fn", "f1_2px", "type_macro_f1", "near_miss_fp_rate", "overlap_dice"):
        assert key in report["totals"], key
    assert "relation" in report["buckets"]
    assert "variant" in report["buckets"]
    assert len(report["scenes"]) == len(records)
