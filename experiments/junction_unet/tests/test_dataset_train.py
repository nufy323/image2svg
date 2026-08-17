"""数据集在线渲染与训练烟测、断点续训。"""

from __future__ import annotations

from pathlib import Path

import torch

from experiments.junction_unet.config import JunctionTrainConfig
from experiments.junction_unet.dataset import JunctionDataset, record_to_arrays
from experiments.junction_unet.manifest import build_manifest
from experiments.junction_unet.relation_scenes import enumerate_base_specs
from experiments.junction_unet.train import run_training


def test_dataset_item_shapes() -> None:
    specs = enumerate_base_specs(8, seed=0, canvas_size=32)
    records = [record for record in build_manifest(specs, include_l3=False) if record.split == "train"]
    sample = record_to_arrays(records[0])
    assert sample["image"].shape == (32, 32)
    assert sample["heatmap"].shape == (32, 32)
    dataset = JunctionDataset(records[:2])
    item = dataset[0]
    assert item["image"].shape == (1, 32, 32)
    assert item["heatmap"].shape == (32, 32)
    assert item["type_index"].dtype == torch.int64


def test_train_smoke_and_resume(tmp_path: Path) -> None:
    output_dir = tmp_path / "run"
    config = JunctionTrainConfig(
        seed=0,
        device="cpu",
        patch_size=32,
        canvas_size=32,
        base_scene_count=8,
        include_l3=False,
        batch_size=2,
        gradient_accumulation_steps=1,
        max_epochs=1,
        patience=2,
        base_channels=8,
        depth=2,
        extra={"mode": "smoke"},
    )
    first = run_training(config, output_dir)
    assert (output_dir / "last.pt").exists()
    assert (output_dir / "best.pt").exists()
    assert (output_dir / "split_manifest.json").exists()
    assert (output_dir / "config.json").exists()
    assert first["history"]
    first_row = first["history"][0]
    for key in (
        "train_type",
        "val_type",
        "train_overlap",
        "val_overlap",
        "val_f1_2px",
        "val_fp_per_image",
    ):
        assert key in first_row, key
    assert first["best_f1"] >= 0.0
    first_payload = torch.load(output_dir / "last.pt", map_location="cpu", weights_only=False)
    first_lrs = [float(group["lr"]) for group in first_payload["optimizer_state"]["param_groups"]]
    assert first_lrs, "optimizer param_groups 不能为空"
    resumed = run_training(
        JunctionTrainConfig(**{**config.to_dict(), "max_epochs": 2}),
        output_dir,
        resume_path=output_dir / "last.pt",
    )
    assert any(int(row["epoch"]) == 1 for row in resumed["history"])
    assert all(lr < config.learning_rate for lr in first_lrs), first_lrs
