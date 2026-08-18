"""数据集在线渲染与训练烟测、断点续训。"""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import torch

from experiments.junction_unet.config import (
    PEAK_THRESHOLD,
    PILOT_BASE_SCENE_COUNT,
    PILOT_MID_SCENE_COUNT,
    JunctionTrainConfig,
)
from experiments.junction_unet.dataset import JunctionDataset, record_to_arrays
from experiments.junction_unet.manifest import build_manifest
from experiments.junction_unet.relation_scenes import enumerate_base_specs
from experiments.junction_unet.train import config_for_mode, loss_weights, run_training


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


def test_config_for_mode_uses_unified_threshold_and_scale_scenes() -> None:
    args = Namespace(device="cuda:2", epochs=None, scenes=None)
    config = config_for_mode("pilot", args)
    assert config.base_scene_count == PILOT_MID_SCENE_COUNT
    assert config.max_epochs == 5
    assert abs(config.peak_threshold - 0.9) < 1e-12
    assert abs(config.peak_threshold - PEAK_THRESHOLD) < 1e-12
    scaled = config_for_mode(
        "pilot",
        Namespace(device="cuda:3", epochs=None, scenes=PILOT_BASE_SCENE_COUNT),
    )
    assert scaled.base_scene_count == PILOT_BASE_SCENE_COUNT
    assert abs(scaled.peak_threshold - 0.9) < 1e-12


def test_config_for_mode_multitask_enables_type_and_overlap_losses() -> None:
    heatmap_only = config_for_mode("pilot", Namespace(device="cuda:0", epochs=None, scenes=None))
    assert heatmap_only.heatmap_only is True
    heatmap_w, type_w, overlap_w = loss_weights(heatmap_only)
    assert heatmap_w > 0.0
    assert type_w == 0.0
    assert overlap_w == 0.0
    multitask = config_for_mode(
        "pilot",
        Namespace(device="cuda:0", epochs=None, scenes=None, multitask=True),
    )
    assert multitask.heatmap_only is False
    heatmap_w, type_w, overlap_w = loss_weights(multitask)
    assert heatmap_w > 0.0
    assert type_w > 0.0
    assert overlap_w > 0.0
    assert bool(multitask.extra["multitask"]) is True


def test_config_for_mode_include_l3_lr_and_init_from() -> None:
    pilot = config_for_mode(
        "pilot",
        Namespace(device="cuda:2", epochs=None, scenes=None, multitask=True),
    )
    assert pilot.include_l3 is False
    assert abs(pilot.learning_rate - JunctionTrainConfig().learning_rate) < 1e-12
    warmed = config_for_mode(
        "pilot",
        Namespace(
            device="cuda:2",
            epochs=8,
            scenes=PILOT_BASE_SCENE_COUNT,
            multitask=True,
            include_l3=True,
            lr=1e-4,
            init_from=Path("experiments/junction_unet/runs/pilot_5000_multitask_ft/best.pt"),
        ),
    )
    assert warmed.include_l3 is True
    assert abs(warmed.learning_rate - 1e-4) < 1e-12
    assert warmed.max_epochs == 8
    assert warmed.base_scene_count == PILOT_BASE_SCENE_COUNT
    assert warmed.extra["init_from"].endswith("pilot_5000_multitask_ft/best.pt")
    full = config_for_mode("full", Namespace(device="cuda:0", epochs=None, scenes=None))
    assert full.include_l3 is True


def test_init_from_restarts_epoch_without_optimizer(tmp_path: Path) -> None:
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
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
    first = run_training(config, first_dir)
    assert first["history"]
    assert int(first["history"][0]["epoch"]) == 0
    second = run_training(config, second_dir, init_from=first_dir / "best.pt")
    assert second["history"]
    assert int(second["history"][0]["epoch"]) == 0
    first_payload = torch.load(first_dir / "last.pt", map_location="cpu", weights_only=False)
    second_payload = torch.load(second_dir / "last.pt", map_location="cpu", weights_only=False)
    first_opt_state = first_payload["optimizer_state"]["state"]
    second_opt_state = second_payload["optimizer_state"]["state"]
    assert first_opt_state, "首轮优化器应已有状态"
    assert second_opt_state, "warm-start 后仍会训练一个 epoch"
    first_step = next(iter(first_opt_state.values()))["step"]
    second_step = next(iter(second_opt_state.values()))["step"]
    assert int(second_step) <= int(first_step) + 1
