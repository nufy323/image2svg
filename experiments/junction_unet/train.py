"""MPS 训练入口：固定种子、断点续训、best/last checkpoint、配置快照。"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from experiments.junction_unet.config import JunctionTrainConfig
from experiments.junction_unet.dataset import JunctionDataset
from experiments.junction_unet.losses import junction_losses
from experiments.junction_unet.manifest import (
    ManifestRecord,
    build_manifest,
    records_for_split,
    save_manifest,
)
from experiments.junction_unet.model import JunctionUNet
from experiments.junction_unet.relation_scenes import enumerate_base_specs


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if name == "mps":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def code_version() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            text=True,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return "unknown"


def collate_skip_meta(batch: list[dict[str, Any]]) -> dict[str, Any]:
    tensor_keys = ("image", "heatmap", "type_index", "type_weight", "overlap")
    collated: dict[str, Any] = {
        key: torch.stack([item[key] for item in batch], dim=0) for key in tensor_keys
    }
    for key in ("base_scene_id", "sample_role", "relation", "variant"):
        collated[key] = [item[key] for item in batch]
    return collated


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path: Path, map_location: str | torch.device) -> dict[str, Any]:
    return torch.load(path, map_location=map_location, weights_only=False)


def _append_metric_row(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    json_path = path.with_suffix(".jsonl")
    with json_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=True) + "\n")
    csv_path = path.with_suffix(".csv")
    write_header = not csv_path.exists()
    keys = list(row.keys())
    with csv_path.open("a", encoding="utf-8") as handle:
        if write_header:
            handle.write(",".join(keys) + "\n")
        handle.write(",".join(str(row[key]) for key in keys) + "\n")


@torch.no_grad()
def evaluate_epoch(
    model: JunctionUNet,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {}
    count = 0
    for batch in loader:
        moved = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in batch.items()
        }
        outputs = model(moved["image"])
        losses = junction_losses(outputs, moved)
        for key, value in losses.items():
            totals[key] = totals.get(key, 0.0) + float(value.detach().cpu())
        count += 1
    assert count > 0, "验证集为空"
    return {key: value / count for key, value in totals.items()}


def train_one_epoch(
    model: JunctionUNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    accumulation_steps: int,
    clip_norm: float,
    scaler: torch.amp.GradScaler | None = None,
) -> dict[str, float]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    totals: dict[str, float] = {}
    count = 0
    for step, batch in enumerate(loader, start=1):
        moved = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in batch.items()
        }
        if scaler is not None:
            with torch.autocast(device_type=device.type, dtype=torch.float16):
                outputs = model(moved["image"])
                losses = junction_losses(outputs, moved)
                loss = losses["total"] / accumulation_steps
            scaler.scale(loss).backward()
        else:
            outputs = model(moved["image"])
            losses = junction_losses(outputs, moved)
            loss = losses["total"] / accumulation_steps
            loss.backward()
        if step % accumulation_steps == 0 or step == len(loader):
            if scaler is not None:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        for key, value in losses.items():
            totals[key] = totals.get(key, 0.0) + float(value.detach().cpu())
        count += 1
    assert count > 0, "训练集为空"
    return {key: value / count for key, value in totals.items()}


def build_loaders(
    records: list[ManifestRecord],
    config: JunctionTrainConfig,
) -> tuple[DataLoader, DataLoader]:
    train_records = records_for_split(records, "train")
    val_records = records_for_split(records, "val")
    if not val_records:
        train_ids = list(dict.fromkeys(record.base_scene_id for record in train_records))
        assert train_ids, "train split 为空"
        moved_id = train_ids[-1]
        val_records = [record for record in train_records if record.base_scene_id == moved_id]
        train_records = [record for record in train_records if record.base_scene_id != moved_id]
    assert train_records and val_records, "train/val 不能为空"
    train_loader = DataLoader(
        JunctionDataset(train_records),
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        collate_fn=collate_skip_meta,
    )
    val_loader = DataLoader(
        JunctionDataset(val_records),
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        collate_fn=collate_skip_meta,
    )
    return train_loader, val_loader


def run_training(
    config: JunctionTrainConfig,
    output_dir: Path,
    *,
    resume_path: Path | None = None,
) -> dict[str, Any]:
    set_seed(config.seed)
    device = resolve_device(config.device)
    output_dir.mkdir(parents=True, exist_ok=True)
    specs = enumerate_base_specs(
        config.base_scene_count,
        seed=config.seed,
        canvas_size=config.canvas_size,
    )
    records = build_manifest(specs, include_l3=config.include_l3)
    save_manifest(records, output_dir / "split_manifest.json")
    (output_dir / "config.json").write_text(
        json.dumps({**config.to_dict(), "code_version": code_version()}, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )
    train_loader, val_loader = build_loaders(records, config)
    model = JunctionUNet(
        base_channels=config.base_channels,
        depth=config.depth,
        include_overlap_head=config.include_overlap_head,
    ).to(device)
    optimizer = AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, config.max_epochs))
    scaler = None
    if config.use_amp and device.type == "cuda":
        scaler = torch.amp.GradScaler("cuda")
    start_epoch = 0
    best_val = float("inf")
    patience_left = config.patience
    if resume_path is not None:
        payload = load_checkpoint(resume_path, device)
        model.load_state_dict(payload["model_state"])
        optimizer.load_state_dict(payload["optimizer_state"])
        start_epoch = int(payload["epoch"]) + 1
        best_val = float(payload.get("best_val", best_val))
        saved_max_epochs = int(payload.get("config", {}).get("max_epochs", start_epoch))
        if config.max_epochs > saved_max_epochs:
            for group in optimizer.param_groups:
                group["lr"] = config.learning_rate
                group["initial_lr"] = config.learning_rate
            remaining_epochs = max(1, config.max_epochs - start_epoch)
            scheduler = CosineAnnealingLR(optimizer, T_max=remaining_epochs)
        else:
            scheduler.load_state_dict(payload["scheduler_state"])
    history: list[dict[str, object]] = []
    for epoch in range(start_epoch, config.max_epochs):
        train_losses = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            accumulation_steps=config.gradient_accumulation_steps,
            clip_norm=config.gradient_clip_norm,
            scaler=scaler,
        )
        val_losses = evaluate_epoch(model, val_loader, device)
        scheduler.step()
        row = {
            "epoch": epoch,
            "train_total": train_losses["total"],
            "val_total": val_losses["total"],
            "train_heatmap": train_losses["heatmap"],
            "val_heatmap": val_losses["heatmap"],
        }
        history.append(row)
        _append_metric_row(output_dir / "metrics", row)
        payload = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "best_val": best_val,
            "config": config.to_dict(),
            "code_version": code_version(),
        }
        save_checkpoint(output_dir / "last.pt", payload)
        if val_losses["total"] < best_val:
            best_val = val_losses["total"]
            patience_left = config.patience
            save_checkpoint(output_dir / "best.pt", {**payload, "best_val": best_val})
        else:
            patience_left -= 1
            if patience_left <= 0:
                break
    return {"history": history, "best_val": best_val, "device": str(device)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练交点 U-Net")
    parser.add_argument("--mode", choices=("smoke", "overfit", "pilot", "full"), default="smoke")
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/junction_unet/runs/default"))
    parser.add_argument("--device", default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    return parser.parse_args()


def config_for_mode(mode: str, args: argparse.Namespace) -> JunctionTrainConfig:
    counts = {"smoke": 32, "overfit": 8, "pilot": 256, "full": 30000}
    epochs = {"smoke": 1, "overfit": 20, "pilot": 5, "full": 80}
    extra = {"mode": mode}
    return JunctionTrainConfig(
        device=args.device or JunctionTrainConfig().device,
        base_scene_count=counts[mode],
        max_epochs=args.epochs or epochs[mode],
        include_l3=mode == "full",
        extra=extra,
    )


def main() -> None:
    args = parse_args()
    config = config_for_mode(args.mode, args)
    run_training(config, args.output_dir, resume_path=args.resume)


if __name__ == "__main__":
    main()
