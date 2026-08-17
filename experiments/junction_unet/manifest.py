"""按 baseSceneId 切分，同一几何的干净/二值/L3 变体必须落在同一 split。"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from experiments.detector_probe.degrade import L3_PRESETS
from experiments.junction_unet.config import (
    TEST_SPLIT_FRACTION,
    TRAIN_SPLIT_FRACTION,
    VAL_SPLIT_FRACTION,
)
from experiments.junction_unet.relation_scenes import RelationSceneSpec, qualitative_gold_specs


SPLIT_NAMES = ("train", "val", "test")
RENDER_VARIANTS = (
    {"name": "clean_aa", "antialiased": True, "degradation": None},
    {"name": "binary", "antialiased": False, "degradation": None},
)


@dataclass(frozen=True)
class ManifestRecord:
    base_scene_id: str
    split: str
    spec: dict[str, object]
    variant: str
    antialiased: bool
    degradation_name: str | None
    is_qualitative_gold: bool = False

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def split_for_base_scene_id(
    base_scene_id: str,
    *,
    train_fraction: float = TRAIN_SPLIT_FRACTION,
    val_fraction: float = VAL_SPLIT_FRACTION,
    test_fraction: float = TEST_SPLIT_FRACTION,
) -> str:
    assert abs(train_fraction + val_fraction + test_fraction - 1.0) < 1e-9
    digest = hashlib.sha256(base_scene_id.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % 10_000
    train_cut = int(train_fraction * 10_000)
    val_cut = train_cut + int(val_fraction * 10_000)
    if bucket < train_cut:
        return "train"
    if bucket < val_cut:
        return "val"
    return "test"


def _variant_records(
    spec: RelationSceneSpec,
    split: str,
    *,
    include_l3: bool,
    is_gold: bool,
) -> list[ManifestRecord]:
    from experiments.junction_unet.relation_scenes import canonical_base_scene_id

    base_id = canonical_base_scene_id(spec)
    records = [
        ManifestRecord(
            base_scene_id=base_id,
            split=split,
            spec=spec.to_dict(),
            variant=str(variant["name"]),
            antialiased=bool(variant["antialiased"]),
            degradation_name=None,
            is_qualitative_gold=is_gold,
        )
        for variant in RENDER_VARIANTS
    ]
    if include_l3:
        for preset in L3_PRESETS:
            records.append(
                ManifestRecord(
                    base_scene_id=base_id,
                    split=split,
                    spec=spec.to_dict(),
                    variant=f"L3_{preset.name}",
                    antialiased=True,
                    degradation_name=preset.name,
                    is_qualitative_gold=is_gold,
                )
            )
    return records


def build_manifest(
    specs: list[RelationSceneSpec],
    *,
    include_l3: bool = True,
    force_test_gold: bool = True,
) -> list[ManifestRecord]:
    records: list[ManifestRecord] = []
    gold_specs = qualitative_gold_specs() if force_test_gold else []
    gold_ids = {spec.qualitative_name for spec in gold_specs}
    for spec in specs:
        from experiments.junction_unet.relation_scenes import canonical_base_scene_id

        split = split_for_base_scene_id(canonical_base_scene_id(spec))
        records.extend(_variant_records(spec, split, include_l3=include_l3, is_gold=False))
    for spec in gold_specs:
        if spec.qualitative_name in gold_ids:
            records.extend(_variant_records(spec, "test", include_l3=include_l3, is_gold=True))
    _assert_no_split_leakage(records)
    return records


def _assert_no_split_leakage(records: list[ManifestRecord]) -> None:
    by_id: dict[str, set[str]] = {}
    for record in records:
        by_id.setdefault(record.base_scene_id, set()).add(record.split)
    leaked = {scene_id: splits for scene_id, splits in by_id.items() if len(splits) > 1}
    assert not leaked, f"同一 baseSceneId 跨 split: {leaked}"


def save_manifest(records: list[ManifestRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [record.to_dict() for record in records]
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")


def load_manifest(path: Path) -> list[ManifestRecord]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [ManifestRecord(**item) for item in payload]


def records_for_split(records: list[ManifestRecord], split: str) -> list[ManifestRecord]:
    assert split in SPLIT_NAMES, split
    return [record for record in records if record.split == split]
