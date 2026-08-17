"""在线渲染关系场景。同一 baseSceneId 的全部退化共享 split，不把真实图纳入。"""

from __future__ import annotations

from typing import Any

import numpy as np

from experiments.detector_probe.degrade import L3_PRESETS
from experiments.junction_unet.geometry_relations import collect_truth_relations
from experiments.junction_unet.manifest import ManifestRecord
from experiments.junction_unet.relation_scenes import RelationSceneSpec, materialize_spec, render_scene
from experiments.junction_unet.targets import build_targets

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:  # pragma: no cover
    torch = None
    Dataset = object  # type: ignore[misc, assignment]


L3_BY_NAME = {preset.name: preset for preset in L3_PRESETS}


def record_to_arrays(record: ManifestRecord) -> dict[str, Any]:
    spec = RelationSceneSpec(**record.spec)
    scene = materialize_spec(spec)
    degradation = L3_BY_NAME[record.degradation_name] if record.degradation_name else None
    image, primitives = render_scene(
        scene,
        antialiased=record.antialiased,
        degradation=degradation,
    )
    junctions, clearances = collect_truth_relations(primitives)
    targets = build_targets(
        primitives,
        junctions,
        canvas_size=spec.canvas_size,
    )
    return {
        "image": image,
        "heatmap": targets["heatmap"],
        "type_index": targets["type_index"],
        "type_weight": targets["type_weight"],
        "overlap": targets["overlap"],
        "primitives": primitives,
        "junctions": junctions,
        "clearances": clearances,
        "base_scene_id": record.base_scene_id,
        "split": record.split,
        "variant": record.variant,
        "sample_role": spec.sample_role,
        "relation": spec.relation,
    }


class JunctionDataset(Dataset):
    """按 manifest 在线渲染。num_workers 必须为 0 才能在 MPS 上稳定。"""

    def __init__(self, records: list[ManifestRecord]) -> None:
        assert torch is not None, "训练数据集需要安装 torch"
        self.records = list(records)
        assert self.records, "数据集不能为空"

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = record_to_arrays(self.records[index])
        image = sample["image"].astype(np.float32) / 255.0
        return {
            "image": torch.from_numpy(image).unsqueeze(0),
            "heatmap": torch.from_numpy(sample["heatmap"]),
            "type_index": torch.from_numpy(sample["type_index"]),
            "type_weight": torch.from_numpy(sample["type_weight"]),
            "overlap": torch.from_numpy(sample["overlap"]),
            "base_scene_id": sample["base_scene_id"],
            "sample_role": sample["sample_role"],
            "relation": sample["relation"],
            "variant": sample["variant"],
        }
