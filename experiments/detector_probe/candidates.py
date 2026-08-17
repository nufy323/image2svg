"""三级候选表：主候选 / 互斥候选组 / 残余碎片。

原始 LSD 边缘表是调试产物，不是给 VLM 的候选表。给模型看的坐标可以量化，
回填必须使用这里保存的原始浮点参数。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from experiments.detector_probe.config import COORDINATE_GRID, DetectorConfig
from experiments.detector_probe.detect import PipelineResult, residue_short_stroke_max_px

Kind = Literal["line", "circle", "arc", "polyline"]
Tier = Literal["primary", "conflict", "residue"]


@dataclass(frozen=True)
class CandidateRecord:
    id: str
    kind: Kind
    tier: Tier
    params: dict[str, float]
    source: str
    support_px: int
    fit_residual: float
    confidence: float
    conflict_group: int | None
    stroke_width_estimate: float | None
    member_edge_indices: tuple[int, ...] = ()
    reject_reason: str | None = None
    gap_flags: tuple[str, ...] = ()
    path_deviation: float | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["member_edge_indices"] = list(self.member_edge_indices)
        payload["gap_flags"] = list(self.gap_flags)
        return payload


def _stable_line_id(index: int, start: np.ndarray, end: np.ndarray) -> str:
    yx = (float(start[1] + end[1]), float(start[0] + end[0]))
    return f"L{index:04d}_{int(round(yx[0]))}_{int(round(yx[1]))}"


def _confidence_from_residual(residual: float, support_px: int) -> float:
    if support_px <= 0:
        return 0.0
    return float(max(0.0, min(1.0, 1.0 / (1.0 + residual) * min(1.0, support_px / 40.0))))


def _conflict_group_ids(member_edges: list[tuple[int, ...]]) -> list[int]:
    """共享原始边的多解编进同一组。"""
    parent = list(range(len(member_edges)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    edge_to_rows: dict[int, list[int]] = {}
    for row, edges in enumerate(member_edges):
        for edge in edges:
            edge_to_rows.setdefault(edge, []).append(row)
    for rows in edge_to_rows.values():
        for other in rows[1:]:
            union(rows[0], other)
    root_to_group: dict[int, int] = {}
    groups: list[int] = []
    next_group = 0
    for row in range(len(member_edges)):
        root = find(row)
        if root not in root_to_group:
            root_to_group[root] = next_group
            next_group += 1
        groups.append(root_to_group[root])
    return groups


def _line_params(start: np.ndarray, end: np.ndarray) -> dict[str, float]:
    return {
        "x1": float(start[0]),
        "y1": float(start[1]),
        "x2": float(end[0]),
        "y2": float(end[1]),
    }


def _circle_kind(sweep_degrees: float) -> Kind:
    return "circle" if sweep_degrees >= 300.0 else "arc"


def records_from_pipeline(result: PipelineResult) -> list[CandidateRecord]:
    """把管线产物编成三级候选表。id 由几何决定，同输入两次运行一致。"""
    records: list[CandidateRecord] = []
    short_max = residue_short_stroke_max_px(result.config)
    merged_sorted = sorted(
        result.centerlines_merged,
        key=lambda line: (float(min(line.start[1], line.end[1])), float(min(line.start[0], line.end[0]))),
    )
    primary_lines = [line for line in merged_sorted if line.length >= short_max]
    short_lines = [line for line in merged_sorted if line.length < short_max]
    for index, line in enumerate(primary_lines):
        length = line.length
        records.append(
            CandidateRecord(
                id=_stable_line_id(index, line.start, line.end),
                kind="line",
                tier="primary",
                params=_line_params(line.start, line.end),
                source="unpaired_midline" if line.source == "unpaired_midline" else "merged",
                support_px=int(round(length)),
                fit_residual=0.0,
                confidence=_confidence_from_residual(0.0, int(round(length))),
                conflict_group=None,
                stroke_width_estimate=float(line.width_estimate),
                member_edge_indices=line.member_edge_indices,
                reject_reason=None,
                gap_flags=line.gap_flags,
            )
        )
    conflict_sorted = sorted(
        result.conflict_centerlines,
        key=lambda line: (float(min(line.start[1], line.end[1])), float(min(line.start[0], line.end[0]))),
    )
    rejected_sorted = sorted(
        result.rejected_circles,
        key=lambda circle: (float(circle.center[1]), float(circle.center[0]), float(circle.radius)),
    )
    conflict_groups = _conflict_group_ids(
        [line.member_edge_indices for line in conflict_sorted]
        + [circle.member_edge_indices for circle in rejected_sorted]
    )
    for index, line in enumerate(conflict_sorted):
        source = (
            "pairing_conflict"
            if line.source in {"paired", "pairing_conflict"}
            else line.source
        )
        records.append(
            CandidateRecord(
                id=_stable_line_id(index + 10_000, line.start, line.end),
                kind="line",
                tier="conflict",
                params=_line_params(line.start, line.end),
                source=source,
                support_px=int(round(line.length)),
                fit_residual=0.0,
                confidence=_confidence_from_residual(0.0, int(round(line.length))),
                conflict_group=conflict_groups[index],
                stroke_width_estimate=float(line.width_estimate),
                member_edge_indices=line.member_edge_indices,
                reject_reason=None,
                gap_flags=line.gap_flags,
            )
        )
    circles_sorted = sorted(
        result.circles,
        key=lambda circle: (float(circle.center[1]), float(circle.center[0]), float(circle.radius)),
    )
    for index, circle in enumerate(circles_sorted):
        kind = _circle_kind(circle.sweep_degrees)
        records.append(
            CandidateRecord(
                id=f"{'C' if kind == 'circle' else 'A'}{index:04d}_{int(round(circle.center[0]))}_{int(round(circle.center[1]))}",
                kind=kind,
                tier="primary",
                params={
                    "cx": float(circle.center[0]),
                    "cy": float(circle.center[1]),
                    "r": float(circle.radius),
                    "sweep": float(circle.sweep_degrees),
                },
                source=circle.source,
                support_px=circle.support_px,
                fit_residual=circle.fit_residual,
                confidence=_confidence_from_residual(circle.fit_residual, circle.support_px),
                conflict_group=None,
                stroke_width_estimate=None,
                member_edge_indices=circle.member_edge_indices,
                reject_reason=None,
                path_deviation=float(circle.path_deviation),
            )
        )
    for index, circle in enumerate(rejected_sorted):
        assert circle.reject_reason is not None, "被拒圆必须带 reject_reason"
        kind = _circle_kind(circle.sweep_degrees)
        records.append(
            CandidateRecord(
                id=f"X{index:04d}_{int(round(circle.center[0]))}_{int(round(circle.center[1]))}",
                kind=kind,
                tier="conflict",
                params={
                    "cx": float(circle.center[0]),
                    "cy": float(circle.center[1]),
                    "r": float(circle.radius),
                    "sweep": float(circle.sweep_degrees),
                },
                source=circle.source,
                support_px=circle.support_px,
                fit_residual=circle.fit_residual,
                confidence=_confidence_from_residual(circle.fit_residual, circle.support_px),
                conflict_group=conflict_groups[len(conflict_sorted) + index],
                stroke_width_estimate=None,
                member_edge_indices=circle.member_edge_indices,
                reject_reason=circle.reject_reason,
                path_deviation=float(circle.path_deviation),
            )
        )
    for index, line in enumerate(short_lines):
        records.append(
            CandidateRecord(
                id=_stable_line_id(index + 20_000, line.start, line.end),
                kind="line",
                tier="residue",
                params=_line_params(line.start, line.end),
                source=line.source,
                support_px=int(round(line.length)),
                fit_residual=0.0,
                confidence=_confidence_from_residual(0.0, int(round(line.length))),
                conflict_group=None,
                stroke_width_estimate=float(line.width_estimate),
                member_edge_indices=line.member_edge_indices,
                reject_reason="short_stroke",
                gap_flags=line.gap_flags,
            )
        )
    unpaired = result.unpaired_edges
    unpaired_indices = result.unpaired_indices
    for index in range(len(unpaired)):
        start = unpaired[index, 0:2].astype(np.float64)
        end = unpaired[index, 2:4].astype(np.float64)
        owner = (int(unpaired_indices[index]),) if index < len(unpaired_indices) else ()
        length = float(np.linalg.norm(end - start))
        records.append(
            CandidateRecord(
                id=_stable_line_id(index + 30_000, start, end),
                kind="line",
                tier="residue",
                params=_line_params(start, end),
                source="lsd_unpaired",
                support_px=int(round(length)),
                fit_residual=0.0,
                confidence=_confidence_from_residual(0.0, int(round(length))),
                conflict_group=None,
                stroke_width_estimate=None,
                member_edge_indices=owner,
                reject_reason="unpaired_edge",
            )
        )
    return records


def dump_candidates(
    path: Path,
    records: list[CandidateRecord],
    config: DetectorConfig,
    extra: dict[str, Any] | None = None,
) -> None:
    payload = {
        "opencv": cv2.__version__,
        "coordinate_grid": COORDINATE_GRID,
        "config": config.to_dict(),
        "candidates": [record.to_dict() for record in records],
    }
    if extra:
        payload["extra"] = extra
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def load_candidates(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))
