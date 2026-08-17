"""真值交点提示 + 几何求解器的 oracle 路径，以及真值图元上界。"""

from __future__ import annotations

import numpy as np

from experiments.detector_probe.config import build_config
from experiments.detector_probe.detect import Centerline, CircleHypothesis, PipelineResult, run_pipeline
from experiments.detector_probe.geometry import TruthArc, TruthPrimitive, TruthSegment
from experiments.junction_unet.config import HINT_CONFIDENCE_MIN, OVERLAP_MASK_RADIUS_MULTIPLE
from experiments.junction_unet.geometry_relations import TruthJunction, collect_truth_relations
from experiments.junction_unet.postprocess import JunctionHint, apply_junction_hints, default_overlap_radius


def _empty_pipeline_fields(image: np.ndarray) -> dict:
    config = build_config(image)
    return {
        "edges": np.zeros((0, 4), dtype=np.float32),
        "unpaired_edges": np.zeros((0, 4), dtype=np.float32),
        "unpaired_indices": [],
        "centerlines_paired": [],
        "circles_before_guards": 0,
        "circle_owned_edge_indices": set(),
        "occlusion_merges": 0,
        "blank_gaps_rejected": 0,
        "ambiguous_edge_count": 0,
        "config": config,
        "conflict_centerlines": [],
        "rejected_circles": [],
    }


def pipeline_from_truth_primitives(
    primitives: list[TruthPrimitive],
    image: np.ndarray,
) -> PipelineResult:
    """把真值图元直接写成检测结果，用作求解器与评测的上界。"""
    centerlines: list[Centerline] = []
    circles: list[CircleHypothesis] = []
    for primitive in primitives:
        if isinstance(primitive, TruthSegment):
            centerlines.append(
                Centerline(
                    start=primitive.start_array.copy(),
                    end=primitive.end_array.copy(),
                    width_estimate=float(primitive.stroke_width),
                    source="oracle_truth",
                )
            )
        elif isinstance(primitive, TruthArc):
            circles.append(
                CircleHypothesis(
                    center=primitive.center_array.copy(),
                    radius=float(primitive.radius),
                    source="oracle_truth",
                    member_edge_indices=(),
                    fit_residual=0.0,
                    support_px=max(1, int(round(primitive.full_extent_length))),
                    sweep_degrees=abs(float(primitive.sweep_angle_degrees)),
                    start_angle_degrees=float(primitive.start_angle_degrees),
                )
            )
        else:
            raise TypeError(f"未知真值类型: {type(primitive)}")
    fields = _empty_pipeline_fields(image)
    return PipelineResult(
        centerlines_merged=centerlines,
        circles=circles,
        **fields,
    )


def hints_from_junctions(
    junctions: list[TruthJunction],
    overlap_radius: float,
) -> list[JunctionHint]:
    assert overlap_radius > 0.0, f"overlap_radius 必须为正，收到 {overlap_radius}"
    return [
        JunctionHint(
            point=junction.point,
            kind=junction.kind,
            pair_kind=junction.pair_kind,
            confidence=1.0,
            overlap_radius=overlap_radius,
            source="oracle_truth",
        )
        for junction in junctions
    ]


def run_baseline_pipeline(image: np.ndarray) -> PipelineResult:
    return run_pipeline(image)


def run_oracle_hint_pipeline(
    image: np.ndarray,
    primitives: list[TruthPrimitive],
    *,
    baseline: PipelineResult | None = None,
    confidence_min: float = HINT_CONFIDENCE_MIN,
) -> PipelineResult:
    """检测器候选 + 真值交点位置，再走解析几何求解器。"""
    result = run_pipeline(image) if baseline is None else baseline
    junctions, _clearances = collect_truth_relations(primitives)
    stroke = max(1.0, float(result.config.estimated_stroke_width))
    overlap_radius = max(default_overlap_radius(result.config), stroke * OVERLAP_MASK_RADIUS_MULTIPLE)
    hints = hints_from_junctions(junctions, overlap_radius)
    return apply_junction_hints(image, result, hints, confidence_min=confidence_min)
