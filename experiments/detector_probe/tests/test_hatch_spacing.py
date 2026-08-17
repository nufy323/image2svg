"""定性剖面线三档必须能靠真实间距区分，不能被 2px 下限截成同图。"""

from __future__ import annotations

from experiments.detector_probe.geometry import TruthSegment
from experiments.detector_probe.scenes import qualitative_scenes


def _hatch_xs(name: str) -> list[float]:
    scenes = [scene for scene in qualitative_scenes() if scene.name == name]
    assert len(scenes) == 1, name
    xs = [
        float(primitive.start[0])
        for primitive in scenes[0].primitives
        if isinstance(primitive, TruthSegment)
    ]
    assert len(xs) >= 2, name
    return sorted(xs)


def test_hatch_factors_have_distinct_spacing() -> None:
    spacing_half = _hatch_xs("qual_hatch_0.5x")[1] - _hatch_xs("qual_hatch_0.5x")[0]
    spacing_two = _hatch_xs("qual_hatch_2.0x")[1] - _hatch_xs("qual_hatch_2.0x")[0]
    spacing_four = _hatch_xs("qual_hatch_4.0x")[1] - _hatch_xs("qual_hatch_4.0x")[0]
    assert abs(spacing_half - 0.5) < 1e-9, spacing_half
    assert abs(spacing_two - 2.0) < 1e-9, spacing_two
    assert abs(spacing_four - 4.0) < 1e-9, spacing_four
    assert spacing_half < spacing_two < spacing_four


if __name__ == "__main__":
    test_hatch_factors_have_distinct_spacing()
    print("hatch spacing: ok")
