"""可选 junction hint 适配器默认关闭，不改变现有检测结果。"""

from __future__ import annotations

import numpy as np

from experiments.detector_probe.detect import run_pipeline
from experiments.detector_probe.geometry import TruthSegment
from experiments.detector_probe.render import render_primitives


def test_run_pipeline_default_ignores_hints() -> None:
    primitives = [
        TruthSegment(stroke_width=3.0, start=(20.0, 64.0), end=(236.0, 64.0)),
    ]
    image = render_primitives(primitives, canvas_width=256, antialiased=True)
    default = run_pipeline(image)
    identity = run_pipeline(image, junction_hint_fn=lambda _image, result: result)
    assert len(default.centerlines_merged) == len(identity.centerlines_merged)
    for left, right in zip(default.centerlines_merged, identity.centerlines_merged):
        assert np.allclose(left.start, right.start)
        assert np.allclose(left.end, right.end)
