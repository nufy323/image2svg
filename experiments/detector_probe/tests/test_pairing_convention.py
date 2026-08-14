"""钉住边缘配对的方向约定。

「同一笔画的两条边缘在对方左法向上投影为正」是探针 0 标定出来的，
不是 OpenCV 的公开承诺。升级版本若翻转，本测试失败而不是指标静默劣化。
"""

from __future__ import annotations

import numpy as np

from experiments.detector_probe.config import build_config
from experiments.detector_probe.detect import (
    SAME_STROKE_OFFSET_SIGN,
    _signed_left_offset,
    detect_lsd,
    pair_edges_into_centerlines,
)
from experiments.detector_probe.geometry import left_normal
from experiments.detector_probe.render import blank_canvas, draw_segment


def test_left_normal_same_stroke_sign() -> None:
    image = blank_canvas(600)
    draw_segment(image, (50.0, 300.0), (550.0, 300.0), 3, antialiased=True)
    segments = detect_lsd(image)
    assert len(segments) == 2, f"w=3 水平线应出 2 条边缘，收到 {len(segments)}"
    starts = segments[:, 0:2].astype(np.float64)
    ends = segments[:, 2:4].astype(np.float64)
    mid0 = (starts[0] + ends[0]) / 2.0
    mid1 = (starts[1] + ends[1]) / 2.0
    signed_01 = _signed_left_offset(starts[0], ends[0], mid1)
    signed_10 = _signed_left_offset(starts[1], ends[1], mid0)
    assert signed_01 * SAME_STROKE_OFFSET_SIGN > 0.0, (
        f"边缘 1 在边缘 0 左法向上应为正，收到 {signed_01}"
    )
    assert signed_10 * SAME_STROKE_OFFSET_SIGN > 0.0, (
        f"边缘 0 在边缘 1 左法向上应为正，收到 {signed_10}"
    )


def test_pairing_recovers_centerline() -> None:
    image = blank_canvas(600)
    draw_segment(image, (50.0, 300.0), (550.0, 300.0), 3, antialiased=True)
    config = build_config(image, estimated_stroke_width=3.0)
    segments = detect_lsd(image)
    centerlines, unpaired, _, _ = pair_edges_into_centerlines(segments, config)
    assert len(centerlines) == 1, f"应配成 1 条中心线，收到 {len(centerlines)}"
    assert unpaired == []
    mid_y = float((centerlines[0].start[1] + centerlines[0].end[1]) / 2.0)
    assert abs(mid_y - 300.0) < 0.5, f"配对后中心线应贴近 y=300，收到 {mid_y}"


def test_facing_gap_not_paired() -> None:
    """隔着白缝相对的两条边：符号相反，不应配对。"""
    image = blank_canvas(600)
    draw_segment(image, (80.0, 291.0), (520.0, 291.0), 3, antialiased=True)
    draw_segment(image, (80.0, 309.0), (520.0, 309.0), 3, antialiased=True)
    config = build_config(image, estimated_stroke_width=3.0)
    segments = detect_lsd(image)
    # 四条边缘：每条笔画两条。外侧两边间距约 18，超过量程；内侧两边符号为负。
    centerlines, _, _, _ = pair_edges_into_centerlines(segments, config)
    ys = sorted(float((c.start[1] + c.end[1]) / 2.0) for c in centerlines)
    assert 2 <= len(centerlines) <= 2, f"应只配出两条真值中心线，收到 {len(centerlines)} ys={ys}"
    assert all(abs(y - 291.0) < 1.5 or abs(y - 309.0) < 1.5 for y in ys)


if __name__ == "__main__":
    test_left_normal_same_stroke_sign()
    test_pairing_recovers_centerline()
    test_facing_gap_not_paired()
    print("pairing convention: ok")
