"""Tests for the frame pipeline shared by the live server and the replay tool.

Driven by the synthetic source, so this is the whole chain short of the
camera and the socket: landmarks -> features -> calibration -> channels ->
grab -> wire message.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from ofp_vision.baseline import BaselineRecorder
from ofp_vision.config import GRAB_CHANNELS, Config
from ofp_vision.indices import POSE_LEFT_WRIST, POSE_RIGHT_WRIST
from ofp_vision.pipeline import Pipeline
from ofp_vision.signals import Frame
from ofp_vision.synthetic import SyntheticSource

FRAME_S = 1 / 30


def run(seconds: float, baseline: dict | None = None):
    pipeline = Pipeline(Config(), baseline or {}, BaselineRecorder(seconds=1.0, warmup=0.0))
    source = SyntheticSource()
    results = []
    for _ in range(int(seconds / FRAME_S)):
        frame = source.next_frame(FRAME_S)
        results.append(pipeline.step(frame, fps=30.0))
    return pipeline, results


def test_it_calibrates_first_and_reports_the_baseline_once():
    _, results = run(3.0)
    captured = [r.calibrated for r in results if r.calibrated is not None]
    assert len(captured) == 1
    assert "face.cheekL" in captured[0]
    assert results[0].message["q"]["cal"] == 0
    assert results[-1].message["q"]["cal"] == 1


def test_grab_features_are_not_part_of_the_baseline():
    _, results = run(3.0)
    baseline = next(r.calibrated for r in results if r.calibrated is not None)
    assert not any(name in baseline for name in GRAB_CHANNELS)


def with_hands_out_of_view(frame: Frame, turn: int) -> Frame:
    """MediaPipe still returns both wrists: a new guess on every frame, some of
    them inside the picture, scored as hardly visible."""
    guess = (0.3 + 0.1 * (turn % 3), 0.9 + 0.1 * (turn % 2), 0.0)
    wrists = (POSE_LEFT_WRIST, POSE_RIGHT_WRIST)
    return replace(
        frame,
        hands=[],
        pose=[guess if i in wrists else point for i, point in enumerate(frame.pose)],
        pose_visibility=[0.1 if i in wrists else 0.9 for i in range(len(frame.pose))],
    )


def test_it_calibrates_with_the_hands_out_of_view():
    recorder = BaselineRecorder(seconds=1.0, warmup=0.0)
    pipeline = Pipeline(Config(), {}, recorder)
    source = SyntheticSource()
    results = [
        pipeline.step(with_hands_out_of_view(source.next_frame(FRAME_S), turn), fps=30.0)
        for turn in range(45)
    ]
    baseline = next(r.calibrated for r in results if r.calibrated is not None)
    assert recorder.rejected == 1, "only the first frame, which has no frame before it"
    assert {"face.cheekL", "body.shoulderRaiseL"} <= set(baseline)
    assert not any(name.startswith("body.arm") for name in baseline), "a guess is not a rest position"
    assert results[-1].message["ch"]["body.armReachL"]["l"] == 1, "the game is told the arm is not visible"


@pytest.mark.parametrize(("frames_with_a_hand", "is_saved"), [(5, False), (45, False), (50, True)])
def test_a_hand_that_only_passes_by_does_not_set_the_baseline(frames_with_a_hand, is_saved):
    """It has to be there for 60% of the 80 frames, which is 48. Otherwise it
    learns its own baseline later (see ChannelManager)."""
    recorder = BaselineRecorder(seconds=3.0, warmup=0.0)
    for i in range(80):
        hand = {"hand.Left.spread": 9.0} if i < frames_with_a_hand else {}
        recorder.update({"face.cheekL": 1.0, **hand}, t=i * 33.3)
    assert "face.cheekL" in recorder.result()
    assert ("hand.Left.spread" in recorder.result()) is is_saved


def test_a_player_who_sits_down_late_still_gets_a_baseline():
    """The frames with nobody in them are not samples."""
    recorder = BaselineRecorder(seconds=3.0, warmup=0.0)
    for i in range(60):
        recorder.update({"face.cheekL": 1.0} if i >= 36 else {}, t=i * 50.0)
    assert recorder.accepted == 24
    assert recorder.result() == {"face.cheekL": 1.0}


def test_the_synthetic_grab_fires_a_release_event():
    _, results = run(10.0)
    # The synthetic player grabs with their left hand.
    events = [e for r in results for e in r.message["ev"] if e["ch"] == "grab.Left.stretch"]
    assert events, "the synthetic player grabs and releases their cheek every cycle"
    assert all(e["peak"] > 0.2 for e in events)


def test_the_message_carries_the_grab_while_held():
    _, results = run(10.0)
    held = [r for r in results if r.message["ch"]["grab.Left.active"]["v"] == 1.0]
    assert held
    assert any(r.message["ch"]["grab.Left.stretch"]["v"] > 0.2 for r in held)
    assert all(r.message["ch"]["grab.Left.target"]["v"] == 1.0 for r in held)
    assert all(r.grabs["Left"].active for r in held)
    assert not any(r.message["ch"]["grab.Right.active"]["v"] for r in results), "the right hand never pinches"


def test_recalibrating_with_reset_clears_the_baseline():
    pipeline, _ = run(3.0)
    pipeline.start_calibration(t_ms=10_000.0, reset=True)
    assert pipeline.calibrating is True
    assert pipeline.manager.baseline == {}
