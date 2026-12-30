"""Tests for the MediaPipe wrapper, with stand-ins for its models.

The real models are a separate download, so this checks what the wrapper does
with their answers, not the answers themselves.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.components.containers.landmark import NormalizedLandmark

from ofp_vision.config import MODEL_FILES, REQUIRED_MODELS
from ofp_vision.landmarks import Tracker


class StandInModel:
    """Gives the same answer for every picture."""

    def __init__(self, answer: SimpleNamespace) -> None:
        self._answer = answer

    def detect_for_video(self, image, timestamp_ms: int) -> SimpleNamespace:
        return self._answer


def make_tracker(folder, monkeypatch, pose: list[NormalizedLandmark]) -> Tracker:
    """A real tracker that sees this body, and no face or hands."""
    answers = {
        vision.FaceLandmarker: SimpleNamespace(face_landmarks=[]),
        vision.HandLandmarker: SimpleNamespace(hand_landmarks=[]),
        vision.PoseLandmarker: SimpleNamespace(pose_landmarks=[pose]),
    }
    for model, answer in answers.items():
        monkeypatch.setattr(model, "create_from_options", lambda _, answer=answer: StandInModel(answer))
    for name in REQUIRED_MODELS:
        (folder / MODEL_FILES[name]).touch()
    return Tracker(folder)


def test_the_tracker_keeps_how_visible_each_body_point_is(tmp_path, monkeypatch):
    """It is the only way to tell a real wrist from a guessed one."""
    body = [
        NormalizedLandmark(x=0.5, y=0.5, z=0.0, visibility=0.98),
        NormalizedLandmark(x=0.4, y=1.2, z=0.0, visibility=0.03),
    ]
    frame = make_tracker(tmp_path, monkeypatch, body).process(np.zeros((90, 160, 3), np.uint8), t_ms=0.0)
    assert len(frame.pose) == 2
    assert frame.pose_visibility == pytest.approx([0.98, 0.03])
