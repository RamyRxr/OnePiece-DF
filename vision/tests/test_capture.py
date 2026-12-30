"""Tests for choosing and opening the camera, on Windows and on a Mac.

No camera is opened and no operating system is asked anything: OpenCV's
capture and Apple's camera API are stand-ins.

- the camera is picked by name, in the numbering OpenCV uses on that system
- a virtual camera is never picked by accident
- on a Mac nothing is opened until macOS allows it, and the first run waits
  for the player's answer instead of failing
"""

from __future__ import annotations

import logging
import sys
import threading
from dataclasses import replace
from types import SimpleNamespace

import cv2
import pytest

from ofp_vision import capture
from ofp_vision.capture import MAC, WINDOWS, CameraSource, camera_system
from ofp_vision.config import BUILT_IN_CAMERA, CaptureConfig

NOT_ASKED, DENIED, ALLOWED = 0, 2, 3


@pytest.fixture
def opened(monkeypatch) -> list[tuple]:
    """What OpenCV was asked to open: (source, backend) pairs."""
    calls: list[tuple] = []

    class FakeCapture:
        def __init__(self, source, backend) -> None:
            calls.append((source, backend))

        def isOpened(self) -> bool:
            return True

        def set(self, prop, value) -> bool:
            return True

        def get(self, prop) -> float:
            return 0.0

        def release(self) -> None:
            pass

    monkeypatch.setattr(cv2, "VideoCapture", FakeCapture)
    return calls


def _device(name: str, hardware_id: str) -> SimpleNamespace:
    return SimpleNamespace(localizedName=lambda: name, uniqueID=lambda: hardware_id)


def _apple(monkeypatch, *, video=(), muxed=(), status=ALLOWED, answer=None) -> SimpleNamespace:
    """A stand-in for Apple's camera API. `answer` is the status the player's
    click leaves behind; None means they never answer."""
    state = SimpleNamespace(status=status, asked=0)

    def ask(media, done) -> None:
        state.asked += 1

        def click() -> None:
            state.status = answer
            done(answer == ALLOWED)

        if answer is not None:  # a moment later, and on another thread
            threading.Timer(0.05, click).start()

    device = SimpleNamespace(
        devicesWithMediaType_=lambda media: list({"video": video, "muxed": muxed}[media]),
        authorizationStatusForMediaType_=lambda media: state.status,
        requestAccessForMediaType_completionHandler_=ask,
    )
    module = SimpleNamespace(
        AVCaptureDevice=device,
        AVMediaTypeVideo="video",
        AVMediaTypeMuxed="muxed",
        AVAuthorizationStatusNotDetermined=NOT_ASKED,
        AVAuthorizationStatusAuthorized=ALLOWED,
    )
    monkeypatch.setitem(sys.modules, "AVFoundation", module)
    return state


def _mac(*names: str, allowed: bool = True):
    return replace(MAC, names=lambda: list(names), allowed=lambda: allowed)


# --- which system -----------------------------------------------------------


@pytest.mark.parametrize(("platform", "system"), [("darwin", MAC), ("win32", WINDOWS)])
def test_each_computer_uses_its_own_camera_system(monkeypatch, platform, system):
    monkeypatch.setattr(capture.sys, "platform", platform)
    assert camera_system() is system


# --- picking by name --------------------------------------------------------


def test_a_mac_opens_its_own_camera_and_not_a_nearby_iphone(opened):
    config = CaptureConfig(device_name=BUILT_IN_CAMERA["darwin"])
    camera = CameraSource(config, _mac("iPhone Camera", "FaceTime HD Camera"))
    assert camera.open()
    assert opened == [(1, cv2.CAP_AVFOUNDATION)]
    assert camera.opened.name == "FaceTime HD Camera"


def test_a_windows_camera_is_still_opened_by_name_through_directshow(opened):
    system = replace(WINDOWS, names=lambda: ["OBS Virtual Camera", "ACER HD User Facing"])
    camera = CameraSource(CaptureConfig(device_name="ACER HD User Facing"), system)
    assert camera.open()
    assert opened == [(1, cv2.CAP_DSHOW)]


def test_without_the_named_camera_the_first_real_one_is_used(opened):
    camera = CameraSource(CaptureConfig(device_name="not here"), _mac("OBS Virtual Camera", "Studio Display Camera"))
    assert camera.open()
    assert opened == [(1, cv2.CAP_AVFOUNDATION)]


def test_mac_cameras_are_listed_in_the_order_opencv_numbers_them(monkeypatch):
    """OpenCV sorts them by hardware id, not in the order macOS gives them.
    Listed any other way, a name would open somebody else's index."""
    _apple(
        monkeypatch,
        video=[_device("FaceTime HD Camera", "C-3"), _device("OBS Virtual Camera", "A-1")],
        muxed=[_device("Capture Card", "B-2")],
    )
    assert capture.list_avfoundation_devices() == ["OBS Virtual Camera", "Capture Card", "FaceTime HD Camera"]


@pytest.mark.parametrize(
    ("system", "setting"),
    [
        (_mac("FaceTime HD Camera"), "System Settings > Privacy & Security > Camera"),
        (replace(WINDOWS, names=lambda: ["ACER HD User Facing"]), "Let desktop apps access your camera"),
    ],
)
def test_a_camera_that_will_not_open_says_what_to_check(monkeypatch, caplog, system, setting):
    monkeypatch.setattr(cv2, "VideoCapture", lambda *args: SimpleNamespace(isOpened=lambda: False))
    assert not CameraSource(CaptureConfig(), system).open()
    assert setting in caplog.text


# --- a network camera skips all of it ---------------------------------------


def test_a_network_camera_needs_no_device_and_no_permission(opened):
    config = CaptureConfig(source_url="http://192.168.1.42:8080/video")
    assert CameraSource(config, _mac(allowed=False)).open()
    assert opened == [("http://192.168.1.42:8080/video", cv2.CAP_FFMPEG)]


# --- macOS permission -------------------------------------------------------


def test_nothing_is_opened_without_permission_and_the_message_says_where_to_allow_it(opened, caplog):
    with caplog.at_level(logging.ERROR):
        assert not CameraSource(CaptureConfig(), _mac("FaceTime HD Camera", allowed=False)).open()
    assert opened == []
    assert "System Settings > Privacy & Security > Camera" in caplog.text


def test_a_mac_that_already_allows_the_camera_is_not_asked_again(monkeypatch):
    apple = _apple(monkeypatch, status=ALLOWED)
    assert capture.mac_camera_allowed()
    assert apple.asked == 0


def test_the_first_run_on_a_mac_waits_for_the_players_yes(monkeypatch):
    apple = _apple(monkeypatch, status=NOT_ASKED, answer=ALLOWED)
    assert capture.mac_camera_allowed()
    assert apple.asked == 1


def test_a_no_on_a_mac_is_a_no(monkeypatch):
    _apple(monkeypatch, status=NOT_ASKED, answer=DENIED)
    assert not capture.mac_camera_allowed()


def test_a_camera_refused_earlier_is_not_asked_for_again(monkeypatch):
    """macOS shows its question only once; asking again does nothing."""
    apple = _apple(monkeypatch, status=DENIED)
    assert not capture.mac_camera_allowed()
    assert apple.asked == 0


def test_a_question_nobody_answers_gives_up(monkeypatch):
    monkeypatch.setattr(capture, "CAMERA_ANSWER_SECONDS", 0.01)
    _apple(monkeypatch, status=NOT_ASKED, answer=None)
    assert not capture.mac_camera_allowed()
