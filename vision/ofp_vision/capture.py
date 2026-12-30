"""Camera acquisition, on Windows and on a Mac.

Rules learned the hard way:

1. **Select the device by name, never by index.** An "OBS Virtual Camera" can
   enumerate *before* the real webcam. Opening it succeeds and yields a
   frozen frame, so an index-based grabber silently records a motionless
   image forever.

2. **List the names in the order the backend numbers them**, or a name opens
   some other camera. On Windows OpenCV's own numbering has not matched
   DirectShow's, so the names come from DirectShow (pygrabber) and the DSHOW
   backend opens that index. On a Mac, OpenCV sorts the cameras by hardware
   id, so the names are sorted the same way.

3. **On a Mac, permission comes first.** macOS asks the player once whether
   this app may use the camera. OpenCV asks too, but gives up without waiting
   for the answer, so the first run would always fail.

4. **A network camera is just a URL.** When `CaptureConfig.source_url` is
   set, the rules above are skipped: a phone app's MJPEG/RTSP stream needs
   no driver and cannot be a stale virtual camera.
"""

from __future__ import annotations

import logging
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass

from .config import CaptureConfig

log = logging.getLogger(__name__)

# How long the first run on a Mac waits for the player to answer macOS's
# question about the camera.
CAMERA_ANSWER_SECONDS = 60.0


def list_directshow_devices() -> list[str]:
    """Device names in DirectShow order. Empty list if enumeration fails."""
    try:
        from pygrabber.dshow_graph import FilterGraph

        graph = FilterGraph()
        return [str(device) for device in graph.get_input_devices()]
    except Exception as exc:  # pragma: no cover - depends on Windows COM
        log.warning("DirectShow enumeration failed: %s", exc)
        return []


def list_avfoundation_devices() -> list[str]:
    """Camera names on a Mac, in the order OpenCV numbers them: every video
    device, sorted by hardware id (its `cap_avfoundation_mac.mm`)."""
    import AVFoundation as av

    device = av.AVCaptureDevice
    found = [
        *device.devicesWithMediaType_(av.AVMediaTypeVideo),
        *device.devicesWithMediaType_(av.AVMediaTypeMuxed),
    ]
    return [str(d.localizedName()) for d in sorted(found, key=lambda d: str(d.uniqueID()))]


def mac_camera_allowed() -> bool:
    """Whether macOS lets this app use the camera. The first time, macOS asks
    the player, and this waits for the answer."""
    import AVFoundation as av

    device, video = av.AVCaptureDevice, av.AVMediaTypeVideo
    if device.authorizationStatusForMediaType_(video) == av.AVAuthorizationStatusNotDetermined:
        log.warning("macOS is asking to use the camera: click Allow (waiting up to %.0fs)", CAMERA_ANSWER_SECONDS)
        answered = threading.Event()
        device.requestAccessForMediaType_completionHandler_(video, lambda granted: answered.set())
        answered.wait(CAMERA_ANSWER_SECONDS)
    return device.authorizationStatusForMediaType_(video) == av.AVAuthorizationStatusAuthorized


@dataclass(frozen=True)
class CameraSystem:
    """How one operating system names, guards and opens its cameras."""

    # The OpenCV backend that opens them: cv2.CAP_<backend>.
    backend: str
    # Camera names, in the order that backend numbers them.
    names: Callable[[], list[str]]
    # Whether this app may use a camera at all.
    allowed: Callable[[], bool]
    # Where to look when the camera will not open.
    privacy_hint: str


WINDOWS = CameraSystem(
    backend="DSHOW",
    names=list_directshow_devices,
    # Windows has no question to answer: a blocked camera just fails to open.
    allowed=lambda: True,
    privacy_hint=(
        "Check that 'Let desktop apps access your camera' is ON in "
        "Settings > Privacy & security > Camera."
    ),
)
MAC = CameraSystem(
    backend="AVFOUNDATION",
    names=list_avfoundation_devices,
    allowed=mac_camera_allowed,
    privacy_hint=(
        "Check that the app you started this from (Terminal, for example) is ON "
        "in System Settings > Privacy & Security > Camera. After changing it, "
        "quit and reopen that app."
    ),
)


def camera_system() -> CameraSystem:
    """The camera system of the computer this is running on."""
    return MAC if sys.platform == "darwin" else WINDOWS


@dataclass
class OpenedCamera:
    index: int
    name: str
    backend: str


class CameraSource:
    """Opens the configured camera and yields BGR frames."""

    def __init__(self, config: CaptureConfig, system: CameraSystem | None = None) -> None:
        self.config = config
        self.system = system or camera_system()
        self.cap = None
        self.opened: OpenedCamera | None = None

    # --- device resolution --------------------------------------------------

    def _api(self, cv2) -> int:
        """OpenCV's number for this system's backend."""
        return getattr(cv2, f"CAP_{self.system.backend}")

    def _looks_virtual(self, name: str) -> bool:
        lowered = name.lower()
        return any(keyword in lowered for keyword in self.config.reject_keywords)

    def resolve_device(self) -> OpenedCamera | None:
        """Pick the device index to open."""
        import cv2

        backend = self.system.backend
        names = self.system.names()

        if names:
            target = self.config.device_name.lower()
            for index, name in enumerate(names):
                if target in name.lower():
                    return OpenedCamera(index=index, name=name, backend=backend)
            # No exact match: take the first non-virtual device.
            for index, name in enumerate(names):
                if not self._looks_virtual(name):
                    return OpenedCamera(index=index, name=name, backend=backend)
            log.warning("All devices look virtual; falling back to index scan")

        for index in self.config.fallback_indices:
            cap = cv2.VideoCapture(index, self._api(cv2))
            if cap.isOpened():
                cap.release()
                return OpenedCamera(index=index, name=f"index {index}", backend=backend)
        return None

    # --- lifecycle -----------------------------------------------------------

    def open(self) -> bool:
        import cv2

        if self.config.source_url:
            return self._open_url(cv2)

        if not self.system.allowed():
            log.error("This app is not allowed to use the camera. %s", self.system.privacy_hint)
            return False

        target = self.resolve_device()
        if target is None:
            log.error("No camera could be opened. %s", self.system.privacy_hint)
            return False

        cap = cv2.VideoCapture(target.index, self._api(cv2))
        if not cap.isOpened():
            log.error(
                "Could not open camera index %d (%s). %s",
                target.index,
                target.name,
                self.system.privacy_hint,
            )
            return False

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
        cap.set(cv2.CAP_PROP_FPS, self.config.fps)

        self.cap = cap
        self.opened = target
        self._log_mode(cap, requested=(self.config.width, self.config.height))
        log.info("Camera opened: index=%d name=%r", target.index, target.name)
        return True

    def _open_url(self, cv2) -> bool:
        """Open a network camera: a phone app's MJPEG/RTSP URL.

        This is the route that needs no driver and no virtual camera, so the
        phone and the PC only have to be able to reach each other on the
        local network. A URL that opens in the PC's browser will open here.
        """
        url = self.config.source_url
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            log.error(
                "Could not open camera URL %s. Open that URL in the PC's "
                "browser first: if the browser cannot play the video, the "
                "problem is the network (firewall, guest-Wi-Fi client "
                "isolation, or phone and PC on different networks), not this "
                "code.",
                url,
            )
            return False
        # Keep only the newest frame. A network stream buffers, and a backlog
        # of a second or two turns into lag: the release detector watches
        # pull *velocity*, so a late frame reads as a slower hand.
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:  # not every backend exposes this
            pass
        self.cap = cap
        self.opened = OpenedCamera(index=-1, name=url, backend="FFMPEG")
        self._log_mode(cap)
        log.info("Camera opened: url=%r", url)
        return True

    @staticmethod
    def _log_mode(cap, requested: tuple[int, int] | None = None) -> None:
        """Log the mode the source actually delivers, not the one requested.

        A driver (or a phone app) may silently ignore the request and hand
        back a smaller frame. The lab then upscales it to fill the window and
        it is easy to blame the sensor for a resolution nobody is capturing.
        """
        import cv2

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        log.info("Camera mode: %dx%d @ %.0f fps", width, height, fps)
        if requested and width and height and (width, height) != requested:
            log.warning(
                "Camera negotiated %dx%d, not the requested %dx%d - the driver "
                "or app is resizing. Pick the resolution in the source itself.",
                width,
                height,
                *requested,
            )

    def read(self):
        """Return (ok, bgr_frame)."""
        if self.cap is None:
            return False, None
        return self.cap.read()

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
