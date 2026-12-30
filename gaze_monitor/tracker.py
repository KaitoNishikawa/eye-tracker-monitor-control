"""Webcam capture and face tracking: turns video frames into gaze features.

Frames are processed in memory and dropped. Nothing here writes an image to disk.
"""
import platform
import time
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from cv2_enumerate_cameras import enumerate_cameras
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision
from PySide6.QtCore import QThread, Signal

MODEL_PATH = Path(__file__).parent.parent / "models" / "face_landmarker.task"
CAMERA_API = {"Windows": cv2.CAP_DSHOW, "Darwin": cv2.CAP_AVFOUNDATION}.get(
    platform.system(), cv2.CAP_V4L2
)

# MediaPipe landmark ids per eye: image-left corner, image-right corner, iris centre, top lid, bottom lid.
EYES = {"right": (33, 133, 468, 159, 145), "left": (362, 263, 473, 386, 374)}
LOOK_SHAPES = [
    f"eyeLook{direction}{side}"
    for side in ("Left", "Right")
    for direction in ("In", "Out", "Up", "Down")
]
FEATURE_NAMES = (
    ["head_yaw", "head_pitch", "head_roll", "head_x", "head_y", "head_z"]
    + [f"{side}_{part}" for side in EYES for part in ("iris_h", "iris_v", "open")]
    + LOOK_SHAPES
)
BLINK_THRESHOLD = 0.5
MAX_BLINK_SECONDS = 0.4


@dataclass(frozen=True)
class Camera:
    """A webcam that OpenCV can open. `physical` is True when it reports a USB vendor id."""

    name: str
    index: int
    api: int
    physical: bool


@dataclass(frozen=True)
class Sample:
    """One processed frame. `features` is None when no face was found."""

    t: float
    features: np.ndarray | None
    blinking: bool = False

    @property
    def usable(self):
        """Whether the eyes were visible and open, so the features mean something."""
        return self.features is not None and not self.blinking


def list_cameras():
    """List the attached cameras without turning any of them on."""
    return [
        Camera(c.name, c.index, c.backend, c.vid is not None)
        for c in enumerate_cameras(CAMERA_API)
    ]


def open_camera(camera):
    """Open a camera at 720p. Call from the main thread: macOS asks for permission there."""
    capture = cv2.VideoCapture(camera.index, camera.api)
    if not capture.isOpened():
        capture.release()
        return None
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if platform.system() != "Darwin":
        # Many USB webcams only reach 30 fps at 720p in MJPG mode. This must come after the size:
        # set first, it is ignored and the webcam stays at 10 fps.
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    return capture


def create_landmarker():
    """Create the MediaPipe face landmarker, set up for a video stream."""
    options = vision.FaceLandmarkerOptions(
        # Passed as bytes because the project may sit on a \\wsl.localhost network path.
        base_options=mp_tasks.BaseOptions(model_asset_buffer=MODEL_PATH.read_bytes()),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        # Below the default of 0.5, to keep hold of a face that is turned well to the side.
        min_face_detection_confidence=0.3,
        min_face_presence_confidence=0.3,
        min_tracking_confidence=0.3,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    return vision.FaceLandmarker.create_from_options(options)


def detect(landmarker, rgb, t):
    """Run the landmarker on an RGB frame taken at time `t` (seconds) and return a Sample."""
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect_for_video(image, int(t * 1000))
    if not result.face_landmarks:
        return Sample(t, None)
    height, width = rgb.shape[:2]
    shapes = {b.category_name: b.score for b in result.face_blendshapes[0]}
    features = np.concatenate(
        [
            head_features(np.asarray(result.facial_transformation_matrixes[0])),
            *(eye_features(result.face_landmarks[0], ids, width, height) for ids in EYES.values()),
            [shapes[name] for name in LOOK_SHAPES],
        ]
    )
    blink = min(shapes["eyeBlinkLeft"], shapes["eyeBlinkRight"])
    return Sample(t, features, blink > BLINK_THRESHOLD)


def head_features(matrix):
    """Head yaw, pitch and roll (radians) and position (cm) from a 4x4 face pose matrix."""
    forward = matrix[:3, 2]
    yaw = np.arctan2(forward[0], forward[2])
    pitch = np.arctan2(-forward[1], np.hypot(forward[0], forward[2]))
    roll = np.arctan2(matrix[1, 0], matrix[1, 1])
    return np.array([yaw, pitch, roll, *matrix[:3, 3]])


def eye_features(landmarks, ids, width, height):
    """Iris position along and across the eye, and lid opening, all relative to eye width."""
    start, end, iris, top, bottom = (
        np.array([landmarks[i].x * width, landmarks[i].y * height]) for i in ids
    )
    axis = end - start
    size = axis @ axis
    offset = iris - (start + end) / 2
    across = axis[0] * offset[1] - axis[1] * offset[0]
    return np.array([offset @ axis / size, across / size, np.linalg.norm(bottom - top) / np.sqrt(size)])


class BlinkFilter:
    """Clears the blink flag when it lasts too long to be a blink.

    Looking down, for example at a laptop below the monitors, lowers the lids enough to look like
    a blink, and those frames are needed.
    """

    def __init__(self):
        """Start with the eyes open."""
        self._since = None

    def apply(self, sample):
        """Return the sample, marked as not blinking if the lids have been low for a while."""
        if not sample.blinking:
            self._since = None
            return sample
        if self._since is None:
            self._since = sample.t
        return replace(sample, blinking=sample.t - self._since < MAX_BLINK_SECONDS)


class Tracker(QThread):
    """Reads a webcam in the background and emits a Sample for every frame."""

    sampled = Signal(object)
    failed = Signal(str)

    def __init__(self, capture):
        """Take ownership of an opened cv2.VideoCapture."""
        super().__init__()
        self._capture = capture
        self._stopping = False

    def stop(self):
        """Stop reading and wait until the webcam has been released."""
        self._stopping = True
        self.wait()

    def run(self):
        """Thread body: read, track and emit until stopped or the webcam goes away."""
        try:
            with create_landmarker() as landmarker:
                self._read_frames(landmarker)
        except Exception as error:
            if not self._stopping:
                self.failed.emit(f"Face tracking stopped: {error}")
        finally:
            self._capture.release()

    def _read_frames(self, landmarker):
        """Emit samples until stopped. Reports failure after about 2 seconds without a frame."""
        last_frame = time.monotonic()
        previous_ms = -1
        blinks = BlinkFilter()
        while not self._stopping:
            ok, frame = self._capture.read()
            now = time.monotonic()
            if not ok:
                if now - last_frame > 2:
                    self.failed.emit("The webcam stopped sending video. Is another app using it?")
                    return
                time.sleep(0.03)
                continue
            last_frame = now
            # MediaPipe requires strictly increasing millisecond timestamps.
            if int(now * 1000) <= previous_ms:
                continue
            previous_ms = int(now * 1000)
            sample = detect(landmarker, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), now)
            self.sampled.emit(blinks.apply(sample))
