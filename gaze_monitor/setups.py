"""Recognising a desk setup (monitors + webcam) and storing its calibration."""
import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from .model import Recording
from .tracker import FEATURE_NAMES

DATA_DIR = Path(__file__).parent.parent / "data"


@dataclass(frozen=True)
class Monitor:
    """A monitor as the operating system reports it, in desktop coordinates."""

    model: str
    serial: str
    x: int
    y: int
    width: int
    height: int


def sort_screens(screens):
    """Order QScreens left to right, then top to bottom. This order numbers the monitors."""
    return sorted(screens, key=lambda s: (s.geometry().x(), s.geometry().y()))


def describe_screen(screen):
    """Build a Monitor from a QScreen."""
    g = screen.geometry()
    return Monitor(
        screen.model() or screen.name(), screen.serialNumber(), g.x(), g.y(), g.width(), g.height()
    )


def _digest(value):
    """Short stable id for a JSON-serialisable value."""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:12]


class SetupStore:
    """Reads and writes per-setup data. Stores numbers only, never images."""

    def __init__(self, root=DATA_DIR):
        """Use `root` as the storage folder. It is created on first write."""
        self.root = Path(root)

    def _folder(self, monitors, camera_name):
        """Folder for one combination of monitors, arrangement and webcam."""
        return self.root / _digest([camera_name, [asdict(m) for m in monitors]])

    def _camera_choices(self):
        """Remembered webcam per monitor layout."""
        path = self.root / "cameras.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def remembered_camera(self, monitors):
        """Name of the webcam last used with these monitors, or None."""
        return self._camera_choices().get(_digest([asdict(m) for m in monitors]))

    def remember_camera(self, monitors, camera_name):
        """Use this webcam next time these monitors are connected."""
        choices = self._camera_choices()
        choices[_digest([asdict(m) for m in monitors])] = camera_name
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "cameras.json").write_text(json.dumps(choices, indent=2))

    def settings(self):
        """Saved preferences, with defaults filled in."""
        path = self.root / "settings.json"
        return {"use_last_position": True, **(json.loads(path.read_text()) if path.exists() else {})}

    def save_settings(self, settings):
        """Store preferences."""
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "settings.json").write_text(json.dumps(settings, indent=2))

    def log_jump(self, monitors, camera_name, jump):
        """Append a cursor jump, or an undone one, to this setup's jumps.jsonl."""
        entry = {
            "time": datetime.now().isoformat(timespec="milliseconds"),
            "event": "undone" if jump.undone else "jump",
            "from": jump.source + 1,
            "to": jump.target + 1,
        }
        with open(self._folder(monitors, camera_name) / "jumps.jsonl", "a") as file:
            file.write(json.dumps(entry) + "\n")

    def save_calibration(self, monitors, camera_name, recording):
        """Store a calibration, replacing any earlier one for the same setup."""
        folder = self._folder(monitors, camera_name)
        folder.mkdir(parents=True, exist_ok=True)
        about = {"camera": camera_name, "monitors": [asdict(m) for m in monitors]}
        (folder / "setup.json").write_text(json.dumps(about, indent=2))
        self._save(folder / "calibration.npz", recording)

    def load_calibration(self, monitors, camera_name):
        """Load this setup's calibration, or None if there is none for the current features."""
        path = self._folder(monitors, camera_name) / "calibration.npz"
        if not path.exists():
            return None
        with np.load(path) as saved:
            fields = list(Recording.__dataclass_fields__)
            if saved["feature_names"].tolist() != FEATURE_NAMES or not set(fields) <= set(saved.files):
                return None  # made by an older version
            return Recording(*(saved[name] for name in fields))

    def save_test(self, monitors, camera_name, recording, results):
        """Store an accuracy test next to the calibration it was run against."""
        folder = self._folder(monitors, camera_name)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self._save(folder / f"test-{stamp}.npz", recording)
        (folder / f"test-{stamp}.json").write_text(json.dumps(results, indent=2))

    @staticmethod
    def _save(path, recording):
        """Write a recording as a compressed .npz file."""
        np.savez_compressed(path, feature_names=np.array(FEATURE_NAMES), **vars(recording))
