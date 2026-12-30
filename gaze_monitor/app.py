"""The prototype app: live view, setup handling and cursor following."""
from datetime import datetime

import numpy as np
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from . import tracker as tracking
from .cursor import CLICK_THROUGH, WINDOWS, CursorMover, LandingRing, Pointer, WindowsHotkey
from .dots import DotSession, calibration_passes, test_passes
from .layout import desk_layout
from .model import GazeModel, Switcher, TurnedAway, score
from .setups import SetupStore, describe_screen, sort_screens

STYLE_NAMES = {
    "natural": "Looking naturally",
    "eyes": "Eyes only",
    "back": "Leaning back",
    "close": "Leaning in",
}


class Badge(QLabel):
    """Small click-through label at the top of a monitor, lit when you look at that monitor."""

    def __init__(self, screen):
        """Create and show the badge on a QScreen without taking focus."""
        super().__init__(None, CLICK_THROUGH)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WA_MacAlwaysShowToolWindow)
        self.setAlignment(Qt.AlignCenter)
        self.setScreen(screen)
        area = screen.availableGeometry()
        self.setGeometry(area.center().x() - 110, area.top() + 8, 220, 34)
        self._state = None
        self.set_state(False, False)
        self.show()

    def set_state(self, active, following):
        """Light the badge if this monitor is looked at, and say if the cursor is following."""
        if (active, following) == self._state:
            return
        self._state = (active, following)
        colours = "background:#1f9d55; color:white" if active else "background:#30343b; color:#8d949e"
        self.setStyleSheet(f"{colours}; font-size:15px; font-weight:600")
        parts = ["Looking here"] * active + ["cursor follows"] * following
        self.setText(" · ".join(parts))


class Panel(QWidget):
    """Control window with the live guess, a log and buttons."""

    closed = Signal()

    def __init__(self):
        """Build the window."""
        super().__init__()
        self.setWindowTitle("Gaze monitor prototype")
        self.resize(560, 460)
        self.setup_label = QLabel(wordWrap=True)
        self.status_label = QLabel(wordWrap=True)
        self.status_label.setStyleSheet("font-size:16px; font-weight:600")
        self.follow_button = QPushButton(checkable=True)
        self.follow_button.setMinimumHeight(40)
        self.last_position_box = QCheckBox("Return to where the cursor was (otherwise the middle)")
        self.jumps_label = QLabel()
        self.set_following(False)
        self.set_jumps(0, 0)
        self.log = QPlainTextEdit(readOnly=True)
        self.log.setMaximumBlockCount(500)
        self.calibrate_button = QPushButton("Calibrate")
        self.test_button = QPushButton("Accuracy test")
        self.camera_button = QPushButton("Change webcam")
        self.retry_button = QPushButton("Restart webcam")
        self._bar_layout = QVBoxLayout()
        self._bars = []
        buttons = QHBoxLayout()
        for button in (self.calibrate_button, self.test_button, self.camera_button, self.retry_button):
            buttons.addWidget(button)
        layout = QVBoxLayout(self)
        layout.addWidget(self.setup_label)
        layout.addWidget(self.status_label)
        layout.addLayout(self._bar_layout)
        layout.addWidget(self.follow_button)
        layout.addWidget(self.last_position_box)
        layout.addWidget(self.jumps_label)
        layout.addWidget(self.log)
        layout.addLayout(buttons)

    def set_following(self, on):
        """Show whether the cursor follows the gaze."""
        self.follow_button.setChecked(on)
        self.follow_button.setText(f"Cursor follows your gaze: {'ON' if on else 'off'}   (Ctrl+Alt+G)")
        self.follow_button.setStyleSheet("background:#1f9d55; color:white; font-weight:600" if on else "")

    def set_jumps(self, jumps, undone):
        """Show how many jumps there were, and how many the user reversed."""
        self.jumps_label.setText(f"Cursor jumps: {jumps}, of which you moved straight back: {undone}")

    def set_monitors(self, names):
        """Show one confidence bar per monitor."""
        for bar in self._bars:
            self._bar_layout.removeWidget(bar)
            bar.deleteLater()
        self._bars = []
        for name in names:
            bar = QProgressBar()
            bar.setFormat(f"{name}: %p%")
            self._bar_layout.addWidget(bar)
            self._bars.append(bar)

    def set_confidence(self, probabilities):
        """Update the bars."""
        for bar, value in zip(self._bars, probabilities):
            bar.setValue(round(value * 100))

    def write(self, text):
        """Add a time-stamped line to the log."""
        self.log.appendPlainText(f"{datetime.now():%H:%M:%S}  {text}")

    def closeEvent(self, event):
        """Closing this window quits the app."""
        self.closed.emit()
        super().closeEvent(event)


def start_tracker(camera):
    """Open a camera and wrap it in a Tracker. Returns None if it can't be opened."""
    capture = tracking.open_camera(camera)
    return tracking.Tracker(capture) if capture else None


class Controller(QObject):
    """Connects the webcam, the model and the windows, and reacts to monitors changing."""

    def __init__(
        self,
        app,
        store=None,
        list_cameras=tracking.list_cameras,
        start_tracker=start_tracker,
        pointer=None,
    ):
        """Everything after `app` can be replaced, so tests need no webcam or real cursor."""
        super().__init__()
        self._app = app
        self._store = store or SetupStore()
        self._list_cameras = list_cameras
        self._start_tracker = start_tracker
        self._screens = []
        self._monitors = []
        self._camera = None
        self._tracker = None
        self._badges = []
        self.model = None
        self.session = None
        self._switcher = Switcher()
        self._turned_away = TurnedAway()
        self._pointer = pointer or Pointer()
        self._mover = CursorMover(self._pointer, [])
        self._following = False
        self._jumps = self._undone = 0
        self._ring = LandingRing()
        self._hotkey = None

        self.panel = Panel()
        self.panel.follow_button.clicked.connect(self.toggle_following)
        self.panel.last_position_box.setChecked(self._store.settings()["use_last_position"])
        self.panel.last_position_box.toggled.connect(self._set_use_last_position)
        self.panel.closed.connect(self.quit)
        self.panel.calibrate_button.clicked.connect(self.calibrate)
        self.panel.test_button.clicked.connect(self.test_accuracy)
        self.panel.camera_button.clicked.connect(self.change_camera)
        self.panel.retry_button.clicked.connect(self.reload)

        # Plugging in a dock fires many events, so wait for them to settle.
        self._reload_timer = QTimer(self, singleShot=True, interval=1500)
        self._reload_timer.timeout.connect(self.reload)
        for screen in app.screens():
            screen.geometryChanged.connect(self._reload_timer.start)
        app.screenAdded.connect(self._on_screen_added)
        app.screenRemoved.connect(lambda _screen: self._reload_timer.start())

    def start(self):
        """Show the control window and load the current setup."""
        self.panel.show()
        self.reload()

    def quit(self):
        """Release the webcam and exit."""
        self._reload_timer.stop()
        self._stop()
        self._ring.close()
        if self._hotkey:
            self._hotkey.unregister(self._app)
            self._hotkey = None
        self._app.quit()

    def register_shortcut(self):
        """Set up Ctrl+Alt+G: in every app on Windows, elsewhere only while this window is active."""
        if WINDOWS:
            hotkey = WindowsHotkey(self.toggle_following)
            if hotkey.register(self._app):
                self._hotkey = hotkey
                return
        # Qt's "Meta" is the Control key on macOS.
        keys = "Ctrl+Alt+G" if WINDOWS else "Meta+Alt+G"
        QShortcut(QKeySequence(keys), self.panel, activated=self.toggle_following)
        reason = "another app is using it" if WINDOWS else "that isn't built for this system yet"
        self.panel.write(f"Ctrl+Alt+G only works while this window is active, because {reason}.")

    def toggle_following(self):
        """Turn cursor following on or off."""
        self._following = not self._following
        self._mover.enabled = self._following
        if self._following and self._switcher.current is not None:
            self._mover.look_at(self._switcher.current)
        else:
            self._mover.cancel()
        self.panel.set_following(self._following)
        self.panel.write(f"Cursor following turned {'on' if self._following else 'off'}.")
        self._update_badges()

    def _set_use_last_position(self, on):
        """Apply and remember where the cursor should land."""
        self._mover.use_last_position = on
        self._store.save_settings({"use_last_position": on})

    def _update_badges(self):
        """Refresh the labels on the monitors."""
        for index, badge in enumerate(self._badges):
            badge.set_state(index == self._switcher.current, self._following)

    def _on_jump(self, jump):
        """Show, count and log a cursor jump, or the user undoing one."""
        if jump.undone:
            self._undone += 1
            self.panel.write("You moved the cursor straight back, so that was probably a mistake.")
        else:
            self._jumps += 1
            self._ring.show_at(self._screens[jump.target], jump.point)
            self.panel.write(f"Moved the cursor to {self._name(jump.target)}")
        self.panel.set_jumps(self._jumps, self._undone)
        self._store.log_jump(self._monitors, self._camera.name, jump)

    def _on_screen_added(self, screen):
        """Watch a new monitor and reload the setup."""
        screen.geometryChanged.connect(self._reload_timer.start)
        self._reload_timer.start()

    def _stop(self):
        """Stop the webcam, any dot session and the live view."""
        if self.session:
            self.session.cancel()
        if self._tracker:
            self._tracker.stop()
            self._tracker = None
        for badge in self._badges:
            badge.close()
            badge.deleteLater()
        self._badges = []
        self.model = None

    def reload(self):
        """Detect the monitors and webcam, then load the matching calibration or start one."""
        self._stop()
        self._screens = sort_screens(self._app.screens())
        self._monitors = [describe_screen(s) for s in self._screens]
        self._mover = CursorMover(self._pointer, self._screens)
        self._mover.enabled = self._following
        self._mover.use_last_position = self.panel.last_position_box.isChecked()
        self.panel.set_monitors([self._name(i) for i in range(len(self._monitors))])
        self.panel.calibrate_button.setEnabled(False)
        self.panel.test_button.setEnabled(False)
        self.panel.setup_label.setText(f"{len(self._monitors)} monitor(s), numbered left to right")
        if len(self._monitors) < 2:
            self._status("Only one monitor is connected, so there is nothing to choose between.")
            return

        self._camera = self._choose_camera()
        if not self._camera:
            self._status("No webcam selected.")
            return
        self.panel.setup_label.setText(
            f"{len(self._monitors)} monitors, numbered left to right. Webcam: {self._camera.name}"
        )
        self._tracker = self._start_tracker(self._camera)
        if not self._tracker:
            self._status("Couldn't open the webcam. Close other apps using it, then restart it here.")
            return
        self._tracker.sampled.connect(self.on_sample)
        self._tracker.failed.connect(self._on_tracker_failed)
        self._tracker.start()
        self.panel.calibrate_button.setEnabled(True)

        recording = self._store.load_calibration(self._monitors, self._camera.name)
        if recording:
            self.panel.write("Recognised this setup and loaded its calibration.")
            if "lean" not in recording.style:
                self.panel.write("It was made before the leaning part existed. Press Calibrate to redo it.")
            self._go_live(recording)
        else:
            self.panel.write("New setup, so it needs calibrating.")
            self.calibrate()

    def _name(self, index):
        """Display name of a monitor."""
        return f"Monitor {index + 1} ({self._monitors[index].model})"

    def _status(self, text):
        """Show the current state in the control window."""
        self.panel.status_label.setText(text)

    def _choose_camera(self):
        """Use the remembered webcam, else the only physical one, else ask."""
        cameras = self._list_cameras()
        remembered = self._store.remembered_camera(self._monitors)
        for camera in cameras:
            if camera.name == remembered:
                return camera
        physical = [c for c in cameras if c.physical]
        if len(physical) == 1 and remembered is None:
            return physical[0]
        return self._ask_camera(cameras)

    def _ask_camera(self, cameras):
        """Ask which webcam to use and remember the answer for these monitors."""
        if not cameras:
            return None
        names = [c.name for c in cameras]
        name, accepted = QInputDialog.getItem(
            self.panel, "Choose a webcam", "Webcam to use with these monitors:", names, 0, False
        )
        if not accepted:
            return None
        self._store.remember_camera(self._monitors, name)
        return cameras[names.index(name)]

    def change_camera(self):
        """Pick a different webcam for the current monitors."""
        if self._ask_camera(self._list_cameras()):
            self.reload()

    def calibrate(self):
        """Run the calibration dots."""
        self._run_session(calibration_passes, self._on_calibrated, repeat_misfits=True)

    def test_accuracy(self):
        """Run fresh dots and score the current calibration on them."""
        self._run_session(test_passes, self._on_tested, repeat_misfits=False)

    def _run_session(self, make_passes, on_finished, repeat_misfits):
        """Start a dot session unless one is already running."""
        if self.session or not self._tracker:
            return
        self._mover.cancel()
        for badge in self._badges:
            badge.hide()
        layout = desk_layout(self._screens)
        self.session = DotSession(self._screens, layout, make_passes(layout), repeat_misfits)
        self.session.finished.connect(on_finished)
        self.session.start()

    def _end_session(self):
        """Forget the finished session and log what happened to its dots."""
        session, self.session = self.session, None
        if session.repeated or session.skipped:
            self.panel.write(f"Dots repeated: {session.repeated}, skipped: {session.skipped}")
        if session.problem:
            self.panel.write(session.problem)

    def _on_calibrated(self, recording):
        """Save a finished calibration and go live with it."""
        self._end_session()
        if recording is None:
            self._after_cancel()
            return
        self._store.save_calibration(self._monitors, self._camera.name, recording)
        self.panel.write("Calibration saved.")
        self._go_live(recording)

    def _on_tested(self, recording):
        """Report and save the accuracy test."""
        self._end_session()
        self._after_cancel()
        if recording is None:
            return
        results = score(self.model, recording)
        self._store.save_test(self._monitors, self._camera.name, recording, results)
        for style, r in results.items():
            dots = r["right"] + r["wrong"] + r["unsure"]
            self.panel.write(
                f"{STYLE_NAMES[style]}: {r['right']} of {dots} dots right, {r['wrong']} wrong, "
                f"{r['unsure']} unsure ({r['frames']:.0%} of single frames right)"
                + (f", sitting {r['distance']:+.0%} from the screen" if style in ("back", "close") else "")
            )

    def _after_cancel(self):
        """Return to the live view, or say that calibration is still needed."""
        for badge in self._badges:
            badge.show()
        self._switcher = Switcher()
        if not self.model:
            self._status("Not calibrated yet. Press Calibrate to begin.")

    def _go_live(self, recording):
        """Train on a calibration and start showing live guesses."""
        self.model = GazeModel(recording)
        self._switcher = Switcher()
        if not self._badges:
            self._badges = [Badge(screen) for screen in self._screens]
        for badge in self._badges:
            badge.show()
        self.panel.test_button.setEnabled(True)
        self._status("Watching…")

    def _on_tracker_failed(self, message):
        """Stop everything and show why the webcam stopped."""
        self._stop()
        self.panel.calibrate_button.setEnabled(False)
        self.panel.test_button.setEnabled(False)
        self._status(message)

    def _outermost(self, side):
        """Full confidence in the rightmost monitor (side 1) or the leftmost one (side -1)."""
        layout = desk_layout(self._screens)
        edges = [r.x + r.width for r in layout] if side > 0 else [-r.x for r in layout]
        return np.eye(len(layout))[int(np.argmax(edges))]

    def on_sample(self, sample):
        """Handle one webcam frame: feed the dot session, or update the live guess."""
        if self.session:
            self.session.feed(sample)
            return
        if not self.model:
            return
        probabilities = self.model.predict(sample.features) if sample.usable else None
        side = self._turned_away.update(sample)
        if side:
            probabilities = self._outermost(side)
        switched = self._switcher.update(sample.t, probabilities)
        if probabilities is not None:
            self.panel.set_confidence(probabilities)
        if switched is not None:
            self._mover.look_at(switched)
        jump = self._mover.update(sample.t)
        if jump:
            self._on_jump(jump)
        current = self._switcher.current
        self._update_badges()
        if side and current is not None:
            self._status(f"Looking at {self._name(current)} (going by which way you turned)")
        elif sample.features is None:
            self._status("Can't find your face in the webcam picture.")
        elif current is None:
            self._status("Watching…")
        else:
            self._status(f"Looking at {self._name(current)}")
