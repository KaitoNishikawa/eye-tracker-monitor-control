"""Tests with a simulated person and simulated monitors. They need no webcam or real screens.

The simulated accuracy only shows that the parts work together. It says nothing about accuracy
on a real face.
"""
import json
import math
import os
import random
import tempfile
from pathlib import Path
from types import SimpleNamespace

SCREENS = [
    {"name": "Left", "x": 0, "y": 0, "width": 2560, "height": 1440},
    {"name": "Right", "x": 2560, "y": 0, "width": 2560, "height": 1440},
    {"name": "Laptop", "x": 5120, "y": 500, "width": 1512, "height": 982},
]
_config = Path(tempfile.mkdtemp()) / "screens.json"
_config.write_text(json.dumps({"screens": SCREENS}))
# Qt splits this value on ":" so a Windows drive letter can't appear in it.
os.chdir(_config.parent)
os.environ["QT_QPA_PLATFORM"] = f"offscreen:configfile={_config.name}"

import numpy as np
import pytest
from PySide6.QtCore import QObject, QPoint, QRect, QSizeF, Signal
from PySide6.QtWidgets import QApplication

from gaze_monitor.app import Controller
from gaze_monitor.cursor import CursorMover
from gaze_monitor.dots import eye_groups
from gaze_monitor.fixation import DONE, MISSED, Fixation, find_misfits, gaze_signal
from gaze_monitor.layout import Rect, borders, desk_layout
from gaze_monitor.model import Switcher
from gaze_monitor.setups import SetupStore, sort_screens
from gaze_monitor.tracker import FEATURE_NAMES, BlinkFilter, Camera, Sample

WEBCAM = Camera("Test cam", 0, 0, True)
LAPTOP_CAM = Camera("Laptop cam", 1, 0, True)
FRAME = 1 / 30


class FakeTracker(QObject):
    """Stands in for the webcam thread. Tests push samples themselves."""

    sampled = Signal(object)
    failed = Signal(str)

    def start(self):
        """Do nothing."""

    def stop(self):
        """Do nothing."""


class FakePointer:
    """A pretend cursor, so tests never move the real one."""

    def __init__(self, x=100, y=100):
        """Start at a position with no recent input."""
        self.at = QPoint(x, y)
        self.idle = 60.0
        self.pressed = False
        self.moves = []

    def position(self):
        """Where the pretend cursor is."""
        return QPoint(self.at)

    def move(self, screen, point):
        """Record a move by the app."""
        assert screen.geometry().contains(point)
        self.at = QPoint(point)
        self.moves.append((point.x(), point.y()))

    def idle_seconds(self):
        """Pretend time since the last input."""
        return self.idle

    def button_down(self):
        """Whether a pretend button is held."""
        return self.pressed


class Person:
    """Simulated user who follows dots with a reaction delay and a head that lags behind the eyes.

    They have a real position in space, so leaning changes every viewing angle. As with a real webcam,
    the reported distance is off by a constant factor, and a head turned past 57 degrees isn't seen.
    """

    USUAL_SEAT = np.array([45.0, 17.0, 60.0])  # desk x, desk y and distance in cm
    WEBCAM = np.array([30.0, -2.0])
    MOVES = {  # guided or tested posture -> change from the usual seat
        "Lean back": (0, 0, 14),
        "Now lean in towards the screen": (0, 0, -12),
        "Shift over to your left": (-8, 0, 0),
        "Now shift to your right": (8, 0, 0),
        "back": (0, 2, 16),
        "close": (0, 0, -10),
    }

    def __init__(self, layout, delay=0.4):
        """Sit in front of the first monitor, reacting to a new dot after `delay` seconds."""
        self.layout = layout
        self.delay = delay
        self.t = 0.0
        self.head = np.zeros(2)
        self.goal = np.array([layout[0].width, layout[0].height / 2])
        self.seat = self.USUAL_SEAT.copy()
        self.history = {}  # time -> where the eyes were pointed
        self._step = None
        self._arrival = 0.0
        self._random = np.random.default_rng(1)

    def follow(self, step, prompt=None):
        """Return the Sample for one frame of following a Step and any head instruction."""
        self.t += FRAME
        if step is not self._step:
            self._step, self._arrival = step, self.t + self.delay
        style = "still"
        if self.t >= self._arrival:
            self.goal = np.array(self.layout[step.monitor].at(step.x, step.y))
            style = step.style
        move = self.MOVES.get(prompt[0] if step.style == "lean" and prompt else step.style, (0, 0, 0))
        self.seat = self.seat + 0.15 * (self.USUAL_SEAT + move - self.seat)
        gaze = np.degrees(np.arctan((self.goal - self.seat[:2]) / self.seat[2]))
        head_goal = {"still": self.head, "eyes": self.head, "face": gaze}.get(style, gaze * 0.6)
        if style == "head":
            head_goal = head_goal + np.multiply(prompt[1] or (0, 0), (15, 10))
        self.head = self.head + 0.2 * (head_goal - self.head)
        self.history[self.t] = self.goal
        if abs(self.head[0]) > 57:
            return Sample(self.t, None)
        head = self.head + self._random.normal(0, 0.2, 2)
        eyes = gaze - self.head + self._random.normal(0, 1, 2)
        seen = self.seat[:2] - self.WEBCAM
        values = dict.fromkeys(FEATURE_NAMES, 0.0)
        values.update(head_yaw=-math.radians(head[0]), head_pitch=math.radians(head[1]))
        values.update(head_x=-seen[0], head_y=-seen[1], head_z=-0.8 * self.seat[2])
        for side in ("left", "right"):
            values.update({f"{side}_iris_h": -eyes[0] / 170, f"{side}_iris_v": eyes[1] / 170})
        features = np.array([values[name] for name in FEATURE_NAMES])
        return Sample(self.t, features + self._random.normal(0, 0.002, len(features)))


@pytest.fixture(autouse=True)
def same_dots_every_run():
    """Fix the random dot order and positions, so results don't vary between runs."""
    random.seed(0)


@pytest.fixture(scope="session")
def app():
    """The one QApplication, checked to have all three simulated monitors."""
    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    assert len(app.screens()) == 3
    return app


@pytest.fixture
def layout(app):
    """Desk layout of the simulated monitors."""
    return desk_layout(sort_screens(app.screens()))


def make_controller(app, folder, cameras=(WEBCAM,), pointer=None):
    """Controller wired to fake cameras, a pretend cursor and a temporary data folder."""
    return Controller(
        app,
        SetupStore(folder),
        lambda: list(cameras),
        lambda camera: FakeTracker(),
        pointer or FakePointer(),
    )


def run_session(controller, person, limit=40000):
    """Act out the dot session that is open, until it finishes. Returns the session."""
    session = controller.session
    for _ in range(limit):
        if controller.session is not session:
            return session
        if session.target is None:
            session._on_advance()
        else:
            controller.on_sample(person.follow(session.target, session.prompt))
    raise AssertionError("session did not finish")


@pytest.mark.parametrize("seed", range(5))
def test_calibrate_then_score_three_monitors(app, layout, tmp_path, seed):
    """Head turns and eyes-only looks both work, and the live view follows them."""
    random.seed(seed)
    controller = make_controller(app, tmp_path)
    controller.start()
    person = Person(layout)
    assert controller.session, "a new setup should start calibrating"
    session = run_session(controller, person)
    # The laptop is so far to the side that facing it leaves the webcam's range. Those dots must be
    # skipped without holding everything up.
    assert controller.model and 0 < session.skipped <= 12
    assert person.t < 240

    controller.test_accuracy()
    run_session(controller, person)
    results = json.loads(next(tmp_path.glob("*/test-*.json")).read_text())
    assert set(results) == {"natural", "eyes", "back", "close"}
    assert results["back"]["distance"] > 0.2 and results["close"]["distance"] < -0.1
    # Judged together: a style has so few dots that two near an edge would sink it.
    total = {key: sum(r[key] for r in results.values()) for key in ("right", "wrong", "unsure")}
    assert total["wrong"] == 0
    assert total["right"] >= 0.85 * sum(total.values())

    for monitor in (0, 2, 1):
        step = SimpleNamespace(monitor=monitor, x=0.5, y=0.5, style="natural")
        for _ in range(60):
            controller.on_sample(person.follow(step))
        assert controller._switcher.current == monitor
    controller.quit()


def test_leaning_does_not_lock_the_guess(app, layout, tmp_path):
    """After leaning far back or in, looking at each monitor still selects it."""
    controller = make_controller(app, tmp_path)
    controller.start()
    person = Person(layout)
    run_session(controller, person)
    for style in ("back", "close"):
        for monitor in (0, 1, 2, 1, 0):
            step = SimpleNamespace(monitor=monitor, x=0.5, y=0.5, style=style)
            for _ in range(60):
                controller.on_sample(person.follow(step))
            assert controller._switcher.current == monitor, (style, monitor)
    controller.quit()


def test_turning_out_of_view_picks_the_outer_monitor(app, layout, tmp_path):
    """Losing the face while turned far right means the rightmost monitor, otherwise nothing changes."""
    controller = make_controller(app, tmp_path)
    controller.start()
    person = Person(layout)
    run_session(controller, person)
    middle = SimpleNamespace(monitor=0, x=0.5, y=0.5, style="natural")
    for _ in range(60):
        controller.on_sample(person.follow(middle))
    assert controller._switcher.current == 0
    for _ in range(30):
        person.t += FRAME
        controller.on_sample(Sample(person.t, None))
    assert controller._switcher.current == 0, "face lost while facing the webcam"

    far_right = SimpleNamespace(monitor=2, x=0.9, y=0.5, style="face")
    samples = [person.follow(far_right) for _ in range(60)]
    assert samples[-1].features is None
    for sample in samples:
        controller.on_sample(sample)
    assert controller._switcher.current == 2
    assert "which way you turned" in controller.panel.status_label.text()
    controller.quit()


class MoverRig:
    """A CursorMover on the simulated monitors with a clock, for testing its rules."""

    def __init__(self, app):
        """Start with following on and the cursor resting on the first monitor."""
        self.pointer = FakePointer()
        self.mover = CursorMover(self.pointer, sort_screens(app.screens()))
        self.mover.enabled = True
        self.t = 0.0
        self.run(1)

    def run(self, seconds):
        """Let time pass and return the jumps reported."""
        jumps = []
        for _ in range(round(seconds * 30)):
            self.t += FRAME
            jumps.append(self.mover.update(self.t))
        return [j for j in jumps if j]


def test_cursor_goes_to_middle_then_last_position(app):
    """First visit lands in the middle, later visits where the cursor was left."""
    rig = MoverRig(app)
    rig.mover.look_at(1)
    rig.run(0.5)
    assert rig.pointer.moves == [(3839, 719)]
    rig.pointer.at = QPoint(3000, 400)
    rig.run(1)
    rig.mover.look_at(0)
    rig.run(1)
    rig.mover.look_at(1)
    rig.run(1)
    assert rig.pointer.moves[1:] == [(100, 100), (3000, 400)]

    rig.mover.use_last_position = False
    rig.mover.look_at(0)
    rig.run(1)
    assert rig.pointer.moves[-1] == (1279, 719)


def test_last_position_ignores_passing_through(app):
    """Dragging the cursor off a monitor by hand doesn't make its edge the remembered spot."""
    rig = MoverRig(app)
    for x in range(100, 3000, 200):
        rig.pointer.at = QPoint(x, 500)
        rig.run(FRAME)
    rig.run(1)
    rig.mover.look_at(0)
    rig.run(1)
    assert rig.pointer.moves == [(100, 100)]


def test_cursor_waits_for_typing_and_dragging(app):
    """No move during input or a drag. It happens afterwards, if the user still looks there."""
    rig = MoverRig(app)
    rig.pointer.idle = 0.1
    rig.mover.look_at(1)
    assert rig.run(3) == []
    rig.pointer.idle, rig.pointer.pressed = 5, True
    assert rig.run(3) == []
    rig.pointer.pressed = False
    assert len(rig.run(1)) == 1

    rig.pointer.idle = 0.1
    rig.mover.look_at(0)
    rig.run(1)
    rig.mover.look_at(1)  # looked back before typing stopped
    rig.pointer.idle = 5
    assert rig.run(1) == []


def test_moving_back_by_hand_counts_as_a_mistake(app):
    """Reversing a jump is reported once, and the app doesn't fight the user over it."""
    rig = MoverRig(app)
    rig.mover.look_at(1)
    assert [j.undone for j in rig.run(1)] == [False]
    rig.pointer.at = QPoint(200, 200)
    assert [j.undone for j in rig.run(5)] == [True]
    assert len(rig.pointer.moves) == 1

    rig.mover.look_at(1)
    rig.run(1)
    rig.run(5)
    rig.pointer.at = QPoint(200, 200)
    assert rig.run(1) == [], "going back much later is not a mistake"


def test_following_from_gaze_to_cursor(app, layout, tmp_path):
    """Following is off at first. Once on, looks move the cursor and are logged. Dots never do."""
    pointer = FakePointer()
    controller = make_controller(app, tmp_path, pointer=pointer)
    controller.start()
    person = Person(layout)
    run_session(controller, person)

    def look(monitor):
        """Look at the middle of a monitor for two seconds."""
        step = SimpleNamespace(monitor=monitor, x=0.5, y=0.5, style="natural")
        for _ in range(60):
            controller.on_sample(person.follow(step))

    look(1)
    look(0)
    assert pointer.moves == []

    controller.toggle_following()
    look(1)
    assert len(pointer.moves) == 1 and SCREENS[1]["x"] <= pointer.at.x() < SCREENS[2]["x"]
    look(0)
    assert (pointer.at.x(), pointer.at.y()) == (100, 100)
    log = [json.loads(line) for line in next(tmp_path.glob("*/jumps.jsonl")).read_text().splitlines()]
    assert [(e["event"], e["from"], e["to"]) for e in log] == [("jump", 1, 2), ("jump", 2, 1)]

    controller.test_accuracy()
    run_session(controller, person)
    assert len(pointer.moves) == 2, "the cursor must stay put during a dot session"

    controller.toggle_following()
    look(1)
    assert len(pointer.moves) == 2
    controller.quit()


def test_landing_choice_is_remembered(app, tmp_path):
    """The checkbox for where to land survives a restart."""
    first = make_controller(app, tmp_path)
    assert first.panel.last_position_box.isChecked()
    first.panel.last_position_box.setChecked(False)
    again = make_controller(app, tmp_path)
    assert not again.panel.last_position_box.isChecked()


@pytest.mark.parametrize("delay", [0.2, 1.0, 3.0])
def test_nothing_is_recorded_before_arriving(app, layout, tmp_path, delay):
    """However slowly someone reacts, frames never carry the label of a monitor they aren't looking at."""
    controller = make_controller(app, tmp_path)
    controller.start()
    person = Person(layout, delay)
    run_session(controller, person)
    recording = controller._store.load_calibration(controller._monitors, WEBCAM.name)
    looked_at = np.array([person.history[t] for t in recording.t])
    starts = np.array([[r.x, r.x + r.width] for r in layout])[recording.monitor]
    off_monitor = (looked_at[:, 0] < starts[:, 0]) | (looked_at[:, 0] > starts[:, 1])
    assert off_monitor.sum() == 0
    controller.quit()


def test_fixation_checks_direction(layout):
    """Looking the wrong way is never accepted, looking the right way is."""
    person = Person(layout, delay=0)
    left = SimpleNamespace(monitor=0, x=0.5, y=0.5, style="natural")
    right = SimpleNamespace(monitor=1, x=0.5, y=0.5, style="natural")
    for _ in range(40):
        reference = gaze_signal(person.follow(left).features)

    def outcome(step):
        """Feed a Fixation expecting a move to the right until it ends."""
        fixation = Fixation(reference, (60, 0), new_monitor=True)
        for _ in range(400):
            result = fixation.feed(person.follow(step))
            if result in (DONE, MISSED):
                return result

    assert outcome(left) == MISSED
    assert outcome(right) == DONE


def test_misfit_is_found():
    """A dot recorded while looking somewhere else stands out from the rest."""
    random = np.random.default_rng(0)
    positions = np.linspace(-60, 60, 12)
    angles = np.degrees(np.arctan(positions / 65))
    signals = [np.array([a * 0.6, 0, a * 0.4, 0]) + random.normal(0, 1, 4) for a in angles]
    assert find_misfits(signals, positions) == []
    signals[2] = signals[9]
    assert find_misfits(signals, positions)[0] == 2


@pytest.mark.parametrize("randomised", [False, True])
def test_eye_dots_stay_near_their_ring(layout, randomised):
    """Eyes-only dots are always within easy reach, also with a laptop below the monitors."""
    below = [Rect(0, 0, 60, 34), Rect(60, 0, 60, 34), Rect(45, 34, 30, 20)]
    for desk in (layout, below):
        groups = eye_groups(desk, randomised)
        crossings = 0
        for ring, *dots in groups:
            start = desk[ring.monitor].at(ring.x, ring.y)
            for dot in dots:
                assert 0 < dot.x < 1 and 0 < dot.y < 1
                assert math.dist(start, desk[dot.monitor].at(dot.x, dot.y)) < 24
                crossings += dot.monitor != ring.monitor
        assert crossings == 2 * len(borders(desk))


def test_windows_scaling_leaves_no_gap(monkeypatch):
    """Two 4K monitors at 150% scaling, exactly as Qt reports them on Windows, end up touching."""
    monkeypatch.setattr("platform.system", lambda: "Windows")
    screens = [
        SimpleNamespace(
            geometry=lambda x=x: QRect(x, 0, 2560, 1440),
            devicePixelRatio=lambda: 1.5,
            physicalSize=lambda: QSizeF(597, 336),
        )
        for x in (0, 3840)
    ]
    first, second = desk_layout(screens)
    assert first.width == pytest.approx(59.7)
    assert second.x == pytest.approx(59.7)
    assert len(borders([first, second])) == 2


def test_setups_are_remembered_separately(app, layout, tmp_path):
    """The same monitors with a different webcam need their own calibration."""
    first = make_controller(app, tmp_path)
    first.start()
    run_session(first, Person(layout))
    first.quit()

    again = make_controller(app, tmp_path)
    again.start()
    assert again.model and not again.session
    again.quit()

    other = make_controller(app, tmp_path, [LAPTOP_CAM])
    other.start()
    assert other.session and not other.model
    other.quit()


def test_old_calibration_is_redone(app, layout, tmp_path):
    """A calibration saved without dot positions is ignored instead of crashing."""
    controller = make_controller(app, tmp_path)
    controller.start()
    run_session(controller, Person(layout))
    path = next(tmp_path.glob("*/calibration.npz"))
    with np.load(path) as saved:
        old = {name: saved[name] for name in saved.files if name not in ("x", "y")}
    np.savez(path, **old)
    controller.reload()
    assert controller.session and not controller.model
    controller.quit()


def test_cancel_keeps_app_usable(app, tmp_path):
    """Cancelling calibration leaves the app running but uncalibrated."""
    controller = make_controller(app, tmp_path)
    controller.start()
    controller.session.cancel()
    assert controller.session is None and controller.model is None
    controller.on_sample(Sample(0.0, np.zeros(len(FEATURE_NAMES))))
    controller.calibrate()
    assert controller.session
    controller.quit()


def test_no_face_pauses_calibration(app, tmp_path):
    """A dot stays up while the face is not visible."""
    controller = make_controller(app, tmp_path)
    controller.start()
    controller.session._on_advance()
    target = controller.session.target
    for i in range(600):
        controller.on_sample(Sample(i * FRAME, None))
    assert controller.session.target is target
    controller.quit()


def test_lowered_lids_are_not_a_blink():
    """A short closure is a blink. Lids that stay low, as when looking down, are usable."""
    blinks = BlinkFilter()
    features = np.zeros(len(FEATURE_NAMES))
    lids_low = [blinks.apply(Sample(i / 30, features, True)).blinking for i in range(30)]
    assert all(lids_low[:11]) and not any(lids_low[13:])
    assert not blinks.apply(Sample(1.1, features, False)).blinking
    assert blinks.apply(Sample(1.2, features, True)).blinking


def test_switcher_ignores_glances_and_blinks():
    """Short glances don't switch, steady looks do, and a blink changes nothing."""
    switcher = Switcher()
    t = 0.0

    def feed(probabilities, seconds):
        """Feed the same frame for a while at 30 fps and return any switches."""
        nonlocal t
        switches = []
        for _ in range(round(seconds * 30)):
            t += FRAME
            result = switcher.update(t, probabilities)
            if result is not None:
                switches.append(result)
        return switches

    left, right, unsure = (np.array(p) for p in ([0.99, 0.01], [0.01, 0.99], [0.45, 0.55]))
    assert feed(left, 0.5) == [0]
    assert feed(right, 0.15) == []
    assert feed(left, 0.5) == []
    assert feed(None, 0.3) == []
    assert feed(unsure, 1.0) == []
    assert feed(right, 0.7) == [1]
