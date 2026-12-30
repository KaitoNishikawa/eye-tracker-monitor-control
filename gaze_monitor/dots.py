"""Full-screen dot sessions, used for both calibration and the accuracy test."""
import math
import random
from dataclasses import dataclass, replace

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPolygonF
from PySide6.QtWidgets import QWidget

from .fixation import (
    DONE,
    GIVE_UP_SECONDS,
    GUIDES,
    MISSED,
    WAITING,
    Fixation,
    GuidedMoves,
    find_misfits,
    gaze_signal,
)
from .layout import borders
from .model import Recording, TurnedAway

MAX_REPEATS = 4  # most misfitting dots to repeat per pass
MIN_DOTS_PER_MONITOR = 3
HEAD_DRIFT_DEGREES = 8


@dataclass(frozen=True)
class Step:
    """One dot. x and y are fractions of the monitor."""

    monitor: int
    x: float
    y: float
    style: str  # "natural", "face", "eyes", "head", "lean", or in tests also "back" and "close"
    record: bool = True


@dataclass(frozen=True)
class DotPass:
    """Dots that share an instruction. Groups are shuffled, but each group keeps its order."""

    title: str
    instruction: str
    groups: list


@dataclass
class Result:
    """What was recorded for one dot."""

    step: Step
    rows: list
    signal: np.ndarray


NATURAL_TEXT = "Look at each dot the way you normally would.\nLet your head and eyes move however they like."
EYES_TEXT = (
    "First point your head at the large ring.\n"
    "Then keep your head there and follow the small dots with your eyes only. They stay close to the ring."
)
HEAD_TEXT = (
    "Keep your eyes on the dot the whole time.\n"
    "Arrows next to it will tell you which way to turn your head."
)
LEAN_TEXT = (
    "Keep your eyes on the dot the whole time.\n"
    "Follow the text next to it: lean back, lean in and shift sideways, about as far as you ever would."
)
BACK_TEXT = "Lean back the way you do when you relax, and stay there.\nLook at each dot however you like."
CLOSE_TEXT = "Lean in towards the screen, and stay there.\nLook at each dot however you like."
PACE_TEXT ="Take your time. A dot turns green once you're looking at it, and waits until then."


def calibration_passes(layout):
    """Passes that teach the model natural looks, eye movement, head movement and leaning."""
    corners = [(0.5, 0.5), (0.07, 0.08), (0.93, 0.08), (0.07, 0.92), (0.93, 0.92)]
    monitors = range(len(layout))
    natural = [[Step(m, x, y, "natural")] for m in monitors for x, y in corners]
    head, lean = (
        [[Step(m, x, 0.5, style)] for m in monitors for x in (0.25, 0.75)] for style in ("head", "lean")
    )
    return [
        DotPass("Look naturally", NATURAL_TEXT, natural),
        DotPass("Eyes only", EYES_TEXT, eye_groups(layout)),
        DotPass("Turn your head", HEAD_TEXT, head),
        DotPass("Lean around", LEAN_TEXT, lean),
    ]


def test_passes(layout):
    """Passes with fresh random dots, for checking accuracy when looking and sitting differently."""

    def random_dots(style, count):
        """`count` random dots on each monitor."""
        return [
            [Step(m, random.uniform(0.08, 0.92), random.uniform(0.08, 0.92), style)]
            for m in range(len(layout))
            for _ in range(count)
        ]

    return [
        DotPass("Test: look naturally", NATURAL_TEXT, random_dots("natural", 4)),
        DotPass("Test: eyes only", EYES_TEXT, eye_groups(layout, randomised=True)),
        DotPass("Test: leaning back", BACK_TEXT, random_dots("back", 3)),
        DotPass("Test: leaning in", CLOSE_TEXT, random_dots("close", 3)),
    ]


def eye_groups(layout, randomised=False):
    """Groups of one ring to point your head at, then dots within about 20 cm of it.

    There is a ring in the middle of each monitor, and one on each side of every shared edge with
    dots just across that edge. `randomised` picks new dot positions and doesn't record the rings.
    """

    def group(ring_monitor, ring, dots):
        """Build the steps from desk positions: a ring, then (monitor, x, y) dots in random order."""
        fraction = layout[ring_monitor].fraction(*ring)
        steps = [Step(m, *layout[m].fraction(x, y), "eyes") for m, x, y in dots]
        random.shuffle(steps)
        return [Step(ring_monitor, *fraction, "face", record=not randomised), *steps]

    groups = []
    for m, rect in enumerate(layout):
        x, y = rect.at(0.5, 0.5)
        offsets = [(-13, 0), (13, 0), (0, -9), (0, 9)]
        if randomised:
            polar = [(random.uniform(8, 17), random.uniform(0, 2 * math.pi)) for _ in range(2)]
            offsets = [(r * math.cos(a), r * math.sin(a) * 0.6) for r, a in polar]
        groups.append(group(m, (x, y), [(m, x + dx, y + dy) for dx, dy in offsets]))
    for b in borders(layout):

        def near_edge(across, along):
            """Desk position `across` cm past the edge and `along` cm along it."""
            return b.x + b.dx * across + b.dy * along, b.y + b.dy * across + b.dx * along

        if randomised:
            dots = [
                (b.target, *near_edge(random.uniform(5, 10), random.uniform(-6, 6))) for _ in range(2)
            ]
        else:
            dots = [
                (b.target, *near_edge(8, -5)),
                (b.target, *near_edge(8, 5)),
                (b.source, *near_edge(-26, 0)),
            ]
        groups.append(group(b.source, near_edge(-12, 0), dots))
    return groups


class Overlay(QWidget):
    """Covers one monitor with a dark background, and shows text or a dot."""

    advance = Signal()
    cancel = Signal()

    def __init__(self, screen):
        """Create the overlay for a QScreen without showing it yet."""
        super().__init__(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setScreen(screen)
        self.setGeometry(screen.geometry())
        self.title = ""
        self.text = ""
        self.warning = ""
        self.clear_dot()

    def clear_dot(self):
        """Remove the dot, the ring and their labels."""
        self.dot = None
        self.ring = None
        self.label = ""
        self.arrow = None
        self.recording = False
        self.progress = 0.0

    def keyPressEvent(self, event):
        """Space or Enter continues, Esc cancels."""
        if event.key() in (Qt.Key_Space, Qt.Key_Return, Qt.Key_Enter):
            self.advance.emit()
        elif event.key() == Qt.Key_Escape:
            self.cancel.emit()

    def mousePressEvent(self, event):
        """Clicking continues too, in case the overlay does not have keyboard focus."""
        self.advance.emit()

    def closeEvent(self, event):
        """Closing one overlay by hand (e.g. Alt+F4) cancels the session."""
        self.cancel.emit()
        super().closeEvent(event)

    def paintEvent(self, event):
        """Draw the instructions, or the ring, dot and label."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor("#14161a"))
        area = QRectF(self.rect())
        if self.title:
            self._draw_text(painter, area.translated(0, -130), self.title, 30, "#ffffff")
            self._draw_text(painter, area, self.text, 17, "#c9ced6")
        if self.warning:
            self._draw_text(painter, area.translated(0, 150), self.warning, 17, "#ffb454")
        if self.ring:
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QColor("#5b6470"))
            for radius in (60, 61, 62):
                painter.drawEllipse(self._point(self.ring), radius, radius)
        if self.dot:
            self._draw_dot(painter)

    def _point(self, fractions):
        """Pixel position of a point given as fractions of the monitor."""
        return QPointF(fractions[0] * self.width(), fractions[1] * self.height())

    def _draw_dot(self, painter):
        """Draw the dot, its shrinking halo, the arrow and the label."""
        centre = self._point(self.dot)
        halo = 10 + 26 * (1 - self.progress)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(61, 214, 140, 130) if self.recording else QColor(77, 163, 255, 90))
        painter.drawEllipse(centre, halo, halo)
        painter.setBrush(QColor("#ffffff"))
        painter.drawEllipse(centre, 7, 7)
        if self.arrow:
            dx, dy = self.arrow
            tip = centre + QPointF(dx * 130, dy * 130)
            back = centre + QPointF(dx * 85, dy * 85)
            side = QPointF(-dy * 32, dx * 32)
            painter.setBrush(QColor("#ffd166"))
            painter.drawPolygon(QPolygonF([tip, back + side, back - side]))
        if self.label:
            box = QRectF(centre.x() - 300, centre.y() + 135, 600, 40)
            if box.bottom() > self.height():
                box.moveBottom(centre.y() - 135)
            box.moveLeft(min(max(box.left(), 0), self.width() - box.width()))
            self._draw_text(painter, box, self.label, 17, "#ffffff")

    @staticmethod
    def _draw_text(painter, area, text, size, colour):
        """Draw centred text."""
        font = QFont()
        font.setPointSize(size)
        painter.setFont(font)
        painter.setPen(QColor(colour))
        painter.drawText(area, Qt.AlignCenter, text)


class DotSession(QObject):
    """Shows dots across all monitors and records the frames captured for each one.

    Driven by `feed`, which must be called with every new Sample.
    """

    finished = Signal(object)  # a Recording, or None if it was cancelled or failed

    def __init__(self, screens, layout, passes, repeat_misfits):
        """Prepare a session. `screens` and `layout` must be in monitor order.

        `repeat_misfits` redoes dots that don't fit with the others. Leave it off when testing
        accuracy, where dropping misses would flatter the score.
        """
        super().__init__()
        self.repeated = 0
        self.skipped = 0
        self.problem = ""  # why the session failed, if it did
        self._layout = layout
        self._passes = passes
        self._repeat_misfits = repeat_misfits
        self._pass_index = -1
        self._queue = []
        self._step = None
        self._watcher = None
        self._retried = set()
        self._checked = False
        self._results = []
        self._pass_start = 0  # index of this pass's first result
        self._last_signal = None  # gaze at the last dot that was reached
        self._last_step = None
        self._ring = None
        self._ring_head = None
        self._turned_away = TurnedAway()
        self._lost_since = None  # when the face was lost by turning too far
        self._done = False
        self._overlays = [Overlay(screen) for screen in screens]
        for overlay in self._overlays:
            overlay.advance.connect(self._on_advance)
            overlay.cancel.connect(self.cancel)

    @property
    def target(self):
        """The Step being shown, or None during instructions."""
        return self._step

    @property
    def prompt(self):
        """The head movement being asked for as (text, arrow), or None."""
        return self._watcher.prompt if self._watcher else None

    def start(self):
        """Show the overlays and the first instructions."""
        for overlay in self._overlays:
            overlay.show()
        self._overlays[0].activateWindow()
        self._overlays[0].raise_()
        self._next_pass()

    def cancel(self):
        """Stop without a result."""
        self._finish(None)

    def feed(self, sample):
        """Advance the session by one webcam frame."""
        if self._done:
            return
        warning = ""
        if self._turned_away.update(sample):
            warning = "Your head is turned too far for tracking. Turn it back a little."
        elif sample.features is None:
            warning = "Can't find your face in the webcam picture."
        self._set_warning(warning)
        if not self._watcher:
            return
        outcome = self._watcher.feed(sample)
        self._update_dot(sample)
        if not self._turned_away.update(sample):
            self._lost_since = None
        elif self._lost_since is None:
            self._lost_since = sample.t
        elif sample.t - self._lost_since >= GIVE_UP_SECONDS:
            outcome = MISSED  # some dots can't be faced without leaving the webcam's range
        if outcome == DONE:
            self._keep_result()
            self._next_step()
        elif outcome != WAITING:
            self._retry_later()
            self._next_step()

    def _on_advance(self):
        """Leave the instructions and start this pass's dots."""
        if self._step is None and not self._done:
            for overlay in self._overlays:
                overlay.title = overlay.text = ""
            self._next_step()

    def _next_pass(self):
        """Show the next pass's instructions, or finish."""
        self._pass_index += 1
        self._step = self._watcher = self._ring = None
        self._checked = False
        self._pass_start = len(self._results)
        if self._pass_index == len(self._passes):
            self._complete()
            return
        dot_pass = self._passes[self._pass_index]
        self._queue = random.sample(dot_pass.groups, len(dot_pass.groups))
        self._queue = [list(group) for group in self._queue]
        for overlay in self._overlays:
            overlay.clear_dot()
            overlay.title = f"{dot_pass.title}  ({self._pass_index + 1} of {len(self._passes)})"
            overlay.text = (
                f"{dot_pass.instruction}\n{PACE_TEXT}\n\nPress Space to start, or Esc to cancel."
            )
            overlay.update()

    def _next_step(self):
        """Move to the next dot, then to repeats, then to the next pass."""
        while self._queue and not self._queue[0]:
            self._queue.pop(0)
        if not self._queue and self._repeat_misfits and not self._checked:
            self._checked = True
            self._queue_misfits()
        if not self._queue:
            self._next_pass()
            return
        self._lost_since = None
        step = self._step = self._queue[0].pop(0)
        expected = ()
        if self._last_step:
            shift = np.subtract(self._position(step), self._position(self._last_step))
            expected = (self._last_signal, shift, step.monitor != self._last_step.monitor)
        guide = GUIDES.get(step.style)
        self._watcher = GuidedMoves(guide, *expected) if guide else Fixation(*expected)
        if step.style != "eyes":
            self._ring = step if step.style == "face" else None
            self._ring_head = None
        for index, overlay in enumerate(self._overlays):
            overlay.clear_dot()
            if self._ring and self._ring.monitor == index:
                overlay.ring = (self._ring.x, self._ring.y)
            if step.monitor == index:
                overlay.dot = (step.x, step.y)
            overlay.update()

    def _position(self, step):
        """Desk position of a dot in cm."""
        return self._layout[step.monitor].at(step.x, step.y)

    def _update_dot(self, sample):
        """Show progress and any instruction next to the dot."""
        overlay = self._overlays[self._step.monitor]
        overlay.progress = self._watcher.progress
        overlay.recording = self._watcher.recording
        if self._step.style == "face":
            overlay.label = "Point your head here"
        elif self._step.style == "eyes":
            overlay.label = "Eyes only"
            if sample.features is not None and self._ring_head is not None:
                drift = np.abs(gaze_signal(sample.features)[:2] - self._ring_head)
                if drift.max() > HEAD_DRIFT_DEGREES:
                    overlay.label = "Try to keep your head pointed at the ring"
        elif self._watcher.prompt:
            overlay.label, overlay.arrow = self._watcher.prompt
        overlay.update()

    def _keep_result(self):
        """Store the frames for the finished dot."""
        self._last_signal = self._watcher.signal
        self._last_step = self._step
        if self._step.style == "face":
            self._ring_head = self._watcher.signal[:2]
        if self._step.record:
            self._results.append(Result(self._step, self._watcher.rows, self._watcher.signal))

    def _retry_later(self):
        """Put a dot that was never reached at the end of the pass, once.

        A ring takes its dots with it, since they can't be done without facing the ring first.
        """
        followers = []
        if self._step.style == "face":
            followers, self._queue[0] = self._queue[0], []
        if self._step in self._retried:
            self.skipped += 1 + len(followers)
        else:
            self._queue_again(self._step)
            self._queue[-1] += followers

    def _queue_again(self, step):
        """Repeat a dot at the end of the pass, along with its ring if it needs one."""
        self._retried.add(step)
        group = [step]
        if step.style == "eyes":
            group.insert(0, replace(self._ring_for(step), record=False))
        self._queue.append(group)

    def _ring_for(self, step):
        """The ring shown before an eyes-only dot."""
        for group in self._passes[self._pass_index].groups:
            if step in group:
                return group[0]
        raise ValueError("dot is not part of this pass")

    def _queue_misfits(self):
        """Discard and repeat this pass's dots that don't fit with everything recorded so far."""
        still = [r for r in self._results if r.step.style not in GUIDES]
        this_pass = self._results[self._pass_start :]
        misfits = find_misfits([r.signal for r in still], [self._position(r.step)[0] for r in still])
        chosen = [
            still[i]
            for i in misfits
            if any(still[i] is r for r in this_pass) and still[i].step not in self._retried
        ]
        for result in chosen[:MAX_REPEATS]:
            self._results = [r for r in self._results if r is not result]
            self._queue_again(result.step)
            self.repeated += 1

    def _set_warning(self, text):
        """Show a warning on every monitor, or clear it."""
        for overlay in self._overlays:
            if overlay.warning != text:
                overlay.warning = text
                overlay.update()

    def _complete(self):
        """Turn the results into a Recording, unless too many dots were missed."""
        counts = [sum(r.step.monitor == m for r in self._results) for m in range(len(self._layout))]
        if min(counts) < MIN_DOTS_PER_MONITOR:
            self.problem = "Too many dots couldn't be tracked. Check the lighting and try again."
            self._finish(None)
            return
        rows = []
        for number, result in enumerate(self._results, start=1):
            step = result.step
            x, y = self._position(step)
            for sample in result.rows:
                rows.append((sample.features, step.monitor, number, step.style, sample.t, x, y))
        self._finish(Recording(*(np.array(column) for column in zip(*rows))))

    def _finish(self, recording):
        """Close the overlays and report the result once."""
        if self._done:
            return
        self._done = True
        for overlay in self._overlays:
            overlay.close()
            overlay.deleteLater()
        self.finished.emit(recording)
