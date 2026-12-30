"""Working out when someone has arrived at a dot, so only good frames are recorded.

A webcam can't confirm that you are on the exact dot. It can tell that your gaze moved the right way
and then stopped, and afterwards that a dot doesn't fit with the others.
"""
from collections import deque

import numpy as np

from .tracker import FEATURE_NAMES

WAITING, DONE, MISSED = "waiting", "done", "missed"

VIEWING_CM = 65  # typical distance to a monitor, for turning cm into rough angles
EYE_SCALE = 200  # iris offset (share of eye width) to very rough degrees
STEADY_SECONDS = 0.3
STEADY_RANGE = np.array([2.5, 2.5, 6, 6])  # most a still gaze varies within STEADY_SECONDS
BREAK_RANGE = np.array([4, 4, 10, 10])  # moving this far while recording means you looked away
RECORD_SECONDS = 0.8
MIN_FRAMES = 10
GIVE_UP_SECONDS = 6
MIN_CHECKED_CM = 12  # shorter moves within a monitor are too small to verify, and matter less
MOVED_SHARE = (0.25, 0.15)  # share of the expected movement that must be seen: sideways, up/down

# Guided movements as (text, arrow direction, index into head_pose, change to reach). A change of 0
# means going back to the start.
GUIDES = {
    "head": [
        ("Turn your head left", (-1, 0), 0, -8),
        ("Now turn it right", (1, 0), 0, 8),
        ("Back to the middle", None, 0, 0),
        ("Tilt your head up", (0, -1), 1, -6),
        ("Now tilt it down", (0, 1), 1, 6),
    ],
    "lean": [
        ("Lean back", None, 2, 0.15),
        ("Now lean in towards the screen", None, 2, -0.10),
        ("Sit normally again", None, 2, 0),
        ("Shift over to your left", (-1, 0), 3, -4),
        ("Now shift to your right", (1, 0), 3, 4),
        ("Sit normally again", None, 3, 0),
    ],
}
RETURN_RANGE = (4, 4, 0.06, 2)  # how close to the start counts as back, per head_pose entry
GUIDE_HOLD_SECONDS = 0.4  # stay there this long, to record some frames
GUIDE_SECONDS = 5  # move on after this long even if the movement wasn't detected


def gaze_signal(features):
    """Rough gaze as [head x, head y, eyes x, eyes y] in degrees. Positive is your right, or down."""
    value = dict(zip(FEATURE_NAMES, features))
    return np.array(
        [
            -np.degrees(value["head_yaw"]),
            np.degrees(value["head_pitch"]),
            -EYE_SCALE * (value["right_iris_h"] + value["left_iris_h"]) / 2,
            EYE_SCALE * (value["right_iris_v"] + value["left_iris_v"]) / 2,
        ]
    )


def head_pose(features):
    """Head as [turn, tilt, distance, sideways]: degrees, degrees, log of distance, cm.

    Positive is your right, down, further away and your right. Log distance makes differences relative.
    """
    value = dict(zip(FEATURE_NAMES, features))
    distance = max(-value["head_z"], 1.0)
    return np.array([*gaze_signal(features)[:2], np.log(distance), -value["head_x"]])


class Fixation:
    """Waits for the gaze to arrive at a still dot, then records it."""

    prompt = None

    def __init__(self, reference=None, shift_cm=(0.0, 0.0), new_monitor=False):
        """Expect a move of `shift_cm` (right, down) from the dot where `reference` was measured.

        `reference` is a gaze signal, or None if there is nothing to compare with.
        """
        self.rows = []
        self.signal = None  # average gaze signal once done
        self.progress = 0.0
        self.recording = False
        self._reference = reference
        across, down = np.abs(shift_cm)
        # Sideways movement is measured far better than up/down, so prefer it.
        self._axis = 1 if new_monitor and across < min(down, MIN_CHECKED_CM) else 0
        self._expected = np.degrees(np.arctan(shift_cm[self._axis] / VIEWING_CM))
        self._check = reference is not None and (across >= MIN_CHECKED_CM or new_monitor)
        # Without a movement to look for, allow time to react before trusting a still gaze.
        self._delay = 0.35 if self._check else 0.7
        self._waited = 0.0
        self._last_t = None
        self._window = deque()
        self._signals = []

    def feed(self, sample):
        """Take one frame and return WAITING, DONE or MISSED."""
        if sample.features is None:
            self._last_t = None  # time without a visible face doesn't count
            self._restart()
            return WAITING
        if self._last_t is not None:
            self._waited += sample.t - self._last_t
        self._last_t = sample.t
        if not sample.usable:
            return WAITING

        signal = gaze_signal(sample.features)
        if self.recording:
            if np.any(np.abs(signal - np.mean(self._signals, axis=0)) > BREAK_RANGE):
                self._restart()
            else:
                self.rows.append(sample)
                self._signals.append(signal)
                elapsed = sample.t - self.rows[0].t
                self.progress = min(1.0, elapsed / RECORD_SECONDS)
                if elapsed >= RECORD_SECONDS and len(self.rows) >= MIN_FRAMES:
                    self.signal = np.mean(self._signals, axis=0)
                    return DONE
                return WAITING

        self._window.append((sample.t, signal))
        while sample.t - self._window[0][0] > STEADY_SECONDS:
            self._window.popleft()
        if self._waited >= self._delay and self._arrived():
            self.recording = True
            self.rows, self._signals = [sample], [signal]
        elif self._waited >= GIVE_UP_SECONDS:
            return MISSED
        return WAITING

    def _restart(self):
        """Throw away what was recorded and wait for a steady gaze again."""
        self.recording = False
        self.progress = 0.0
        self.rows, self._signals = [], []
        self._window.clear()

    def _arrived(self):
        """Whether the gaze is steady and has moved the way the dot did."""
        times, signals = zip(*self._window)
        if times[-1] - times[0] < STEADY_SECONDS * 0.7 or len(signals) < 3:
            return False
        if np.any(np.ptp(signals, axis=0) > STEADY_RANGE):
            return False
        if not self._check:
            return True
        change = np.mean(signals, axis=0) - self._reference
        moved = change[self._axis] + change[self._axis + 2]  # head plus eyes
        return moved * np.sign(self._expected) >= MOVED_SHARE[self._axis] * abs(self._expected)


class GuidedMoves:
    """Records a still dot while guiding the user through some head movements."""

    def __init__(self, steps, *args):
        """`steps` is an entry of GUIDES. The rest goes to the Fixation that waits for the dot."""
        self.rows = []
        self.signal = None  # gaze signal at the end, once done
        self._steps = steps
        self._fixation = Fixation(*args)
        self._start = None  # head pose before moving
        self._step = 0
        self._step_start = None
        self._reached_at = None

    @property
    def recording(self):
        """Whether the user has found the dot."""
        return self._start is not None

    @property
    def prompt(self):
        """The current instruction as (text, arrow direction or None)."""
        if self._start is None:
            return "Keep your eyes on this dot", None
        return self._steps[min(self._step, len(self._steps) - 1)][:2]

    @property
    def progress(self):
        """Share of the movements completed."""
        return self._step / len(self._steps)

    def feed(self, sample):
        """Take one frame and return WAITING, DONE or MISSED."""
        if self._start is None:
            result = self._fixation.feed(sample)
            if result == DONE:
                self.rows = list(self._fixation.rows)
                self._start = np.mean([head_pose(row.features) for row in self.rows], axis=0)
            return MISSED if result == MISSED else WAITING
        if sample.usable:
            self.rows.append(sample)
        if self._step_start is None:
            self._step_start = sample.t
        if self._reached(sample) or sample.t - self._step_start > GUIDE_SECONDS:
            self._step += 1
            self._step_start = sample.t
            self._reached_at = None
        if self._step < len(self._steps):
            return WAITING
        self.signal = np.mean([gaze_signal(row.features) for row in self.rows[-5:]], axis=0)
        return DONE

    def _reached(self, sample):
        """Whether the head has been where the current step asks for long enough."""
        if sample.features is None:
            return False
        _, _, index, target = self._steps[self._step]
        change = head_pose(sample.features)[index] - self._start[index]
        if target == 0:
            there = abs(change) < RETURN_RANGE[index]
        else:
            there = change * np.sign(target) >= abs(target)
        if there and self._reached_at is None:
            self._reached_at = sample.t
        return self._reached_at is not None and sample.t - self._reached_at >= GUIDE_HOLD_SECONDS


def find_misfits(signals, positions, limit_cm=15.0):
    """Indexes of dots whose gaze doesn't match their horizontal position, worst first.

    Each dot is predicted from all the others, so a bad one can't hide by bending the fit.
    """
    if len(signals) < 8:
        return []
    inputs = np.column_stack([np.array(signals), np.ones(len(signals))])
    positions = np.array(positions)
    ridge = np.diag([1.0, 1.0, 1.0, 1.0, 0.0])
    errors = np.empty(len(positions))
    for i in range(len(positions)):
        keep = np.arange(len(positions)) != i
        a, b = inputs[keep], positions[keep]
        errors[i] = abs(inputs[i] @ np.linalg.solve(a.T @ a + ridge, a.T @ b) - positions[i])
    limit = max(limit_cm, 3 * 1.4826 * np.median(errors))
    return [int(i) for i in np.argsort(-errors) if errors[i] > limit]
