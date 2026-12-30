"""Turning gaze features into a monitor: the classifier, the switching rule and the scoring."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .tracker import FEATURE_NAMES

MAX_ANGLE = np.radians(75)
TYPICAL_ERROR_CM = 8
TURNED_AWAY_DEGREES = 35

# Starting values and how far each may stray, for left/right and up/down. They keep the fit physical,
# so that it still holds when the user leans: iris-to-angle gain, angle offset (radians), distance
# scale (the tracker doesn't know the webcam's true field of view), webcam position (cm), head gain.
GEOMETRY_START = np.array([2.5, 0.0, 1.2, 0.0, 1.0])
GEOMETRY_SPREAD = (np.array([1.0, 0.05, 0.25, 200, 0.3]), np.array([1.0, 0.4, 0.25, 200, 0.3]))


@dataclass
class Recording:
    """Labelled frames from a dot session, one row per frame."""

    features: np.ndarray
    monitor: np.ndarray  # index of the monitor the dot was on
    dot: np.ndarray  # which dot the frame belongs to
    style: np.ndarray  # how the user was looking, e.g. "natural" or "eyes", see dots.py
    t: np.ndarray
    x: np.ndarray  # dot position on the desk in cm, see layout.py
    y: np.ndarray


def head_distance(features):
    """Distance from the webcam for each row of features, in the tracker's rough cm."""
    return -features[:, FEATURE_NAMES.index("head_z")]


def _measurements(features, axis):
    """Head position, head angle and iris offset along an axis. Positive is the user's right, or down."""
    value = {name: features[:, i] for i, name in enumerate(FEATURE_NAMES)}
    if axis == 0:
        iris = -(value["right_iris_h"] + value["left_iris_h"]) / 2
        return -value["head_x"], -value["head_yaw"], iris
    iris = (value["right_iris_v"] + value["left_iris_v"]) / 2
    return -value["head_y"], value["head_pitch"], iris


def _landing(params, features, axis):
    """Where the gaze meets the monitors along one axis, in desk cm: position + distance * tan(angle)."""
    eye_gain, offset, distance_scale, webcam, head_gain = params
    position, head, iris = _measurements(features, axis)
    angle = np.clip(head_gain * head + eye_gain * iris + offset, -MAX_ANGLE, MAX_ANGLE)
    return webcam + position + distance_scale * head_distance(features) * np.tan(angle)


class GazeModel:
    """Predicts the monitor being looked at. Trained separately for each setup.

    It first works out where on the desk the gaze lands, then picks the monitor from that point alone.
    Head position only enters through the geometry. As a direct input it would make the model latch
    onto how the user happened to sit during calibration.
    """

    def __init__(self, recording):
        """Fit on a calibration recording."""
        _, dot_ids, counts = np.unique(recording.dot, return_inverse=True, return_counts=True)
        # Dots with guided movement have many more, and more varied, frames, so they count for more.
        weights = 1 / np.sqrt(counts[dot_ids])
        weights *= len(weights) / weights.sum()
        targets = (recording.x, recording.y)
        self._geometry = [
            self._fit_axis(recording.features, targets[axis], axis, weights * len(counts) / len(weights))
            for axis in (0, 1)
        ]
        # A larger alpha makes the model too unsure near monitor edges to ever switch there.
        self._classifier = make_pipeline(
            StandardScaler(), LogisticRegression(alpha=0.2, max_iter=2000)
        )
        self._classifier.fit(
            self.locate(recording.features), recording.monitor, logisticregression__sample_weight=weights
        )

    @staticmethod
    def _fit_axis(features, target, axis, weights):
        """Fit the geometry for one axis, staying near physically plausible values."""
        spread = GEOMETRY_SPREAD[axis]

        def residuals(params):
            """Distance from the dots, plus distance from the starting values."""
            misses = np.sqrt(weights) * (_landing(params, features, axis) - target) / TYPICAL_ERROR_CM
            return np.concatenate([misses, (params - GEOMETRY_START) / spread])

        return least_squares(residuals, GEOMETRY_START, x_scale=spread).x

    def locate(self, features):
        """Estimated gaze points in desk cm, one (x, y) row per row of features."""
        return np.column_stack(
            [_landing(params, features, axis) for axis, params in enumerate(self._geometry)]
        )

    def predict(self, features):
        """Probability for each monitor, in monitor order."""
        return self._classifier.predict_proba(self.locate(features.reshape(1, -1)))[0]


class TurnedAway:
    """Notices when the face was lost because the head turned too far for the tracker."""

    def __init__(self):
        """Start without having seen a face."""
        self._yaw = 0.0

    def update(self, sample):
        """Feed one frame. Returns 1 if the user is turned away to their right, -1 to their left, else 0."""
        if sample.features is not None:
            self._yaw = -np.degrees(sample.features[FEATURE_NAMES.index("head_yaw")])
            return 0
        return int(np.sign(self._yaw)) if abs(self._yaw) >= TURNED_AWAY_DEGREES else 0


class Switcher:
    """Decides when a guess is steady enough to act on."""

    def __init__(self, threshold=0.8, hold=0.15, smoothing=0.07):
        """Need `threshold` confidence for `hold` seconds, after smoothing over `smoothing` seconds."""
        self.threshold = threshold
        self.hold = hold
        self.smoothing = smoothing
        self.current = None
        self._smoothed = None
        self._last_t = None
        self._candidate = None
        self._since = None

    def update(self, t, probabilities):
        """Feed one frame (None for a blink or no face). Returns the new monitor when it switches."""
        if probabilities is None:
            self._candidate = None
            return None
        if self._smoothed is None:
            self._smoothed = np.array(probabilities)
        else:
            blend = 1 - np.exp(-(t - self._last_t) / self.smoothing)
            self._smoothed = self._smoothed + blend * (probabilities - self._smoothed)
        self._last_t = t

        best = int(np.argmax(self._smoothed))
        if best == self.current or self._smoothed[best] < self.threshold:
            self._candidate = None
        elif best != self._candidate:
            self._candidate, self._since = best, t
        elif t - self._since >= self.hold:
            self.current, self._candidate = best, None
            return best
        return None


def score(model, recording):
    """Score a test recording by pass.

    Returns {style: {"frames": share of frames guessed right, "right"/"wrong"/"unsure": dot counts,
    "distance": how much further from the webcam the user was than when looking naturally}}. The dot
    counts use the same switching rule as the live view.
    """
    results = {}
    distance = head_distance(recording.features)
    natural = recording.style == "natural"
    usual = np.median(distance[natural] if natural.any() else distance)
    for style in dict.fromkeys(recording.style.tolist()):
        result = {"frames": 0.0, "right": 0, "wrong": 0, "unsure": 0}
        result["distance"] = float(np.median(distance[recording.style == style]) / usual - 1)
        hits = []
        for dot in np.unique(recording.dot[recording.style == style]):
            rows = np.flatnonzero(recording.dot == dot)
            actual = recording.monitor[rows[0]]
            switcher = Switcher()
            for row in rows:
                probabilities = model.predict(recording.features[row])
                hits.append(np.argmax(probabilities) == actual)
                switcher.update(recording.t[row], probabilities)
            if switcher.current is None:
                result["unsure"] += 1
            else:
                result["right" if switcher.current == actual else "wrong"] += 1
        result["frames"] = float(np.mean(hits))
        results[style] = result
    return results
