"""Where the monitors sit relative to each other, in centimetres."""
import platform
from dataclasses import dataclass
from statistics import median

FALLBACK_CM_PER_PIXEL = 0.025
TOUCHING_CM = 3  # monitors this close count as side by side
MIN_SHARED_EDGE_CM = 4


@dataclass(frozen=True)
class Rect:
    """A monitor's position and size on the desk, in cm. y points down."""

    x: float
    y: float
    width: float
    height: float

    def at(self, fx, fy):
        """Desk position of a point given as fractions of the monitor."""
        return self.x + fx * self.width, self.y + fy * self.height

    def fraction(self, x, y, margin=2.0):
        """Fractions of the monitor for a desk position, kept `margin` cm inside its edges."""
        fx, fy = (x - self.x) / self.width, (y - self.y) / self.height
        mx, my = margin / self.width, margin / self.height
        return min(max(fx, mx), 1 - mx), min(max(fy, my), 1 - my)


@dataclass(frozen=True)
class Border:
    """A shared edge, seen from one monitor: its midpoint and the direction to the other monitor."""

    source: int
    target: int
    x: float
    y: float
    dx: int
    dy: int


def desk_layout(screens):
    """Rects for the QScreens, based on the arrangement in the system's display settings.

    One scale is used for every monitor, so that neighbours keep touching.
    """
    boxes, scales = [], []
    for screen in screens:
        g = screen.geometry()
        # On Windows, Qt scales a monitor's size but not its position, which leaves false gaps.
        ratio = 1 if platform.system() == "Darwin" else screen.devicePixelRatio()
        boxes.append((g.x(), g.y(), g.width() * ratio, g.height() * ratio))
        if screen.physicalSize().width() > 0:
            scales.append(screen.physicalSize().width() / 10 / boxes[-1][2])
    scale = median(scales) if scales else FALLBACK_CM_PER_PIXEL
    return [Rect(*(value * scale for value in box)) for box in boxes]


def borders(layout):
    """Every shared edge, once from each side."""
    found = []
    for i, a in enumerate(layout):
        for j, b in enumerate(layout):
            top, bottom = max(a.y, b.y), min(a.y + a.height, b.y + b.height)
            left, right = max(a.x, b.x), min(a.x + a.width, b.x + b.width)
            if abs(b.x - (a.x + a.width)) < TOUCHING_CM and bottom - top > MIN_SHARED_EDGE_CM:
                x, y = b.x, (top + bottom) / 2
                found += [Border(i, j, x, y, 1, 0), Border(j, i, x, y, -1, 0)]
            if abs(b.y - (a.y + a.height)) < TOUCHING_CM and right - left > MIN_SHARED_EDGE_CM:
                x, y = (left + right) / 2, b.y
                found += [Border(i, j, x, y, 0, 1), Border(j, i, x, y, 0, -1)]
    return found
