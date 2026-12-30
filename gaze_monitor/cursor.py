"""Moving the mouse cursor between monitors, and deciding when that is welcome.

Typing is detected from how long ago the last input was. Which keys were pressed is never read.
"""
import ctypes
import ctypes.util
import platform
from dataclasses import dataclass

from PySide6.QtCore import QAbstractNativeEventFilter, QPoint, QPointF, Qt, QVariantAnimation
from PySide6.QtGui import QColor, QCursor, QGuiApplication, QPainter, QPen
from PySide6.QtWidgets import QWidget

QUIET_SECONDS = 0.5 # don't move within this long of any typing, clicking, scrolling or mouse movement
REST_SECONDS = 0.3  # the cursor was "left" somewhere if it stayed still this long
UNDO_SECONDS = 3  # moving the cursor back by hand this soon after a jump suggests a mistake

# For small windows that sit on top of everything without taking clicks or focus.
CLICK_THROUGH = (
    Qt.Tool
    | Qt.FramelessWindowHint
    | Qt.WindowStaysOnTopHint
    | Qt.WindowTransparentForInput
    | Qt.WindowDoesNotAcceptFocus
)

WINDOWS = platform.system() == "Windows"
MACOS = platform.system() == "Darwin"


class _LastInputInfo(ctypes.Structure):
    """Windows LASTINPUTINFO."""

    _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]


class _CGPoint(ctypes.Structure):
    """macOS CGPoint."""

    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]


def _load_quartz():
    """Load the macOS functions used below and declare their types."""
    quartz = ctypes.CDLL(ctypes.util.find_library("ApplicationServices"))
    quartz.CGEventSourceSecondsSinceLastEventType.restype = ctypes.c_double
    quartz.CGEventSourceSecondsSinceLastEventType.argtypes = [ctypes.c_int32, ctypes.c_uint32]
    quartz.CGEventSourceButtonState.restype = ctypes.c_bool
    quartz.CGEventSourceButtonState.argtypes = [ctypes.c_int32, ctypes.c_uint32]
    quartz.CGWarpMouseCursorPosition.argtypes = [_CGPoint]
    quartz.CGAssociateMouseAndMouseCursorPosition.argtypes = [ctypes.c_uint32]
    return quartz


class Pointer:
    """The real mouse cursor and input state."""

    def __init__(self):
        """Load what this operating system needs."""
        self._quartz = _load_quartz() if MACOS else None

    def position(self):
        """Cursor position in Qt desktop coordinates."""
        return QCursor.pos()

    def move(self, screen, point):
        """Put the cursor at a desktop position on a QScreen."""
        if MACOS:
            # Qt's own way needs the Accessibility permission, this doesn't.
            self._quartz.CGWarpMouseCursorPosition(_CGPoint(point.x(), point.y()))
            self._quartz.CGAssociateMouseAndMouseCursorPosition(1)  # skips a short freeze after warping
        else:
            QCursor.setPos(screen, point)

    def idle_seconds(self):
        """Time since the last keyboard or mouse input in any app."""
        if WINDOWS:
            info = _LastInputInfo(ctypes.sizeof(_LastInputInfo), 0)
            if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(info)):
                return 0.0
            return ((ctypes.windll.kernel32.GetTickCount() - info.dwTime) & 0xFFFFFFFF) / 1000
        if MACOS:
            hid_state, any_input = 1, 0xFFFFFFFF
            return self._quartz.CGEventSourceSecondsSinceLastEventType(hid_state, any_input)
        return float("inf")

    def button_down(self):
        """Whether any mouse button is held, as when dragging."""
        if WINDOWS:
            buttons = (0x01, 0x02, 0x04, 0x05, 0x06)
            return any(ctypes.windll.user32.GetAsyncKeyState(b) & 0x8000 for b in buttons)
        if MACOS:
            return any(self._quartz.CGEventSourceButtonState(1, b) for b in range(3))
        return QGuiApplication.mouseButtons() != Qt.NoButton


@dataclass(frozen=True)
class Jump:
    """A cursor move made by the app, or (if undone) one the user reversed by hand."""

    source: int
    target: int
    t: float
    point: QPoint
    undone: bool = False


class CursorMover:
    """Moves the cursor to the monitor being looked at, at most once per change of monitor."""

    def __init__(self, pointer, screens):
        """`screens` are the QScreens in monitor order."""
        self.enabled = False
        self.use_last_position = True
        self._pointer = pointer
        self._screens = screens
        self._left_at = {}  # monitor -> where the cursor last rested
        self._position = None
        self._still_since = 0.0
        self._monitor = None
        self._wanted = None
        self._last_jump = None

    def look_at(self, monitor):
        """Note that the user now looks at a monitor. The move happens in `update` once it's welcome."""
        self._wanted = monitor if self.enabled else None

    def cancel(self):
        """Drop a move that hasn't happened yet."""
        self._wanted = None

    def update(self, t):
        """Call for every frame. Returns a Jump when one happens or is undone, else None."""
        position = self._pointer.position()
        monitor = self._monitor_at(position)
        if monitor is None:
            return None
        if position != self._position:
            self._position, self._still_since = position, t
        elif t - self._still_since >= REST_SECONDS:
            self._left_at[monitor] = position

        crossed_by_hand = self._monitor is not None and monitor != self._monitor
        self._monitor = monitor
        if crossed_by_hand:
            self._wanted = None  # the user is steering, so stay out of the way
            jump, self._last_jump = self._last_jump, None
            if jump and monitor == jump.source and t - jump.t <= UNDO_SECONDS:
                return Jump(jump.source, jump.target, t, position, undone=True)
            return None

        if monitor == self._wanted:
            self._wanted = None
        if self._wanted is None or not self.enabled:
            return None
        if self._pointer.button_down() or self._pointer.idle_seconds() < QUIET_SECONDS:
            return None
        return self._jump(t)

    def _jump(self, t):
        """Move the cursor to the wanted monitor."""
        target, self._wanted = self._wanted, None
        point = self._screens[target].geometry().center()
        if self.use_last_position:
            point = self._left_at.get(target, point)
        self._pointer.move(self._screens[target], point)
        self._last_jump = Jump(self._monitor, target, t, point)
        self._monitor = target
        self._position, self._still_since = point, t
        return self._last_jump

    def _monitor_at(self, position):
        """Index of the monitor containing a position, or None."""
        for index, screen in enumerate(self._screens):
            if screen.geometry().contains(position):
                return index
        return None


class LandingRing(QWidget):
    """A ring that briefly closes in on the cursor to show where it landed. Clicks pass through it."""

    SIZE = 180

    def __init__(self):
        """Create the ring, hidden."""
        super().__init__(None, CLICK_THROUGH)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WA_MacAlwaysShowToolWindow)
        self.resize(self.SIZE, self.SIZE)
        self._animation = QVariantAnimation(self, startValue=1.0, endValue=0.0, duration=600)
        self._animation.valueChanged.connect(lambda _value: self.update())
        self._animation.finished.connect(self.hide)

    def show_at(self, screen, point):
        """Play the animation around a desktop position."""
        self._animation.stop()
        self.setScreen(screen)
        self.move(point - QPoint(self.SIZE // 2, self.SIZE // 2))
        self.show()
        self._animation.start()

    def paintEvent(self, event):
        """Draw the ring at its current size."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        radius = 14 + (self.SIZE / 2 - 20) * self._animation.currentValue()
        centre = QPointF(self.SIZE / 2, self.SIZE / 2)
        # Dark under light, so it shows up on any background.
        for colour, width in ((QColor(0, 0, 0, 150), 9), (QColor(61, 214, 140), 5)):
            painter.setPen(QPen(colour, width))
            painter.drawEllipse(centre, radius, radius)


class WindowsHotkey(QAbstractNativeEventFilter):
    """Ctrl+Alt+G, working in every app. Windows only."""

    ID = 0x47
    WM_HOTKEY = 0x0312

    def __init__(self, on_press):
        """Call `on_press` whenever the shortcut is used."""
        super().__init__()
        self._on_press = on_press

    def register(self, app):
        """Claim the shortcut. Returns False if another app already has it."""
        control_alt_no_repeat = 0x0002 | 0x0001 | 0x4000
        if not ctypes.windll.user32.RegisterHotKey(None, self.ID, control_alt_no_repeat, ord("G")):
            return False
        app.installNativeEventFilter(self)
        return True

    def unregister(self, app):
        """Give the shortcut back."""
        app.removeNativeEventFilter(self)
        ctypes.windll.user32.UnregisterHotKey(None, self.ID)

    def nativeEventFilter(self, event_type, message):
        """Pick the shortcut out of the Windows messages Qt receives."""
        from ctypes import wintypes  # not importable on every system

        msg = wintypes.MSG.from_address(int(message))
        if msg.message == self.WM_HOTKEY and msg.wParam == self.ID:
            self._on_press()
            return True, 0
        return False, 0
