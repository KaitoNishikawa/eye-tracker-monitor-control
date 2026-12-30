"""Entry point: python -m gaze_monitor"""
import sys

from PySide6.QtWidgets import QApplication

from .app import Controller


def main():
    """Run the prototype until its window is closed."""
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    controller = Controller(app)
    controller.register_shortcut()
    controller.start()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
