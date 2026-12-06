"""Start the optional Qt application without changing the standalone QUAC backend."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

# Select the same Qt binding as the widgets before importing Matplotlib's Qt backend.
os.environ['QT_API'] = 'pyside6'

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from .window import MainWindow


# Accept an optional initial FITS file and leave all scientific options in the visible GUI.
def main(argv=None):
    parser = argparse.ArgumentParser(description='QUAC Goose: interactive QUAC astrometry')
    parser.add_argument('image', nargs='?', type=Path)
    args = parser.parse_args(argv)
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName('QUAC Goose')
    app.setOrganizationName('QUAC')
    window = MainWindow()
    # Keep bottom-right GO/navigation controls reachable on smaller or high-DPI Windows desktops.
    screen = app.primaryScreen()
    if screen is not None:
        available = screen.availableGeometry()
        window.resize(min(1400, int(available.width()*.95)), min(930, int(available.height()*.9)))
    window.show()
    if args.image is not None:
        QTimer.singleShot(0, lambda: window.open_file(args.image))
    return app.exec()
