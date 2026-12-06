"""Interactive FITS and diagnostic views built with Qt and existing QUAC normalization."""
from __future__ import annotations

import numpy as np
from astropy import units as u
from astropy.io import fits
from astropy.wcs import WCS
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPainter, QPixmap
from PySide6.QtWidgets import QGraphicsScene, QGraphicsView

from development.quaclib.images import frames_in
from development.quaclib.definitions import QACError
from development.quaclib.plotting import diagnostic_normalization


# Read one display plane through FITS sections so large cubes need not be loaded in full.
def frame_data(path, index):
    with fits.open(path, memmap=False) as hdul:
        inventory = frames_in(hdul)
        if not inventory:
            raise ValueError('No supported image frames in this FITS file')
        frame = inventory[index]
        hdu = hdul[frame.hdu]
        section = (slice(None), slice(None)) if frame.plane is None else (frame.plane, slice(None), slice(None))
        pixels = np.array(hdu.section[section], dtype=float, copy=True)
        header = hdu.header.copy()
    wcs = None
    try:
        candidate = WCS(header, naxis=2).celestial
        matrix = candidate.pixel_scale_matrix
        if candidate.has_celestial and np.isfinite(matrix).all() and abs(np.linalg.det(matrix)) > 0:
            wcs = candidate
    except (ValueError, TypeError, KeyError):
        pass
    return pixels, wcs, inventory, header


# Preserve independent world-coordinate readout while the engine runs in a separate process.
class FieldCanvas(FigureCanvasQTAgg):
    position = Signal(str)

    # Create a canvas without pyplot or a global backend switch.
    def __init__(self, parent=None):
        super().__init__(Figure(facecolor='white'))
        self.setParent(parent)
        self.axis = None
        self.wcs = None
        self.shape = None
        self.overlay = None
        self.mpl_connect('button_press_event', self.clicked)
        self.mpl_connect('scroll_event', self.scrolled)

    # Rebuild axes for the current frame, sharing the engine's light-sky/inverted-star normalization.
    def show_frame(self, pixels, wcs):
        self.figure.clear()
        self.wcs, self.shape, self.overlay = wcs, pixels.shape, None
        self.axis = self.figure.add_subplot(111, projection=wcs) if wcs is not None else self.figure.add_subplot(111)
        try:
            norm = diagnostic_normalization(pixels)
        except (ValueError, QACError):
            finite = pixels[np.isfinite(pixels)]
            low = float(np.min(finite)) if len(finite) else 0.
            high = float(np.max(finite)) if len(finite) else 1.
            norm = Normalize(low, max(high, low+1))
        self.axis.imshow(np.ma.masked_invalid(pixels), origin='lower', cmap='gray_r', norm=norm,
                         interpolation='nearest')
        if wcs is None:
            self.axis.set(xlabel='X (FITS pixel, 1-based)', ylabel='Y (FITS pixel, 1-based)')
            self.axis.xaxis.set_major_formatter(FuncFormatter(lambda value, pos: f'{value+1:g}'))
            self.axis.yaxis.set_major_formatter(FuncFormatter(lambda value, pos: f'{value+1:g}'))
        elif wcs.wcs.lngtyp == 'RA' and wcs.wcs.lattyp == 'DEC':
            self.axis.set(xlabel='Right ascension', ylabel='Declination')
        self.figure.subplots_adjust(left=.12, right=.97, bottom=.12, top=.97)
        self.fit_view()

    # Return to the original field boundaries without modifying the FITS pixels or WCS.
    def fit_view(self):
        if self.shape is not None:
            self.axis.set_xlim(-.5, self.shape[1]-.5)
            self.axis.set_ylim(-.5, self.shape[0]-.5)
            self.draw_idle()

    # Preview circles denote catalogue objects, never inferred final-fit membership or weights.
    def set_catalogue(self, positions):
        if self.overlay is not None:
            self.overlay.remove()
            self.overlay = None
        positions = np.asarray(positions, dtype=float).reshape(-1, 2)
        if len(positions):
            self.overlay = self.axis.scatter(positions[:, 0], positions[:, 1], s=60,
                                             facecolors='none', edgecolors='#b549c7', linewidths=1.)
        self.draw_idle()

    # Convert only real field clicks; display FITS 1-based pixels and celestial coordinates when usable.
    def clicked(self, event):
        if self.axis is None or event.inaxes is not self.axis or event.xdata is None or event.ydata is None:
            return
        x, y = event.xdata, event.ydata
        if not (-.5 <= x < self.shape[1]-.5 and -.5 <= y < self.shape[0]-.5):
            return
        text = f'X: {x+1:.2f}   Y: {y+1:.2f} (FITS 1-based)'
        if self.wcs is not None:
            # Display equatorial ICRS readout even when the input WCS uses another celestial frame.
            sky = self.wcs.pixel_to_world(x, y).icrs
            if np.isfinite(sky.ra.deg) and np.isfinite(sky.dec.deg):
                ra = sky.ra.to_string(unit=u.hourangle, sep=':', precision=2, pad=True)
                dec = sky.dec.to_string(unit=u.deg, sep=':', precision=1, pad=True, alwayssign=True)
                text = f'RA: {ra}   Dec: {dec} (ICRS)   |   {text}'
        self.position.emit(text)

    # Anchor wheel zoom to the mouse position while retaining equal pixel aspect.
    def scrolled(self, event):
        if event.inaxes is not self.axis or event.xdata is None or event.ydata is None:
            return
        factor = 1.2**(-event.step)
        for get_limits, set_limits, center in [(self.axis.get_xlim, self.axis.set_xlim, event.xdata),
                                               (self.axis.get_ylim, self.axis.set_ylim, event.ydata)]:
            limits = np.asarray(get_limits())
            changed = center+(limits-center)*factor
            if .5 < abs(changed[1]-changed[0]) < 1e8:
                set_limits(changed)
        self.draw_idle()


# Display the actual engine PNG, with wheel zoom and drag-to-pan independent of FITS-coordinate interaction.
class DiagnosticView(QGraphicsView):
    # Use a scene-backed pixmap rather than altering the calibrated diagnostic image.
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.item = None
        self.auto_fit = True

    # Replace the scene with one published diagnostic page.
    def show_png(self, path):
        pixmap = QPixmap(str(path))
        if pixmap.isNull():
            raise ValueError(f'Cannot open diagnostic PNG: {path}')
        self.scene().clear()
        self.item = self.scene().addPixmap(pixmap)
        self.scene().setSceneRect(self.item.boundingRect())
        self.auto_fit = True
        self.fit_view()

    # Remove a previous target's diagnostic when another image or astrometry request is selected.
    def clear_view(self):
        self.scene().clear()
        self.item = None

    # Fit the entire diagnostic page while preserving its aspect ratio.
    def fit_view(self):
        if self.item is not None:
            self.fitInView(self.item, Qt.AspectRatioMode.KeepAspectRatio)
            self.auto_fit = True

    # Preserve a manual zoom when the window is resized.
    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.auto_fit:
            self.fit_view()

    # Provide readable inspection of the PNG's text and small residual graphs.
    def wheelEvent(self, event):
        self.auto_fit = False
        self.scale(1.2 if event.angleDelta().y() > 0 else 1/1.2,
                   1.2 if event.angleDelta().y() > 0 else 1/1.2)
        event.accept()
