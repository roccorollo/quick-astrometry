"""QUAC Goose desktop controls, preview navigation and asynchronous solve orchestration."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict
from pathlib import Path

from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFileDialog, QFormLayout,
    QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox, QPlainTextEdit,
    QProgressBar, QPushButton, QScrollArea, QSplitter, QTabWidget, QVBoxLayout, QWidget)

from development.quaclib.definitions import INSTRUMENTS, VERSION as ENGINE_VERSION
from . import VERSION
from .jobs import Job
from .options import Options, REMEMBERED, SURVEYS, load_preferences, save_preferences
from .viewer import DiagnosticView, FieldCanvas, frame_data


# Construct small editable/noneditable choices without duplicating option-to-engine translation.
def combo(items, editable=False):
    widget = QComboBox()
    widget.setEditable(editable)
    widget.addItems(items)
    return widget


# Own the GUI state while treating every engine run as an independent immutable request.
class MainWindow(QMainWindow):
    # Initialize one window and restore only the explicitly approved preference fields.
    def __init__(self, settings=None):
        super().__init__()
        self.setWindowTitle(f'QUAC Goose {VERSION} — QUAC {ENGINE_VERSION}')
        self.resize(1400, 930)
        self.settings = settings if settings is not None else QSettings('QUAC', 'QUACGoose')
        restored, remember = load_preferences(self.settings)
        self.input_path = self.display_path = None
        self.index, self.inventory = 0, []
        self.solve_job = self.preview_job = None
        self.preview_token = 0
        self.preview_cache = OrderedDict()
        self.plots = []
        self.loading = True
        self.controls = {}
        self.create_layout()
        for name in REMEMBERED:
            widget = self.controls[name]
            if name == 'survey':
                widget.setCurrentIndex(max(0, widget.findData(restored.survey)))
            elif isinstance(widget, QLineEdit):
                widget.setText(getattr(restored, name))
            else:
                widget.setCurrentText(getattr(restored, name))
        self.remember.setChecked(remember)
        self.loading = False
        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.timeout.connect(self.refresh_preview)
        self.update_navigation()

    # Assemble a large image area, scrollable options and fixed bottom-right action/navigation controls.
    def create_layout(self):
        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.setCentralWidget(splitter)
        left = QWidget()
        layout = QVBoxLayout(left)
        toolbar = QHBoxLayout()
        self.open_button = QPushButton('Open')
        self.open_button.clicked.connect(self.choose_image)
        toolbar.addWidget(self.open_button)
        fit = QPushButton('Fit view')
        fit.clicked.connect(self.fit_view)
        toolbar.addWidget(fit)
        original = QPushButton('Show original')
        original.clicked.connect(self.show_original)
        toolbar.addWidget(original)
        self.preview_enabled = QCheckBox('Catalogue circles')
        self.preview_enabled.setChecked(True)
        self.preview_enabled.toggled.connect(self.schedule_preview)
        toolbar.addWidget(self.preview_enabled)
        refresh = QPushButton('Refresh catalogue')
        refresh.clicked.connect(lambda: self.refresh_preview(force=True))
        toolbar.addWidget(refresh)
        toolbar.addStretch()
        layout.addLayout(toolbar)
        self.tabs = QTabWidget()
        self.field = FieldCanvas()
        self.field.position.connect(self.show_position)
        self.tabs.addTab(self.field, 'Field')
        diagnostic_panel = QWidget()
        diagnostics = QVBoxLayout(diagnostic_panel)
        self.page = QComboBox()
        self.page.currentIndexChanged.connect(self.show_page)
        diagnostics.addWidget(self.page)
        self.diagnostics = DiagnosticView()
        diagnostics.addWidget(self.diagnostics)
        self.tabs.addTab(diagnostic_panel, 'Diagnostics')
        self.tabs.setTabEnabled(1, False)
        layout.addWidget(self.tabs, 1)
        self.frame_state = QLabel('Open a FITS image or cube')
        self.frame_state.setWordWrap(True)
        layout.addWidget(self.frame_state)
        self.catalogue_state = QLabel('Catalogue circles are preview references, not final-fit membership.')
        self.catalogue_state.setWordWrap(True)
        layout.addWidget(self.catalogue_state)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(2000)
        self.log.setMaximumHeight(145)
        self.log.setPlaceholderText('Astrometry progress and errors appear here.')
        layout.addWidget(self.log)
        splitter.addWidget(left)
        right = QWidget()
        right.setMinimumWidth(335)
        right_layout = QVBoxLayout(right)
        self.option_panel = QWidget()
        self.form = QFormLayout(self.option_panel)
        coordinates = QWidget()
        # Highlight the requested pointing without changing the rest of the application's native typography.
        coordinates.setObjectName('coordinateInputs')
        coordinates.setStyleSheet('QWidget#coordinateInputs { background: #e8f5f1; border: 1px solid #16846b; border-radius: 4px; }')
        row = QHBoxLayout(coordinates)
        row.setContentsMargins(5, 5, 5, 5)
        for name, placeholder in [('ra', 'RA: degrees or HMS'), ('dec', 'Dec: degrees or DMS')]:
            entry = QLineEdit()
            font = entry.font()
            font.setBold(True)
            font.setPointSizeF(font.pointSizeF()+1)
            entry.setFont(font)
            entry.setPlaceholderText(placeholder)
            self.controls[name] = entry
            row.addWidget(entry)
        self.coordinate_label = QLabel('Coordinates')
        font = self.coordinate_label.font()
        font.setBold(True)
        font.setPointSizeF(font.pointSizeF()+1)
        self.coordinate_label.setFont(font)
        self.form.addRow(self.coordinate_label, coordinates)
        self.bad = QCheckBox('Bad pointing (--bad)')
        self.form.addRow(self.bad)
        self.add_entry('scale', 'Pixel scale (arcsec/pixel)', 'Auto: header / instrument')
        self.add_combo('binning', 'Analysis binning', ['Auto', '1', '2', '4', '8'], True)
        self.add_combo('instrument', 'Instrument', ['', *sorted(INSTRUMENTS)], True)
        survey = QComboBox()
        for key, label in SURVEYS:
            survey.addItem(label, key)
        self.controls['survey'] = survey
        self.form.addRow('Survey', survey)
        local = QWidget()
        local_layout = QHBoxLayout(local)
        local_layout.setContentsMargins(0, 0, 0, 0)
        self.controls['local_catalog'] = QLineEdit()
        self.local_button = QPushButton('Browse')
        self.local_button.clicked.connect(self.choose_catalogue)
        local_layout.addWidget(self.controls['local_catalog'], 1)
        local_layout.addWidget(self.local_button)
        self.form.addRow('Local catalogue', local)
        self.remember = QCheckBox('Remember instrument/options')
        self.remember.setToolTip('Saves only instrument, pixel scale, binning, flip and survey. Never saves coordinates.')
        self.remember.toggled.connect(self.remember_changed)
        self.form.addRow(self.remember)
        advanced_toggle = QPushButton('Advanced options')
        advanced_toggle.setCheckable(True)
        self.form.addRow(advanced_toggle)
        self.advanced = QGroupBox()
        self.advanced.setVisible(False)
        advanced = QFormLayout(self.advanced)
        # Keep flip and distortion controls together with their dependent resampling flag.
        for name, label, choices in [('flip', 'Flip', ['preset', 'auto', 'x', 'y', 'xy']),
                                     ('distortion', 'Distortion degree', ['None', '2', '3'])]:
            self.controls[name] = combo(choices)
            advanced.addRow(label, self.controls[name])
        self.resample = QCheckBox('Resample (requires SIP distortion)')
        self.resample.setChecked(False)
        self.resample.toggled.connect(self.resample_changed)
        advanced.addRow(self.resample)
        for name, label, placeholder in [('band', 'Band', 'Survey default'),
            ('magnitudes', 'Magnitude limits', 'Faint, or bright faint'),
            ('detections', 'Detection budget', 'QUAC default'), ('grid', 'Grid per side', 'Off; e.g. 3'),
            ('radius', 'Radius (arcmin)', 'Auto')]:
            entry = QLineEdit()
            entry.setPlaceholderText(placeholder)
            self.controls[name] = entry
            advanced.addRow(label, entry)
        for name, label, choices, editable in [('fwhm', 'FWHM (pixels)', ['Auto', 'Off'], True),
            ('elongation', 'Elongation', ['Default', 'Auto'], True),
            ('matcher', 'Matching', ['auto', 'pair', 'triangle'], False)]:
            widget = combo(choices, editable)
            self.controls[name] = widget
            advanced.addRow(label, widget)
        advanced_toggle.toggled.connect(self.advanced.setVisible)
        self.form.addRow(self.advanced)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.option_panel)
        right_layout.addWidget(scroll, 1)
        self.controls['selection'] = QLineEdit()
        self.controls['selection'].setPlaceholderText('All; or frame number / EXTNAME')
        right_layout.addWidget(QLabel('Solve frames (-q behaviour)'))
        right_layout.addWidget(self.controls['selection'])
        self.use_displayed = QPushButton('Use displayed frame')
        self.use_displayed.clicked.connect(lambda: self.controls['selection'].setText(str(self.index+1)))
        right_layout.addWidget(self.use_displayed)
        self.go = QPushButton('GO')
        self.go.setMinimumHeight(58)
        self.go.setStyleSheet('QPushButton { background: #16846b; color: white; font-size: 23px; font-weight: bold; }')
        self.go.clicked.connect(self.run_astrometry)
        right_layout.addWidget(self.go)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setVisible(False)
        right_layout.addWidget(self.progress)
        self.stop_button = QPushButton('Stop current run')
        self.stop_button.clicked.connect(self.stop_solve)
        self.stop_button.setEnabled(False)
        right_layout.addWidget(self.stop_button)
        navigation = QHBoxLayout()
        self.previous = QPushButton('◀')
        self.next = QPushButton('▶')
        self.previous.clicked.connect(lambda: self.navigate(-1))
        self.next.clicked.connect(lambda: self.navigate(1))
        self.frame_number = QLabel('0 / 0')
        self.frame_number.setAlignment(Qt.AlignmentFlag.AlignCenter)
        navigation.addWidget(self.previous)
        navigation.addWidget(self.frame_number, 1)
        navigation.addWidget(self.next)
        right_layout.addLayout(navigation)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setSizes([1030, 370])
        self.coordinates = QLabel('Click the Field tab for RA/Dec or FITS pixel coordinates.')
        self.coordinates.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.statusBar().addWidget(self.coordinates, 1)
        for name, widget in self.controls.items():
            signal = widget.textChanged if isinstance(widget, QLineEdit) else widget.currentTextChanged
            signal.connect(lambda value, name=name: self.option_changed(name))
        self.resample_changed(self.resample.isChecked())

    # Add a text field to the shared options form.
    def add_entry(self, name, label, placeholder):
        widget = QLineEdit()
        widget.setPlaceholderText(placeholder)
        self.controls[name] = widget
        self.form.addRow(label, widget)

    # Add a validated choice or editable numeric choice to the shared options form.
    def add_combo(self, name, label, values, editable=False):
        self.controls[name] = combo(values, editable)
        self.form.addRow(label, self.controls[name])

    # Snapshot widget values; remembered configuration and running jobs never share mutable GUI state.
    def options(self):
        values = {}
        for name, widget in self.controls.items():
            values[name] = widget.currentData() if name == 'survey' else (widget.text() if isinstance(widget, QLineEdit) else widget.currentText())
        # Resolve manual catalogue paths before the worker changes its working directory.
        if values['local_catalog'].strip():
            values['local_catalog'] = str(Path(values['local_catalog']).expanduser().resolve())
        return Options(**values, bad=self.bad.isChecked(), resample=self.resample.isChecked())

    # Keep the GUI's explicit resampling default consistent with the engine's implied degree-2 SIP.
    def resample_changed(self, enabled):
        widget = self.controls['distortion']
        if enabled and widget.currentText() == 'None':
            widget.setCurrentText('2')
        widget.model().item(0).setEnabled(not enabled)

    # Save only the whitelist and request a debounced preview for catalogue-relevant control changes.
    def option_changed(self, name):
        if self.loading:
            return
        if name in REMEMBERED and self.remember.isChecked():
            self.persist(True)
        if name in ('survey', 'local_catalog', 'band', 'magnitudes'):
            self.schedule_preview()

    # Clearing the flag removes prior values, including any coordinates left by older/unrelated settings.
    def remember_changed(self, enabled):
        if not self.loading:
            self.persist(enabled)

    # Report a real preferences write failure rather than presenting an unsaved configuration as remembered.
    def persist(self, enabled):
        try:
            save_preferences(self.settings, self.options(), enabled)
        except OSError as error:
            self.log.appendPlainText(str(error))
            self.remember.blockSignals(True)
            self.remember.setChecked(False)
            self.remember.blockSignals(False)

    # Open Windows/Linux/macOS FITS dialogs without invoking a shell or altering paths with spaces.
    def choose_image(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Open FITS', '', 'FITS (*.fits *.fit *.fts *.fits.gz *.fz);;All files (*)')
        if path:
            self.open_file(Path(path))

    # Preserve a distinct input path so rerunning GO never calibrates a previously generated output by accident.
    def open_file(self, path):
        try:
            self.show_frame(Path(path).resolve(), 0)
        except Exception as error:
            QMessageBox.warning(self, 'Cannot open FITS', str(error))
            return
        self.input_path = Path(path).resolve()
        # Never present a previous target's PNG as diagnostics for the newly opened FITS file.
        self.plots = []
        self.page.clear()
        self.diagnostics.clear_view()
        self.tabs.setTabEnabled(1, False)
        self.controls['selection'].clear()
        self.controls['ra'].clear()
        self.controls['dec'].clear()
        self.tabs.setCurrentIndex(0)
        self.update_navigation()

    # Display only one selected source/output plane and label unverified input WCS explicitly.
    def show_frame(self, path, index):
        pixels, wcs, inventory, header = frame_data(path, index)
        self.field.show_frame(pixels, wcs)
        self.display_path, self.index, self.inventory = path, index, inventory
        state = ('Solved WCS' if header.get('QACSTAT') == 'SOLVED' else 'Header WCS (unverified)') if wcs is not None else 'No usable celestial WCS; pixel coordinates only'
        if header.get('QACSTAT') == 'FAILED':
            state = 'FAILED frame — ' + state
        self.frame_state.setText(f'{path.name} | {inventory[index].label} | {state}')
        self.update_navigation()
        self.schedule_preview()

    # Return to the original frame set without discarding the input options or saved output files.
    def show_original(self):
        if self.input_path is not None:
            try:
                self.show_frame(self.input_path, 0)
                self.tabs.setCurrentIndex(0)
            except Exception as error:
                QMessageBox.warning(self, 'Cannot display input', str(error))

    # Change the displayed frame independently of the explicitly requested solve selection.
    def navigate(self, offset):
        if self.display_path is not None and 0 <= self.index+offset < len(self.inventory):
            try:
                self.show_frame(self.display_path, self.index+offset)
            except Exception as error:
                QMessageBox.warning(self, 'Cannot display frame', str(error))

    # Keep navigation and file replacement unavailable while a scientific job owns the current request.
    def update_navigation(self):
        busy = self.solve_job is not None
        self.frame_number.setText(f'{self.index+1 if self.inventory else 0} / {len(self.inventory)}')
        self.previous.setEnabled(not busy and self.index > 0)
        self.next.setEnabled(not busy and self.index+1 < len(self.inventory))
        self.go.setEnabled(not busy and self.input_path is not None)
        self.open_button.setEnabled(not busy)
        self.option_panel.setEnabled(not busy)
        self.controls['selection'].setEnabled(not busy)
        self.use_displayed.setEnabled(not busy and bool(self.inventory))
        self.stop_button.setEnabled(busy)
        self.go.setText('Running…' if busy else 'GO')
        self.progress.setVisible(busy)

    # Read catalogue filenames using an explicit dialog; only survey choice is eligible for persistence.
    def choose_catalogue(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Local RA/Dec catalogue', '', 'Catalogue (*.txt *.csv *.dat);;All files (*)')
        if path:
            self.controls['local_catalog'].setText(path)
            self.controls['survey'].setCurrentIndex(self.controls['survey'].findData('local'))

    # Avoid querying on every keystroke and invalidate callbacks from an older frame/options snapshot.
    def schedule_preview(self, *args):
        if self.loading or not hasattr(self, 'preview_timer'):
            return
        self.preview_token += 1
        if self.preview_job is not None:
            self.preview_job.stop()
            self.preview_job = None
        self.field.set_catalogue([]) if self.field.axis is not None else None
        self.preview_timer.start(600)

    # Fetch or reuse an exact frame/options preview; lack of usable WCS is not an astrometry failure.
    def refresh_preview(self, force=False):
        if self.display_path is None:
            self.catalogue_state.setText('Open a FITS image for catalogue preview.')
            return
        if not self.preview_enabled.isChecked():
            self.catalogue_state.setText('Catalogue circles are off.')
            return
        if self.field.wcs is None:
            self.catalogue_state.setText('No usable celestial WCS for this frame; solve astrometry first.')
            return
        if self.solve_job is not None:
            self.catalogue_state.setText('Catalogue preview paused while astrometry runs.')
            return
        options = self.options()
        # Query settings do not include coordinates, binning or flips: the overlay uses the displayed header WCS.
        key = (str(self.display_path), self.display_path.stat().st_mtime_ns, self.index,
               options.survey, options.local_catalog, options.band, options.magnitudes)
        token = self.preview_token
        if key in self.preview_cache and not force:
            self.preview_ready(token, key, self.preview_cache[key])
            return
        if options.survey == 'local' and not options.local_catalog.strip():
            self.catalogue_state.setText('Choose a local catalogue for the preview.')
            return
        # A manual refresh replaces an earlier in-flight request instead of losing its process handle.
        if self.preview_job is not None:
            self.preview_token += 1
            self.preview_job.stop()
            self.preview_job = None
            token = self.preview_token
        request = {'image': str(self.display_path), 'frame': self.index, 'options': asdict(options)}
        job = Job('preview', request, self)
        self.preview_job = job
        self.catalogue_state.setText('Loading catalogue preview…')
        job.done.connect(lambda result: self.preview_ready(token, key, result))
        job.start()

    # Ignore stale query responses and distinguish preview catalogue sources from cyan diagnostic fit markers.
    def preview_ready(self, token, key, result):
        if token != self.preview_token:
            return
        self.preview_job = None
        if result.get('status') == 0:
            self.preview_cache[key] = result
            self.preview_cache.move_to_end(key)
            while len(self.preview_cache) > 16:
                self.preview_cache.popitem(last=False)
            self.field.set_catalogue(result['positions'])
            self.catalogue_state.setText(f"{result['label']}: {len(result['positions'])} catalogue sources (purple preview circles).")
        else:
            error = result.get('error', 'query failed')
            self.log.appendPlainText('Catalogue preview: ' + error)
            dns = any(term in error.lower() for term in ('name resolution', 'getaddrinfo', 'nameresolutionerror', 'nodename nor servname'))
            self.catalogue_state.setText('Catalogue preview unavailable: DNS lookup failed; see run log.'
                                         if dns else 'Catalogue preview unavailable: ' + error)

    # Keep coordinate text selectable without replacing it with transient progress notifications.
    def show_position(self, text):
        self.coordinates.setText(text)

    # Fit whichever left-side representation the user is currently inspecting.
    def fit_view(self):
        self.field.fit_view() if self.tabs.currentIndex() == 0 else self.diagnostics.fit_view()

    # Validate and freeze controls before requesting an overwrite decision or launching the worker.
    def run_astrometry(self):
        if self.input_path is None or self.solve_job is not None:
            return
        options = self.options()
        try:
            options.argv(self.input_path)
            existing = [p for p in options.artifacts(self.input_path) if p.exists()]
        except Exception as error:
            QMessageBox.warning(self, 'Invalid astrometry options', str(error))
            return
        if existing:
            answer = QMessageBox.question(self, 'Replace existing outputs?', '\n'.join(str(p) for p in existing),
                                           QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                           QMessageBox.StandardButton.No)
            if answer != QMessageBox.StandardButton.Yes:
                return
            options.overwrite = True
        self.preview_timer.stop()
        self.preview_token += 1
        if self.preview_job is not None:
            self.preview_job.stop()
            self.preview_job = None
        self.log.clear()
        self.log.appendPlainText('Running QUAC astrometry…')
        # A failed replacement run must not leave an older diagnostic looking like its new result.
        self.tabs.setCurrentIndex(0)
        self.tabs.setTabEnabled(1, False)
        self.diagnostics.clear_view()
        request = {'image': str(self.input_path), 'options': asdict(options)}
        self.solve_job = Job('solve', request, self)
        self.solve_job.log.connect(self.log.appendPlainText)
        self.solve_job.done.connect(self.solved)
        self.update_navigation()
        self.solve_job.start()

    # Open only published outputs, including partial successes, and select the actual engine diagnostic PNG.
    def solved(self, result):
        self.solve_job = None
        self.update_navigation()
        output = result.get('output')
        if result.get('status') in (0, 1) and output and Path(output).is_file():
            try:
                self.show_frame(Path(output), 0)
                self.plots = [Path(p) for p in result.get('plots', []) if Path(p).is_file()]
                self.page.blockSignals(True)
                self.page.clear()
                for p in self.plots:
                    self.page.addItem(p.name)
                self.page.blockSignals(False)
                if self.plots:
                    self.show_page(0)
                    self.tabs.setCurrentIndex(1)
                message = 'PARTIAL SUCCESS' if result['status'] == 1 else 'ASTROMETRY OK'
                self.log.appendPlainText(f'{message}: {output}')
            except Exception as error:
                QMessageBox.warning(self, 'Output display error', str(error))
        else:
            error = result.get('error', 'Astrometry failed; see the run log for details.')
            self.log.appendPlainText(error)
            if result.get('status') != 130:
                QMessageBox.warning(self, 'Astrometry failed', error)
        self.update_navigation()

    # Select a published combined/cube diagnostic page without inventing missing frame results.
    def show_page(self, index):
        if 0 <= index < len(self.plots):
            try:
                self.diagnostics.show_png(self.plots[index])
                self.tabs.setTabEnabled(1, True)
            except Exception as error:
                self.log.appendPlainText(str(error))

    # Keep already published results when a user explicitly stops the current process.
    def stop_solve(self):
        if self.solve_job is not None:
            self.solve_job.stop()

    # Ask before stopping an active solve; automatic preview requests can be discarded when closing.
    def closeEvent(self, event):
        if self.solve_job is not None:
            job = self.solve_job
            answer = QMessageBox.question(self, 'Astrometry is running', 'Stop the run and close? Saved outputs will be kept.',
                                           QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                           QMessageBox.StandardButton.No)
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            # The question's nested event loop may have delivered the completed job already.
            if self.solve_job is job:
                job.stop()
                if not job.finished:
                    job.process.waitForFinished(3000)
        self.preview_timer.stop()
        self.preview_token += 1
        if self.preview_job is not None:
            self.preview_job.stop()
            self.preview_job.process.waitForFinished(3000)
        super().closeEvent(event)
