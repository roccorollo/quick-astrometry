"""Qt process transport for isolated, streamed GUI work."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, QTimer, Signal

from .worker import RESULT_PREFIX

# Locate the unchanged engine and GUI worker from the source/release root on every platform.
ROOT = Path(__file__).resolve().parents[2]


# Keep structured stdout available when the GUI itself was launched through Windows pythonw.exe.
def worker_python():
    executable = Path(sys.executable)
    console = executable.with_name('python.exe')
    return str(console) if executable.name.lower() == 'pythonw.exe' and console.is_file() else sys.executable


# Run one structured worker job without blocking the Qt event loop.
class Job(QObject):
    log = Signal(str)
    done = Signal(dict)

    # Prepare signals before starting, giving callers time to connect their handlers.
    def __init__(self, kind, request, parent=None):
        super().__init__(parent)
        self.kind, self.request = kind, request
        self.directory = None
        self.buffer = ''
        self.result = None
        self.finished = False
        self.tail = []
        self.process = QProcess(self)
        self.process.setWorkingDirectory(str(ROOT))
        environment = QProcessEnvironment.systemEnvironment()
        environment.insert('PYTHONUTF8', '1')
        environment.insert('PYTHONUNBUFFERED', '1')
        self.process.setProcessEnvironment(environment)
        self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.process.readyReadStandardOutput.connect(self.read)
        self.process.started.connect(self.started)
        self.process.finished.connect(self.complete)
        self.process.errorOccurred.connect(self.process_error)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.timeout)

    # Write only a temporary JSON request; scientific outputs remain under the engine's publication policy.
    def start(self):
        self.directory = tempfile.TemporaryDirectory(prefix='quacgoose-')
        request = Path(self.directory.name)/'request.json'
        request.write_text(json.dumps(self.request), encoding='utf-8')
        self.process.start(worker_python(), ['-m', 'development.gui.worker', self.kind, str(request)])
        if self.kind == 'preview':
            self.timer.start(90000)

    # A stop requested while QProcess was still starting must also terminate the eventual child.
    def started(self):
        if self.result is not None:
            self.process.kill()

    # Decode complete lines, allowing long catalogue responses and partial operating-system reads.
    def read(self):
        self.buffer += bytes(self.process.readAllStandardOutput()).decode('utf-8', errors='replace')
        while '\n' in self.buffer:
            line, self.buffer = self.buffer.split('\n', 1)
            self.line(line.rstrip('\r'))

    # Separate structured results from human-readable engine progress.
    def line(self, text):
        if text.startswith(RESULT_PREFIX):
            try:
                self.result = json.loads(text[len(RESULT_PREFIX):])
            except ValueError:
                self.result = {'status': 2, 'error': 'Worker returned an invalid result'}
        elif text:
            self.tail = (self.tail+[text])[-12:]
            self.log.emit(text)

    # Complete exactly once, including failed starts and stopped processes.
    def complete(self, code=2, status=None):
        if self.finished:
            return
        self.read()
        if self.buffer:
            self.line(self.buffer.rstrip('\r\n'))
            self.buffer = ''
        self.finished = True
        self.timer.stop()
        result = self.result or {'status': int(code), 'error': '\n'.join(self.tail[-3:]) or 'Worker stopped without a result'}
        if self.directory is not None:
            self.directory.cleanup()
        self.done.emit(result)
        self.deleteLater()

    # Report a missing interpreter or worker launch failure rather than leaving the GO button disabled.
    def process_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self.tail.append(self.process.errorString())
            self.complete(2)

    # Bound automatic preview queries independently of user-triggered astrometric runs.
    def timeout(self):
        self.result = {'status': 2, 'error': 'Catalogue preview timed out'}
        self.process.kill()

    # Cancellation applies only to this worker; no input data or already published products are deleted.
    def stop(self):
        if not self.finished:
            self.result = {'status': 130, 'error': 'Stopped; already saved outputs are kept'}
            self.process.kill()
