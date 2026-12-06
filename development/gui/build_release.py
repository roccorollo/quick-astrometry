#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Package the optional GUI around the unchanged, verified engine release."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

# Resolve from either source or unpacked GUI distribution, without installing the project as a package.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from development.gui import VERSION
from development.tools import build_standalone

# Keep the GUI distribution focused on its own guide and runtime/development sources.
EXCLUDED_NOTES = {'AGENTS.md', 'SOURCE_ANALYSIS.md', 'SCAMP_MATCHING.md', 'QUACGOOSE.md'}

# Refuse accidental engine modifications and stale standalone files before preparing GUI artifacts.
def verify_engine():
    baseline = json.loads((ROOT/'development/gui/engine_baseline.json').read_text())
    for relative, expected in baseline['sha256'].items():
        actual = hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f'Engine baseline changed: {relative}')
    generated = build_standalone.standalone_text()
    if (ROOT/'quac.py').read_text(encoding='utf-8') != generated:
        raise ValueError('Standalone engine is stale; review the engine source before releasing')
    return generated


# Reuse the existing curated engine package and add only GUI source, optional requirements and documentation.
def build(destination: Path):
    generated = verify_engine()
    destination.mkdir(parents=True, exist_ok=True)
    name = f'quacgoose-v{VERSION}'
    folder, archive = destination/name, destination/f'{name}.zip'
    if folder.exists() or archive.exists():
        raise FileExistsError(f'GUI release already exists: {folder}')
    with tempfile.TemporaryDirectory(prefix='quacgoose-release-') as directory:
        staging = Path(directory)
        engine = build_standalone.release_package(staging, generated)
        staged = staging/name
        engine.rename(staged)
        files = [ROOT/'quacgoose.py', ROOT/'requirements-gui.txt', ROOT/'GUI_CHANGELOG.md', ROOT/'GUI_VALIDATION.md',
                 ROOT/'development/tests/test_gui_app.py', ROOT/'development/tests/test_gui_options.py',
                 *sorted((ROOT/'development/gui').glob('*.py')), ROOT/'development/gui/engine_baseline.json']
        for source in files:
            target = staged/source.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        # Omit legacy master-only notes even when inherited from an older engine release manifest.
        for filename in EXCLUDED_NOTES:
            (staged/filename).unlink(missing_ok=True)
        # Check archived bytes before publishing either artifact, and keep paths relative to the release root.
        zipped = staging/f'{name}.zip'
        with zipfile.ZipFile(zipped, 'w', zipfile.ZIP_DEFLATED) as stream:
            for source in sorted(staged.rglob('*')):
                if source.is_file():
                    stream.write(source, str(source.relative_to(staging)))
        with zipfile.ZipFile(zipped) as stream:
            for source in staged.rglob('*'):
                if source.is_file():
                    assert stream.read(str(source.relative_to(staging))) == source.read_bytes()
            assert not any('__pycache__' in n or Path(n).name in EXCLUDED_NOTES for n in stream.namelist())
        shutil.copytree(staged, folder)
        shutil.copy2(zipped, archive)
    return folder, archive


# Expose a small explicit build command; do not regenerate or change the engine automatically.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, default=ROOT)
    args = parser.parse_args()
    folder, archive = build(args.destination)
    print(f'GUI release: {folder}\nArchive: {archive}')


# Keep import useful for deterministic packaging tests without publishing anything implicitly.
if __name__ == '__main__':
    main()
