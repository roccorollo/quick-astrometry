"""Verify deterministic generation, preserved algorithms and isolated standalone execution."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest
from development.quaclib.definitions import VERSION

# Resolve verification inputs relative to the test, including installed release copies.
ROOT = Path(__file__).resolve().parents[2]


# Normalize AST metadata added in Python 3.12 without ignoring any executable expression.
def signature(node):
    for item in ast.walk(node):
        if hasattr(item, 'type_params'):
            del item.type_params
    return hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()


# Compare every original scientific function and class in both forms against the frozen pre-refactor baseline.
def test_preserved_algorithm_bodies():
    record = json.loads((ROOT/'development/tests/baseline_10_0_1_ast.json').read_text())
    baseline = record['definitions']
    modular = {}
    for path in (ROOT/'development/quaclib').glob('*.py'):
        if not path.name.startswith('_'):
            modular.update({n.name: signature(n) for n in ast.parse(path.read_text()).body
                            if isinstance(n, (ast.FunctionDef, ast.ClassDef))})
    standalone = {n.name: signature(n) for n in ast.parse((ROOT/'quac.py').read_text()).body
                  if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    assert standalone == modular
    # Freeze this refactor's baseline without preventing intentional scientific changes in later releases.
    if VERSION == record['target_version']:
        assert modular == baseline


# Require clean reproducibility in either supported interpreter, without scientific-package imports in the builder.
def test_generated_file_is_current():
    result = subprocess.run([sys.executable, str(ROOT/'development/tools/build_standalone.py'), '--check'],
                            cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


# A copied standalone script must run without the modules or project directory on its import path.
def test_standalone_runs_in_isolation(tmp_path):
    script = tmp_path/'quac.py'
    script.write_bytes((ROOT/'quac.py').read_bytes())
    result = subprocess.run([sys.executable, '-I', str(script), '--version'], cwd=tmp_path,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f'quac {VERSION}'


# Release artifacts must include editable canonical sources and exclude the development-only SCAMP note.
def test_release_manifest(tmp_path):
    spec = importlib.util.spec_from_file_location('quac_release_builder', ROOT/'development/tools/build_standalone.py')
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    destination = builder.release_package(tmp_path, builder.standalone_text())
    assert (destination/'development/quaclib/cli.py').is_file()
    assert not (destination/'SCAMP_MATCHING.md').exists()
    assert (destination/'quac.py').read_text() == (ROOT/'quac.py').read_text()
    # The builder must refuse to overwrite an already published release.
    with pytest.raises(FileExistsError):
        builder.release_package(tmp_path, builder.standalone_text())
