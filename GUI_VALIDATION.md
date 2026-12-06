# QUAC Goose validation

## 0.2.2 — 2026-12-06

- Engine: QUAC 11.0.0. The canonical engine files and generated standalone script match the main workspace.
- On Python 3.10 and 3.12, each headless run passed 53 GUI and CLI viewer tests. The GUI displayed published diagnostics after a real offline astrometric solve on a synthetic FITS image. Viewer launch behavior was tested with simulated system openers.

## 0.2.1 — 2026-11-24

- QUAC 10.5.0 engine modules and standalone bytes match the main checkout. Both supported Python environments passed package dependency, syntax and generation checks.
- On Python 3.10 and 3.12, each standalone and modular run passed 128 headless GUI and catalogue tests. A separate offline preview check placed a UCAC5 overlay using a simulated IRSA response after an empty VizieR result.
- The live IRSA solve was previously confirmed in the standalone CLI. Live service access from the GUI and Windows desktop validation were not exercised for this update.

## 0.2.0 — 2026-11-04

- Engine: QUAC 10.4.0; GUI and main canonical sources and generated standalone bytes are identical. Engine seal updated after review.
- Python 3.10.21 and 3.12.14: all four standalone/modular engine suites passed with 722 tests and 61 subtests each. No failures or skips in the final runs.
- Focused headless GUI and wide-field tests: 90 passed in each environment. The 48 new wide-field checks cover catalogue budgets, explicit overrides, central masks, flips, pair/triangle expansion, coverage rejection, pixel extraction above 200 sources, cached priority and shifted-window regional retries.
- Syntax/compilation, dependency and standalone freshness checks passed in both environments.
- Observed wide-field success/runtime comparisons, strong-distortion recovery experiments and Windows desktop validation remain pending. Scientific wide-field checks here use synthetic pixels and catalogue positions.

## 0.1.2 — 2026-11-04

- Engine: QUAC 10.3.0; inherited engine modules and standalone bytes match the main workspace. The engine seal was refreshed for this reviewed update.
- Python 3.10.21 and Python 3.12.14: 59 focused GUI/catalogue-fallback checks passed in each environment with headless Qt.
- Shared engine: 672 tests and 61 subtests passed for each standalone/modular form in each Python environment. The 17 fallback regressions also passed explicitly against the modular form in both environments.
- Syntax/compilation, standalone freshness and installed dependency checks passed in both environments. Live ARI, IRSA and VizieR mirror requests could not resolve their hostnames from the restricted test session; live catalogue/real-data fallback validation remains pending. Windows desktop validation remains pending.

# QUAC Goose 0.1.1 validation

- Baseline engine: QUAC 10.2.0. The GUI branch's committed parent contains the same standalone bytes as the original modular workspace; the 19-file engine/build/dependency seal is verified before packaging.
- The inherited 0.1.0 full regression runs passed in Python 3.12.14 and 3.10.21, with both standalone and modular engine forms: **692 tests and 61 subtests per run**, including the first 35 GUI checks.
- The 0.1.0 focused GUI suite passed **39 tests in each interpreter**, including subsequent GUI-only fixes for ICRS conversion, remembered-setting write scope, relative catalogue paths, close/completion races, and stale diagnostic clearing.
- Real worker subprocess tests used deterministic offline stellar images/catalogues. They exercised full GO/save/Diagnostics flow, paths containing spaces, cube all-frame and explicit-frame selection, partial success, default degree-2 SIP/resampling, and input-file preservation.
- Widget tests verified one-based pixel readout, equatorial and Galactic-to-ICRS readout, cursor-centred wheel zoom, frame navigation and stale preview rejection. Settings tests verified the exact five-field whitelist and absence of coordinate persistence.
- GUI entry-loop smoke checks passed in both interpreters. Field/Diagnostics layouts were inspected with offscreen Qt rendering. Syntax checks and release byte checks passed.
- **Native Windows 10/11 execution, native file dialogs, display scaling and mouse hardware remain untested.** The current evidence is headless Linux with PySide6 6.11.2. No claim of Windows validation is made.

The original CLI code and separate upload repository were not modified. The `quacgoose` branch is an independent checkout, and its implementation changes are intentionally uncommitted and unpushed.

The 0.1.1 checks add explicit TAN/resampling-off defaults, Advanced control placement, highlighted coordinate typography and catalogue error/precondition feedback. Enabling resampling remains covered by the opt-in worker test. Gaia DNS probing in the agent environment returned `[Errno -3] Temporary failure in name resolution`; the user desktop network has not been diagnosed.

For 0.1.1, all **42 focused GUI checks passed under both Python 3.12 and 3.10**, with headless Qt. The engine seal remains unchanged.
