# QUAC Goose changelog

## 0.2.2 — 2026-12-06

- Update to QUAC 11.0.0. Read saved PNG paths from the solve status to keep the Diagnostics tab working with the new plot and viewer options.

## 0.2.1 — 2026-11-24

- Update to QUAC 10.5.0 so UCAC5 astrometry and catalogue previews can recover through IRSA when VizieR fails or returns no stars.

## 0.2.0 — 2026-11-04

- Inherit QUAC 10.4.0 field-scaled detection retention, revised catalogue budgets, central-to-full-field seeding and spatial acceptance checks. Preserve GUI controls and saved preferences. This compatible automatic workflow change increases the minor version.

## 0.1.2 — 2026-11-04

- Inherit QUAC 10.3.0 catalogue-service fallback in both astrometry and catalogue previews. Preserve GUI controls and preferences; refresh the verified engine baseline.

## 0.1.1 — 2026-10-31

- Documentation/package refresh (2026-11-02): combine GUI and CLI usage in a single GUI-first `README.md`; omit master-only `AGENTS.md` and `SOURCE_ANALYSIS.md` from GUI distributions without changing the version.
- Default to distortion None and resampling off. Move flip, distortion and dependent resampling controls into Advanced options.
- Highlight the coordinate-entry row with larger bold text and a coloured border/background.
- Distinguish unavailable WCS, disabled circles, paused previews and DNS failures; retain full query errors in the run log. The QUAC engine is unchanged.

## 0.1.0 — 2026-10-31

- Add an optional PySide6/Matplotlib desktop interface around the unchanged QUAC 10.2.0 modules.
- Open FITS images, multi-extension files and 3-D cubes; show one frame at a time, click for celestial/FITS pixel coordinates and zoom with the mouse wheel.
- Translate visible options to the existing CLI, with Auto binning, Gaia DR3, degree-2 distortion and resampling initially enabled. Cubes use all frames unless a frame number or EXTNAME is supplied.
- Run astrometry and catalogue previews in separate processes; preserve engine validation, default filenames, partial results and FITS/PNG publication rules. Show calibrated outputs and automatically select the Diagnostics tab.
- Remember only instrument, pixel scale, binning, flip and survey when explicitly enabled; do not persist coordinates, file paths or other options.
- Keep the CLI's requirements, generated standalone, source modules and behaviour unchanged. Windows 10/11 validation remains pending.
