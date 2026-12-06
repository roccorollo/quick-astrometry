"""Check the current QAC command-line option aliases without network access."""

import contextlib
import io
import unittest
from unittest.mock import patch

import quac as qac


# Verify CLI aliases by inspecting the arguments passed to the solver.
class CliOptionTests(unittest.TestCase):
    # Explicit flags override each SIFAPSOFT default independently, including bare flags and either option order.
    def test_sifapsoft_analysis_policy(self):
        cases = (([], 4, None), (['--binning', '1'], 1, None), (['--elongation', '2'], 4, 2.),
                 (['--binning', '1', '--elongation', '2'], 1, 2.),
                 (['--binning', '2', '--elongation', '1.3'], 2, 1.3),
                 (['--binning'], 2, None), (['--elongation'], 4, None))
        for options, binning, elongation in cases:
            for ordered in (['-i', 'sifapsoft', *options], [*options, '-i', 'sifapsoft']):
                with self.subTest(options=ordered), patch.object(qac, 'solve', return_value='out.fits') as solve:
                    with contextlib.redirect_stdout(io.StringIO()):
                        self.assertEqual(qac.main(['image.fits', *ordered]), 0)
                    arguments = solve.call_args.args[0]
                    self.assertEqual(arguments.binning, binning)
                    self.assertEqual(arguments.elongation, elongation)
                    # Frame-level resolution must not reapply defaults over the already resolved arguments.
                    qac.apply_instrument_analysis(arguments)
                    self.assertEqual(arguments.binning, binning)
                    self.assertEqual(arguments.elongation, elongation)

    # Omitted and bare binning both select two, while explicit one preserves native analysis.
    def test_binning_modes(self):
        for options, expected in (([], 2), (['--binning'], 2), (['--binning', '1'], 1), (['--binning', '4'], 4)):
            with self.subTest(options=options), patch.object(qac, 'solve', return_value='out.fits') as solve:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(qac.main(['image.fits', *options]), 0)
                self.assertEqual(solve.call_args.args[0].binning, expected)

    # Keep the default cutoff distinct from a numeric maximum and an automatically learned band.
    def test_elongation_modes(self):
        for options, expected in (([], 1.3), (['--elongation'], None), (['--elongation', '2.5'], 2.5)):
            with self.subTest(options=options), patch.object(qac, 'solve', return_value='out.fits') as solve:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(qac.main(['image.fits', *options]), 0)
                self.assertEqual(solve.call_args.args[0].elongation, expected)

    # Invalid axis-ratio maxima fail before source extraction or catalogue access.
    def test_invalid_elongation(self):
        for value in ('0', '1', '-1', 'nan', 'inf'):
            with self.subTest(value=value), patch.object(qac, 'solve') as solve:
                with contextlib.redirect_stderr(io.StringIO()) as error:
                    with self.assertRaises(SystemExit) as result:
                        qac.main(['missing.fits', '--elongation', value])
                self.assertEqual(result.exception.code, 2)
                self.assertIn('--elongation', error.getvalue())
                solve.assert_not_called()

    # Check every scale spelling with the survey short flag.
    def test_scale_aliases_and_survey(self):
        for flag in ("-ps", "--scale", "--pixel-scale"):
            with self.subTest(flag=flag), patch.object(qac, "solve", return_value="out.fits") as solve:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(qac.main(["image.fits", "-s", "ps1", flag, "0.25"]), 0)
                self.assertEqual(solve.call_args.args[0].catalog, "ps1")
                self.assertEqual(solve.call_args.args[0].scale, 0.25)

    # Plotting, opening, the spatial grid and pixel scale must retain separate settings.
    def test_plot_short_alias_and_scale(self):
        for flag in ("-p", "--plot", "-g", "--graphics"):
            for options in ([flag, "-ps", "0.25"], ["-ps", "0.25", flag]):
                with self.subTest(options=options), patch.object(qac, "solve", return_value="out.fits") as solve:
                    with contextlib.redirect_stdout(io.StringIO()):
                        self.assertEqual(qac.main(["image.fits", "--grid", "4", *options]), 0)
                    args = solve.call_args.args[0]
                    self.assertTrue(args.plot)
                    self.assertEqual(args.graphics, flag in ("-g", "--graphics"))
                    self.assertEqual(args.grid, 4)
                    self.assertEqual(args.scale, .25)

    # Distinguish the estimated default, explicit legacy retry, and fixed widths.
    def test_fwhm_default_and_explicit_values(self):
        for options, expected in (([], qac.ESTIMATE_STAR_FWHM),
                                  (['--fwhm'], qac.ESTIMATE_STAR_FWHM),
                                  (['--nofwhm'], None),
                                  (['--fwhm', '1.5'], 1.5),
                                  (['--fwhm', '2'], 2.), (['--fwhm', '2.5'], 2.5),
                                  (['--fwhm', '7'], 7.)):
            with self.subTest(options=options), patch.object(qac, 'solve', return_value='out.fits') as solve:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(qac.main(['image.fits', *options]), 0)
                self.assertEqual(solve.call_args.args[0].fwhm, expected)

    # A fixed width and the explicit legacy retry are alternative modes.
    def test_fwhm_modes_are_mutually_exclusive(self):
        with patch.object(qac, 'solve') as solve, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as result:
                qac.main(['image.fits', '--fwhm', '7', '--nofwhm'])
        self.assertEqual(result.exception.code, 2)
        solve.assert_not_called()

    # Invalid widths must fail before opening an image or launching catalogue work.
    def test_invalid_fwhm(self):
        for value in ('0', '-1', 'nan', 'inf', '-inf'):
            with self.subTest(value=value), patch.object(qac, 'solve') as solve:
                with contextlib.redirect_stderr(io.StringIO()) as error:
                    with self.assertRaises(SystemExit) as result:
                        qac.main(['missing.fits', '--fwhm', value])
                self.assertEqual(result.exception.code, 2)
                self.assertIn('--fwhm', error.getvalue())
                solve.assert_not_called()

    # The former short scale spelling must not silently set a scale or run the solver.
    def test_old_short_scale_syntax_rejected(self):
        with patch.object(qac, "solve") as solve, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as result:
                qac.main(["image.fits", "-p", "0.25"])
            self.assertEqual(result.exception.code, 2)
            solve.assert_not_called()

    # Confirm both long source names still pass through to the same solver field.
    def test_survey_long_aliases(self):
        for flag in ("--survey", "--catalog"):
            with self.subTest(flag=flag), patch.object(qac, "solve", return_value="out.fits") as solve:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(qac.main(["image.fits", flag, "2mass"]), 0)
                self.assertEqual(solve.call_args.args[0].catalog, "2mass")

    # Ensure the short PS1 name uses the existing PS1 provider and magnitude defaults.
    def test_ps_catalog_alias(self):
        for flag in ("-s", "--survey", "--catalog"):
            for name in ('pan-starrs', 'Pan-STARRS', 'ps', 'ps1'):
                with self.subTest(flag=flag, name=name), patch.object(qac, "solve", return_value="out.fits") as solve:
                    with contextlib.redirect_stdout(io.StringIO()):
                        self.assertEqual(qac.main(["image.fits", flag, name, "-m", "21"]), 0)
                    self.assertEqual(solve.call_args.args[0].catalog, "ps1")
                    self.assertEqual(qac.catalog_bright_limit(name, 'r'), 15.)

    # Ensure both version spellings report the current release without input.
    def test_version_aliases(self):
        for flag in ("-v", "--version"):
            with self.subTest(flag=flag), contextlib.redirect_stdout(io.StringIO()) as output:
                with self.assertRaises(SystemExit) as result:
                    qac.main([flag])
                self.assertEqual(result.exception.code, 0)
                self.assertIn(qac.VERSION, output.getvalue())


# Allow the module's offline checks to run directly with unittest.
if __name__ == "__main__":
    unittest.main()
