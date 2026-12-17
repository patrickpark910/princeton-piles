"""Python input/analysis checks only. No OpenMC transport, plotting or depletion runs."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np
import openmc
import pandas as pd
from scipy.linalg import expm
from scipy.sparse import csc_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import pileC02
import pileC03
import pileC04
import plot_pileC_gammas as analysis
from python.c_gamma import DECAY_TIMES, EDGES, IR_TIME, PA_EV, case_parser
from python.irradiate import irradiate
from python.pile_c import PileC, FISSION_TALLY, SPECTRUM_TALLY
from python.postprocess import write_passive
from python.utilities import save_spectrum


class GammaTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory()))
        self.chain_file = case_parser("test").parse_args([]).chain_file
        for name in ("openmc.Model.run", "openmc.Model.plot_geometry", "openmc.run"):
            self.enterContext(patch(name, side_effect=AssertionError("no OpenMC runs")))
        openmc.reset_auto_ids()

    def test_inputs_only(self):
        benchmark, original = PileC().build(10, 100000, 100, "9a", "coll2")
        self.assertAlmostEqual(original["width_cm"], 29.4)
        self.assertEqual([t.name for t in benchmark.tallies], [FISSION_TALLY, SPECTRUM_TALLY])
        self.assertFalse(benchmark.settings.photon_transport)
        with patch.object(sys, "argv", ["pileC02.py", "--export-only", "--case-dir", str(self.path)]):
            pileC02.main()
        summary = json.loads((self.path / "inputs.json").read_text())
        self.assertEqual(summary["source_neutrons_per_s"], 500000000)
        self.assertEqual(summary["cube_count"], 9)
        self.assertAlmostEqual(summary["width_cm"], 30.48)
        self.assertAlmostEqual(summary["source_to_face_cm"], 70.96)
        self.assertAlmostEqual(summary["ptfe_mass_kg"], 59.7013515648)
        self.assertEqual(summary["u238_kg"], original["u238_kg"])
        xml = self.path / "c02/model.xml"
        root = ElementTree.parse(xml)
        for key, value in [("photon_transport", "true"), ("use_decay_photons", "false"),
                           ("delayed_photon_scaling", "false")]:
            self.assertEqual(root.findtext(f"settings/{key}"), value)
        tallies = {t.get("name"): t for t in root.findall("tallies/tally")}
        self.assertEqual(len(tallies), 6)
        for t in benchmark.tallies:
            self.assertEqual(tallies[t.name].findtext("scores").split(), list(t.scores))
        self.assertEqual(tallies["U-235 fission"].findtext("nuclides"), "U235")
        self.assertEqual(set(tallies["prompt gamma production"].findtext("nuclides").split()),
                         {"C12", "C13", "F19", "U235", "U238"})
        self.assertIn(2e6, EDGES)
        openmc.reset_auto_ids()
        ptfe, du = pileC03.read_materials(xml, summary["material_ids"])
        self.assertAlmostEqual(ptfe.volume + du.volume, 30.48**3)
        self.assertAlmostEqual(du.volume, 9 * 5.08**3)

    def test_branching_and_line_selection(self):
        chain = pileC04.Chain.from_xml(self.chain_file)
        atoms, activities = pileC04.equilibrium(chain, {"U238": 1e22, "U235": 1e20})
        self.assertAlmostEqual(activities["Th234"], activities["Pa234_m1"])
        self.assertAlmostEqual(activities["Pa234"] / activities["Pa234_m1"], 0.0016)
        self.assertNotIn("Ra226", atoms)
        output = self.path / "spectrum.csv"
        write_passive(output, chain, atoms, EDGES, "du_passive")
        df = pd.read_csv(output)
        line = analysis.line(df, "Pa234_m1", PA_EV / 1000)
        self.assertAlmostEqual(line / activities["Pa234_m1"], 0.008416512)
        self.assertGreater(analysis.line(df, "Pa234_m1", 996.1), 0.)

    def test_partition(self):
        # Use a toy linear system and SciPy instead of the actual CRAM solver.
        class Toy:
            decay_matrix = csc_matrix((3, 3))

            def __len__(self):
                return 3

        initial = np.array([1., 0., 0.])
        matrix = csc_matrix([[-3., 0., 0.], [1., -1., 0.], [2., 1., 0.]])
        no_yields = csc_matrix([[-3., 0., 0.], [1., -1., 0.], [0., 0., 0.]])
        with patch("python.irradiate.CRAM48", lambda a, x, t: expm(a.toarray() * t) @ x):
            split = irradiate(Toy(), matrix, initial, 1., without_yields=no_yields)
            combined = irradiate(Toy(), matrix, initial, 1.)
        np.testing.assert_allclose(split.sum(axis=1), expm(matrix.toarray()) @ initial)
        np.testing.assert_allclose(split[:, 1:].sum(axis=1), combined[:, 1])
        self.assertGreater(split[2, 2], 0.)
        self.assertEqual(split[2, 1], 0.)

    def test_analysis(self):
        for folder in ("c02", "c03", "c04"):
            (self.path / folder).mkdir()
        (self.path / "inputs.json").write_text("{}")
        (self.path / "c04/inputs.json").write_text("{}")
        (self.path / "c03/inputs.json").write_text(json.dumps(
            dict(irradiation_s=IR_TIME, cooling_times_s=DECAY_TIMES)))

        def write(name, rows):
            rates = np.zeros((len(EDGES) - 1, len(rows)))
            for i, (_, _, e, rate) in enumerate(rows):
                rates[np.searchsorted(EDGES, e, side="right") - 1, i] = rate
            save_spectrum(self.path / name, [r[0] for r in rows], rates, rates * 0,
                          EDGES, origins=[r[1] for r in rows])

        write("c02/prompt.csv", [("U238", "du", 2e6, 10), ("F19", "ptfe", 2e6, 50)])
        write("c04/passive.csv", [("Pa234_m1", "du_passive", PA_EV, 1),
                                  ("Pa234", "du_passive", 2072200, 2)])
        for t in DECAY_TIMES:
            write(f"c03/delayed_t+{t:06d}s.csv",
                  [("F18", "ptfe", 511000, 10 * 10**(-t / 3600)),
                   ("N16", "ptfe", 2e6, 7), ("X1", "fp", 2e6, 3),
                   ("X1", "du_activation", 2e6, 4), ("X2", "fp", 1999999, 20)])
        figures = self.path / "figures"
        with patch.object(sys, "argv", ["analysis", "--case-dir", str(self.path),
                                        "--figures-dir", str(figures)]):
            analysis.main()
        tables = self.path / "analysis/tables"
        high = pd.read_csv(tables / "above_2MeV.csv")
        self.assertEqual(high.du_total[:3].tolist(), [2, 19, 9])
        self.assertEqual(high.ptfe[:3].tolist(), [0, 57, 7])
        self.assertEqual(high.fp[2], 3)
        self.assertIn(600, high.seconds_after_shutoff.values)
        crossings = pd.read_csv(tables / "crossover_times.csv")
        np.testing.assert_allclose(crossings.seconds_after_shutoff, [3600, 10800])
        for ext in ("pdf", "png"):
            self.assertEqual(len(list(figures.glob(f"pile_c_*.{ext}"))), 4)
        tex = (tables / "pile_c_tables.tex").read_text()
        self.assertEqual(tex.count(r"\begin{table}"), 2)
        self.assertIn(r"Beam on & $3$ & $19$ & $57$", tex)
        self.assertIn(r"0~s & $3$ & $9$ & $7$", tex)
        self.assertIn(r"\textbf{7.5~min}", tex)


if __name__ == "__main__":
    unittest.main()
