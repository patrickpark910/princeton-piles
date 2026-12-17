"""Exercise XML export and synthetic tally analysis without running transport."""

import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from xml.etree import ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import numpy as np
import openmc

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import pileC05
from python import c_flux


class FluxTests(unittest.TestCase):
    def setUp(self):
        openmc.reset_auto_ids()
        self.case = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.case / "c05"
        for target in ("openmc.run", "openmc.Model.run", "openmc.Model.plot_geometry"):
            self.enterContext(patch(target, side_effect=AssertionError("Transport forbidden")))
        # Element expansion also consults the global library before set_xs_path.
        if "cross_sections" in openmc.config:
            self.addCleanup(openmc.config.__setitem__, "cross_sections",
                            openmc.config.pop("cross_sections"))
        self.enterContext(patch("python.pile_c.set_xs_path", return_value="cross_sections.xml"))

    def command(self, *args):
        with patch.object(sys, "argv", ["pileC05.py", "--case-dir", str(self.case), *args]):
            pileC05.main()

    def test_export(self):
        self.command("--export-only")
        self.assertFalse((self.case / "inputs.json").exists())
        summary = json.loads((self.path / "inputs.json").read_text())
        self.assertEqual(summary["du_code"], "9a")
        self.assertEqual(summary["excalibur_mode"], "coll2")
        self.assertEqual(summary["cube_count"], 9)
        self.assertAlmostEqual(summary["depth_cm"], 30.48)
        xml = ET.parse(self.path / "model.xml")
        self.assertEqual(xml.findtext("settings/state_point/batches"), "100")
        self.assertEqual(xml.findtext("settings/particles"), "100000")
        self.assertNotEqual(xml.findtext("settings/photon_transport"), "true")
        mesh = xml.find("tallies/mesh")
        self.assertEqual(mesh.findtext("dimension"), "51 51 51")
        for key, expected in [("lower_left", [-10, -25.24, -25.24]),
                              ("upper_right", [40.48, 25.24, 25.24])]:
            np.testing.assert_allclose(np.fromstring(mesh.findtext(key), sep=" "), expected)
        filters = {f.get("id"): f for f in xml.findall("tallies/filter")}
        tallies = xml.findall("tallies/tally")
        self.assertEqual([t.get("name") for t in tallies], [c_flux.TOTAL, c_flux.SPECTRUM])
        for i, tally in enumerate(tallies):
            self.assertEqual(tally.findtext("scores"), "flux")
            self.assertEqual(tally.findtext("estimator"), "tracklength")
            selected = [filters[k] for k in tally.findtext("filters").split()]
            self.assertEqual([f.get("type") for f in selected], ["mesh", "particle", "energy"][:2+i])
            self.assertEqual(selected[1].findtext("bins"), "neutron")
        edges = np.fromstring(selected[2].findtext("bins"), sep=" ")
        np.testing.assert_allclose(edges, summary["energy_edges_eV"])
        self.assertTrue(np.all(np.diff(edges) > 0))
        self.assertTrue(set(c_flux.GROUP_EDGES + [14.05e6]).issubset(edges))
        (self.path / "statepoint.100.h5").touch()
        with patch("sys.stderr", new_callable=io.StringIO) as stderr, self.assertRaises(SystemExit) as error:
            self.command("--export-only")
        self.assertEqual(error.exception.code, 2)
        self.assertIn("Statepoint already", stderr.getvalue())

    def test_synthetic_analysis(self):
        model, summary = pileC05.PileC05().build_flux_model()
        # Asymmetric mesh and distinct x/y/z values expose axis swaps.
        shape = [5, 3, 7]
        summary["mesh_shape_xyz"] = shape
        lower = np.array(summary["mesh_lower_xyz_cm"])
        volume = np.prod((summary["mesh_upper_xyz_cm"] - lower) / shape)
        scale = summary["source_neutrons_per_s"] / volume
        mesh = model.tallies[0].find_filter(openmc.MeshFilter).mesh
        mesh.dimension = shape
        total = np.arange(np.prod(shape), dtype=float)
        bins = np.zeros((len(total), len(summary["energy_edges_eV"]) - 1))
        bins[:, 1] = total * 0.25
        bins[:, -3] = total * 0.75
        tallies = {}
        for tally, mean, error in zip(model.tallies, [total, bins], [0.1, 0.2]):
            tally.nuclides = ["total"]
            data = mean.reshape(-1, 1, 1)
            results = {"mean": data, "std_dev": error * data}
            tally.get_values = lambda value, results=results: results[value]
            tallies[tally.name] = tally
        sp = Mock()
        sp.get_tally.side_effect = lambda name: tallies[name]
        self.path.mkdir()
        (self.path / "inputs.json").write_text(json.dumps(summary))
        with patch("openmc.StatePoint") as statepoint:
            statepoint.return_value.__enter__.return_value = sp
            self.command("--analyze-only")
        with np.load(self.path / "flux.npz") as arrays:
            expected = total.reshape(shape, order="F") * scale
            np.testing.assert_allclose(arrays["flux"], expected)
            np.testing.assert_allclose(arrays["flux_std_err"], 0.1 * expected)
            np.testing.assert_allclose(arrays["spectrum"][..., 1], 0.25 * expected)
            np.testing.assert_allclose(arrays["spectrum_std_err"][..., -3], 0.15 * expected)
        self.assertEqual(len(list(self.path.glob("*.png"))), 7)
        bins[1, 1] += 1
        with self.assertRaisesRegex(ValueError, "do not sum"):
            c_flux.read_flux(sp, summary)


if __name__ == "__main__":
    unittest.main()
