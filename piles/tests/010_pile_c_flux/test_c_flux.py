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
import pileC06
from openmc.deplete import Chain, Nuclide
from python import c_flux, c_activation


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
        self.assertEqual(xml.findall("tallies/mesh")[1].findtext("dimension"), "24 24 24")
        mesh = xml.find("tallies/mesh")
        self.assertEqual(mesh.findtext("dimension"), "40 40 40")
        for key, expected in [("lower_left", [-10, -25.4, -25.4]),
                              ("upper_right", [40.8, 25.4, 25.4])]:
            np.testing.assert_allclose(np.fromstring(mesh.findtext(key), sep=" "), expected)
        filters = {f.get("id"): f for f in xml.findall("tallies/filter")}
        tallies = xml.findall("tallies/tally")
        self.assertEqual([t.get("name") for t in tallies], [
            "C05 total neutron flux", "C05 neutron flux by energy",
            c_activation.ACTIVATION])
        self.assertEqual(tallies[2].findtext("scores").split(), c_activation.REACTIONS)
        self.assertEqual(tallies[2].findtext("nuclides").split(), ["C12", "C13", "F19", "U235", "U238"])
        for i, tally in enumerate(tallies[:2]):
            self.assertEqual(tally.findtext("scores"), "flux")
            self.assertEqual(tally.findtext("estimator"), "tracklength")
            selected = [filters[k] for k in tally.findtext("filters").split()]
            self.assertEqual([f.get("type") for f in selected], ["mesh", "particle", "energy"][:2 + i % 2])
            self.assertEqual(selected[1].findtext("bins"), "neutron")
            self.assertEqual(selected[0].findtext("bins"), mesh.get("id"))
            if i % 2:
                edges = np.fromstring(selected[2].findtext("bins"), sep=" ")
                key = "energy_edges_eV"
                np.testing.assert_allclose(edges, summary[key])
                self.assertTrue(np.all(np.diff(edges) > 0))
                required = c_flux.GROUP_EDGES + [14.05e6]
                self.assertTrue(set(required).issubset(edges))
        (self.path / "statepoint.100.h5").touch()
        with patch("sys.stderr", new_callable=io.StringIO) as stderr, self.assertRaises(SystemExit) as error:
            self.command("--export-only")
        self.assertEqual(error.exception.code, 2)
        self.assertIn("Statepoint already", stderr.getvalue())

    def test_half_inch_mesh(self):
        model, summary = pileC05.PileC05().build_flux_model()
        photon = pileC06.PileC06().build_field(summary)
        for tally in [*model.tallies, *photon.tallies]:
            mesh = tally.find_filter(openmc.MeshFilter).mesh
            np.testing.assert_allclose(mesh.width, [1.27] * 3, atol=1e-12, rtol=0)
            self.assertAlmostEqual(np.prod(mesh.width), 1.27**3)
        for key, old in [("mesh_shape_xyz", 51), ("activation_shape_xyz", 36)]:
            with self.assertRaisesRegex(ValueError, "Rebuild C05"):
                pileC06.PileC06().build_field(dict(summary, **{key: [old] * 3}))

    def test_synthetic_analysis(self):
        model, summary = pileC05.PileC05().build_flux_model()
        # Asymmetric mesh and distinct x/y/z values expose axis swaps.
        shape = [7, 9, 11]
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
        activation = model.tallies[-1]
        counts = np.zeros(activation.shape)
        counts[7, 2, 0] = 2.
        activation.get_values = lambda value: counts if value == "mean" else counts * 0.1
        tallies = {activation.name: activation}
        for tally, mean, error in zip(model.tallies[:2], [total, bins], [0.1, 0.2]):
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
        with np.load(self.path / "activation.npz") as archive:
            self.assertEqual(archive["reactions_per_s"][7, 0, 0, 2, 0], 1e9)
            self.assertEqual(archive["std_err_per_s"][7, 0, 0, 2, 0], 1e8)
        self.assertTrue((self.path / "faces.png").is_file())
        air = np.genfromtxt(self.path / "air_flux.csv", delimiter=",", names=True)
        # One x and y layer and two z layers per side fit inside 10 cm.
        self.assertEqual(len(air), 7 * 9 * 11 - 5 * 7 * 7)
        indices = tuple(air[k].astype(int) for k in "ijk")
        i, j, k = indices
        self.assertTrue(np.all((i == 0) | (i == 6) | (j == 0) | (j == 8) | (k < 2) | (k > 8)))
        np.testing.assert_allclose(air["neutron_flux_cm2_s"], expected[indices])
        self.assertTrue(np.isnan(air["neutron_rel_err_pct"][0]))
        np.testing.assert_allclose(air["neutron_rel_err_pct"][1:], 10)
        bins[1, 1] += 1
        with self.assertRaisesRegex(ValueError, "do not sum"):
            c_flux.read_flux(sp, summary)


    def synthetic_case(self):
        # Inventory and yields here are artificial, with a 60 s half-life.
        model, inputs = pileC05.PileC05().build_flux_model()
        self.path.mkdir()
        (self.path / "inputs.json").write_text(json.dumps(inputs))
        activation = model.tallies[-1]
        mesh = activation.find_filter(openmc.MeshFilter).mesh
        du = c_activation.du_mask(mesh, inputs)
        self.assertEqual(du.sum(), 9 * 4**3)
        rates = np.zeros((*mesh.dimension, len(activation.nuclides), len(activation.scores)))
        rates[2, 4, 6, 2, 0] = 8.
        rates[..., 4, -1] = du * 2.
        np.savez(self.path / "activation.npz", nuclides=activation.nuclides,
                 reactions=activation.scores, reactions_per_s=rates)
        names = [*activation.nuclides, "F18", "Th234", "Pa234_m1", "Pa234", "Th231"]
        nuclei = {name: Nuclide(name) for name in names}
        nuclei["F19"].add_reaction("(n,2n)", "F18", 0., 1.)
        nuclei["U238"].add_reaction("fission", None, 0., 1.)
        nuclei["U238"].yield_data = {14e6: {"F18": 0.5}, 0.0253: {"F18": 0.1}}
        for parent, daughter in [("U238", "Th234"), ("Th234", "Pa234_m1"),
                                 ("Pa234_m1", "Pa234"), ("Pa234", None),
                                 ("U235", "Th231"), ("Th231", None), ("F18", None)]:
            nuclei[parent].half_life = 60. if parent == "F18" else 1e24
            nuclei[parent].add_decay_mode("beta-", daughter, 1.)
        nuclei["F18"].sources["photon"] = openmc.stats.Discrete([511000.], [np.log(2.) / 60])
        nuclei["Pa234_m1"].sources["photon"] = openmc.stats.Discrete([1001030.], [1.e-24])
        chain = Chain()
        for n in nuclei.values():
            chain.add_nuclide(n)
        chain_file = self.case / "chain.xml"
        chain.export_to_xml(chain_file)
        return chain_file

    def test_decay_and_export(self):
        chain_file = self.synthetic_case()
        self.assertEqual((pileC06.DECAY_TIMES[0], pileC06.DECAY_TIMES[-1]), (0, 172800))
        self.assertEqual(len(pileC06.DECAY_TIMES), 18)
        path = self.case / "c06"
        for model, summary in pileC06.prepare(self.case, chain_file, pileC06.DECAY_TIMES):
            time = summary["cooling_s"]
            components = summary["component_photons_per_s"]
            if time in (0, 60):
                self.assertAlmostEqual(components["F19 (n,2n)"], 8 * 2 ** (-time / 60))
                self.assertAlmostEqual(components["U238 fission"], 9 * 4**3 * 2 ** (-time / 60))
            if time == 0:
                passive = components["du_passive"]
                self.assertGreater(passive, 0)
                self.assertEqual(np.argmax(model.settings.source[0].space.strengths),
                                 np.ravel_multi_index((2, 4, 6), (24,) * 3, order="F"))
            self.assertEqual(components["du_passive"], passive)
            self.assertAlmostEqual(sum(s.strength for s in model.settings.source), 1.)
            self.assertTrue(all(s.particle == "photon" for s in model.settings.source))
        with patch.object(sys, "argv", ["pileC06.py", "--case-dir", str(self.case), "--chain-file",
                                       str(chain_file), "--export-only"]):
            pileC06.main()
        self.assertEqual(len(list(path.glob("t+*/model.xml"))), 18)
        final = json.loads((path / "t+172800s/inputs.json").read_text())
        self.assertAlmostEqual(final["source_photons_per_s"], passive)
        xml = ET.parse(path / "t+000000s/model.xml")
        self.assertEqual(xml.findtext("settings/photon_transport"), "true")
        self.assertEqual(xml.findtext("settings/use_decay_photons"), "false")
        self.assertEqual(float(xml.findtext("settings/cutoff/energy_photon")), 1000.)
        self.assertEqual(xml.findtext("settings/mesh/dimension"), "24 24 24")
        self.assertEqual(xml.findtext("tallies/mesh/dimension"), "40 40 40")
        self.assertEqual(len(xml.findall("settings/source")), 3)
        self.assertEqual(len(xml.findall("tallies/tally")), 2)
        self.assertEqual(xml.find("tallies/filter[@type='particle']").findtext("bins"), "photon")

    def test_single_time_and_protection(self):
        chain_file = self.synthetic_case()
        args = ["pileC06.py", "--case-dir", str(self.case), "--time-s", "0",
                "--chain-file", str(chain_file), "--export-only"]
        with patch.object(sys, "argv", args):
            pileC06.main()
            root = self.case / "c06"
            self.assertEqual([p.name for p in root.iterdir()], ["t+000000s"])
            inputs = root / "t+000000s/inputs.json"
            before = inputs.read_bytes()
            (inputs.parent / "statepoint.100.h5").touch()
            with patch("sys.stderr", new_callable=io.StringIO) as stderr, self.assertRaises(SystemExit):
                pileC06.main()
            self.assertIn("Protected C06 results", stderr.getvalue())
            self.assertEqual(before, inputs.read_bytes())

    def test_cooling_summary(self):
        chain_file = self.synthetic_case()
        times = (0, 60, 172800)
        root = self.case / "c06"
        for model, summary in pileC06.prepare(self.case, chain_file, times):
            path = pileC06.step_path(root, summary["cooling_s"])
            path.mkdir(parents=True)
            mesh = model.tallies[0].find_filter(openmc.MeshFilter).mesh
            mesh.dimension = summary["mesh_shape_xyz"] = [7, 9, 11]
            (path / "inputs.json").write_text(json.dumps(summary))
            sp = Mock()
            tallies = {}
            for tally in model.tallies:
                tally.nuclides = ["total"]
                n = np.prod(mesh.dimension)
                groups = len(c_flux.PHOTON_EDGES_EV) - 1 if len(tally.filters) == 3 else 1
                data = np.zeros((n, groups))
                peak = np.searchsorted(c_flux.PHOTON_EDGES_EV, 511000.) - 1
                data[:, 0 if groups == 1 else peak] = np.arange(n) + 1
                tally.get_values = lambda value, data=data: data if value == "mean" else 0.1 * data
                tallies[tally.name] = tally
            sp.get_tally.side_effect = lambda name: tallies[name]
            if summary["cooling_s"] == 0:
                with patch("openmc.StatePoint") as statepoint:
                    statepoint.return_value.__enter__.return_value = sp
                    pileC06.analyze_step(path, summary)
                air = np.genfromtxt(path / "air_flux.csv", delimiter=",", names=True)
                np.testing.assert_allclose(air["511keV_cm2_s"], air["photon_flux_cm2_s"])
                self.assertTrue((path / "511keV.png").is_file())
                self.assertTrue((path / "1001keV.png").is_file())
            else:
                arrays = c_flux.read_flux(sp, summary, "photon")
                np.savez(path / "flux.npz", **arrays)
            with np.load(path / "flux.npz") as saved:
                self.assertAlmostEqual(saved["flux"][0, 0, 0], summary["source_photons_per_s"] / np.prod(mesh.width))
        pileC06.summarize(root, times)
        self.assertTrue((root / "cooling.gif").is_file())
        self.assertEqual(len((root / "cooling.csv").read_text().splitlines()), 1 + 6 * len(times))


if __name__ == "__main__":
    unittest.main()
