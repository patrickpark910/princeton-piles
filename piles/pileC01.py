"""Model Pile C01 with one to nine depleted-uranium cubes in PTFE."""

import argparse
import csv
from itertools import product
import json
import math
from pathlib import Path
import re

import numpy as np
import openmc
from PIL import Image

from python.excalibur import excalibur_geometry, excalibur_source
from python.geometries import Geometry
from python.materials import Material
from python.parameters import DIR_OPENMC, DT_SOURCE_RATE, N_CYCLES, N_PARTICLES
from python.settings import Settings
from python.utilities import remove_intermediate_statepoints, set_xs_path


STANDOFFS = [2] # , 4, 6, 8, 10, 12
PTFE_DENSITY  = 2.20
FLIBE_DENSITY = 1.95
DEFAULT_DU_CODE = "9a"
COLLIMATOR_MODES = ("coll1", "coll2")
DU_EDGE_CM = 5.08
GRID_SIZE = 5
GRID_SPAN_CM = GRID_SIZE * DU_EDGE_CM
PILE_EDGE_CM = 29.4
BORDER_CM = (PILE_EDGE_CM - GRID_SPAN_CM) / 2
LAYOUT_PATH = Path(__file__).with_name("pileC01_layouts.txt")
DU_DENSITY = 18.90
U235_WEIGHT_FRACTION = 0.002
U238_WEIGHT_FRACTION = 1.0 - U235_WEIGHT_FRACTION
FISSION_TALLY = "U-238 fission"
SPECTRUM_TALLY = "Front face incident neutron spectrum"
ENERGY_EDGES_EV = np.geomspace(1e-5, 20e6, 301)


class PileC01(Material, Geometry, Settings):
    # Shared settings use the B-series selector for the Excalibur source.
    pile_code = "b03"
    temp_k = 294

    def build_materials(self):
        self.m_breeder = openmc.Material(name="Teflon (PTFE)", temperature=self.temp_k)
        self.m_breeder.set_density("g/cm3", PTFE_DENSITY)
        self.m_breeder.add_elements_from_formula("C2F4", "ao")

        self.m_du = openmc.Material(name="Depleted uranium metal", temperature=self.temp_k)
        self.m_du.set_density("g/cm3", DU_DENSITY)
        self.m_du.add_nuclide("U235", U235_WEIGHT_FRACTION, "wo")
        self.m_du.add_nuclide("U238", U238_WEIGHT_FRACTION, "wo")

        self.materials = openmc.Materials([self.m_breeder, self.m_du])
        self._build_excalibur_materials()

    def build(self, standoff_cm, neutrons, cycles, du_code=DEFAULT_DU_CODE, excalibur_mode="coll1"):
        if excalibur_mode not in COLLIMATOR_MODES:
            raise ValueError(f"Unknown Excalibur collimator mode {excalibur_mode!r}.")
        self.excalibur_mode = excalibur_mode
        width_cm = height_cm = depth_cm = PILE_EDGE_CM
        centers = cube_layout(du_code)
        du_count = len(centers)

        self.n_particles = neutrons
        self.n_cycles = cycles
        self.target_dist = 60.96 + standoff_cm
        self.build_materials()
        self.materials.cross_sections = set_xs_path()

        du_volume_cm3 = du_count * DU_EDGE_CM**3
        u238_kg = du_volume_cm3 * self.m_du.get_mass_density("U238") / 1000
        pile_volume_cm3 = width_cm * height_cm * depth_cm
        ptfe_liters = (pile_volume_cm3 - du_volume_cm3) / 1000
        ptfe_mass_kg = ptfe_liters * PTFE_DENSITY
        loading = u238_kg / (ptfe_liters / 1000)
        flibe_loading = u238_kg / ptfe_mass_kg * (1000 * FLIBE_DENSITY)

        boundary = openmc.model.RectangularParallelepiped(
            0, depth_cm, -width_cm / 2, width_cm / 2, -height_cm / 2, height_cm / 2
        )
        self.pile_cell = openmc.Cell(name="Pile C01", region=-boundary)
        self.environment_cells, self.excalibur_mouth, self.room_boundary = excalibur_geometry(
            self._facility_materials, mode=self.excalibur_mode, distance=self.target_dist,
            pile_region=self.pile_cell.region,
        )
        lower, upper = self.pile_cell.region.bounding_box
        room_lower, room_upper = (-self.room_boundary).bounding_box
        if np.any(lower <= room_lower) or np.any(upper >= room_upper):
            raise ValueError("The pile must fit strictly inside the air enclosure's vacuum boundary.")

        half_edge = DU_EDGE_CM / 2
        cubes = []
        for i, (x, y, z) in enumerate(centers, start=1):
            box = openmc.model.RectangularParallelepiped(
                x - half_edge, x + half_edge, y - half_edge, y + half_edge,
                z - half_edge, z + half_edge,
            )
            cubes.append(openmc.Cell(name=f"DU cube {i}", fill=self.m_du, region=-box))
        ptfe = openmc.Cell(
            name="PTFE matrix", fill=self.m_breeder,
            region=-boundary & ~openmc.Union([cube.region for cube in cubes]),
        )
        self.pile_cell.fill = openmc.Universe(cells=[*cubes, ptfe])
        geometry = openmc.Geometry([self.pile_cell, *self.environment_cells.values()])

        self.build_settings(source=excalibur_source((-self.target_dist, 0.0, 0.0)))
        fission = openmc.Tally(name=FISSION_TALLY)
        fission.filters = [openmc.MaterialFilter(self.m_du), openmc.ParticleFilter(["neutron"])]
        fission.nuclides = ["U238"]
        fission.scores = ["fission"]

        # At zero gap the crossing starts in Excalibur, on its mouth surface.
        # The destination cell restricts both scores to neutrons entering the pile.
        front = self.excalibur_mouth if standoff_cm == 0 else boundary.xmin
        spectrum = openmc.Tally(name=SPECTRUM_TALLY)
        spectrum.filters = [
            openmc.SurfaceFilter(front), openmc.CellFilter(self.pile_cell),
            openmc.ParticleFilter(["neutron"]), openmc.EnergyFilter(ENERGY_EDGES_EV),
        ]
        spectrum.scores = ["current", "flux"]

        summary = {
            "excalibur_mode": self.excalibur_mode,
            "standoff_cm": standoff_cm,
            "source_to_face_cm": self.target_dist,
            "air_enclosure_lower_xyz_cm": room_lower.tolist(),
            "air_enclosure_upper_xyz_cm": room_upper.tolist(),
            "width_cm": width_cm,
            "height_cm": height_cm,
            "depth_cm": depth_cm,
            "neutrons": neutrons,
            "cycles": cycles,
            "cross_sections": str(self.materials.cross_sections),
            "temperature_K": self.temp_k,
            "source_neutrons_per_s": DT_SOURCE_RATE,
            "du_code": du_code,
            "cube_count": du_count,
            "cube_edge_cm": DU_EDGE_CM,
            "du_density_g_cm3": DU_DENSITY,
            "u235_wt_percent": 100 * U235_WEIGHT_FRACTION,
            "cube_grid_shape_xyz": [GRID_SIZE] * 3,
            "cube_centers_xyz_cm": centers,
            "border_width_cm": BORDER_CM,
            "border_height_cm": BORDER_CM,
            "border_depth_cm": BORDER_CM,
            "u238_kg": u238_kg,
            "pile_volume_liters": pile_volume_cm3 / 1000,
            "ptfe_liters": ptfe_liters,
            "ptfe_density_g_cm3": PTFE_DENSITY,
            "ptfe_mass_kg": ptfe_mass_kg,
            "loading_kg_u238_per_m3_ptfe": loading,
            "flibe_reference_density_g_cm3": FLIBE_DENSITY,
            "loading_kg_u238_per_m3_flibe_equivalent": flibe_loading,
        }
        plots = self.build_slice_plots(room_lower, room_upper)
        model = openmc.Model(
            geometry, self.materials, self.settings, openmc.Tallies([fission, spectrum]), plots=plots
        )
        return model, summary

    def build_slice_plots(self, lower, upper):
        colors = {
            self.m_du: "darkorange",
            self.m_breeder: "teal",
            self.m_air: "lightyellow",
            self.m_steel: "slategray",
            self.m_bpoly: "mediumseagreen",
            self.m_ss304: "steelblue",
        }
        midpoint = (lower + upper) / 2
        span = upper - lower
        plots = openmc.Plots()
        for name, basis, axis in (("horizontal", "xy", 1), ("vertical", "xz", 2)):
            plot = openmc.SlicePlot()
            plot.filename = name
            plot.basis = basis
            origin = [midpoint[0], 0.0, 0.0]
            origin[axis] = midpoint[axis]
            plot.origin = origin
            plot.width = (span[0], span[axis])
            plot.pixels = tuple(round(8 * width) for width in plot.width)
            plot.color_by = "material"
            plot.colors = colors
            plot.background = "white"
            plots.append(plot)
        return plots


def read_layouts():
    layouts = {}
    for block in re.split(r"\n\s*\n", LAYOUT_PATH.read_text().strip()):
        label, _, matrix = block.partition("=")
        code = label.strip()
        if not re.fullmatch(r"[0-9]+[a-z]*", code) or code in layouts:
            raise ValueError(f"Invalid or duplicate DU code {code!r} in {LAYOUT_PATH}.")
        layouts[code] = matrix
    return layouts


def cube_layout(du_code=DEFAULT_DU_CODE):
    """Locate DU cubes in the centered grid in OpenMC x, y, z order."""
    layouts = read_layouts()
    if du_code not in layouts:
        raise ValueError(f"Unknown DU code {du_code!r} in {LAYOUT_PATH}.")
    layers = [
        [row.split() for row in layer.strip().splitlines()]
        for layer in re.findall(r"\[([^\[\]]+)\]", layouts[du_code])
    ]
    if len(layers) != GRID_SIZE or any(
        len(layer) != GRID_SIZE or any(
            len(row) != GRID_SIZE or any(cell not in ("0", "1") for cell in row)
            for row in layer
        )
        for layer in layers
    ):
        raise ValueError(f"Layout {du_code} must be a {GRID_SIZE}×{GRID_SIZE}×{GRID_SIZE} binary grid.")

    x0 = BORDER_CM
    y0 = z0 = -GRID_SPAN_CM / 2
    # Test 008 places column zero at the beam, row zero at +y, and layer zero at the bottom.
    centers = [
        [x0 + (column + 0.5) * DU_EDGE_CM,
         y0 + (GRID_SIZE - row - 0.5) * DU_EDGE_CM,
         z0 + (level + 0.5) * DU_EDGE_CM]
        for level, layer in enumerate(layers)
        for row, cells in enumerate(layer)
        for column, cell in enumerate(cells)
        if cell == "1"
    ]
    if len(centers) != int(re.match(r"\d+", du_code).group()):
        raise ValueError(f"Layout {du_code} contains {len(centers)} DU cubes.")
    return centers


def write_rates(statepoint, output):
    with openmc.StatePoint(statepoint, autolink=False) as sp, output.open("w", newline="") as stream:
        tally = sp.get_tally(name=FISSION_TALLY, nuclides=["U238"], scores=["fission"])
        mean = tally.mean.item()
        error = tally.std_dev.item()
        rate = mean * DT_SOURCE_RATE
        rate_error = error * DT_SOURCE_RATE

        writer = csv.writer(stream)
        writer.writerow([
            "material", "nuclide", "score", "mean_per_source_neutron",
            "std_err_per_source_neutron", "reactions_per_s", "std_err_reactions_per_s",
        ])
        writer.writerow(["DU", "U238", "fission", mean, error, rate, rate_error])

    return rate, rate_error


def write_spectrum(statepoint, output):
    """Export bin-integrated incident rates and face averages with one standard error."""
    with openmc.StatePoint(statepoint, autolink=False) as sp:
        tally = sp.get_tally(name=SPECTRUM_TALLY, scores=["current", "flux"])
        bins = tally.find_filter(openmc.EnergyFilter).bins
        means = tally.get_values(scores=["current", "flux"], value="mean").reshape(-1, 2)
        errors = tally.get_values(scores=["current", "flux"], value="std_dev").reshape(-1, 2)

    area = PILE_EDGE_CM**2
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "energy_low_eV", "energy_high_eV",
            "incident_current_n_per_s", "std_err_current_n_per_s",
            "incident_current_n_per_cm2_s", "std_err_current_n_per_cm2_s",
            "incident_flux_n_per_cm2_s", "std_err_flux_n_per_cm2_s",
        ])
        for (low, high), (current, flux), (dc, df) in zip(
            bins, means * DT_SOURCE_RATE, errors * DT_SOURCE_RATE, strict=True
        ):
            writer.writerow([low, high, current, dc, current / area, dc / area, flux / area, df / area])


def write_slice_plots(model, case_dir):
    plot_dir = case_dir / "plots"
    plot_dir.mkdir(exist_ok=True)
    # Keep plot-mode XML separate from the transport inputs in the case directory.
    settings = openmc.Settings()
    settings.run_mode = "plot"
    plot_model = openmc.Model(
        geometry=model.geometry, materials=model.materials, settings=settings, plots=model.plots
    )
    plot_model.plot_geometry(cwd=plot_dir)

    for plot in model.plots:
        png = plot_dir / f"{plot.filename}.png"
        ppm = png.with_suffix(".ppm")
        if not png.is_file() and ppm.is_file():
            with Image.open(ppm) as image:
                image.save(png)
        if not png.is_file():
            raise FileNotFoundError(f"OpenMC did not write the slice image: {png}")
        print(f"{plot.filename.capitalize()} slice: {png}", flush=True)


def run_case(standoff_cm, neutrons, cycles, output_dir, du_code=DEFAULT_DU_CODE, *,
             excalibur_mode="coll1", plot_only=False):
    model, summary = PileC01().build(standoff_cm, neutrons, cycles, du_code, excalibur_mode)
    particles = model.settings.particles
    particle_label = f"{particles:.0e}".replace("e+0", "e").replace("e+", "e")
    if int(float(particle_label)) != particles:
        particle_label = str(particles)
    standoff = str(standoff_cm).removesuffix(".0").zfill(2)
    loading = summary["loading_kg_u238_per_m3_ptfe"]
    folder_name = (f"c01_ptfe_{summary['temperature_K']:g}K_{loading:.3f}kgm3_{excalibur_mode}_du{du_code}_s{standoff}cm_{particle_label}x{cycles}")
    case_dir = output_dir / folder_name
    case_dir.mkdir(parents=True, exist_ok=True)

    print(f"Run directory: {case_dir}", flush=True)
    print(f"Pile depth: {summary['depth_cm']:.8g} cm", flush=True)
    print(f"Achieved loading: {loading:.8g} kg(u238)/m^3(ptfe)", flush=True)
    write_slice_plots(model, case_dir)
    if plot_only:
        return

    statepoint = case_dir / f"statepoint.{model.settings.batches}.h5"
    if statepoint.is_file():
        print(f"Reusing {statepoint.name}. Skipping OpenMC.", flush=True)
    else:
        (case_dir / "inputs.json").write_text(json.dumps(summary, indent=2) + "\n")
        model.run(cwd=case_dir)
        if not statepoint.is_file():
            raise FileNotFoundError(f"OpenMC finished without writing the final statepoint: {statepoint}")
        remove_intermediate_statepoints(case_dir, model.settings.batches)

    rates = case_dir / "reaction_rates.csv"
    rate, error = write_rates(statepoint, rates)
    print(f"Reaction rates: {rates}")
    spectrum = case_dir / "front_face_spectrum.csv"
    write_spectrum(statepoint, spectrum)
    print(f"Incident neutron spectrum: {spectrum}")

    return {
        "excalibur_mode": excalibur_mode,
        "du_code": du_code,
        "width_cm": PILE_EDGE_CM,
        "height_cm": PILE_EDGE_CM,
        "depth_cm": summary["depth_cm"],
        "standoff_cm": standoff_cm,
        "u238_fissions_per_s": rate,
        "u238_fissions_per_s_std_error": error,
        "case": case_dir.name,
    }


def positive_int(text):
    value = float(text)
    if not value.is_integer() or value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return int(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("-hh", "--help", action="help", help="Show this help message and exit.")
    parser.add_argument("-s", "--standoff-cm", type=float, nargs="+", default=STANDOFFS,
                        help="Gap between the Excalibur mouth and pile face.")
    parser.add_argument("--excalibur-mode", nargs="+", choices=COLLIMATOR_MODES, default=("coll1",),
                        help="One or more Excalibur collimator modes (default: coll1).")
    parser.add_argument("-np", "--neutrons", type=positive_int, default=N_PARTICLES)
    parser.add_argument("-nc", "--cycles", type=positive_int, default=N_CYCLES)
    parser.add_argument("--du-code", "--du-count", nargs="+", choices=read_layouts(),
                        default=(DEFAULT_DU_CODE,),
                        help=f"DU layout codes from {LAYOUT_PATH.name} (default: {DEFAULT_DU_CODE}).")
    parser.add_argument("--plot-only", action="store_true",
                        help="Generate both geometry slices for each case and skip neutron transport.")
    parser.add_argument("--output-dir", type=Path, default=DIR_OPENMC / "c01",
                        help="Root for C01 run directories and rankings (default: outputs/c01 under piles).")
    args = parser.parse_args()

    if any(not math.isfinite(value) or value < 0 for value in args.standoff_cm):
        parser.error("--standoff-cm values must be finite and nonnegative")

    for mode in dict.fromkeys(args.excalibur_mode):
        run_mode(args, mode, parser)


def run_mode(args, mode, parser):
    output_dir = args.output_dir.resolve()
    du_codes = tuple(dict.fromkeys(args.du_code))
    cases = []
    for du_code, standoff in product(du_codes, dict.fromkeys(args.standoff_cm)):
        try:
            result = run_case(
                standoff, args.neutrons, args.cycles, output_dir, du_code,
                excalibur_mode=mode, plot_only=args.plot_only,
            )
        except ValueError as exc:
            parser.error(f"{mode}, DU layout {du_code}, standoff {standoff:g} cm. {exc}")
        if result is not None:
            cases.append(result)

    if args.plot_only:
        return

    cases.sort(key=lambda case: -case["u238_fissions_per_s"])
    ranking_prefix = f"c01_{mode}_du" + "-".join(sorted(du_codes))
    ranking = output_dir / f"{ranking_prefix}_ranking.csv"
    with ranking.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["rank", *cases[0]])
        writer.writeheader()
        for rank, case in enumerate(cases, start=1):
            writer.writerow({"rank": rank, **case})

    best = cases[0]
    print(
        f"Highest estimated rate for {mode}: DU layout {best['du_code']}, "
        f"{best['standoff_cm']:g} cm standoff, {best['u238_fissions_per_s']:.6g} ± "
        f"{best['u238_fissions_per_s_std_error']:.6g} U-238 fissions/s (standard error)"
    )
    print(f"Ranking: {ranking}")


if __name__ == "__main__":
    main()
