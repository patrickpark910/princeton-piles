"""Sweep Pile B face dimensions with depleted-uranium cubes in PTFE."""

import argparse
import csv
from itertools import permutations, product
import json
import math
from pathlib import Path

import numpy as np
import openmc

from python.geometries import Geometry
from python.materials import Material
from python.parameters import DIR_OPENMC, DT_SOURCE_RATE, N_CYCLES, N_PARTICLES
from python.settings import Settings
from python.utilities import lattice_coords, remove_intermediate_statepoints, set_xs_path


STANDOFFS = (2, 4, 6, 8, 10, 12)
WIDTHS = tuple(range(20, 47, 2))
HEIGHTS = tuple(range(10, 37, 2))
PTFE_LITERS = 20.0
PTFE_DENSITY_G_CM3 = 2.20
FLIBE_REFERENCE_DENSITY_G_CM3 = 1.97
DU_COUNT = 9
DU_EDGE_CM = 5.08
DU_DENSITY_G_CM3 = 19.05
U235_WEIGHT_FRACTION = 0.002
U238_WEIGHT_FRACTION = 1.0 - U235_WEIGHT_FRACTION
FISSION_TALLY = "U-238 fission"

# Fully occupied rectangular grids, ordered for reproducible ties.
GRID_SHAPES = {
    8: sorted(set(permutations((1, 1, 8))) | set(permutations((1, 2, 4))) | {(2, 2, 2)}),
    9: sorted(set(permutations((1, 3, 3))) | set(permutations((1, 1, 9)))),
}


class PileB02(Material, Geometry, Settings):
    pile_code = "b02"
    excalibur_mode = "coll"
    temp_k = 294

    def build_materials(self):
        self.m_breeder = openmc.Material(name="Teflon (PTFE)", temperature=self.temp_k)
        self.m_breeder.set_density("g/cm3", PTFE_DENSITY_G_CM3)
        self.m_breeder.add_elements_from_formula("C2F4", "ao")

        self.m_du = openmc.Material(name="Depleted uranium metal", temperature=self.temp_k)
        self.m_du.set_density("g/cm3", DU_DENSITY_G_CM3)
        self.m_du.add_nuclide("U235", U235_WEIGHT_FRACTION, "wo")
        self.m_du.add_nuclide("U238", U238_WEIGHT_FRACTION, "wo")

        self.materials = openmc.Materials([self.m_breeder, self.m_du])
        self._build_excalibur_materials()

    def build(self, standoff_cm, width_cm, height_cm, neutrons, cycles, du_count=DU_COUNT):
        self.n_particles = neutrons
        self.n_cycles = cycles
        self.target_dist = 60.96 + standoff_cm
        self.build_materials()
        self.materials.cross_sections = set_xs_path()

        du_volume_cm3 = du_count * DU_EDGE_CM**3
        u238_kg = du_volume_cm3 * self.m_du.get_mass_density("U238") / 1000
        ptfe_mass_kg = PTFE_LITERS * PTFE_DENSITY_G_CM3
        loading = u238_kg / (PTFE_LITERS / 1000)
        flibe_loading = u238_kg / ptfe_mass_kg * (1000 * FLIBE_REFERENCE_DENSITY_G_CM3)
        pile_volume_cm3 = 1000 * PTFE_LITERS + du_volume_cm3
        depth_cm = pile_volume_cm3 / (width_cm * height_cm)

        boundary = openmc.model.RectangularParallelepiped(
            0, depth_cm, -width_cm / 2, width_cm / 2, -height_cm / 2, height_cm / 2
        )
        self.pile_cell = openmc.Cell(name="Pile B02", region=-boundary)
        self.environment_cells = {}
        self._build_excalibur_geometry()
        lower, upper = self.pile_cell.region.bounding_box
        room_lower, room_upper = (-self.room_boundary).bounding_box
        if np.any(lower < room_lower + 10) or np.any(upper > room_upper - 10):
            raise ValueError("The pile does not fit inside the concrete enclosure.")

        shape, centers = cube_layout(lower, upper, du_count)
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

        self.build_settings()
        fission = openmc.Tally(name=FISSION_TALLY)
        fission.filters = [openmc.MaterialFilter(self.m_du), openmc.ParticleFilter(["neutron"])]
        fission.nuclides = ["U238"]
        fission.scores = ["fission"]

        summary = {
            "standoff_cm": standoff_cm,
            "source_to_face_cm": self.target_dist,
            "width_cm": width_cm,
            "height_cm": height_cm,
            "depth_cm": depth_cm,
            "neutrons": neutrons,
            "cycles": cycles,
            "cross_sections": str(self.materials.cross_sections),
            "temperature_K": self.temp_k,
            "source_neutrons_per_s": DT_SOURCE_RATE,
            "cube_count": du_count,
            "cube_edge_cm": DU_EDGE_CM,
            "du_density_g_cm3": DU_DENSITY_G_CM3,
            "u235_wt_percent": 100 * U235_WEIGHT_FRACTION,
            "cube_grid_shape_xyz": list(shape),
            "cube_centers_xyz_cm": centers,
            "u238_kg": u238_kg,
            "pile_volume_liters": pile_volume_cm3 / 1000,
            "ptfe_liters": PTFE_LITERS,
            "ptfe_density_g_cm3": PTFE_DENSITY_G_CM3,
            "ptfe_mass_kg": ptfe_mass_kg,
            "loading_kg_u238_per_m3_ptfe": loading,
            "flibe_reference_density_g_cm3": FLIBE_REFERENCE_DENSITY_G_CM3,
            "loading_kg_u238_per_m3_flibe_equivalent": flibe_loading,
        }
        return openmc.Model(geometry, self.materials, self.settings, openmc.Tallies([fission])), summary


def cube_layout(lower, upper, du_count=DU_COUNT):
    """Center a fully occupied grid with the smallest ratio of axis pitches."""
    lengths = upper - lower
    candidates = []
    for shape in GRID_SHAPES[du_count]:
        pitch = lengths / shape
        if np.all(pitch >= DU_EDGE_CM):
            candidates.append((pitch.max() / pitch.min(), shape))
    if not candidates:
        raise ValueError(f"The pile dimensions cannot fit a rectangular grid of {du_count} DU cubes.")
    _, shape = min(candidates)
    centers = [list(map(float, point)) for point in lattice_coords(lower, shape, lengths / shape)]
    return shape, centers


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


def run_case(standoff_cm, width_cm, height_cm, neutrons, cycles, output_dir, du_count=DU_COUNT):
    model, summary = PileB02().build(standoff_cm, width_cm, height_cm, neutrons, cycles, du_count)
    particles = model.settings.particles
    particle_label = f"{particles:.0e}".replace("e+0", "e").replace("e+", "e")
    if int(float(particle_label)) != particles:
        particle_label = str(particles)
    width = str(width_cm).removesuffix(".0")
    height = str(height_cm).removesuffix(".0")
    dimensions = f"{width}x{height}x{summary['depth_cm']:.0f}"
    standoff = str(standoff_cm).removesuffix(".0").zfill(2)
    loading = summary["loading_kg_u238_per_m3_ptfe"]
    folder_name = (
        f"b02_teflon_{summary['temperature_K']:g}K_U238_{loading:.3f}kgm3_"
        f"s{standoff}cm_{dimensions}cm_{particle_label}x{cycles}"
    )
    case_dir = output_dir / folder_name
    case_dir.mkdir(parents=True, exist_ok=True)

    print(f"Run directory: {case_dir}", flush=True)
    print(f"Pile depth: {summary['depth_cm']:.8g} cm", flush=True)
    print(f"Achieved loading: {summary['loading_kg_u238_per_m3_ptfe']:.8g} kg U-238/m³ PTFE", flush=True)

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

    return {
        "width_cm": width_cm,
        "height_cm": height_cm,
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
    parser.add_argument("-w", "--width-cm", type=float, nargs="+", default=WIDTHS)
    parser.add_argument("-h", "--height-cm", type=float, nargs="+", default=HEIGHTS)
    parser.add_argument("-np", "--neutrons", type=positive_int, default=N_PARTICLES)
    parser.add_argument("-nc", "--cycles", type=positive_int, default=N_CYCLES)
    parser.add_argument("--du-count", type=int, choices=sorted(GRID_SHAPES), default=DU_COUNT,
                        help="Number of 2-inch DU cubes (default: %(default)s).")
    parser.add_argument("--output-dir", type=Path, default=DIR_OPENMC)
    args = parser.parse_args()

    sweeps = (args.standoff_cm, args.width_cm, args.height_cm)
    for name, values in zip(("standoff", "width", "height"), sweeps):
        minimum = 0 if name == "standoff" else DU_EDGE_CM
        if any(not math.isfinite(value) or value < minimum for value in values):
            parser.error(f"--{name}-cm values must be finite and at least {minimum:g} cm")

    output_dir = args.output_dir.resolve()
    cases = []
    for standoff, width, height in product(*(dict.fromkeys(values) for values in sweeps)):
        try:
            cases.append(run_case(standoff, width, height, args.neutrons, args.cycles, output_dir, args.du_count))
        except ValueError as exc:
            parser.error(f"standoff {standoff:g}, width {width:g}, height {height:g} cm. {exc}")

    cases.sort(key=lambda case: -case["u238_fissions_per_s"])
    ranking_prefix = "b02" if args.du_count == DU_COUNT else f"b02_du{args.du_count}"
    if len(set(args.width_cm)) == 1:
        width = str(args.width_cm[0]).removesuffix(".0")
        ranking_prefix += f"_w{width}"
    ranking = output_dir / f"{ranking_prefix}_ranking.csv"
    with ranking.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["rank", *cases[0]])
        writer.writeheader()
        for rank, case in enumerate(cases, start=1):
            writer.writerow({"rank": rank, **case})

    best = cases[0]
    print(
        f"Highest estimated rate: {best['width_cm']:g} × {best['height_cm']:g} cm face, "
        f"{best['standoff_cm']:g} cm standoff, {best['u238_fissions_per_s']:.6g} ± "
        f"{best['u238_fissions_per_s_std_error']:.6g} U-238 fissions/s (standard error)"
    )
    print(f"Ranking: {ranking}")


if __name__ == "__main__":
    main()
