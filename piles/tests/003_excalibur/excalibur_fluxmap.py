#!/usr/bin/env python3
"""
TEST 003 - Excalibur Neutron Flux Map

Run `python excalibur_fluxmap.py [options]`.
    -r, --run [MODE ...]    Run transport and generate flux plots (default).
    -p, --plot [MODE ...]   Generate geometry plans and elevations.
    -np, --n_particles N  Particles per cycle (default: 1e6, accepts 1e5).
    -nc, --n_cycles N     Number of cycles (default: 100).
Both options default to coll1 and coll2. List modes to set the order,
for example `--run coll2 coll1`. Use `-p -r` for both workflows.
Run files and geometry plots go under outputs/<mode>_<particles>x<cycles>/,
for example outputs/coll2_1e5x100/.
The runner removes intermediate statepoints after a successful run.

Neutron flux in a box mesh along the beam axis (+x), starting at the target spot at the origin
(the midpoint of Excalibur), for both collimator geometries from the shared model:
    coll1   original collimator: 17.5 deg slit through the steel and bpoly, 2 in (5.08 cm) tall
    coll2   5.08 cm steel slit, with the polyethylene slit extended downward to 8.00 cm tall
and plots of the neutron flux and the median neutron energy in each voxel.

The box is a RegularMesh of 1 cm cubes:
    x    0 to 200 cm    (through the collimator and mouth, then room air)
    y    -20 to +20 cm
    z    -20 to +20 cm
Each voxel gets the neutron flux in one catch-all group from 1e-5 eV to 1 keV, then 86 log-uniform
groups from 1 keV to 20 MeV (~20 per decade).
"""

import argparse
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import openmc

from excalibur_postprocess import (
    E_MAX, E_MIN, MODES, OUTPUTS, VOXEL, X_MAX, Y_HALF, Z_HALF, plot_statepoints,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # piles/
from python.excalibur import excalibur_geometry, excalibur_materials, excalibur_source
from python.utilities import remove_intermediate_statepoints, set_xs_path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repo root
from plotstyle import C


E_FLOOR  = 1e-5    # [eV] Bottom of the catch-all group
N_GROUPS = 86      # Log-uniform groups: log10(E_MAX/E_MIN) = 4.30 decades x 20 per decade
SAVE_SP_EVERY = 5  # [batches] Interval between intermediate statepoints
DEFAULT_PARTICLES = 1_000_000
DEFAULT_CYCLES = 100


def positive_count(value):
    """Read a positive whole number in decimal or scientific notation."""
    try:
        count = Decimal(value)
    except InvalidOperation as error:
        raise argparse.ArgumentTypeError("expected a positive whole number") from error
    if not count.is_finite() or count <= 0 or count != count.to_integral_value():
        raise argparse.ArgumentTypeError("expected a positive whole number")
    return int(count)


def build_model(mode, n_particles=DEFAULT_PARTICLES, n_cycles=DEFAULT_CYCLES):
    """Build the empty facility and the geometry plots from the shared model."""
    materials = excalibur_materials()
    cells, _, boundary = excalibur_geometry(materials, mode=mode, downstream_clearance=180.0)
    geometry = openmc.Geometry(openmc.Universe(cells=list(cells.values())))

    settings = openmc.Settings()
    settings.photon_transport = False
    settings.temperature = {"default": 294}
    settings.run_mode = "fixed source"
    settings.batches = n_cycles
    settings.particles = n_particles
    settings.source = excalibur_source()

    colors = {
        materials["air"]: "lightyellow",
        materials["steel"]: "slategray",
        materials["bpoly"]: "mediumseagreen",
        materials["ss304"]: "steelblue",
    }

    bounds = (-boundary).bounding_box
    center = bounds.center
    span = 1.04 * bounds.width  # Leave a 2% margin on each side.
    plots = openmc.Plots()
    for name, basis, transverse_axis, slice_axis in (
        ("elevation", "xz", 2, 1),
        ("plan", "xy", 1, 2),
    ):
        origin = center.copy()
        origin[slice_axis] = 0.0  # Keep each slice on the beam axis.
        plot = openmc.SlicePlot()
        plot.filename = f"plot_{name}_{mode}"
        plot.basis = basis
        plot.origin = origin
        plot.width = (span[0], span[transverse_axis])
        plot.pixels = tuple(round(5 * width) for width in plot.width)
        plot.color_by = "material"
        plot.colors = colors
        plots.append(plot)

    return openmc.Model(
        geometry=geometry, materials=openmc.Materials(materials.values()),
        settings=settings, plots=plots,
    )


def add_flux_tally(model):
    """Score energy-resolved neutron flux on the beam box mesh."""
    mesh = openmc.RegularMesh(name="Excalibur beam box")
    mesh.lower_left = (0., -Y_HALF, -Z_HALF)
    mesh.upper_right = (X_MAX, Y_HALF, Z_HALF)
    mesh.dimension = (round(X_MAX / VOXEL), round(2 * Y_HALF / VOXEL), round(2 * Z_HALF / VOXEL))

    tally = openmc.Tally(name="flux map")
    tally.filters = [
        openmc.MeshFilter(mesh),
        openmc.ParticleFilter(["neutron"]),
        openmc.EnergyFilter(np.r_[E_FLOOR, np.geomspace(E_MIN, E_MAX, N_GROUPS + 1)]),
    ]
    tally.scores = ["flux"]
    model.tallies = openmc.Tallies([tally])


def run_transport(model, run_dir):
    """Run OpenMC unless the final statepoint already exists."""
    batches = model.settings.batches
    statepoint = run_dir / f"statepoint.{batches}.h5"
    if statepoint.is_file():
        print(f"{C.Y}Comment.{C.X} Reusing {statepoint}")
        return statepoint

    model.materials.cross_sections = Path(set_xs_path()).resolve()
    intermediate_batches = range(SAVE_SP_EVERY, batches, SAVE_SP_EVERY)
    model.settings.statepoint = {"batches": [*intermediate_batches, batches]}
    model.settings.output = {"tallies": False}  # Avoid a multi-GB tallies.out.
    run_dir.mkdir(parents=True, exist_ok=True)
    model.run(cwd=run_dir)
    remove_intermediate_statepoints(run_dir, batches)
    return statepoint


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("-p", "--plot", nargs="*", choices=MODES, metavar="MODE",
                        help="generate geometry plots for the listed modes (default: coll1 coll2)")
    parser.add_argument("-r", "--run", nargs="*", choices=MODES, metavar="MODE",
                        help="run or reuse transport and plot flux for the listed modes (default: coll1 coll2)")
    parser.add_argument("-np", "--n_particles", type=positive_count, default=DEFAULT_PARTICLES,
                        help="particles per cycle, accepts scientific notation (default: 1e6)")
    parser.add_argument("-nc", "--n_cycles", type=positive_count, default=DEFAULT_CYCLES,
                        help="number of cycles (default: 100)")
    args = parser.parse_args()
    particle_label = format(Decimal(args.n_particles).normalize(), "e").replace("e+", "e")
    run_size = f"{particle_label}x{args.n_cycles}"

    if args.plot is not None:
        for mode in args.plot or MODES:
            openmc.reset_auto_ids()
            run_dir = OUTPUTS / f"{mode}_{run_size}"
            run_dir.mkdir(parents=True, exist_ok=True)
            # Keep the plot input separate from the transport model.xml.
            with TemporaryDirectory() as temp_dir:
                model = build_model(mode, args.n_particles, args.n_cycles)
                model.plot_geometry(cwd=run_dir, path=Path(temp_dir) / "geometry.xml")

    if args.run is not None or args.plot is None:
        statepoints = {}
        for mode in args.run or MODES:
            openmc.reset_auto_ids()
            model = build_model(mode, args.n_particles, args.n_cycles)
            add_flux_tally(model)
            statepoints[mode] = run_transport(model, OUTPUTS / f"{mode}_{run_size}")

        plot_statepoints(statepoints)


if __name__ == "__main__":
    main()
