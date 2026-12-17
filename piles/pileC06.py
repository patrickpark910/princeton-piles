"""Transport decay photons from C05 activation and passive DU at C03 cooling times."""

import csv
import hashlib
import json

import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter
from matplotlib.colors import LogNorm
import numpy as np
import openmc
from openmc.deplete import Chain

from python.c_activation import PITCH_CM, photon_sources, source_components
from python.c_flux import (PHOTON_EDGES_EV, field_tallies, photon_bands, read_flux,
                           save_maps, write_air_flux)
from python.c_gamma import DECAY_TIMES, DU_CODE, IR_TIME, MODE, PLATE_CM, STANDOFF_CM, case_parser
from python.parameters import N_CYCLES, N_PARTICLES, A03_FISSION_YIELD_EV
from python.pile_c import PileC


class PileC06(PileC):
    pile_code = "c06"

    def build_field(self, inputs):
        model, summary = self.build(STANDOFF_CM, N_PARTICLES, N_CYCLES, DU_CODE, MODE,
                                    plate_cm=PLATE_CM)
        for key in ("du_code", "cube_centers_xyz_cm", "cube_edge_cm", "excalibur_mode",
                    "standoff_cm", "width_cm", "height_cm", "depth_cm", "temperature_K",
                    "du_density_g_cm3", "ptfe_density_g_cm3", "u235_wt_percent"):
            if summary[key] != inputs[key]:
                raise ValueError(f"C05 and C06 disagree on {key}")
        mesh = openmc.RegularMesh()
        mesh.lower_left = inputs["mesh_lower_xyz_cm"]
        mesh.upper_right = inputs["mesh_upper_xyz_cm"]
        mesh.dimension = inputs["mesh_shape_xyz"]
        size = np.array([summary[k + "_cm"] for k in ("depth", "width", "height")])
        if (not np.allclose(mesh.width, PITCH_CM) or
                not np.allclose(size / inputs["activation_shape_xyz"], PITCH_CM)):
            raise ValueError(f"Rebuild C05 with {PITCH_CM} cm field and activation meshes")
        model.tallies = field_tallies(mesh, openmc.ParticleFilter(["photon"]), PHOTON_EDGES_EV)
        model.settings.statepoint = {"batches": [N_CYCLES]}
        # Remove the generator before installing the distributed decay sources.
        model.settings.source = []
        return model


def prepare(case, chain_file, times):
    path = case / "c05"
    inputs = json.loads((path / "inputs.json").read_text())
    archive = path / "activation.npz"
    if "activation_shape_xyz" not in inputs or not archive.is_file():
        raise ValueError("C06 requires a completed spatial C05 run and activation.npz")
    pile = PileC06()
    model = pile.build_field(inputs)
    with np.load(archive) as rates:
        mesh, components = source_components(Chain.from_xml(chain_file), pile, inputs, rates, times)
    summary = dict(inputs, cycles=N_CYCLES, photons_per_batch=N_PARTICLES,
                   irradiation_s=IR_TIME, fission_yield_energy_eV=A03_FISSION_YIELD_EV,
                   photon_energy_edges_eV=PHOTON_EDGES_EV.tolist(), photon_cutoff_eV=1000.,
                   chain_sha256=hashlib.sha256(chain_file.read_bytes()).hexdigest(),
                   activation_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                   photon_cross_sections=str(model.materials.cross_sections))
    for index, time in enumerate(times):
        sources, strengths = photon_sources(mesh, components, index)
        model.settings.source = sources
        yield model, dict(summary, cooling_s=time, component_photons_per_s=strengths,
                          source_photons_per_s=sum(strengths.values()))


def step_path(root, time):
    return root / f"t+{time:06d}s"


def analyze_step(path, summary):
    with openmc.StatePoint(path / f"statepoint.{summary['cycles']}.h5", autolink=False) as sp:
        arrays = read_flux(sp, summary, "photon")
    save_maps(path, summary, arrays, "photon")
    write_air_flux(path / "air_flux.csv", summary, arrays, "photon")


def summarize(root, times):
    """Compare fixed locations through time, using one color scale for all frames."""
    frames, rows = [], []
    reference = None
    for time in times:
        path = step_path(root, time)
        summary = json.loads((path / "inputs.json").read_text())
        if summary["cooling_s"] != time:
            raise ValueError(f"Wrong time in {path}")
        common = {k: v for k, v in summary.items()
                  if k not in ("cooling_s", "component_photons_per_s", "source_photons_per_s")}
        if reference is not None and common != reference:
            raise ValueError("C06 inputs differ across cooling times")
        reference = common
        with np.load(path / "flux.npz") as data:
            flux, err = data["flux"], data["flux_std_err"]
            edges = [data[f"{axis}_edges_cm"] for axis in "xyz"]
            centers = [(e[:-1] + e[1:]) / 2 for e in edges]
            bands = dict(photon_bands(data["spectrum"], data["energy_edges_eV"]))
            midpoint = np.array(flux.shape) // 2
            midpoint[0] = np.argmin(abs(centers[0] - summary["depth_cm"] / 2))
            plane_z = centers[2][midpoint[2]]
            frames.append(flux[:, :, midpoint[2]].T)
            for axis, key in enumerate(("depth_cm", "width_cm", "height_cm")):
                for sign in (-1, 1):
                    target = (summary[key] / 2 if axis == 0 else 0.) + sign * (summary[key] / 2 + 5)
                    index = midpoint.copy()
                    index[axis] = np.argmin(abs(centers[axis] - target))
                    coords = [c[i] for c, i in zip(centers, index)]
                    face = ("-" if sign < 0 else "+") + "xyz"[axis]
                    voxel = tuple(index)
                    rows.append((time, face, *coords, flux[voxel], err[voxel],
                                 *(values[voxel] for values in bands.values())))
    with (root / "cooling.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["cooling_s", "face", "x_cm", "y_cm", "z_cm", "photons_cm2_s", "std_err_cm2_s",
                         *(f"{name}_cm2_s" for name in bands)])
        writer.writerows(rows)
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for i in range(6):
        values = rows[i::6]
        ax.errorbar(times, [r[5] for r in values], yerr=[r[6] for r in values],
                    label=values[0][1], marker=".", capsize=2)
    ax.set_xscale("symlog", linthresh=10)
    ax.set(xlabel="Cooling time (s)", ylabel="Photon flux (photons/cm²/s)",
           title="Beam-off flux near face centers · 5 cm clearance")
    ax.legend(ncol=3)
    fig.savefig(root / "cooling.png", dpi=160)
    plt.close(fig)

    values = np.asarray(frames)
    positive = values[values > 0]
    if not positive.size:
        raise ValueError("No photons scored in the central plane")
    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    image = ax.pcolormesh(*edges[:2], frames[0], norm=LogNorm(positive.min(), positive.max()))
    ax.set(xlabel="x (cm)", ylabel="y (cm)", aspect="equal")
    fig.colorbar(image, ax=ax, label="Photons/cm²/s")
    writer = PillowWriter(fps=1)
    with writer.saving(fig, root / "cooling.gif", dpi=120):
        for time, frame in zip(times, frames):
            ax.set_title(f"Beam-off photon flux · z = {plane_z:.3f} cm · +{time:,} s")
            image.set_array(frame)
            writer.grab_frame()
    plt.close(fig)


def main():
    parser = case_parser(__doc__)
    parser.add_argument("--time-s", type=int, choices=DECAY_TIMES, help="Only one cooling time.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--export-only", action="store_true", help="Write inputs without transport.")
    modes.add_argument("--analyze-only", action="store_true", help="Read saved photon statepoints.")
    modes.add_argument("--summarize-only", action="store_true", help="Combine all processed time steps.")
    args = parser.parse_args()
    case = args.case_dir.resolve()
    root = case / "c06"
    if args.summarize_only:
        if args.time_s is not None:
            parser.error("--summarize-only requires the entire schedule")
        summarize(root, DECAY_TIMES)
        return
    times = DECAY_TIMES if args.time_s is None else (args.time_s,)
    if args.analyze_only:
        for time in times:
            path = step_path(root, time)
            analyze_step(path, json.loads((path / "inputs.json").read_text()))
    else:
        for model, summary in prepare(case, args.chain_file, times):
            path = step_path(root, summary["cooling_s"])
            path.mkdir(parents=True, exist_ok=True)
            inputs = path / "inputs.json"
            print(f"C06 +{summary['cooling_s']} s: {summary['source_photons_per_s']:.6g} photons/s")
            if any(path.glob("statepoint.*.h5")):
                if args.export_only or not inputs.exists() or json.loads(inputs.read_text()) != summary:
                    parser.error(f"Protected C06 results in {path}. Use a fresh case directory.")
                print(f"Reusing {path}")
            else:
                inputs.write_text(json.dumps(summary, indent=2) + "\n")
                if args.export_only:
                    model.export_to_model_xml(path / "model.xml")
                    continue
                model.run(cwd=path)
            analyze_step(path, summary)
    if not args.export_only and args.time_s is None:
        summarize(root, times)


if __name__ == "__main__":
    main()
