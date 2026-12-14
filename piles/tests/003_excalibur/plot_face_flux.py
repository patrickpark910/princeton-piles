"""Plot empty-room neutron flux at candidate pile entrance faces.

Reads the largest completed Test 003 run for each collimator. Each section
interpolates between the two neighboring X voxel centers. Colors show the
transverse mesh and labels show the area-weighted mean over each active cube.
Saves separate collimator figures and a stacked comparison for each flux range.
"""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle

from excalibur_postprocess import E_FAST, MODES, largest_statepoint

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parents[1]))  # piles/
from python.parameters import DT_SOURCE_RATE
from python.plot_depths import INK, save

MOUTH_X_CM = 60.96
STANDOFFS_CM = np.array([2, 10, 20, 30, 40, 50])
CUBE_EDGE_CM = 5.08
PILE_Z_CENTER_CM = {"coll1": 0.0, "coll2": -1.46}
FLUX_NORM = LogNorm(vmin=1e1, vmax=1e5)


@dataclass(frozen=True)
class PileFace:
    width_cubes: int
    height_cubes: int
    width_border_cm: float
    height_border_cm: float
    label: str

    @property
    def cube_edges(self):
        return tuple(
            (np.arange(count + 1) - count / 2) * CUBE_EDGE_CM
            for count in (self.width_cubes, self.height_cubes)
        )

    @property
    def bounds(self):
        return tuple(
            (edges[0] - border, edges[-1] + border)
            for edges, border in zip(self.cube_edges, (self.width_border_cm, self.height_border_cm))
        )


FACES = (
    PileFace(5, 5, 2.0, 2.0, "5 × 5 × 5 cubes\n2 cm border on all sides"),
    PileFace(5, 3, 2.0, 2.0, "5 × 3 cube face\n2 cm border on all sides"),
)


def read_face_flux(path, face_x_cm):
    """Return transverse edges and total and fast flux arrays."""
    with h5py.File(path, "r") as statepoint:
        tallies = statepoint["tallies"]
        tally = next(
            tallies[f"tally {tally_id}"] for tally_id in tallies.attrs["ids"]
            if tallies[f"tally {tally_id}/name"][()] == b"flux map"
        )
        filters = [tallies[f"filters/filter {filter_id}"]
                   for filter_id in tally["filters"][()]]
        if ([item["type"][()] for item in filters] != [b"mesh", b"particle", b"energy"]
                or tally["score_bins"][()].tolist() != [b"flux"]
                or tally["nuclides"][()].tolist() != [b"total"]):
            raise ValueError(f"Unexpected flux map tally in {path}")

        mesh_id = int(filters[0]["bins"][()])
        mesh = tallies[f"meshes/mesh {mesh_id}"]
        nx, ny, nz = mesh["dimension"][()]
        x_edges, y_edges, z_edges = [
            np.linspace(lower, upper, count + 1)
            for lower, upper, count in zip(
                mesh["lower_left"][()], mesh["upper_right"][()], (nx, ny, nz)
            )
        ]
        x_centers = (x_edges[:-1] + x_edges[1:]) / 2
        if np.any((face_x_cm < x_centers[0]) | (face_x_cm > x_centers[-1])):
            raise ValueError(f"A face lies outside the X voxel centers in {path}")
        right = np.clip(np.searchsorted(x_centers, face_x_cm), 1, nx - 1)
        left = right - 1
        fraction = (face_x_cm - x_centers[left]) / (x_centers[right] - x_centers[left])
        first_x, last_x = left.min(), right.max()
        energy_bins = int(filters[2]["n_bins"][()])
        energy_edges = filters[2]["bins"][()]
        # Use the same complete energy groups as the beam-axis plot.
        fast_start = np.searchsorted(energy_edges[:-1], E_FAST)
        results = tally["results"]
        if results.shape != (nx * ny * nz * energy_bins, 1, 2):
            raise ValueError(f"Unexpected flux map dimensions in {path}")

        flux = np.empty((2, len(face_x_cm), nz, ny))
        for z in range(nz):
            for y in range(ny):
                # OpenMC stores energy bins inside each voxel, with X varying fastest.
                offset = (z * ny + y) * nx
                start = (offset + first_x) * energy_bins
                stop = (offset + last_x + 1) * energy_bins
                groups = results[start:stop, 0, 0].reshape(-1, energy_bins)
                track_length = np.stack((groups.sum(axis=1), groups[:, fast_start:].sum(axis=1)))
                flux[:, :, z, y] = ((1 - fraction) * track_length[:, left - first_x]
                                    + fraction * track_length[:, right - first_x])

        voxel_volume = mesh["width"][()].prod()
        flux *= DT_SOURCE_RATE / (tally["n_realizations"][()] * voxel_volume)
    return y_edges, z_edges, flux[0], flux[1]


def format_flux(value):
    if value == 0:
        return "0"
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def overlap_fractions(mesh_edges, target_edges):
    """Return the fraction of each target interval covered by each mesh cell."""
    target_edges = np.asarray(target_edges)
    left = np.maximum(mesh_edges[:-1], target_edges[:-1, None])
    right = np.minimum(mesh_edges[1:], target_edges[1:, None])
    return np.maximum(right - left, 0) / np.diff(target_edges)[:, None]


def draw_cubes(ax, y_cubes, z_cubes, means):
    """Overlay the active cube grid and its area-weighted flux labels."""
    ax.vlines(y_cubes[1:-1], z_cubes[0], z_cubes[-1], color=INK, linewidth=0.45, alpha=0.65)
    ax.hlines(z_cubes[1:-1], y_cubes[0], y_cubes[-1], color=INK, linewidth=0.45, alpha=0.65)
    ax.add_patch(Rectangle(
        (y_cubes[0], z_cubes[0]), np.ptp(y_cubes), np.ptp(z_cubes),
        fill=False, edgecolor=INK, linewidth=0.75,
    ))

    y_centers = (y_cubes[:-1] + y_cubes[1:]) / 2
    z_centers = (z_cubes[:-1] + z_cubes[1:]) / 2
    for (iz, iy), value in np.ndenumerate(means):
        ax.text(
            y_centers[iy], z_centers[iz], format_flux(value),
            ha="center", va="center", fontsize=6, color=INK,
            path_effects=[path_effects.withStroke(linewidth=0.9, foreground="white")],
        )


def plot_faces(fig, mode, y_edges, z_edges, flux, *, fast=False):
    z_center_cm = PILE_Z_CENTER_CM[mode]
    # Express the facility mesh in pile-centered coordinates so the same shift
    # applies to the colors and to the cube and face area averages.
    z_edges = z_edges - z_center_cm
    if any(lower < edges[0] or upper > edges[-1]
           for face in FACES
           for (lower, upper), edges in zip(face.bounds, (y_edges, z_edges))):
        raise ValueError(f"A {mode} face extends beyond the transverse mesh")

    axes = fig.subplots(
        len(FACES), len(STANDOFFS_CM),
        height_ratios=[face.height_cubes * CUBE_EDGE_CM + 2 * face.height_border_cm for face in FACES],
    )
    for row, face in enumerate(FACES):
        y_bounds, z_bounds = face.bounds
        y_cubes, z_cubes = face.cube_edges
        y_cube_weights = overlap_fractions(y_edges, y_cubes)
        z_cube_weights = overlap_fractions(z_edges, z_cubes)
        y_face_weights = overlap_fractions(y_edges, y_bounds)[0]
        z_face_weights = overlap_fractions(z_edges, z_bounds)[0]
        for column, standoff in enumerate(STANDOFFS_CM):
            ax = axes[row, column]
            plane = flux[column]
            colors = ax.pcolormesh(
                y_edges, z_edges, plane, cmap="coolwarm", norm=FLUX_NORM,
                rasterized=True,
            )
            ax.set(
                xlim=y_bounds, ylim=z_bounds,
                aspect="equal", xticks=[], yticks=[],
            )
            means = z_cube_weights @ plane @ y_cube_weights.T
            draw_cubes(ax, y_cubes, z_cubes, means)
            for spine in ax.spines.values():
                spine.set(color=INK, linewidth=0.75)
            mean = z_face_weights @ plane @ y_face_weights
            ax.set_xlabel(f"Face mean {format_flux(mean)} n/cm²/s", color=INK, fontsize=7)
            if row == 0:
                ax.set_title(f"{standoff:g} cm standoff", color=INK)
            if column == 0:
                size = f"{y_bounds[1] - y_bounds[0]:.2f} × {z_bounds[1] - z_bounds[0]:.2f} cm"
                ax.set_ylabel(f"{face.label}\n{size}", color=INK)

    title = f"{mode} · Neutron flux at the pile face in air"
    if fast:
        title += f" (≥ {E_FAST / 1e6:g} MeV)"
    title += f" · Pile center at z = {z_center_cm:g} cm"
    fig.suptitle(title)
    fig.supxlabel('Each cell label is the mean over one 2″ active cube face.', fontsize=8)
    return colors, axes


def add_flux_scale(fig, colors, **placement):
    exponent = int(np.floor(np.log10(DT_SOURCE_RATE)))
    rate = DT_SOURCE_RATE / 10**exponent
    fig.colorbar(
        colors, extend="both",
        label=rf"Neutron flux [n/cm²/s] at {rate:g}×10$^{{{exponent}}}$ n/s",
        **placement,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=SCRIPT_DIR,
                        help="Directory for the PNG and PDF plots")
    args = parser.parse_args()

    try:
        statepoints = {mode: largest_statepoint(mode) for mode in MODES}
    except FileNotFoundError as error:
        parser.error(str(error))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    face_flux = {}
    for mode, path in statepoints.items():
        print(f"Using {path.relative_to(SCRIPT_DIR)}")
        face_flux[mode] = read_face_flux(path, MOUTH_X_CM + STANDOFFS_CM)

    width, height = 2 * len(STANDOFFS_CM) + 0.4, 4.4
    for fast, stem in ((False, "fig_face_flux"), (True, "fig_face_flux_10MeV")):
        combined = plt.figure(figsize=(width + 0.65, height * len(face_flux)), layout="constrained")
        grid = combined.add_gridspec(len(face_flux), 2, width_ratios=(1, 0.02))
        for row, (mode, (y_edges, z_edges, total_flux, fast_flux)) in enumerate(face_flux.items()):
            flux = fast_flux if fast else total_flux
            fig = plt.figure(figsize=(width, height), layout="compressed")
            colors, axes = plot_faces(fig, mode, y_edges, z_edges, flux, fast=fast)
            add_flux_scale(fig, colors, ax=axes)
            save(fig, args.output_dir / f"{stem}_{mode}")
            section = combined.add_subfigure(grid[row, 0])
            combined_colors, _ = plot_faces(section, mode, y_edges, z_edges, flux, fast=fast)
        scale_slot = combined.add_subplot(grid[:, 1])
        scale_slot.set_axis_off()
        scale = scale_slot.inset_axes((0, 0.225, 1, 0.55))
        add_flux_scale(combined, combined_colors, cax=scale)
        save(combined, args.output_dir / f"{stem}_{'_'.join(face_flux)}")


if __name__ == "__main__":
    main()
