"""Plot empty-room neutron flux at candidate pile entrance faces.

Reads the saved Test 003 statepoints without running OpenMC. Each section
interpolates between the two neighboring X voxel centers. The transverse
colors retain the original mesh cells, clipped at the face outline.
"""

import argparse
import sys
from pathlib import Path

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parents[2]))
from piles.python.parameters import DT_SOURCE_RATE
from piles.python.plot_depths import save

MODES = ("coll1", "coll2")
MOUTH_X_CM = 60.96
STANDOFFS_CM = np.array([2, 5, 10, 15])
FACE_WIDTH_CM = 30
FACE_HEIGHTS_CM = (30, 15)
FAST_THRESHOLD_EV = 10e6
FLUX_NORM = LogNorm(vmin=1e1, vmax=1e5)
INK = "black"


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
        if (y_edges[0] > -FACE_WIDTH_CM / 2 or y_edges[-1] < FACE_WIDTH_CM / 2
                or z_edges[0] > -max(FACE_HEIGHTS_CM) / 2
                or z_edges[-1] < max(FACE_HEIGHTS_CM) / 2):
            raise ValueError(f"A face extends beyond the transverse mesh in {path}")

        right = np.clip(np.searchsorted(x_centers, face_x_cm), 1, nx - 1)
        left = right - 1
        fraction = (face_x_cm - x_centers[left]) / (x_centers[right] - x_centers[left])
        first_x, last_x = left.min(), right.max()
        energy_bins = int(filters[2]["n_bins"][()])
        energy_edges = filters[2]["bins"][()]
        # Match the existing beam-axis plot by using the nearest saved group edge.
        fast_start = int(np.abs(energy_edges[:-1] - FAST_THRESHOLD_EV).argmin())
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


def face_mean_flux(y_edges, z_edges, plane, height):
    """Weight each cell by its area inside the centered face."""
    y_widths = np.diff(np.clip(y_edges, -FACE_WIDTH_CM / 2, FACE_WIDTH_CM / 2))
    z_heights = np.diff(np.clip(z_edges, -height / 2, height / 2))
    return np.average(plane, weights=np.outer(z_heights, y_widths))


def label_flux_samples(ax, y_edges, z_edges, plane, height):
    """Mark a 3 × 3 grid at mesh cell centers inside the face."""
    y_bins = np.searchsorted(y_edges, [-10, 0, 10], side="right") - 1
    z_bins = np.searchsorted(z_edges, [-height / 3, 0, height / 3], side="right") - 1
    y_centers = (y_edges[:-1] + y_edges[1:]) / 2
    z_centers = (z_edges[:-1] + z_edges[1:]) / 2
    for z_bin in z_bins:
        for y_bin in y_bins:
            y, z = y_centers[y_bin], z_centers[z_bin]
            label = format_flux(plane[z_bin, y_bin])
            ax.plot(y, z, "o", color=INK, markersize=1.8,
                    markeredgecolor="white", markeredgewidth=0.3)
            ax.annotate(
                label, (y, z), xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=4.7, color=INK,
                path_effects=[path_effects.withStroke(linewidth=0.8, foreground="white")],
            )


def plot_faces(mode, y_edges, z_edges, flux, *, fast=False):
    fig, axes = plt.subplots(
        len(FACE_HEIGHTS_CM), len(STANDOFFS_CM), figsize=(8.4, 4.4),
        height_ratios=FACE_HEIGHTS_CM, layout="compressed",
    )
    for row, height in enumerate(FACE_HEIGHTS_CM):
        for column, standoff in enumerate(STANDOFFS_CM):
            ax = axes[row, column]
            plane = flux[column]
            colors = ax.pcolormesh(
                y_edges, z_edges, plane, cmap="coolwarm", norm=FLUX_NORM,
                rasterized=True,
            )
            ax.set(
                xlim=(-FACE_WIDTH_CM / 2, FACE_WIDTH_CM / 2),
                ylim=(-height / 2, height / 2),
                aspect="equal", xticks=[], yticks=[],
            )
            label_flux_samples(ax, y_edges, z_edges, plane, height)
            for spine in ax.spines.values():
                spine.set(color=INK, linewidth=0.75)
            mean = face_mean_flux(y_edges, z_edges, plane, height)
            ax.set_xlabel(f"Face mean {format_flux(mean)} n/cm²/s", color=INK, fontsize=7)
            if row == 0:
                ax.set_title(f"{standoff:g} cm standoff", color=INK)
            if column == 0:
                ax.set_ylabel(f"{FACE_WIDTH_CM} × {height} cm", color=INK)

    title = f"{mode} · Neutron flux at the pile face in air"
    if fast:
        title += f" (≥ {FAST_THRESHOLD_EV / 1e6:g} MeV)"
    fig.suptitle(title)
    exponent = int(np.floor(np.log10(DT_SOURCE_RATE)))
    rate = DT_SOURCE_RATE / 10**exponent
    fig.colorbar(
        colors, ax=axes, extend="both",
        label=rf"Neutron flux [n/cm²/s] at {rate:g}×10$^{{{exponent}}}$ n/s",
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=SCRIPT_DIR,
                        help="Directory for the PNG and PDF plots")
    args = parser.parse_args()

    for mode in MODES:
        path = SCRIPT_DIR / "outputs" / mode / "statepoint.100.h5"
        if not path.is_file():
            parser.error(f"Missing saved statepoint: {path}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for mode in MODES:
        path = SCRIPT_DIR / "outputs" / mode / "statepoint.100.h5"
        y_edges, z_edges, total_flux, fast_flux = read_face_flux(
            path, MOUTH_X_CM + STANDOFFS_CM,
        )
        save(plot_faces(mode, y_edges, z_edges, total_flux),
             args.output_dir / f"{mode}_face_flux")
        save(plot_faces(mode, y_edges, z_edges, fast_flux, fast=True),
             args.output_dir / f"{mode}_face_flux_10MeV")


if __name__ == "__main__":
    main()
