"""C05 mesh tallies, volume normalization and diagnostic plots."""

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from matplotlib.patches import Rectangle
import numpy as np
import openmc


TOTAL = "C05 total neutron flux"
SPECTRUM = "C05 neutron flux by energy"
# Guard bins retain out-of-range contributions. Refine the D-T peak at 25 keV.
GROUP_EDGES = [0., 0.625, 1e5, 13e6, 1e30]
ENERGY_EDGES_EV = np.unique(np.r_[GROUP_EDGES, np.geomspace(1e-5, 20e6, 101),
                                  np.linspace(13.8e6, 14.3e6, 21)])


def read_flux(sp, summary):
    """Convert track length per source to n/cm²/s, integrated within each bin."""
    shape = summary["mesh_shape_xyz"]
    lower = np.asarray(summary["mesh_lower_xyz_cm"])
    upper = np.asarray(summary["mesh_upper_xyz_cm"])
    edges = np.asarray(summary["energy_edges_eV"])
    scale = summary["source_neutrons_per_s"] / np.prod((upper - lower) / shape)
    arrays = {"energy_edges_eV": edges}
    for axis, lo, hi, n in zip("xyz", lower, upper, shape):
        arrays[f"{axis}_edges_cm"] = np.linspace(lo, hi, n + 1)

    for name, key in [(TOTAL, "flux"), (SPECTRUM, "spectrum")]:
        tally = sp.get_tally(name=name)
        mesh = tally.find_filter(openmc.MeshFilter).mesh
        if (list(mesh.dimension) != list(shape) or not np.allclose(mesh.lower_left, lower)
                or not np.allclose(mesh.upper_right, upper)):
            raise ValueError(f"{name} mesh differs from inputs.json")
        if name == SPECTRUM and not np.allclose(
                tally.find_filter(openmc.EnergyFilter).values, edges, atol=0, rtol=1e-10):
            raise ValueError("C05 energy grid differs from inputs.json")
        for value, suffix in [("mean", ""), ("std_dev", "_std_err")]:
            # expand_dims handles OpenMC's x-fastest mesh ordering. Drop the
            # singleton particle, nuclide and score axes, preserving x,y,z,E.
            data = tally.get_reshaped_data(value=value, expand_dims=True)
            arrays[key + suffix] = data[:, :, :, 0, ..., 0, 0] * scale

    if not np.allclose(arrays["spectrum"].sum(axis=-1), arrays["flux"], rtol=1e-7, atol=1e-12):
        raise ValueError("Energy bins do not sum to the independent total flux tally")
    return arrays


def plot_maps(path, summary, arrays, field, title, *, error=False):
    edges = [arrays[f"{a}_edges_cm"] for a in "xyz"]
    center = np.array([summary["depth_cm"] / 2, 0., 0.])
    size = np.array([summary[k + "_cm"] for k in ("depth", "width", "height")])
    cubes = np.asarray(summary["cube_centers_xyz_cm"])
    boxes = [(center, size)] + [(c, np.full(3, summary["cube_edge_cm"])) for c in cubes]
    views = [(2, 0.), (1, 0.), (0, center[0]), (0, cubes[:, 0].min())]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.2), layout="constrained")
    fig.suptitle(title)
    positive = field[field > 0]
    norm = Normalize(0, 100) if error or not positive.size else LogNorm(
        min(positive.min(), positive.max() / 10), positive.max())
    for ax, (normal, coordinate) in zip(axes, views):
        u, v = [i for i in range(3) if i != normal]
        index = np.searchsorted(edges[normal], coordinate, side="right") - 1
        position = edges[normal][index:index + 2].mean()
        plane = field.take(index, axis=normal).T
        image = ax.pcolormesh(edges[u], edges[v], plane, norm=norm,
                              cmap="magma" if error else "viridis")
        for origin, lengths in boxes:
            if abs(origin[normal] - position) <= lengths[normal] / 2:
                corner = origin - lengths / 2
                for color, width in [("black", 1.5), ("white", 0.7)]:
                    ax.add_patch(Rectangle((corner[u], corner[v]), lengths[u], lengths[v],
                                           fill=False, edgecolor=color, linewidth=width))
        ax.set(aspect="equal", xlabel=f"{'xyz'[u]} (cm)", ylabel=f"{'xyz'[v]} (cm)",
               title=f"{'xyz'[normal]} = {position:.2f} cm")
    fig.colorbar(image, ax=axes, shrink=0.7, label="Relative error (%)" if error else "n/cm²/s")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def analyze(sp, summary, path):
    arrays = read_flux(sp, summary)
    np.savez_compressed(path / "flux.npz", **arrays)
    flux, sigma = arrays["flux"], arrays["flux_std_err"]
    relative = np.divide(100 * sigma, flux, out=np.full_like(flux, np.nan), where=flux > 0)
    plot_maps(path / "total.png", summary, arrays, flux, "Total neutron flux")
    plot_maps(path / "relative_error.png", summary, arrays, relative,
              "Total neutron flux · relative standard error", error=True)
    edges = arrays["energy_edges_eV"]
    spectrum = arrays["spectrum"]
    cuts = np.searchsorted(edges, GROUP_EDGES)
    groups = [("thermal", "Below 0.625 eV"), ("epithermal", "0.625 eV to 100 keV"),
              ("fast", "100 keV to 13 MeV"), ("high", "13 MeV and above")]
    for (key, label), start, stop in zip(groups, cuts, cuts[1:]):
        plot_maps(path / f"{key}.png", summary, arrays, spectrum[..., start:stop].sum(axis=-1),
                  f"Neutron flux · {label}")

    x = arrays["x_edges_cm"]
    centers = (x[1:] + x[:-1]) / 2
    _, j, k = np.array(flux.shape) // 2
    fig, (profile, spectra) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    profile.errorbar(centers, flux[:, j, k], yerr=sigma[:, j, k], capsize=2)
    profile.axvspan(0, summary["depth_cm"], color="gray", alpha=0.15)
    profile.set(xlabel="x (cm)", ylabel="Flux (n/cm²/s)", title="Beam axis · ±1 standard error")
    # Normalize uneven bin widths for display only. Omit both guard bins.
    for target in [centers[0], 0, summary["depth_cm"] / 2, summary["depth_cm"], centers[-1]]:
        i = np.argmin(abs(centers - target))
        density = spectrum[i, j, k, 1:-1] / np.diff(np.log(edges[1:-1]))
        spectra.stairs(density, edges[1:-1], label=f"x = {centers[i]:.2f} cm", baseline=None)
    spectra.set(xscale="log", xlabel="Neutron energy (eV)", ylabel="Flux per unit lethargy (n/cm²/s)",
                title="Beam-axis spectra")
    spectra.legend(fontsize=8)
    fig.savefig(path / "beam_axis.png", dpi=160)
    plt.close(fig)
