"""C05 and C06 mesh tallies, volume normalization and diagnostic plots."""

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from matplotlib.patches import Rectangle
import numpy as np
import openmc

from python.c_activation import WINDOWS, save_rates


# Guard bins retain out-of-range contributions. Refine the D-T peak at 25 keV.
GROUP_EDGES = [0., 0.625, 1e5, 13e6, 1e30]
ENERGY_EDGES_EV = np.unique(np.r_[GROUP_EDGES, np.geomspace(1e-5, 20e6, 101),
                                  np.linspace(13.8e6, 14.3e6, 21)])


PHOTON_GROUP_EDGES = [0., 5e5, 1e6, 2e6, 1e30]
PHOTON_EDGES_EV = np.unique(np.r_[PHOTON_GROUP_EDGES, *WINDOWS.values(), np.geomspace(1e3, 20e6, 101)])


def tally_names(particle):
    code = "C05" if particle == "neutron" else "C06"
    return f"{code} total {particle} flux", f"{code} {particle} flux by energy"


def field_tallies(mesh, selected, edges):
    spatial = openmc.MeshFilter(mesh)
    particle = selected.bins[0]
    total, spectrum = tally_names(particle)
    tallies = openmc.Tallies()
    for name, extra in [(total, []), (spectrum, [openmc.EnergyFilter(edges)])]:
        tally = openmc.Tally(name=name)
        tally.filters = [spatial, selected, *extra]
        tally.scores = ["flux"]
        tally.estimator = "tracklength"
        tallies.append(tally)
    return tallies


def read_flux(sp, summary, particle="neutron"):
    """Convert track length per source to particles/cm²/s, integrated within each bin."""
    shape = summary["mesh_shape_xyz"]
    lower = np.asarray(summary["mesh_lower_xyz_cm"])
    upper = np.asarray(summary["mesh_upper_xyz_cm"])
    total, spectrum = tally_names(particle)
    edges = np.asarray(summary["photon_energy_edges_eV" if particle == "photon" else "energy_edges_eV"])
    rate = summary["source_photons_per_s" if particle == "photon" else "source_neutrons_per_s"]
    scale = rate / np.prod((upper - lower) / shape)
    arrays = {"energy_edges_eV": edges}
    for axis, lo, hi, n in zip("xyz", lower, upper, shape):
        arrays[f"{axis}_edges_cm"] = np.linspace(lo, hi, n + 1)

    for name, key in [(total, "flux"), (spectrum, "spectrum")]:
        tally = sp.get_tally(name=name)
        mesh = tally.find_filter(openmc.MeshFilter).mesh
        if (list(mesh.dimension) != list(shape) or not np.allclose(mesh.lower_left, lower)
                or not np.allclose(mesh.upper_right, upper)):
            raise ValueError(f"{name} mesh differs from inputs.json")
        if name == spectrum and not np.allclose(
                tally.find_filter(openmc.EnergyFilter).values, edges, atol=0, rtol=1e-10):
            raise ValueError("Energy grid differs from inputs.json")
        for value, suffix in [("mean", ""), ("std_dev", "_std_err")]:
            # expand_dims handles OpenMC's x-fastest mesh ordering. Drop the
            # singleton particle, nuclide and score axes, preserving x,y,z,E.
            data = tally.get_reshaped_data(value=value, expand_dims=True)
            arrays[key + suffix] = data[:, :, :, 0, ..., 0, 0] * scale

    if not np.allclose(arrays["spectrum"].sum(axis=-1), arrays["flux"], rtol=1e-7, atol=1e-12):
        raise ValueError("Energy bins do not sum to the independent total flux tally")
    return arrays


def plot_maps(path, summary, arrays, field, title, unit, *, error=False, faces=False):
    edges = [arrays[f"{a}_edges_cm"] for a in "xyz"]
    center = np.array([summary["depth_cm"] / 2, 0., 0.])
    size = np.array([summary[k + "_cm"] for k in ("depth", "width", "height")])
    cubes = np.asarray(summary["cube_centers_xyz_cm"])
    boxes = [(center, size)] + [(c, np.full(3, summary["cube_edge_cm"])) for c in cubes]
    views = [(2, 0.), (1, 0.), (0, center[0]), (0, cubes[:, 0].min())]
    if faces:
        boxes = boxes[:1]
        # Sample the voxel containing a point 5 cm outward from each face.
        views = [(i, center[i] + side * (size[i] / 2 + 5))
                 for side in (-1, 1) for i in range(3)]
        fig, axes = plt.subplots(2, 3, figsize=(12, 8), layout="constrained")
    else:
        fig, axes = plt.subplots(1, 4, figsize=(15, 4.2), layout="constrained")
    fig.suptitle(title)
    positive = field[field > 0]
    norm = Normalize(0, 100) if error or not positive.size else LogNorm(
        min(positive.min(), positive.max() / 10), positive.max())
    for ax, (normal, coordinate) in zip(axes.flat, views):
        u, v = [i for i in range(3) if i != normal]
        index = np.searchsorted(edges[normal], coordinate, side="right") - 1
        position = edges[normal][index:index + 2].mean()
        plane = field.take(index, axis=normal).T
        image = ax.pcolormesh(edges[u], edges[v], plane, norm=norm,
                              cmap="magma" if error else "viridis")
        for origin, lengths in boxes:
            if faces or abs(origin[normal] - position) <= lengths[normal] / 2:
                corner = origin - lengths / 2
                for color, width in [("black", 1.5), ("white", 0.7)]:
                    ax.add_patch(Rectangle((corner[u], corner[v]), lengths[u], lengths[v],
                                           fill=False, edgecolor=color, linewidth=width))
        ax.set(aspect="equal", xlabel=f"{'xyz'[u]} (cm)", ylabel=f"{'xyz'[v]} (cm)",
               title=f"{'xyz'[normal]} = {position:.3f} cm")
    fig.colorbar(image, ax=axes, shrink=0.7, label="Relative error (%)" if error else unit)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_maps(path, summary, arrays, particle):
    photon = particle == "photon"
    label = f"Beam-off photon at +{summary['cooling_s']} s" if photon else "Neutron"
    unit = "photons/cm²/s" if photon else "n/cm²/s"
    path.mkdir(exist_ok=True)
    np.savez_compressed(path / "flux.npz", **arrays)
    flux, sigma = arrays["flux"], arrays["flux_std_err"]
    relative = np.divide(100 * sigma, flux, out=np.full_like(flux, np.nan), where=flux > 0)
    plot_maps(path / "total.png", summary, arrays, flux, f"{label} flux", unit)
    plot_maps(path / "relative_error.png", summary, arrays, relative,
              f"{label} flux · relative standard error", unit, error=True)
    plot_maps(path / "faces.png", summary, arrays, flux,
              f"{label} flux · 5 cm outside each face · projected pile outline", unit, faces=True)
    plot_maps(path / "faces_error.png", summary, arrays, relative,
              f"{label} relative standard error · 5 cm outside each face", unit, error=True, faces=True)
    edges = arrays["energy_edges_eV"]
    spectrum = arrays["spectrum"]
    cuts = np.searchsorted(edges, PHOTON_GROUP_EDGES if photon else GROUP_EDGES)
    groups = [("thermal", "Below 0.625 eV"), ("epithermal", "0.625 eV to 100 keV"),
              ("fast", "100 keV to 13 MeV"), ("high", "13 MeV and above")]
    if photon:
        groups = [("below_500keV", "Below 500 keV"), ("500keV_1MeV", "500 keV to 1 MeV"),
                  ("1_2MeV", "1 to 2 MeV"), ("above_2MeV", "2 MeV and above")]
    for (key, interval), start, stop in zip(groups, cuts, cuts[1:]):
        plot_maps(path / f"{key}.png", summary, arrays, spectrum[..., start:stop].sum(axis=-1),
                  f"{label} flux · {interval}", unit)

    if photon:
        for name, bounds in WINDOWS.items():
            start, stop = np.searchsorted(edges, bounds)
            plot_maps(path / f"{name}.png", summary, arrays, spectrum[..., start:stop].sum(axis=-1),
                      f"{label} flux · {name} window", unit)

    x = arrays["x_edges_cm"]
    centers = (x[1:] + x[:-1]) / 2
    _, j, k = np.array(flux.shape) // 2
    y = arrays["y_edges_cm"][j:j+2].mean()
    z = arrays["z_edges_cm"][k:k+2].mean()
    fig, (profile, spectra) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    profile.errorbar(centers, flux[:, j, k], yerr=sigma[:, j, k], capsize=2)
    profile.axvspan(0, summary["depth_cm"], color="gray", alpha=0.15)
    profile.set(xlabel="x (cm)", ylabel=f"Flux ({unit})", title=f"y = {y:.3f}, z = {z:.3f} cm · ±1 standard error")
    # Normalize uneven bin widths for display only. Omit both guard bins.
    for target in [centers[0], 0, summary["depth_cm"] / 2, summary["depth_cm"], centers[-1]]:
        i = np.argmin(abs(centers - target))
        density = spectrum[i, j, k, 1:-1] / np.diff(np.log(edges[1:-1]))
        spectra.stairs(density, edges[1:-1], label=f"x = {centers[i]:.2f} cm", baseline=None)
    spectra.set(xscale="log", xlabel=f"{particle.capitalize()} energy (eV)", ylabel=f"Flux per unit ln E ({unit})",
                title="Near-axis spectra")
    spectra.legend(fontsize=8)
    fig.savefig(path / "beam_axis.png", dpi=160)
    plt.close(fig)


def photon_bands(spectrum, edges):
    """Detector comparison bands integrated over energy, retaining spatial axes."""
    for name, bounds in {**WINDOWS, "above_2MeV": (2e6, edges[-1])}.items():
        start, stop = np.searchsorted(edges, bounds)
        yield name, spectrum[..., start:stop].sum(axis=-1)


def write_air_flux(path, summary, arrays, particle):
    """Export centers and errors for air voxels. Exclude even partial pile overlap."""
    half = np.array([summary[k + "_cm"] for k in ("depth", "width", "height")]) / 2
    center = np.array([half[0], 0., 0.])
    edges = [arrays[f"{axis}_edges_cm"] for axis in "xyz"]
    # Ignore roundoff where mesh edges coincide with the pile surfaces.
    outside = [(e[1:] <= c - h + 1e-10) | (e[:-1] >= c + h - 1e-10)
               for e, c, h in zip(edges, center, half)]
    air = outside[0][:, None, None] | outside[1][None, :, None] | outside[2][None, None, :]
    indices = np.nonzero(air)
    coords = [(e[i] + e[i + 1]) / 2 for e, i in zip(edges, indices)]
    columns = [*indices, *coords]
    headers = ["i", "j", "k", "x_cm", "y_cm", "z_cm"]
    flux = arrays["flux"][air]
    sigma = arrays["flux_std_err"][air]
    relative = np.divide(100 * sigma, flux, out=np.full_like(flux, np.nan), where=flux > 0)
    columns.extend([flux, sigma, relative])
    headers.extend([f"{particle}_flux_cm2_s", f"{particle}_std_err_cm2_s", f"{particle}_rel_err_pct"])
    if particle == "photon":
        for name, values in photon_bands(arrays["spectrum"], arrays["energy_edges_eV"]):
            headers.append(f"{name}_cm2_s")
            columns.append(values[air])
    np.savetxt(path, np.column_stack(columns), delimiter=",", header=",".join(headers),
               comments="", fmt=["%d"] * 3 + ["%.10g"] * (len(columns) - 3))


def analyze(sp, summary, path):
    if "activation_shape_xyz" in summary:
        save_rates(sp, summary, path)
    neutron = read_flux(sp, summary)
    save_maps(path, summary, neutron, "neutron")
    write_air_flux(path / "air_flux.csv", summary, neutron, "neutron")
