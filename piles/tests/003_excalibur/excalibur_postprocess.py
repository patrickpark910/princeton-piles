#!/usr/bin/env python3
"""Replot the saved Test 003 neutron flux maps.

Run `python excalibur_postprocess.py`. For each mode, reads the final
statepoint from the completed outputs/<mode>_<particles>x<cycles>/ run
with the most particle histories. Saves the plots as PNG and PDF alongside
this script. Combined elevation comparisons are saved as PNGs in figures/.
"""

import re
import sys
from decimal import Decimal
from pathlib import Path

import numpy as np
import openmc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

from matplotlib.colors import LogNorm
from matplotlib.ticker import MultipleLocator

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # piles/
from python.parameters  import DT_SOURCE_RATE
from python.plot_depths import INK, save
from python.postprocess import Postprocess

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repo root
from plotstyle import LONG_DASH


SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUTS    = SCRIPT_DIR / "outputs"

MODES    = ["coll1", "coll2"]
X_MAX    = 200.0   # [cm] Box runs x = 0 to X_MAX along the beam
Y_HALF   =  20.0   # [cm] Box runs y = -Y_HALF to +Y_HALF
Z_HALF   =  20.0   # [cm] Box runs z = -Z_HALF to +Z_HALF
VOXEL    =   1.0   # [cm] Edge of each cubic voxel
E_MIN    = 1e3     # [eV] Lowest log-uniform edge (top of the catch-all group)
E_MAX    = 2e7     # [eV] Highest energy edge
E_PLOT   = 16e6    # [eV] Top of the median energy color scale (the bottom is E_MIN)

# [n/cm²/s] Flux color scale, shared by all modes. Uncollided flux S/(4 pi r²) at 5e8 n/s is 7.6e7 in the
# voxels touching the source and 1e3 at x = 200 cm; voxels in the steel, bpoly, or shadow go lower.
FLUX_RANGE = (1e1, 1e8)

TICK_EVERY  = 10.0  # [cm] x-axis tick spacing
LABEL_EVERY =  5.0  # [cm] Print the beam-axis voxel value this often along x
IY, IZ      = round(Y_HALF / VOXEL), round(Z_HALF / VOXEL)  # Beam-axis voxels: y = 0 to VOXEL, z = 0 to VOXEL
E_FAST      = 10e6  # [eV] "Flux over 10 MeV" sums the groups whose lower edge is at or above this

# Beam-axis plot: one line style per mode, one color per quantity
LINESTYLES = {"coll1": "-", "coll2": LONG_DASH}
FLUX_COLOR, FAST_COLOR, MEDIAN_COLOR = '#0b0b0b', '#8c8b87', '#e34948'  # black, gray, red
BEAM_FLUX_RANGE = (1e2, 1e8)   # [n/cm²/s] Beam-axis flux never drops below 1e3
BEAM_E_RANGE    = (1e4, E_MAX) # [eV]
AXIS_PAD        = 0.03         # Widen each axis limit by this fraction of the axis length

# coolwarm: blue low, red high. Its midpoint is a light gray (#dddcdc), so the catch-all gets a darker gray.
COOLWARM    = matplotlib.colormaps['coolwarm']
BELOW_COLOR = '#6e6e6e'  # Voxels with their median in the catch-all group (below 1 keV)


def fmt_energy(e):
    """Median energy label: '<1 keV' for the catch-all group, blank for no flux."""
    if np.isnan(e):
        return ''
    if e < E_MIN:
        return '<1 keV'
    return f'{e / 1e6:.3g} MeV' if e >= 1e6 else f'{e / 1e3:.3g} keV'


def fmt_flux(f):
    """Flux label like 3.2e5, blank for no flux."""
    if not f > 0.:
        return ''
    mantissa, exponent = f'{f:.1e}'.split('e')
    return f'{mantissa}e{int(exponent)}'


def plot_map(panels, cmap, norm, label, fmt, extend):
    """Draw two (mode, view, data[z, y, x]) panels with one color scale."""
    fig, axes = plt.subplots(2, 1, figsize=(6.5, 3.6), layout='constrained',
                             height_ratios=[Y_HALF if view == 'plan' else Z_HALF for _, view, _ in panels])
    for ax, (mode, view, data) in zip(axes, panels, strict=True):
        nz, ny, nx = data.shape
        x = np.linspace(0., X_MAX, nx + 1)
        y = np.linspace(-Y_HALF, Y_HALF, ny + 1)
        z = np.linspace(-Z_HALF, Z_HALF, nz + 1)
        if view == 'plan':
            values, vertical, top = data[IZ], y, y[IY + 1]
            ylabel, cut = 'y [cm]', f'z = {z[IZ]:g} to {z[IZ + 1]:g} cm'
        else:
            values, vertical, top = data[:, IY, :], z, z[IZ + 1]
            ylabel, cut = 'z [cm]', f'y = {y[IY]:g} to {y[IY + 1]:g} cm'

        im = ax.pcolormesh(x, vertical, values, cmap=cmap, norm=norm)
        ax.set(aspect='equal', xlabel='x [cm]', ylabel=ylabel, title=f'{mode} {view}, {cut}')
        ax.xaxis.set_major_locator(MultipleLocator(TICK_EVERY))
        for i in range(0, nx, round(LABEL_EVERY / VOXEL)):
            ax.text((x[i] + x[i + 1]) / 2, top + 0.5, fmt(data[IZ, IY, i]), rotation=90, ha='center', va='bottom',
                    fontsize=4.5, color=INK, path_effects=[pe.withStroke(linewidth=1.2, foreground='white')])

    cbar = fig.colorbar(im, ax=axes, extend=extend, label=label)
    return fig, cbar


def padded(lo, hi, log=False):
    """(lo, hi) widened by AXIS_PAD of the axis length on each side; log axes pad in decades."""
    if log:
        return tuple(10 ** np.array(padded(np.log10(lo), np.log10(hi))))
    pad = AXIS_PAD * (hi - lo)
    return lo - pad, hi + pad


def plot_beam_axis(beam_axis):
    """Flux, flux over E_FAST, and median energy in the beam-axis voxels, beam_axis[mode][quantity][x], for all modes."""
    fig, ax_flux = plt.subplots(figsize=(7.16, 3.), layout='constrained')
    ax_energy = ax_flux.twinx()
    for ax, quantity, color, name in ((ax_flux,   'flux',   FLUX_COLOR,   'flux'),
                                      (ax_flux,   'fast',   FAST_COLOR,   'flux > 10 MeV'),
                                      (ax_energy, 'median', MEDIAN_COLOR, 'median energy')):
        for mode, lines in beam_axis.items():
            x = (np.arange(len(lines[quantity])) + 0.5) * VOXEL  # voxel centers [cm]
            ax.plot(x, lines[quantity], color=color, linestyle=LINESTYLES[mode], linewidth=0.75, label=f'{mode} {name}')

    exponent = int(np.log10(DT_SOURCE_RATE))
    ax_flux.set(xlim=padded(0., X_MAX), yscale='log', ylim=padded(*BEAM_FLUX_RANGE, log=True),
                xlabel='Distance from source along the beam axis [cm]',
                ylabel=f'Neutron flux [n/cm²/s] at {DT_SOURCE_RATE / 10**exponent:g}×10$^{{{exponent}}}$ n/s')
    ax_flux.xaxis.set_major_locator(MultipleLocator(TICK_EVERY))
    ax_flux.grid(True, which='major')
    ax_energy.set(yscale='log', ylim=padded(*BEAM_E_RANGE, log=True), ylabel='Median neutron energy')
    ax_energy.set_yticks([1e4, 1e5, 1e6, 1e7], labels=['10 keV', '100 keV', '1 MeV', '10 MeV'])

    # One legend for both axes, drawn on the twin so it sits above every line
    handles, labels = [sum(pair, []) for pair in zip(ax_flux.get_legend_handles_labels(), ax_energy.get_legend_handles_labels())]
    legend = ax_energy.legend(handles, labels, loc='center right', fancybox=False, edgecolor='black')
    legend.get_frame().set_linewidth(0.25)
    save(fig, SCRIPT_DIR / f"fig_beam_axis_{'_'.join(beam_axis)}")


def read_maps(statepoint):
    """Return the flux and median energy meshes and beam-axis data."""
    with openmc.StatePoint(statepoint, autolink=False) as sp:
        result = sp.get_tally(name="flux map")
        mesh   = result.find_filter(openmc.MeshFilter).mesh
        edges  = np.asarray(result.find_filter(openmc.EnergyFilter).values)
        # OpenMC numbers mesh bins with x fastest, then y, then z
        flux   = result.mean.reshape(-1, len(edges) - 1)  # [voxel, energy bin] track length per source neutron [cm]

    # Total flux [n/cm²/s]: summed over energy, per voxel volume, at the source rate
    total    = (flux.sum(axis=1) * DT_SOURCE_RATE / np.prod(mesh.width)).reshape(mesh.dimension[::-1])  # [z, y, x]
    with np.errstate(divide='ignore', invalid='ignore'):  # voxels with no flux come out NaN
        median = Postprocess.median_energy(flux, edges).reshape(mesh.dimension[::-1])  # [z, y, x]

    on_axis = flux.reshape(*mesh.dimension[::-1], -1)[IZ, IY]  # [x, energy bin]
    return {"flux": total, "median_energy": median}, {
        "flux": total[IZ, IY],
        "fast": on_axis[:, edges[:-1] >= E_FAST].sum(axis=1) * DT_SOURCE_RATE / np.prod(mesh.width),
        "median": median[IZ, IY],
    }


def plot_flux_maps(panels):
    """Use the same scales and annotations for individual maps and comparisons."""
    def slices(quantity):
        return [(mode, view, maps[quantity]) for mode, view, maps in panels]

    exponent = int(np.log10(DT_SOURCE_RATE))
    fig, _ = plot_map(slices('flux'), COOLWARM, LogNorm(*FLUX_RANGE),
                      f'Neutron flux [n/cm²/s] at {DT_SOURCE_RATE / 10**exponent:g}×10$^{{{exponent}}}$ n/s', fmt_flux,
                      extend='both')
    yield "flux", fig

    # Catch-all medians fall below E_MIN, so they take the under color
    fig, cbar = plot_map(slices('median_energy'), COOLWARM.with_extremes(under=BELOW_COLOR), LogNorm(vmin=E_MIN, vmax=E_PLOT),
                         'Median neutron energy (gray: below 1 keV)', fmt_energy, extend='min')
    cbar.set_ticks([1e3, 1e4, 1e5, 1e6, 1e7], labels=['1 keV', '10 keV', '100 keV', '1 MeV', '10 MeV'])
    cbar.minorticks_off()
    yield "median_energy", fig


def plot_elevations(maps):
    panels = [(mode, "elevation", maps[mode]) for mode in MODES]
    directory = SCRIPT_DIR / "figures"
    directory.mkdir(exist_ok=True)
    for quantity, fig in plot_flux_maps(panels):
        output = directory / f"fig_{quantity}_elevation_{'_'.join(MODES)}.png"
        fig.savefig(output, dpi=300)
        plt.close(fig)
        print(f"Saved: {output}")


def plot_statepoints(statepoints):
    """Plot individual maps and compare modes along the beam axis and in elevation."""
    maps, beam_axis = {}, {}
    for mode, path in statepoints.items():
        maps[mode], beam_axis[mode] = read_maps(path)
        panels = [(mode, view, maps[mode]) for view in ("plan", "elevation")]
        for quantity, fig in plot_flux_maps(panels):
            save(fig, SCRIPT_DIR / f"fig_{quantity}_{mode}")
    plot_beam_axis(beam_axis)
    if all(mode in maps for mode in MODES):
        plot_elevations(maps)


def largest_statepoint(mode):
    """Select the final statepoint with the most particles times cycles."""
    candidates = []
    for directory in OUTPUTS.glob(f"{mode}_*"):
        run_size = directory.name.removeprefix(f"{mode}_")
        match = re.fullmatch(r"(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)x([1-9]\d*)", run_size)
        if match is None:
            continue
        particles = Decimal(match[1])
        cycles = int(match[2])
        statepoint = directory / f"statepoint.{cycles}.h5"
        if statepoint.is_file():
            candidates.append((particles * cycles, particles, statepoint))
    if not candidates:
        raise FileNotFoundError(f"No completed {mode} statepoint found in {OUTPUTS}")
    return max(candidates)[2]


def main():
    plot_statepoints({mode: largest_statepoint(mode) for mode in MODES})


if __name__ == "__main__":
    main()
