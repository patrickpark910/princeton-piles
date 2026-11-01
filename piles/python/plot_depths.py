"""Depth plots from depth_profile.csv, saved as PNG and PDF in the same run folder."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from matplotlib.ticker import FuncFormatter, MultipleLocator

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from plotstyle import C

INK = '#0b0b0b'


def plot_depths(run_dir):

    profile = pd.read_csv(run_dir / "depth_profile.csv")

    # Neutrons entering each slab through its front face, plotted at that face (the slab's left edge)
    fig, ax = plt.subplots(figsize=(3.5, 2.5), layout='constrained')
    ax.plot(profile.depth_lower_cm, profile.median_incoming_energy_eV, color=INK, linewidth=0.75, marker='o', markersize=2)
    ax.set(yscale='log', xlabel='Depth into pile [cm]', ylabel='Median incoming neutron energy [eV]', ) # title=run_dir.name

    # 3% visual padding beyond each range; on the log axis the padding is 3% of the span in decades
    (x0, x1), (y0, y1), pad = (0., profile.depth_upper_cm.iloc[-1]), (5e5, 2e7), 0.03
    ax.set_xlim(x0 - pad * (x1 - x0), x1 + pad * (x1 - x0))
    ax.set_ylim(y0 / (y1 / y0)**pad, y1 * (y1 / y0)**pad)
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda y, _: f"{y / 10**np.floor(np.log10(y)):.0f}"))  # leading digit only: 2, 3, ..., 9
    ax.tick_params(axis='y', which='minor', labelsize=5)
    ax.xaxis.set_minor_locator(MultipleLocator(5))  # unlabeled minor ticks every 5 cm
    ax.grid(True, which='major')
    ax.grid(True, which='minor')
    save(fig, run_dir / "median_incoming_energy")


def save(fig, stem):
    for suffix in ('.png', '.pdf'):
        output = stem.with_suffix(suffix)
        fig.savefig(output, dpi=300)
        print(f"{C.Y}Comment.{C.X} Saved: {output}")
    plt.close(fig)
