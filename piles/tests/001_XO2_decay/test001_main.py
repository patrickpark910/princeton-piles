"""
TEST 001 - Natural UO2/ThO2 Passive Decay Inventory

Measures isotopic evolution of natural UO2, ThO2 over time. Used as inputs for Pile materials,
since for U-238, the presence of Pa234m1 and its passive decay gamma of 1 MeV is important to passively
detecting U-238.

NB1. For passive radioactive decay, the thermal and fast depletion chains will give identical results.
The depletion equation is:

    dN/dt = A*N = (A_decay + A_flux)*N

for vector of nuclide inventories (N), depletion matrix (A [1/sec]), and rate of change dN/dt [atoms/sec].
Because neutron flux is 0, any depletion chain will give the same A = A_decay.

NB2. Because I am new to OpenMC depletion, here's how 'openmc.deplete' works. It splits the depletion 
calculation into three steps:
    
    (1) Operator    (2) Integrator  (3) Depletion solver

(1) Operator determines how reaction rates are obtained. The two choices are
    (a) CoupledOperator     - runs OpenMC transport
    (b) IndependentOperator - you supply neutron flux and effective microscopic cross-sections
For passive decay, phi = 0 so reaction rate R = N*sigma*phi = 0, so we use (b) with all zeros.

(2) Integrator evolve the composition through time. OpenMC v.0.16 has eight integrators and we use the
simplest one, PredictorIntegrator, that uses discrete beginning-of-step reaction rates. This is because
for passive decay, the depletion matrix is constant:

    N(t+dt) = exp(A*dt) * N(t) = N(t+dt) = exp(A_decay*dt) * N(t).

(3) Solver solves the Bateman equation. There's either:
    (a) CRAM16 - 16th-order Chebyshev Rational Approximation Method, faster but less accurate
    (b) CRAM48 - 48th-order Chebyshev Rational Approximation Method
    (c) Custom function
Both CRAMs approximate the matrix exponential exp(A*dt)
    
This file is 100% human-written by P. J. Park
File create: 2026-10-17 (Sat)
Last update: ---
"""

import os, sys, openmc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from datetime import datetime
from pathlib import Path
from test001_model import make_model

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  
from plotstyle import C


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
CHAIN_PATH  = "/home/patri/openmc/data/chain_endfb81_fast.xml"
RESULT_PATH = SCRIPT_DIR / "decay_results.h5"
MATS_PATH   = SCRIPT_DIR / "mats_XO2.txt"

PARENTS  = {'UO2': ('U234', 'U235', 'U236', 'U238'), 'ThO2': ('Th232',)}  # Need comma after 'Th232', to register as tuple
MAT_IDS  = {'UO2': '1', 'ThO2': '2'}
MAT_VARS = {'UO2': 'm_uo2', 'ThO2': 'm_tho2'}  # Variable names printed in mats_XO2.txt

MIN_PLOT_ABUNDANCE = 1e-16
MATS_TIME_DAYS     = 365    # [days] Time at which to print isotopics to mats_XO2.txt
MIN_MATS_ABUNDANCE = 1e-20  # Skip nuclides with atom fractions below this in mats_XO2.txt

# No neutron data in ENDF/B-VIII.1, so comment out in mats_XO2.txt
NO_XS_NUCLIDES = ['Ra228', 'Ac228', 'Rn220', 'Pb212', 'Bi212', 'Tl208', 'Pa234', 'Pa234_m1', 'Pb210']


def main():

    # OpenMC model setup from test001_model.py
    materials, integrator = make_model(chain_path=CHAIN_PATH)

    # Run OpenMC if result h5 does not exist
    if not RESULT_PATH.is_file():
        print(f"{C.Y}Comment.{C.X} Running OpenMC...")
        integrator.integrate(path=RESULT_PATH)

    # openmc.deplete.Results acts as a list that stores the results from each depletion step 
    # and provides extra methods for interrogating these results.
    
    print(f"{C.Y}Comment.{C.X} Unpacking depletion results...")
    results = openmc.deplete.Results(RESULT_PATH)

    datasets = {}

    for m, p in PARENTS.items():

        print(f"{C.Y}Comment.{C.X} Extracting decay of {p}...")
        df = extract_results(results, m, p)

        df_path = SCRIPT_DIR / f"isotopics_{m}.csv"
        print(f"{C.Y}Comment.{C.X} Saving data to: {df_path}")
        df.to_csv(df_path, index=False)

        datasets[m] = df

    # Print isotopics at MATS_TIME_DAYS for Pile materials
    write_mats(results)

    # Plot isotopics
    for m, df in datasets.items():

        plot_isotopics(df, m)

    # plt.show()


def extract_results(results, material, parents):
    """ 
    Extract nuclide inventories normalized to the initial total number of U or Th atoms
    
    Returns DataFrame:
        rows: cumulative time
        columns: nuclides
        units: atoms per original U/Th atom
    """
    
    # results[i] is a openmc.deplete.StepResult object
    mat_id = MAT_IDS[material]
    initial = results[0]
    times   = results.get_times(time_units='d')
    atoms   = np.stack([step[mat_id, :] for step in results]) 

    # Initial uranium or thorium inventory
    # (basically summing up the uranium isotopes)
    N0 = sum( initial[mat_id, nuclide] for nuclide in parents )

    # Initialize dataframe
    data = {'time_days': times}

    for nuc, idx in sorted(initial.index_nuc.items()):

        # Ignore oxygen isotopes for now
        if nuc.startswith('O'):
            continue

        abundance = atoms[:, idx] / N0

        if np.any(abundance > 0):
            data[nuc] = abundance

    return pd.DataFrame(data)


def write_mats(results):
    """
    Write the UO2 and ThO2 isotopics at MATS_TIME_DAYS to mats_XO2.txt,
    as atom fractions of the whole material in Material.add_nuclide() form.
    Between saved timesteps, each nuclide inventory is interpolated log-log in time.
    """

    if MATS_PATH.is_file():
        print(f"{C.R}Warning.{C.X} File {MATS_PATH} already exists, so it will not be overwritten. Delete before regenerating.")
        return

    times    = results.get_times(time_units='d')
    index    = results[0].index_nuc
    nuclides = sorted(index, key=index.get)  # In the same order as the atom arrays

    lines = [f"# Generated: {datetime.now():%Y-%m-%d %H:%M:%S}", ""]

    for name, mat_id in MAT_IDS.items():

        atoms     = atoms_at(results, times, mat_id, MATS_TIME_DAYS)
        fractions = atoms / atoms.sum()

        # Heaviest element first, then by mass number, e.g. U234 ... U238, O16 ... O18
        kept  = [(nuc, f) for nuc, f in zip(nuclides, fractions) if f >= MIN_MATS_ABUNDANCE]
        kept.sort(key=lambda item: (-openmc.data.zam(item[0])[0], openmc.data.zam(item[0])[1:]))
        width = max(len(nuc) for nuc, _ in kept) + 3  # Quotes and comma

        lines.append(f"# {name} at {MATS_TIME_DAYS:g} days passive decay from TEST001")
        for nuc, f in kept:
            label   = f"'{nuc}',"
            comment = "# " if nuc in NO_XS_NUCLIDES else ""
            # lines.append(f"{comment}{MAT_VARS[name]}.add_nuclide({label:<{width}} {f:.6e})")
            lines.append(f"{comment}self.m_xo2.add_nuclide({label:<{width}} {f:.6e})")
        lines.append("")

    MATS_PATH.write_text("\n".join(lines))
    print(f"Saved: {MATS_PATH}")


def atoms_at(results, times, mat_id, time):
    """
    Atoms of each nuclide at 'time' [days].
    Uses log-log interpolation between the two neighboring saved timesteps,
    and linear interpolation where a time or inventory is zero.
    """

    if not times[0] <= time <= times[-1]:
        raise ValueError(f"{time:g} days is outside the saved times ({times[0]:g} to {times[-1]:g} days).")

    k = np.searchsorted(times, time)  # times[k-1] < time <= times[k]
    if times[k] == time:
        return results[k][mat_id, :]

    t0, t1 = times[k - 1], times[k]
    n0, n1 = results[k - 1][mat_id, :], results[k][mat_id, :]

    linear = n0 + (n1 - n0) * (time - t0) / (t1 - t0)
    if t0 == 0:
        return linear

    w = np.log(time / t0) / np.log(t1 / t0)
    with np.errstate(divide='ignore', invalid='ignore'):
        loglog = n0 * (n1 / n0) ** w

    return np.where((n0 > 0) & (n1 > 0), loglog, linear)


def plot_isotopics(df, material_name):

    fig, ax = plt.subplots(figsize=(9, 6))
    times = df["time_days"].to_numpy()
    # Sort nuclides by maximum abundance
    nuclides = sorted(df.columns.drop("time_days"), key=lambda nuc: df[nuc].max(), reverse=True)

    for nuc in nuclides:

        abundance = df[nuc].to_numpy()

        # Exclude insignificant isotopes from plots
        if np.max(abundance) < MIN_PLOT_ABUNDANCE:
            continue

        # Logarithmic axes require positive values
        mask = (times > 0) & (abundance > 0)

        if np.any(mask):
            # ax.plot(times[mask], abundance[mask], label=nuc)

            x, y = times[mask], abundance[mask]
            line, = ax.plot(x, y)
            ax.annotate(nuc, xy=(x[0], y[0]), xytext=(-6, 0), textcoords="offset points", ha="right", va="center", color=line.get_color())

    element = "U" if material_name == "UO2" else "Th"

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Time [days]")
    ax.set_ylabel(f"Atoms per original {element} atom")
    ax.set_title(f"{material_name} natural decay, 1 hr -- 10 yrs")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.tight_layout()

    path = SCRIPT_DIR / f"isotopics_{material_name}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")

    print(f"Saved: {path}")

    return fig
    

if __name__ == '__main__':
    main()
