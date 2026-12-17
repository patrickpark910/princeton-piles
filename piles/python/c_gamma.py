"""The shared C02–C06 experiment and file conventions."""

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np

from python.parameters import (A03_IR_TIME, CHAIN_FILE, DIR_OPENMC, DT_SOURCE_RATE,
                               GAMMA_EDGES, N_CYCLES, N_PARTICLES)
from python.pile_c import (DU_DENSITY, DU_EDGE_CM, PTFE_DENSITY, U235_WEIGHT_FRACTION,
                           PileC, cube_layout)

DU_CODE = "9a"
MODE = "coll2"
STANDOFF_CM = 10.0
PLATE_CM = 2.54
IR_TIME = A03_IR_TIME
DECAY_TIMES = (0, 10, 60, 300, 450, 600, 900, 1800,
               *(3600 * h for h in (1, 2, 4, 8, 12, 17, 24, 29, 36, 48)))

# Isolate the native Pa-234m transition from the nearby 996.1 keV line.
# Include the lower boundary of the >=2 MeV interval exactly.
PA_EV = 1_001_030.
EDGES = np.unique(np.r_[GAMMA_EDGES, PA_EV - 0.5, PA_EV + 0.5, 2_000_000.])
DEFAULT_CASE = DIR_OPENMC / "c" / (
    f"ptfe_{PileC.temp_k}K_{MODE}_du{DU_CODE}_s{STANDOFF_CM:g}cm_p{PLATE_CM:g}cm_"
    f"{N_PARTICLES:.0e}x{N_CYCLES}".replace("e+0", "e")
)


def case_parser(description, *, chain=True):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--case-dir", type=Path, default=DEFAULT_CASE,
                        help=f"Shared C02–C06 case directory (default: {DEFAULT_CASE}).")
    if chain:
        parser.add_argument("--chain-file", type=Path,
                            default=os.environ.get("OPENMC_CHAIN_FILE") or CHAIN_FILE,
                            help="Fast depletion chain XML (default: OPENMC_CHAIN_FILE or CHAIN_FILE).")
    return parser


def signature(chain_file):
    """Portable across cluster/local paths, including the actual layout and chain."""
    return dict(du_code=DU_CODE, excalibur_mode=MODE, standoff_cm=STANDOFF_CM,
                plate_cm=PLATE_CM, source_neutrons_per_s=DT_SOURCE_RATE,
                neutrons=N_PARTICLES, cycles=N_CYCLES, cube_edge_cm=DU_EDGE_CM,
                du_density_g_cm3=DU_DENSITY, u235_wt_percent=100 * U235_WEIGHT_FRACTION,
                ptfe_density_g_cm3=PTFE_DENSITY, temperature_K=PileC.temp_k,
                cube_centers_xyz_cm=cube_layout(DU_CODE, PLATE_CM),
                chain_sha256=hashlib.sha256(chain_file.read_bytes()).hexdigest())
