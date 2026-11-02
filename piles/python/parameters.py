
# ------------------------------------------------
# Code parameters
# ------------------------------------------------

import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # resolve() converts to absolute path, parent goes one above
DIR_FIGURES = ROOT/"figures"
DIR_OPENMC  = ROOT/"outputs"

# Run settings
FERTILE_KGM3 = [0.01, 0.10, 1, 10, 100]
BLANKETS     = ['flibe','cllif90','grph','lead']
ISOTOPES     = ['U238', 'Th232']
TEMP_K       = 900   # use 294 K for room temp (to align with endf available temps)
N_PARTICLES  = int(1e5)
N_CYCLES     = int(100)

# Pile settings
PILE_FACE  = 20.0  # [cm]
PILE_DEPTH = 50.0  # [cm]

# Excalibur settings
TARGET_DIST    = {20.0: 65.0, 40.0: 110.0}  # D-T source to pile face. Must be \geq 61. D-T is x = -60.96 cm deep in Excalibur
# DT_ION_EV      = 565.6  # from Test 004
DT_SOURCE_RATE = int(5e8) # [n/s] -- real Excalibur source rate is 5e8-8e8 n/s

# Photon energy bin edges [eV] shared by A02/A03/A04 so spectra can be summed.
# 1000 log bins from 1 keV to 20 MeV, plus guard bins below 1 keV and above 20 MeV (up to 100 MeV).
GAMMA_EDGES = np.r_[0.0, np.geomspace(1e3, 20e6, 1001), 1e8]

A02_IR_TIME = 3600.0 # [s] Irradiation time for a02; source stays on.

# A03 delayed gammas: irradiate from t = -A03_IR_TIME to 0, then report at these times after shutoff.
A03_IR_TIME     = 3600.0 # [s]
A03_DECAY_TIMES = [0, 10, 60, 300, 900, 1800, 3600, 7200, 14400, 28800] # [s] 0 s ... 8 h
CHAIN_FILE      = Path("/home/patri/openmc/data/chain_endfb81_fast.xml") # beside the XS library in utilities.set_xs_path()
A03_FISSION_YIELD_EV = 14.0e6 # [eV] fission-product yield set; most fertile fissions come from the uncollided D-T neutrons

# A04 passive gammas: TEST001's decay of fresh XO2, at the same age used for materials.py
A04_INVENTORY_DIR = ROOT / "tests" / "001_XO2_decay"  # isotopics_UO2.csv, isotopics_ThO2.csv [atoms per original U/Th atom]
A04_AGE_DAYS      = 365  # [days] Must match MATS_TIME_DAYS in test001_main.py


# ------------------------------------------------
# General physical-chemical parameters
# ------------------------------------------------

DENSITY = {'UO2': 10.50, 'ThO2': 10.00, 'UF4': 4.50, 'ThF4': 4.00, 
           'flibe': 1.95, 'teflon': 2.1674, 'cllif': 2.42, 'lead': 11.34}  # [g/cm³] at 900 K, 1 atm 


AMU = {'U235': 235.05, 'U238': 238.05, 'Th232': 232.04, 'O': 16.00}  # [g/mol]

U_ENRICH = 0.00711  # [wt-frac] natural uranium enrichment of U-235
AMU['U'] = 1.0 / (U_ENRICH / AMU['U235'] + (1-U_ENRICH) / AMU['U238'])

# Radii of TRISO layers: [fuel kernel, buffer, inner PyC, SiC, outer PyC]
TRISO_RADII  = [0.0215, 0.0315, 0.0350, 0.0385, 0.0425] # [cm] 

# Mass of fertile isotope in a single TRISO particle
FERTILE_MASS_IN_TRISO = {"U238": 3.8254e-4, "Th232": 3.6584e-4} # [g] 

FISSILE = {'U238': 'Pu239', 'Th232': 'U233'}






# ------------------------------------------------
# Breeder-specific parameters
# ------------------------------------------------

# FLiBe (2(LiF)-BeF2)
# NB. can also use utilities.py/flibe_density() to calculate density at different (T, P)
DENSITY_FLIBE    =  1.9505  # [g/cm³] at 900 K, 1 atm -- calculated by utilities.py
ENRICH_FLIBE     =  7.50    # [at%] enrich of Li-6

# Teflon
# T_melt = 326°C / 600 K / 621 F
DENSITY_TEFLON   =  2.1674  # [g/cm³] at 294 K -- calculated by utilities.py/density_teflon(294)

# ClLiF (LiF-ClF2)
# DENSITY_CLLIF   =  2.42  # [g/cm³] 
# ENRICH_CLLIF    =  7.50  # [at%] enrich of Li-6

# Pb
DENSITY_PB      =  11.34  # [g/cm³]
