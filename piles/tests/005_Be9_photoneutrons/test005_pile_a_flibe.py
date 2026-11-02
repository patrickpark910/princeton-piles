"""
Pile A, hardcoded: a 20 x 20 x 50 cm box of FLiBe (no TRISO) with vacuum boundaries.

Matches piles.py pile A at its defaults (python/parameters.py, materials.py, geometries.py, settings.py):
  FLiBe     2(LiF)-BeF2, natural Li, 900 K, 1.95075 g/cm³ (utilities.density_flibe(900))
  Geometry  X is the beam direction: x = 0 to 50 cm, y and z = -10 to +10 cm
  Source    14.07 MeV neutrons along +x, uniform over the entrance face at x = 1e-6 cm
  Run       fixed source, 1e5 particles x 100 batches

Added for the Be-9 photoneutron test:
  Photons   transported, cut off at 1.6 MeV (just below the Be-9 (γ,n) threshold of 1.665 MeV)
  Tally     "photon spectrum": photon flux in the FLiBe, 1.6 to 20 MeV in 10 keV bins.
            Multiply by the Be-9 (γ,n) cross section and Be-9 atom density afterward.
  Tally     "neutron production": every reaction in Li-6, Li-7, Be-9, and F-19 that emits more than one
            neutron, to compare with the photoneutrons. test005_main.py does both.

Usage:
    python test005_pile_a_flibe.py        # runs OpenMC; model.xml and statepoint.100.h5 go to outputs/
    from test005_pile_a_flibe import model

A statepoint is dumped every 5 batches, and the intermediates are removed after the run.
OpenMC is skipped if outputs/statepoint.100.h5 already exists.
"""
from pathlib import Path

import numpy as np
import openmc

FACE, DEPTH = 20.0, 50.0  # [cm]
HL = FACE / 2.0

flibe = openmc.Material(name='2(LiF)-BeF2', temperature=900)
flibe.set_density('g/cm3', 1.95075)
flibe.add_elements_from_formula('F4Li2Be', 'ao')

boundary = openmc.model.RectangularParallelepiped(0, DEPTH, -HL, HL, -HL, HL, boundary_type="vacuum")
pile = openmc.Cell(name="Pile", region=-boundary, fill=flibe)

settings = openmc.Settings()
settings.run_mode  = 'fixed source'
settings.particles = int(1e6)
settings.batches   = 100
SAVE_SP_EVERY      = 5  # [batches] Dump a statepoint this often to allow restarts
settings.statepoint = {'batches': sorted(set(range(SAVE_SP_EVERY, settings.batches + 1, SAVE_SP_EVERY)) | {settings.batches})}
settings.source = openmc.IndependentSource(particle="neutron",
                                           space=openmc.stats.CartesianIndependent(x=openmc.stats.Discrete([1e-6], [1.0]),
                                                                                   y=openmc.stats.Uniform(-HL, HL),
                                                                                   z=openmc.stats.Uniform(-HL, HL)),
                                           angle=openmc.stats.Monodirectional((1.0, 0.0, 0.0)),
                                           energy=openmc.stats.Discrete([14.07e6], [1.0]))
settings.photon_transport = True
settings.cutoff = {"energy_photon": 1.6e6}  # [eV] Photons below the (γ,n) threshold can't make photoneutrons

# Photon flux spectrum from just below the Be-9 (γ,n) threshold (1.665 MeV) to 20 MeV, in 10 keV bins
photon_spectrum = openmc.Tally(name="photon spectrum")
photon_spectrum.filters = [openmc.ParticleFilter(["photon"]),
                           openmc.EnergyFilter(np.linspace(1.6e6, 20e6, 1841))]
photon_spectrum.scores = ["flux"]

# Neutron multiplication in the FLiBe. These are the only reactions in Li-6, Li-7, Be-9, and F-19 (ENDF/B-VIII.1)
# that emit more than one neutron: (n,2n) in Li-7, Be-9, F-19; (n,2na) and (n,3na) in Li-7; (n,2np) in Li-6
neutron_production = openmc.Tally(name="neutron production")
neutron_production.filters  = [openmc.ParticleFilter(["neutron"])]
neutron_production.nuclides = ["Li6", "Li7", "Be9", "F19"]
neutron_production.scores   = ["(n,2n)", "(n,2na)", "(n,3na)", "(n,2np)"]

materials = openmc.Materials([flibe])
materials.cross_sections = "/home/patri/openmc/data/endf-b8.1-hdf5/cross_sections.xml"

model = openmc.Model(geometry=openmc.Geometry([pile]), materials=materials,
                     settings=settings, tallies=openmc.Tallies([photon_spectrum, neutron_production]))

def run():
    """Run OpenMC in outputs/, unless the final statepoint is already there."""
    run_dir    = Path(__file__).resolve().parent / "outputs"
    statepoint = run_dir / f"statepoint.{settings.batches}.h5"
    if statepoint.is_file():
        print(f"Warning. File {statepoint} already exists, so this OpenMC run will be skipped...")
    else:
        model.run(cwd=run_dir)  # model.xml + statepoints land here

        # Clean up intermediate statepoint files
        for sp_file in sorted(run_dir.glob("statepoint.*.h5")):
            if int(sp_file.name.split('.')[1]) < settings.batches:
                print(f"Comment. Removing intermediate {sp_file.name} (< {settings.batches} batches)...")
                sp_file.unlink()


if __name__ == "__main__":
    run()
