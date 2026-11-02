"""
Be-9 photoneutrons in the Pile A FLiBe box, compared with the FLiBe's other neutron production.
Runs test005_pile_a_flibe.py first (skipped if outputs/statepoint.100.h5 exists), then reads that statepoint.

Photoneutrons per source neutron = N_Be9 x sum over bins of sigma(E) x photon track length(E), with
  sigma = sigma(γ,n2α) [MT 29, threshold 1.573 MeV] + sigma(γ,np) [MT 28] + 2 sigma(γ,2n) [MT 16]
from g-004_Be_009.endf, the ENDF/B-VIII.0 photonuclear file (CNDC 1998 evaluation), taken at each 10 keV bin's
midpoint. Its grid is 10 keV too, so the midpoint value is the bin average. The photon tally starts at 1.6 MeV;
sigma(γ,n2α) is under 0.1 mb from 1.573 to 1.6 MeV, so that missing sliver adds ~0.02%.

Other neutron production: the extra neutrons from the (n,xn) reactions, per source neutron:
  (n,2n), (n,2na), (n,2np): 1 extra each;  (n,3na): 2 extra
"""
from io import StringIO
from pathlib import Path

import numpy as np
import openmc
from openmc.data.endf import Evaluation, get_head_record, get_tab1_record

from test005_pile_a_flibe import flibe, settings, run

SCRIPT_DIR = Path(__file__).resolve().parent
STATEPOINT = SCRIPT_DIR / "outputs" / f"statepoint.{settings.batches}.h5"
EXTRA      = {"(n,2n)": 1, "(n,2na)": 1, "(n,3na)": 2, "(n,2np)": 1}  # Extra neutrons per reaction
BE9_GAMMA  = Evaluation(SCRIPT_DIR / "g-004_Be_009.endf")


def photonuclear_xs(mt):
    """Be-9 photonuclear cross section for reaction mt: E [eV] -> sigma [b]."""
    section = StringIO(BE9_GAMMA.section[3, mt])
    get_head_record(section)
    return get_tab1_record(section)[1]


run()

with openmc.StatePoint(STATEPOINT) as sp:
    photons    = sp.get_tally(name="photon spectrum")
    production = sp.get_tally(name="neutron production")
    histories  = sp.n_particles * sp.n_batches

# Photoneutrons. Bins are added in quadrature, which ignores correlations between them.
edges = photons.find_filter(openmc.EnergyFilter).values
mid   = (edges[:-1] + edges[1:]) / 2
sigma = photonuclear_xs(29)(mid) + photonuclear_xs(28)(mid) + 2 * photonuclear_xs(16)(mid)  # [b]
n_be9 = flibe.get_nuclide_atom_densities()["Be9"]  # [atoms/b-cm]
photoneutrons     = n_be9 * np.sum(sigma * photons.mean.ravel())
photoneutrons_err = n_be9 * np.sqrt(np.sum((sigma * photons.std_dev.ravel())**2))

# (n,xn) extra neutrons by nuclide and reaction
rows = []
for nuclide in production.nuclides:
    for score, extra in EXTRA.items():
        mean, err = (production.get_values(scores=[score], nuclides=[nuclide], value=v).item() for v in ("mean", "std_dev"))
        if mean > 0:
            rows.append((f"{nuclide} {score}", extra * mean, extra * err))
nxn = sum(r[1] for r in rows)

lines = [f"Extra neutrons per 14.07 MeV source neutron ({histories:.0e} histories)"]
for name, mean, err in sorted(rows, key=lambda r: -r[1]):
    lines.append(f"  {name:16s} {mean:.4e} ± {err:.1e}   {100 * mean / nxn:7.3g}% of (n,xn)")
lines.append(f"  {'all (n,xn)':16s} {nxn:.4e}")
lines.append(f"  {'Be9 (γ,xn)':16s} {photoneutrons:.4e} ± {photoneutrons_err:.1e}   {100 * photoneutrons / nxn:7.3g}% of (n,xn)")
lines.append("Comment. Net gain, not neutrons emitted\nReactions per source neutron x extra neutrons per reaction,\n1 for (n,2n), (n,2na), (n,2np), and (γ,n2α); 2 for (n,3na).\neg. Be9 (n,2n) emits twice the value shown.")

result = "\n".join(lines) + "\n"
print("\n" + result)
(SCRIPT_DIR / "test005_result.txt").write_text(result, encoding="utf-8")
