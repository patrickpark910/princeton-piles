"""Calculate passive DU emission in short-chain secular equilibrium, independently of C02."""

import json
import math

import pandas as pd
from openmc.deplete import Chain

from python.c_gamma import DU_CODE, EDGES, PLATE_CM, case_parser, signature
from python.pile_c import DU_EDGE_CM, PileC, cube_layout
from python.postprocess import write_passive


def equilibrium(chain, uranium_atoms):
    """Balance short-lived daughter activities, stopping before U-234 and Pa-231."""
    activities = {n: count * math.log(2) / chain[n].half_life for n, count in uranium_atoms.items()}
    atoms = dict(uranium_atoms)
    for parent, daughter in (("U238", "Th234"), ("Th234", "Pa234_m1"),
                             ("Pa234_m1", "Pa234"), ("U235", "Th231")):
        branch = sum(d.branching_ratio for d in chain[parent].decay_modes if d.target == daughter)
        if not branch:
            raise ValueError(f"Missing {parent} to {daughter} branch in the depletion chain")
        activities[daughter] = activities[parent] * branch
        atoms[daughter] = activities[daughter] * chain[daughter].half_life / math.log(2)
    return atoms, activities


def main():
    args = case_parser(__doc__).parse_args()
    path = args.case_dir / "c04"
    pile = PileC()
    pile.build_pile_materials()
    volume = len(cube_layout(DU_CODE, PLATE_CM)) * DU_EDGE_CM**3
    chain = Chain.from_xml(args.chain_file)
    atoms, activities = equilibrium(chain, pile.m_du.get_nuclide_atoms(volume))
    path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"atoms": atoms, "activity_Bq": activities}).to_csv(
        path / "passive_inventory.csv", index_label="nuclide")
    write_passive(path / "passive.csv", chain, atoms, EDGES, origin="du_passive")
    (path / "inputs.json").write_text(json.dumps(signature(args.chain_file), indent=2) + "\n")
    print(f"Passive DU inventory and spectrum saved in {path}")


if __name__ == "__main__":
    main()
