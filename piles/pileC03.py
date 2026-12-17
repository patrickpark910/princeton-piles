"""Read the C02 statepoint and calculate delayed photons by material and production path."""

import json
from xml.etree import ElementTree

import openmc

from python.c_gamma import DECAY_TIMES, EDGES, IR_TIME, case_parser, signature
from python.irradiate import activation_inputs, irradiate, write_delayed
from python.parameters import A03_FISSION_YIELD_EV, N_CYCLES


def read_materials(path, ids):
    """Recover C02's exact material compositions, volumes and IDs, excluding the facility."""
    xml = ElementTree.parse(path).getroot().find("materials")
    return [openmc.Material.from_xml_element(xml.find(f"material[@id='{ids[key]}']"))
            for key in ("ptfe", "du")]


def inventories(chain, initial, rates, material_ids, du_id):
    produced = {}
    for i, (inventory, mat_id) in enumerate(zip(initial, material_ids, strict=True)):
        yields = chain.fission_yields[i]
        matrix = chain.form_matrix(rates[i], yields)
        if mat_id == du_id:
            # Suppress product births only. Fission still removes its parent.
            no_yields = chain.form_matrix(rates[i], {name: {} for name in yields})
            atoms = irradiate(chain, matrix, inventory, IR_TIME, without_yields=no_yields)
            produced["du_activation"] = atoms[:, 1]
            produced["fp"] = atoms[:, 2]
        else:
            produced["ptfe"] = irradiate(chain, matrix, inventory, IR_TIME)[:, 1]
    return produced


def main():
    parser = case_parser(__doc__)
    args = parser.parse_args()
    case = args.case_dir
    statepoint = case / "c02" / f"statepoint.{N_CYCLES}.h5"
    if not statepoint.is_file():
        parser.error(f"Run C02 first. Missing {statepoint}")
    summary = json.loads((case / "inputs.json").read_text())
    inputs = signature(args.chain_file)
    if any(summary.get(k) != v for k, v in inputs.items()):
        parser.error("C02 inputs or depletion chain differ from the current C03 case.")
    ids = summary["material_ids"]
    materials = read_materials(case / "c02" / "model.xml", ids)
    with openmc.StatePoint(statepoint, autolink=False) as sp:
        for name in ("neutron flux by material", "neutron microscopic reaction rates by material (micro_xs*phi)"):
            bins = sp.get_tally(name=name).find_filter(openmc.MaterialFilter).bins
            if list(bins) != [m.id for m in materials]:
                raise ValueError(f"Unexpected material order for {name}")
        chain, initial, rates, mat_ids = activation_inputs(sp, materials, args.chain_file)
    produced = inventories(chain, initial, rates, mat_ids, ids["du"])
    write_delayed(case / "c03", chain, produced, DECAY_TIMES, EDGES)
    inputs.update(irradiation_s=IR_TIME, cooling_times_s=DECAY_TIMES,
                  fission_yield_energy_eV=A03_FISSION_YIELD_EV)
    (case / "c03/inputs.json").write_text(json.dumps(inputs, indent=2) + "\n")


if __name__ == "__main__":
    main()
