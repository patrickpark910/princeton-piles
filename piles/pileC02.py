"""Run C02 once to score the C01 neutron tallies, prompt photons and C03 inputs."""

import json

import openmc

from python.c_gamma import (DU_CODE, EDGES, MODE, PLATE_CM, STANDOFF_CM,
                            case_parser, signature)
from python.parameters import N_CYCLES, N_PARTICLES
from python.pile_c import PileC, write_rates, write_spectrum
from python.postprocess import write_prompt
from python.tallies import gamma_tallies
from python.utilities import remove_intermediate_statepoints


class PileC02(PileC):
    pile_code = "c02"

    def build_gamma_model(self, chain_file):
        model, summary = self.build(STANDOFF_CM, N_PARTICLES, N_CYCLES, DU_CODE, MODE,
                                    plate_cm=PLATE_CM)
        # Keep the two C01 tallies intact, including their names and filter order.
        u235 = openmc.Tally(name="U-235 fission")
        u235.filters = [self.du_filter, self.neutron_filter]
        u235.nuclides = ["U235"]
        u235.scores = ["fission"]
        model.tallies.append(u235)
        model.tallies.extend(gamma_tallies(self.cell_filter, self.neutron_filter,
                                           self.pile_materials, EDGES, chain_file))
        summary.update(signature(chain_file))
        summary["material_ids"] = {"ptfe": self.m_breeder.id, "du": self.m_du.id}
        return model, summary


def main():
    parser = case_parser(__doc__)
    parser.add_argument("--export-only", action="store_true", help="Write inputs without transport.")
    args = parser.parse_args()
    case = args.case_dir.resolve()
    path = case / "c02"
    inputs = case / "inputs.json"
    statepoint = path / f"statepoint.{N_CYCLES}.h5"
    pile = PileC02()
    model, summary = pile.build_gamma_model(args.chain_file)
    path.mkdir(parents=True, exist_ok=True)
    if statepoint.exists():
        if not inputs.is_file() or json.loads(inputs.read_text()) != summary:
            parser.error("Existing C02 statepoint has different or missing inputs. Choose a fresh --case-dir.")
        if args.export_only:
            parser.error("Cannot replace the inputs of a completed C02 run.")
        print(f"Reusing {statepoint}")
    else:
        inputs.write_text(json.dumps(summary, indent=2) + "\n")
        if args.export_only:
            model.export_to_model_xml(path / "model.xml")
            return
        model.run(cwd=path)
        if not statepoint.is_file():
            raise FileNotFoundError(statepoint)
        remove_intermediate_statepoints(path, N_CYCLES)

    origins = {n: label for material, label in [(pile.m_du, "du"), (pile.m_breeder, "ptfe")]
               for n in material.get_nuclides()}
    with openmc.StatePoint(statepoint, autolink=False) as sp:
        write_prompt(sp, path / "prompt.csv", origins)
    write_rates(statepoint, path / "reaction_rates.csv", include_u235=True)
    write_spectrum(statepoint, path / "front_face_spectrum.csv", summary["width_cm"])


if __name__ == "__main__":
    main()
