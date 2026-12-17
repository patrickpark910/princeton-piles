"""Map total and energy-resolved neutron flux and activation rates in and around the C02 pile."""

import argparse
import json
from pathlib import Path

import numpy as np
import openmc

from python.c_flux import ENERGY_EDGES_EV, field_tallies, analyze
from python.c_activation import PITCH_CM, activation_tally
from python.c_gamma import DEFAULT_CASE, DU_CODE, MODE, PLATE_CM, STANDOFF_CM
from python.parameters import N_CYCLES, N_PARTICLES
from python.pile_c import PileC


class PileC05(PileC):
    pile_code = "c05"

    def build_flux_model(self):
        model, summary = self.build(STANDOFF_CM, N_PARTICLES, N_CYCLES, DU_CODE, MODE,
                                    plate_cm=PLATE_CM)
        # Anchor x at the collimator exit and round the coverage up to whole pixels.
        margin = summary["standoff_cm"]
        size = np.array([summary[k + "_cm"] for k in ("depth", "width", "height")])
        shape = np.ceil((size + 2 * margin) / PITCH_CM).astype(int)
        span = shape * PITCH_CM
        lower = np.array([-margin, -span[1] / 2, -span[2] / 2])
        upper = lower + span
        if (np.any(lower < summary["air_enclosure_lower_xyz_cm"]) or
                np.any(upper > summary["air_enclosure_upper_xyz_cm"])):
            raise ValueError("C05 mesh extends outside the air enclosure")
        mesh = openmc.RegularMesh()
        mesh.lower_left = lower
        mesh.upper_right = upper
        mesh.dimension = shape.tolist()
        model.tallies = field_tallies(mesh, self.neutron_filter, ENERGY_EDGES_EV)
        model.tallies.append(activation_tally(self, summary))

        # Avoid writing the large energy mesh every five batches.
        model.settings.statepoint = {"batches": [N_CYCLES]}
        summary.update(mesh_lower_xyz_cm=lower.tolist(), mesh_upper_xyz_cm=upper.tolist(),
                       mesh_shape_xyz=list(mesh.dimension), energy_edges_eV=ENERGY_EDGES_EV.tolist())
        return model, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", type=Path, default=DEFAULT_CASE,
                        help="Parent directory for the isolated c05/ outputs.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--export-only", action="store_true", help="Write XML and JSON only.")
    modes.add_argument("--analyze-only", action="store_true", help="Reprocess an existing statepoint.")
    args = parser.parse_args()
    path = args.case_dir.resolve() / "c05"
    inputs = path / "inputs.json"
    if args.analyze_only:
        summary = json.loads(inputs.read_text())
    else:
        if any(path.glob("statepoint.*.h5")):
            parser.error(f"Statepoint already in {path}. Use --analyze-only or a fresh --case-dir.")
        model, summary = PileC05().build_flux_model()
        path.mkdir(parents=True, exist_ok=True)
        inputs.write_text(json.dumps(summary, indent=2) + "\n")
        if args.export_only:
            model.export_to_model_xml(path / "model.xml")
            print(f"Exported C05 inputs to {path}")
            return
        model.run(cwd=path)

    statepoint = path / f"statepoint.{summary['cycles']}.h5"
    with openmc.StatePoint(statepoint, autolink=False) as sp:
        analyze(sp, summary, path)
    print(f"Saved C05 flux arrays and figures in {path}")


if __name__ == "__main__":
    main()
