"""Model Pile C01 with one to nine depleted-uranium cubes in PTFE."""

import argparse
import csv
from itertools import product
import json
import math
from pathlib import Path

import openmc
from PIL import Image

from python.parameters import DIR_OPENMC, N_CYCLES, N_PARTICLES
from python.pile_c import (
    COLLIMATOR_MODES, DEFAULT_DU_CODE, LAYOUT_PATH, PILE_EDGE_CM, PileC as PileC01,
    read_layouts, write_rates, write_spectrum,
)
from python.utilities import remove_intermediate_statepoints


STANDOFFS = [2]


def write_slice_plots(model, case_dir):
    plot_dir = case_dir / "plots"
    plot_dir.mkdir(exist_ok=True)
    # Keep plot-mode XML separate from the transport inputs in the case directory.
    settings = openmc.Settings()
    settings.run_mode = "plot"
    plot_model = openmc.Model(
        geometry=model.geometry, materials=model.materials, settings=settings, plots=model.plots
    )
    plot_model.plot_geometry(cwd=plot_dir)

    for plot in model.plots:
        png = plot_dir / f"{plot.filename}.png"
        ppm = png.with_suffix(".ppm")
        if not png.is_file() and ppm.is_file():
            with Image.open(ppm) as image:
                image.save(png)
        if not png.is_file():
            raise FileNotFoundError(f"OpenMC did not write the slice image: {png}")
        print(f"{plot.filename.capitalize()} slice: {png}", flush=True)


def run_case(standoff_cm, neutrons, cycles, output_dir, du_code=DEFAULT_DU_CODE, *,
             excalibur_mode="coll1", plot_only=False):
    model, summary = PileC01().build(standoff_cm, neutrons, cycles, du_code, excalibur_mode)
    particles = model.settings.particles
    particle_label = f"{particles:.0e}".replace("e+0", "e").replace("e+", "e")
    if int(float(particle_label)) != particles:
        particle_label = str(particles)
    standoff = str(standoff_cm).removesuffix(".0").zfill(2)
    loading = summary["loading_kg_u238_per_m3_ptfe"]
    folder_name = (f"c01_ptfe_{summary['temperature_K']:g}K_{loading:.3f}kgm3_{excalibur_mode}_du{du_code}_s{standoff}cm_{particle_label}x{cycles}")
    case_dir = output_dir / folder_name
    case_dir.mkdir(parents=True, exist_ok=True)

    print(f"Run directory: {case_dir}", flush=True)
    print(f"Pile depth: {summary['depth_cm']:.8g} cm", flush=True)
    print(f"Achieved loading: {loading:.8g} kg(u238)/m^3(ptfe)", flush=True)
    write_slice_plots(model, case_dir)
    if plot_only:
        return

    statepoint = case_dir / f"statepoint.{model.settings.batches}.h5"
    if statepoint.is_file():
        print(f"Reusing {statepoint.name}. Skipping OpenMC.", flush=True)
    else:
        (case_dir / "inputs.json").write_text(json.dumps(summary, indent=2) + "\n")
        model.run(cwd=case_dir)
        if not statepoint.is_file():
            raise FileNotFoundError(f"OpenMC finished without writing the final statepoint: {statepoint}")
        remove_intermediate_statepoints(case_dir, model.settings.batches)

    rates = case_dir / "reaction_rates.csv"
    rate, error = write_rates(statepoint, rates)
    print(f"Reaction rates: {rates}")
    spectrum = case_dir / "front_face_spectrum.csv"
    write_spectrum(statepoint, spectrum)
    print(f"Incident neutron spectrum: {spectrum}")

    return {
        "excalibur_mode": excalibur_mode,
        "du_code": du_code,
        "width_cm": PILE_EDGE_CM,
        "height_cm": PILE_EDGE_CM,
        "depth_cm": summary["depth_cm"],
        "standoff_cm": standoff_cm,
        "u238_fissions_per_s": rate,
        "u238_fissions_per_s_std_error": error,
        "case": case_dir.name,
    }


def positive_int(text):
    value = float(text)
    if not value.is_integer() or value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return int(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("-hh", "--help", action="help", help="Show this help message and exit.")
    parser.add_argument("-s", "--standoff-cm", type=float, nargs="+", default=STANDOFFS,
                        help="Gap between the Excalibur mouth and pile face.")
    parser.add_argument("--excalibur-mode", nargs="+", choices=COLLIMATOR_MODES, default=("coll1",),
                        help="One or more Excalibur collimator modes (default: coll1).")
    parser.add_argument("-np", "--neutrons", type=positive_int, default=N_PARTICLES)
    parser.add_argument("-nc", "--cycles", type=positive_int, default=N_CYCLES)
    parser.add_argument("--du-code", "--du-count", nargs="+", choices=read_layouts(),
                        default=(DEFAULT_DU_CODE,),
                        help=f"DU layout codes from {LAYOUT_PATH.name} (default: {DEFAULT_DU_CODE}).")
    parser.add_argument("--plot-only", action="store_true",
                        help="Generate both geometry slices for each case and skip neutron transport.")
    parser.add_argument("--output-dir", type=Path, default=DIR_OPENMC / "c01",
                        help="Root for C01 run directories and rankings (default: outputs/c01 under piles).")
    args = parser.parse_args()

    if any(not math.isfinite(value) or value < 0 for value in args.standoff_cm):
        parser.error("--standoff-cm values must be finite and nonnegative")

    for mode in dict.fromkeys(args.excalibur_mode):
        run_mode(args, mode, parser)


def run_mode(args, mode, parser):
    output_dir = args.output_dir.resolve()
    du_codes = tuple(dict.fromkeys(args.du_code))
    cases = []
    for du_code, standoff in product(du_codes, dict.fromkeys(args.standoff_cm)):
        try:
            result = run_case(
                standoff, args.neutrons, args.cycles, output_dir, du_code,
                excalibur_mode=mode, plot_only=args.plot_only,
            )
        except ValueError as exc:
            parser.error(f"{mode}, DU layout {du_code}, standoff {standoff:g} cm. {exc}")
        if result is not None:
            cases.append(result)

    if args.plot_only:
        return

    cases.sort(key=lambda case: -case["u238_fissions_per_s"])
    ranking_prefix = f"c01_{mode}_du" + "-".join(sorted(du_codes))
    ranking = output_dir / f"{ranking_prefix}_ranking.csv"
    with ranking.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["rank", *cases[0]])
        writer.writeheader()
        for rank, case in enumerate(cases, start=1):
            writer.writerow({"rank": rank, **case})

    best = cases[0]
    print(
        f"Highest estimated rate for {mode}: DU layout {best['du_code']}, "
        f"{best['standoff_cm']:g} cm standoff, {best['u238_fissions_per_s']:.6g} ± "
        f"{best['u238_fissions_per_s_std_error']:.6g} U-238 fissions/s (standard error)"
    )
    print(f"Ranking: {ranking}")


if __name__ == "__main__":
    main()
