"""Build an offline HTML explorer from a completed Pile C case. No OpenMC dependency."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DEFAULT_CASE = ROOT / "outputs/c/ptfe_294K_coll2_du9a_s10cm_p2.54cm_1e5x100"
TEMPLATE = ROOT / "python/pile_c_results.html"
FIGURE = ROOT / "figures/pile_c_gammas.html"
KEYS = ("fp", "ptfe", "du_passive", "du_activation", "du_prompt")
RATE = "photons_per_s"


def load_case(case):
    """Pack occupied bins, grouped by origin. Preserve full precision for tables."""
    inputs = json.loads((case / "inputs.json").read_text())
    delayed = json.loads((case / "c03/inputs.json").read_text())
    passive = json.loads((case / "c04/inputs.json").read_text())
    if any(inputs.get(k) != v or delayed.get(k) != v for k, v in passive.items()):
        raise ValueError("C02–C04 metadata disagree. Use outputs from one case.")
    times = delayed["cooling_times_s"]
    tables = case / "analysis/tables"
    high = pd.read_csv(tables / "above_2MeV.csv")
    lines = pd.read_csv(tables / "pa234m_vs_f18.csv")
    if (high.phase.tolist() != ["before", "beam_on"] + ["beam_off"] * len(times)
            or high.seconds_after_shutoff.iloc[2:].tolist() != times
            or lines.seconds_after_shutoff.tolist() != times):
        raise ValueError("Inconsistent time samples. Regenerate the analysis tables.")
    edges = {}

    def spectrum(path, prompt=False):
        frame = pd.read_csv(path, usecols=["origin", "nuclide", "E_low_keV", "E_high_keV", RATE])
        if prompt:
            frame.origin = frame.origin.replace({"du": "du_prompt", "ptfe": "ptfe_prompt"})
        if not set(frame.origin).issubset((*KEYS, "ptfe_prompt")):
            raise ValueError(f"Unknown photon origin in {path}")
        if not np.isfinite(frame[RATE]).all() or (frame[RATE] < 0).any():
            raise ValueError(f"Invalid emission rates in {path}")
        return frame

    def pack(frame):
        bins = {}
        grouped = frame.groupby(["origin", "E_low_keV", "E_high_keV"])[RATE].sum()
        for (key, lo, hi), rate in grouped.items():
            code = edges.setdefault((lo, hi), len(edges))
            bins.setdefault(key, []).extend((code, float(f"{rate:.8g}")))
        return bins

    prompt = spectrum(case / "c02/prompt.csv", prompt=True)
    background = spectrum(case / "c04/passive.csv")
    line_rows = lines.to_numpy().tolist()
    snapshots = []
    for i, t in enumerate(times):
        frame = spectrum(case / f"c03/delayed_t+{t:06d}s.csv")
        # Rank all relevant emitters by their integrated >=2 MeV rates, not their peak bins.
        top = (frame.loc[(frame.E_low_keV >= 2000) & (frame.origin == "fp")]
               .groupby("nuclide")[RATE].sum().nlargest(10))
        snapshots.append(dict(bins=pack(frame), top=list(top.items())))
        total = frame.loc[frame.E_low_keV >= 2000].groupby("origin")[RATE].sum()
        for origin in ("fp", "ptfe", "du_activation"):
            if not np.isclose(total.get(origin, 0.), high.iloc[i + 2][origin], rtol=1e-7, atol=1e-60):
                raise ValueError(f"Stale {origin} summary at {t} s. Regenerate the analysis tables.")

    # Limit embedded metadata to the physical parameters. Avoid exporting local paths.
    meta = {k: inputs[k] for k in ("excalibur_mode", "du_code", "cube_count", "standoff_cm",
            "cube_edge_cm", "plate_cm", "width_cm", "u238_kg", "ptfe_mass_kg", "temperature_K",
            "source_neutrons_per_s", "source_to_face_cm", "neutrons", "cycles", "u235_wt_percent")}
    meta["irradiation_s"] = delayed["irradiation_s"]
    neutron = pd.read_csv(case / "c02/front_face_spectrum.csv")
    reactions = pd.read_csv(case / "c02/reaction_rates.csv")
    inventory = pd.read_csv(case / "c04/passive_inventory.csv")
    fixed = {**pack(background), **pack(prompt)}
    return dict(meta=meta, times=times, fixed=fixed, edges=list(edges), snaps=snapshots,
                high=high.fillna("").to_dict("records"), lines=line_rows,
                peaks=pd.read_csv(tables / "dominant_signals.csv").fillna("").to_dict("records"),
                inventory=inventory.to_dict("records"), reactions=reactions.to_dict("records"),
                neutron=neutron.to_dict("records"))


def build(case, output):
    data = json.dumps(load_case(case), allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    page = TEMPLATE.read_text(encoding="utf-8").replace("<!--CASE_DATA-->", data)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", type=Path, default=DEFAULT_CASE)
    parser.add_argument("--output", type=Path, default=FIGURE)
    args = parser.parse_args()
    build(args.case_dir, args.output)
