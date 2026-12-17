"""Combine C02–C04 pile emission rates into tables and cooling curves."""

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import pandas as pd

from python.c_gamma import DECAY_TIMES, IR_TIME, PA_EV, case_parser
from python.parameters import DIR_FIGURES, DT_SOURCE_RATE
from python.pile_c_figures import time_figure, URANIUM, PASSIVE, PTFE
from python.pile_c_tables import write_tables

RATE = "photons_per_s"
PA = "Pa234m_1001keV_per_s"
F18 = "F18_511keV_per_s"
ORIGINS = ("fp", "du_activation", "du_passive", "du_prompt", "ptfe")


def read_spectrum(path, allowed):
    df = pd.read_csv(path)
    if not set(df.origin).issubset(allowed):
        raise ValueError(f"Unexpected origin in {path}")
    if ((df.E_low_keV < 2000) & (df.E_high_keV > 2000)).any():
        raise ValueError(f"Missing 2 MeV bin boundary in {path}")
    return df


def line(df, nuclide, energy_kev):
    match = (df.nuclide == nuclide) & (df.E_low_keV <= energy_kev) & (df.E_high_keV > energy_kev)
    return df.loc[match, RATE].sum()


def summarize(case):
    """Keep beam-on (end of irradiation) and beam-off at zero seconds distinct."""
    prompt = read_spectrum(case / "c02/prompt.csv", {"du", "ptfe"})
    prompt["origin"] = prompt.origin.replace({"du": "du_prompt"})
    prompt["source"] = "prompt"
    passive = read_spectrum(case / "c04/passive.csv", {"du_passive"})
    passive["source"] = "passive"
    pa = line(passive, "Pa234_m1", PA_EV / 1000)
    if pa <= 0:
        raise ValueError("Missing passive Pa-234m line. Check the chain and C04 inventory.")

    signals = {"f19": prompt.loc[prompt.nuclide == "F19", RATE].sum(),
               "prompt_du": prompt.loc[prompt.origin == "du_prompt", RATE].sum()}
    high, dominant, lines = [], [], []

    def record(phase, seconds, parts):
        row = {"phase": phase, "seconds_after_shutoff": seconds}
        frame = pd.concat(parts, ignore_index=True)
        above = frame[frame.E_low_keV >= 2000].groupby("origin")[RATE].sum()
        high.append({**row, **{o: above.get(o, 0.) for o in ORIGINS},
                     "du_total": sum(above.get(o, 0.) for o in ORIGINS if o != "ptfe")})
        # One strongest bin per emitter, ranked within each origin. Preserve bin bounds.
        if "fp" in above:
            dominant.append({**row, "origin": "fp", "source": "delayed", "nuclide": "all",
                             "E_low_keV": 2000., "E_high_keV": None, RATE: above["fp"]})
        peaks = frame.sort_values(RATE, ascending=False).drop_duplicates(["origin", "nuclide", "source"])
        peaks = peaks.groupby("origin").head(5)
        for peak in peaks.itertuples():
            dominant.append({**row, "origin": peak.origin, "source": peak.source,
                             "nuclide": peak.nuclide,
                             "E_low_keV": peak.E_low_keV, "E_high_keV": peak.E_high_keV,
                             RATE: peak.photons_per_s})

    record("before", None, [passive])
    for t in DECAY_TIMES:
        delayed = read_spectrum(case / f"c03/delayed_t+{t:06d}s.csv",
                                {"fp", "du_activation", "ptfe"})
        delayed["source"] = "delayed"
        if t == 0:
            ptfe = delayed[delayed.origin == "ptfe"]
            signals.update(n16=line(ptfe, "N16", 6129.), o19=line(ptfe, "O19", 1357.))
            record("beam_on", 0, [passive, delayed, prompt])
        record("beam_off", t, [passive, delayed])
        f18 = line(delayed[delayed.origin == "ptfe"], "F18", 511.)
        lines.append({"seconds_after_shutoff": t, PA: pa, F18: f18, "F18_over_Pa": f18 / pa})
    return pd.DataFrame(high), pd.DataFrame(dominant), pd.DataFrame(lines), signals


def crossovers(lines):
    """Interpolate log ratios only inside a measured time bracket."""
    times = lines.seconds_after_shutoff.to_numpy()
    ratios = lines.F18_over_Pa.to_numpy()
    for target in (1., 0.01):
        status, time = "not_reached", None
        if ratios[0] <= target:
            status, time = "at_or_below_at_shutoff", 0.
        else:
            for i in range(1, len(times)):
                if ratios[i] <= target:
                    a, b = ratios[i - 1], ratios[i]
                    if b > 0:
                        fraction = math.log(target / a) / math.log(b / a)
                        time = times[i - 1] + fraction * (times[i] - times[i - 1])
                        status = "log_interpolated"
                    else:
                        status = "zero_endpoint"
                    break
        yield {"F18_over_Pa": target, "seconds_after_shutoff": time, "status": status}


def main():
    parser = case_parser(__doc__, chain=False)
    parser.add_argument("--figures-dir", type=Path, default=DIR_FIGURES,
                        help="Directory for Pile C PDFs and PNGs (default: piles/figures).")
    args = parser.parse_args()
    case = args.case_dir
    inputs = json.loads((case / "inputs.json").read_text())
    passive = json.loads((case / "c04/inputs.json").read_text())
    delayed = json.loads((case / "c03/inputs.json").read_text())
    if any(inputs.get(k) != v or delayed.get(k) != v for k, v in passive.items()):
        raise ValueError("C02–C04 use different case inputs or decay chains.")
    if delayed["irradiation_s"] != IR_TIME or delayed["cooling_times_s"] != list(DECAY_TIMES):
        raise ValueError("C03 used a different irradiation or cooling schedule.")
    high, dominant, lines, signals = summarize(case)
    tables, figures = case / "analysis/tables", args.figures_dir
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    high.to_csv(tables / "above_2MeV.csv", index=False)
    dominant.to_csv(tables / "dominant_signals.csv", index=False)
    lines.to_csv(tables / "pa234m_vs_f18.csv", index=False)
    pd.DataFrame(crossovers(lines)).to_csv(tables / "crossover_times.csv", index=False)
    write_tables(tables / "pile_c_tables.tex", high, lines, signals,
                 inputs.get("source_neutrons_per_s", DT_SOURCE_RATE), delayed["irradiation_s"])
    time_figure(high[high.phase == "beam_off"],
                [("fp", "FP decay", URANIUM), ("du_passive", r"DU $\alpha$-decay", PASSIVE),
                 ("ptfe", "PTFE activation", PTFE)],
                r"$E_\gamma \geq$ 2 MeV photon emission [$\gamma$/s]",
                figures / "pile_c_above_2MeV_vs_time")
    time_figure(lines, [(PA, r"$^{234m}$Pa (1,001 keV)", URANIUM),
                        (F18, r"$^{18}$F (511 keV)", PTFE)],
                r"Line photon emission [$\gamma$/s]", figures / "pile_c_pa234m_vs_f18",
                line_comparison=True)
    print(f"Emission tables saved in {tables} and figures in {figures}")


if __name__ == "__main__":
    main()
