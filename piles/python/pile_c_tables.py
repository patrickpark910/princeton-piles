"""LaTeX tables for the Pile C photon measurement protocol (requires booktabs)."""

from string import Template


class Table(Template):
    delimiter = "@"


def rate(value):
    """Round gamma/s for display, keeping the CSV values for computations."""
    if value == 0:
        return "0"
    if value >= 1e5 or value < 0.1:
        mantissa, exponent = f"{value:.2e}".split("e")
        return rf"{mantissa}\times10^{{{int(exponent)}}}"
    if value >= 100:
        return f"{value:,.0f}".replace(",", r"\,")
    return f"{value:.3g}"


def time_label(t):
    if t >= 3600:
        return f"{t / 3600:g}~h"
    if t >= 60:
        return f"{t / 60:g}~min"
    return f"{t:g}~s"


def write_tables(output, high, lines, signals, source_rate, irradiation_s):
    off = high[high.phase == "beam_off"].set_index("seconds_after_shutoff")
    fluorine = lines.set_index("seconds_after_shutoff").F18_511keV_per_s
    rows = []
    for row in high.itertuples():
        t = row.seconds_after_shutoff
        if row.phase == "before":
            label = "Before IR"
        elif row.phase == "beam_on":
            label = "Beam on"
        else:
            label = time_label(t)
            if t in (300, 450, 600):
                label = rf"\textbf{{{label}}}"
        ptfe = r"<10^{-6}" if 0 < row.ptfe < 1e-6 else rate(row.ptfe)
        rows.append(rf"    {label} & ${rate(row.fp)}$ & ${rate(row.du_total)}$ & ${ptfe}$ \\")
        if row.phase == "beam_on" or t in (60, 600, 28800):
            rows.append(r"    \midrule")
    output.write_text(TABLES.substitute(
        pa=rate(lines.Pa234m_1001keV_per_s.iloc[0]),
        f19=rate(signals["f19"]), prompt_du=rate(signals["prompt_du"]),
        n16=rate(signals["n16"]), o19=rate(signals["o19"]),
        f0=rate(fluorine[0]), f5=rate(fluorine[300]), f10=rate(fluorine[600]),
        f15=rate(fluorine[900]), f24=rate(fluorine[86400]), f36=rate(fluorine[129600]),
        fp0=rate(off.fp[0]), fp5=rate(off.fp[300]), fp10=rate(off.fp[600]),
        fp15=rate(off.fp[900]), passive=rate(off.du_passive[0]),
        strength=rate(source_rate), duration=time_label(irradiation_s),
        rows="\n".join(rows)), encoding="utf-8")


TABLES = Table(r"""% Requires \usepackage{booktabs}. Rates are emitted photons per second.
\begin{table}[htbp]
  \centering
  \caption{Selected photon signals in Pile~C before, during, and after
    irradiation (IR). Rates in parentheses are in $\gamma$/s.
    FP denotes fission products.}
  \label{tab:pile-c-signals}
  \small
  \setlength{\tabcolsep}{4pt}
  \begin{tabular}{@@{}l|l|l@@{}}
    \toprule
    Time & PTFE signals & Uranium signals \\
    \midrule
    Before IR & --- & $^{234\mathrm{m}}$Pa, $1\,001$~keV ($@pa$) \\
    \midrule
    During IR & $^{19}$F prompt ($@f19$) & DU prompt ($@prompt_du$) \\
    \midrule
    0~s & $^{16}$N, $6\,129$~keV ($@n16$) & FP $\geq 2$~MeV ($@fp0$) \\
        & $^{19}$O, $1\,357$~keV ($@o19$) & \\
        & $^{18}$F, 511~keV ($@f0$) & \\
    \midrule
    5--10~min & $^{18}$F, 511~keV & FP $\geq 2$~MeV \\
              & ($@f5$ to $@f10$) & ($@fp5$ to $@fp10$) \\
    15~min & $^{18}$F, 511~keV ($@f15$) & FP $\geq 2$~MeV ($@fp15$) \\
    \midrule
    24~h & $^{18}$F, 511~keV ($@f24$) & $^{234\mathrm{m}}$Pa, $1\,001$~keV ($@pa$) \\
    36~h & $^{18}$F, 511~keV ($@f36$) & $^{234\mathrm{m}}$Pa, $1\,001$~keV ($@pa$) \\
    \bottomrule
  \end{tabular}
  \par\smallskip
  \begin{minipage}{\linewidth}\footnotesize
    Prompt rates here include all energies. The passive $^{234\mathrm{m}}$Pa
    line persists throughout. The 5--10~min entries give the two endpoint rates.
  \end{minipage}
\end{table}

\begin{table}[htbp]
  \centering
  \caption{Emission rates of $E_\gamma\geq 2.0$~MeV photons in Pile~C
    by origin for a @duration irradiation at $@strength$~n/s.}
  \label{tab:pile-c-emission}
  \small
  \begin{tabular}{@@{}l|rr|r@@{}}
    \toprule
    Time after & \multicolumn{2}{c|}{U-derived [$\gamma$/s]} & PTFE \\
    beam-off & FP only & Total DU & [$\gamma$/s] \\
    \midrule
@rows
    \bottomrule
  \end{tabular}
  \par\smallskip
  \begin{minipage}{\linewidth}\footnotesize
    Total DU includes the FP contribution, passive decay ($@passive$~$\gamma$/s),
    other DU activation, and prompt emission while the beam is on.
    The beam-on row is evaluated at the end of IR. The 0~s row excludes
    prompt photons. Bold times mark the proposed measurement window.
  \end{minipage}
\end{table}
""")
