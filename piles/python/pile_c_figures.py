"""C02–C04 time series in the TEST002 Pile A single- and double-column styles."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter, NullLocator
from scipy.interpolate import PchipInterpolator

# Same colors, weights, marker order and spacing as TEST002/plot_together_1col.py.
# The shared Pile C imports load the repository's plotstyle.py (Arial, ticks, spines).
URANIUM = dict(color="#e37e00", marker="o", markersize=2.5, markerfacecolor="white",
               markeredgewidth=0.5, zorder=3)
PTFE = dict(color="#b41f24", marker="s", markersize=3, zorder=4)
PASSIVE = dict(color="#0047ba", marker="D", markersize=3, zorder=4)
WINDOW = (300., 600.)
PAD = 0.03
WIDTH = 0.5


def tick_label(seconds, narrow):
    if seconds == 0:
        return "0"
    if seconds >= 3600:
        return f"{seconds / 3600:g} h"
    if seconds >= 60:
        return f"{seconds / 60:g} " + ("m" if narrow else "min")
    return f"{seconds:g} s"


def draw_curve(ax, times, rates, label, style):
    """Interpolate in the same transformed coordinates as Pile A, only for display."""
    valid = rates > 0
    if not valid.any():
        return None
    transform = ax.xaxis.get_transform()
    for run in np.split(np.arange(len(times)), np.flatnonzero(np.diff(valid)) + 1):
        if not valid[run[0]] or len(run) < 2:
            continue
        u = transform.transform(times[run, None])[:, 0]
        fine = np.linspace(u[0], u[-1], 500)
        curve = PchipInterpolator(u, np.log10(rates[run]))
        ax.plot(transform.inverted().transform(fine[:, None])[:, 0], 10.**curve(fine),
                color=style["color"], linewidth=WIDTH, zorder=style["zorder"] - 1)
    ax.plot(times[valid], rates[valid], linestyle="none", **style)
    return Line2D([], [], linewidth=WIDTH, label=label, **style)


def time_figure(frame, series, ylabel, output, *, line_comparison=False):
    times = frame.seconds_after_shutoff.to_numpy(dtype=float)
    for narrow in (False, True):
        fig, ax = plt.subplots(figsize=(3.5 if narrow else 7.5, 2.5), layout="constrained")
        ax.set_xscale("symlog", linthresh=10.)
        handles = [draw_curve(ax, times, frame[key].to_numpy(), label, style)
                   for key, label, style in series]
        # Keep every sample marker, but leave room for labels on the extended 48 h axis.
        ticks = [0, 10, 60, 300, 600, 1800, 3600, 14400, 43200, 172800] if narrow else [
            0, 10, 60, 300, 600, 900, 1800, 3600, 7200, 14400, 28800, 61200, 86400, 172800]
        ax.set_xticks(ticks, [tick_label(t, narrow) for t in ticks], rotation=45)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.margins(x=PAD)
        # Retain the 5–10 min PTFE points and the late F-18 tail.
        bottom, top = (1e-4 if line_comparison else 1e-6), 1e8
        pad = 10. ** (PAD * np.log10(top / bottom))
        ax.set(yscale="log", ylim=(bottom / pad, top * pad),
               xlabel="Time after beam shutoff", ylabel=ylabel)
        ax.yaxis.set_minor_locator(LogLocator(base=10., subs=(1.,), numticks=100))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.axvspan(*WINDOW, color="#fff5cc", linewidth=0, zorder=0)
        if not narrow:
            ax.text(np.sqrt(np.prod(WINDOW)), 0.985 if line_comparison else 0.96, "counting\nwindow",
                    transform=ax.get_xaxis_transform(), ha="center", va="top")
        ax.grid(True, which="major", linewidth=0.5)
        ax.legend(handles=[h for h in handles if h is not None],
                  loc="lower left" if line_comparison else "upper right", frameon=False)
        stem = output.name + ("_1col" if narrow else "")
        for extension in ("pdf", "png"):
            fig.savefig(output.parent / f"{stem}.{extension}", dpi=200)
        plt.close(fig)
