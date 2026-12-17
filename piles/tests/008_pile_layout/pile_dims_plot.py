"""U-238 loading versus the thickness of each outer PTFE plate."""

from pathlib import Path
from runpy import run_path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.ticker import MultipleLocator

HERE = Path(__file__).resolve().parent
ARIAL = HERE.parents[1] / "figures" / "fonts" / "arial.ttf"
material = run_path(str(HERE / "pile_quantities.py"))
CUBE_CM = material["L_CUBE"]
N_SIDE = 5
N_DU = 9
CM_PER_INCH = 2.54
DU_CM3 = N_DU * CUBE_CM**3
U238_KG = DU_CM3 * material["DU_DENSITY"] * (1 - material["DU_ENRICH"]) / 1000

# C2F4 and Li2BeF4 each have four F atoms per formula unit. The common
# 4 * N_A cancels in the ratio of fluorine number densities. At equal
# fluorine inventory, loading scales inversely with the required volume.
FLIBE_SCALE = (material["FLIBE_DENSITY"] / material["FLIBE_AMU"]) / (
    material["PTFE_DENSITY"] / material["PTFE_AMU"]
)


def ptfe_loading(thickness_cm, rows=5):
    """Return kg U-238 per cubic metre of PTFE, including inactive cells."""
    side_cm = N_SIDE * CUBE_CM + 2 * thickness_cm
    height_cm = rows * CUBE_CM + 2 * thickness_cm
    ptfe_cm3 = side_cm**2 * height_cm - DU_CM3
    return U238_KG / (ptfe_cm3 * 1e-6)


@plt.rc_context({"font.family": "Arial", "text.color": "black",
                 "axes.labelcolor": "black", "pdf.fonttype": 42})
def main():
    font_manager.fontManager.addfont(ARIAL)
    thickness = np.linspace(0, 2 * CM_PER_INCH, 501)
    fig, ax = plt.subplots(figsize=(8, 5.2), layout="constrained")
    fig.suptitle("U-238 loading for arrays with 9 DU cubes", fontsize=15)
    print("Array      Plate (cm)   kg(U-238)/m³(PTFE)   kg(U-238)/m³(FLiBe)")
    for rows, color, style in [(5, "#176784", "-"), (3, "#c45716", "--")]:
        for cm in (1.0, 2.0, 2.54):
            ptfe = ptfe_loading(cm, rows)
            print(f"5 × {rows} × 5  {cm:10.2f}   {ptfe:18.3f}   {ptfe * FLIBE_SCALE:19.3f}")
        ax.plot(
            thickness, ptfe_loading(thickness, rows), color=color,
            linestyle=style, linewidth=2.6, label=f"5 × {rows} × 5",
        )
    legend = ax.legend(
        loc="upper right", fontsize=11, handlelength=3,
        fancybox=False, edgecolor="black", framealpha=1,
    )
    legend.get_frame().set_linewidth(0.6)
    ax.set_xlim(0, thickness[-1])
    ax.set_xlabel("Plate thickness per face (cm)", labelpad=7)
    ax.set_ylabel("kg(U-238) / m³(PTFE)", labelpad=9)
    ax.xaxis.set_major_locator(MultipleLocator(0.5))
    ax.grid(color="#dce3e8", linewidth=0.7)
    ax.set_axisbelow(True)

    top = ax.secondary_xaxis(
        "top", functions=(lambda cm: cm / CM_PER_INCH, lambda inch: inch * CM_PER_INCH)
    )
    top.set_xlabel("Plate thickness per face (in)", labelpad=7)
    top.xaxis.set_major_locator(MultipleLocator(0.25))
    right = ax.secondary_yaxis(
        "right", functions=(lambda y: y * FLIBE_SCALE, lambda y: y / FLIBE_SCALE)
    )
    right.set_ylabel("kg(U-238) / m³(FLiBe)", labelpad=9)
    for axis in (ax, top, right):
        axis.tick_params(direction="in", colors="black", pad=5)

    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"pile_dims_plot.{ext}", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    main()
