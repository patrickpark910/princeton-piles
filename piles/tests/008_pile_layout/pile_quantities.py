import numpy as np

Y = 5*5.08 + 2*2.00
Z = 3*5.08 + 2*2.00 # 5*5.08 + 2*2.00
X = 5*5.08 + 2*2.00
PILE_DIMS = [Y, Z, X] # [35.56, 35.56, 35.56,]  # [cm] (y, z, x) of pile # 28, 26, 30

DU_ENRICH  = 0.002 # [wt%] U-235 in DU

U238_AMU   = 238.050786936
U235_AMU   = 235.043928117

DU_DENSITY    = 18.90
PTFE_DENSITY  =  2.20
FLIBE_DENSITY =  1.95

PTFE_AMU  = 4*18.998 + 2*12.011
FLIBE_AMU = 4*18.998 + 2*6.941 + 9.0122

L_CUBE  = 2 * 2.54  # [cm] edge length of DU cube
N_CUBES = [0.03, 1, 2, 3, 4, 5, 6, 8, 9]


def main():

    print(f"==============================")

    pile_cm3 = np.prod(PILE_DIMS)
    borders  = [round(d - 5*L_CUBE,4) for d in PILE_DIMS]

    print(f"pile dims    = {PILE_DIMS} cm")
    print(f"pile borders = {borders} cm")

    for N in N_CUBES:
        
        ptfe_cm3  = pile_cm3 - L_CUBE**3 * N
        flibe_cm3 = ptfe_cm3 * PTFE_DENSITY / FLIBE_DENSITY * FLIBE_AMU / PTFE_AMU

        du_kg    = N * L_CUBE**3 * DU_DENSITY / 1000
        u238_kg  = du_kg * (1 - DU_ENRICH)

        print(f" ")
        print(f"{N} cubes" \
            f"\npile_cm3    = {pile_cm3:.2f} cm³" \
            f"\nptfe_cm3    = {ptfe_cm3:.2f} cm³" \
            f"\nflibe_cm3   = {flibe_cm3:.2f} cm³" \
            f"\ndu_kg       = {du_kg:.4f} kg" \
            f"\nu238_kg     = {u238_kg:.4f} kg" \
            f"\nU238/ptfe   = {(u238_kg / (ptfe_cm3 * 1e-6)):.3f} kg/m³" \
            f"\nU238/flibe  = {(u238_kg / (flibe_cm3 * 1e-6)):.3f} kg/m³")
        







if __name__ == "__main__":
    for n in N_CUBES:
        main()