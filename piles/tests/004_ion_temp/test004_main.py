"""
Beam-target neutron spectrum of the Thermo Scientific P385 at maximum yield,
and the ion_temp [eV] that openmc.stats.fusion_neutron_spectrum(ion_temp, 'DT')
(Ballabio et al. 1998 width) needs to reproduce its width.

Beam composition and energies: Jeon, Goldston & Gilson (2024), Table I.
Target: ~1.5 um Ti loaded with 1.85 hydrogenic atoms/Ti, n_T = n_D = 0.925 n_Ti.
Cross section: Bosch & Hale (1992) T(d,n)4He.
Stopping: ICRU-49 proton parametrisation (as coded in Geant4 G4BraggModel),
velocity-scaled for D and T, Bragg's rule for TiH(1.85).
Kinematics: relativistic two-body, isotropic in the CM frame.
"""
import numpy as np

rng = np.random.default_rng(1)

# ---------------- constants ----------------
m_n, m_d, m_t, m_a = 939.56542, 1875.61294, 2808.92113, 3727.37941  # MeV
amu = 931.49410
mass_amu = {"D": m_d / amu, "T": m_t / amu}
e = 1.602176634e-19

# ICRU49 proton stopping coefficients (eV / 1e15 atoms/cm2), E in keV/amu
ICRU = {
    1: (1.254, 1.440, 242.6, 1.200e4, 0.1159),
    22: (4.858, 5.489, 5260.0, 651.1, 8.930e-3),
}


def s_elem(Z, T):
    """Electronic stopping of a proton of T keV/amu in element Z."""
    T = np.asarray(T, float)
    a0, a1, a2, a3, a4 = ICRU[Z]
    fac = np.where(T < 10.0, np.sqrt(np.clip(T, 1e-9, None) * 0.1), 1.0)
    Tc = np.maximum(T, 10.0)
    slow = a1 * Tc**0.45
    shigh = np.log(1.0 + a3 / Tc + a4 * Tc) * a2 / Tc
    return slow * shigh * fac / (slow + shigh)


def s_mol(T_per_amu, x=1.85):
    """Stopping per TiH_x molecule, eV per 1e15 molecules/cm2."""
    return s_elem(22, T_per_amu) + x * s_elem(1, T_per_amu)


def sigma_dt(E_cm_keV):
    """Bosch-Hale T(d,n)a cross section, mb, E_cm in keV."""
    E = np.asarray(E_cm_keV, float)
    BG = 34.3827
    A = (6.927e4, 7.454e8, 2.050e6, 5.2002e4, 0.0)
    B = (6.38e1, -9.95e-1, 6.981e-5, 1.728e-4)
    S = (A[0] + E * (A[1] + E * (A[2] + E * (A[3] + E * A[4])))) / (
        1 + E * (B[0] + E * (B[1] + E * (B[2] + E * B[3])))
    )
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        out = S / (E * np.exp(BG / np.sqrt(E)))
    return np.nan_to_num(out)


def ecm(species, E_lab):
    """CM energy for a beam ion of lab energy E_lab hitting the other isotope at rest."""
    mp = m_d if species == "D" else m_t
    mt = m_t if species == "D" else m_d
    return E_lab * mt / (mp + mt)


# ---------------- P385 operating point ----------------
CASES = {
    "A3083 (90 uA, 140 kV)": (90e-6, 140.0),
    "A3082 (70 uA, 130 kV)": (70e-6, 130.0),
}

# (label, species, energy fraction of eV_acc, nuclei per second per (I/e))
COMPONENTS = [
    ("D+  (atomic)", "D", 1.0, 0.05),
    ("T+  (atomic)", "T", 1.0, 0.05),
    ("DD+ (D)", "D", 0.5, 0.45),
    ("TT+ (T)", "T", 0.5, 0.45),
    ("DT+ (D)", "D", 0.4, 0.45),
    ("DT+ (T)", "T", 0.6, 0.45),
]

n_ti = 4.5e22  # Ti atoms / cm3 for TiH~1.85-2 (rho ~3.8 g/cc); only used for the range check
# All ranges come out < 1.5 um, so the target is "thick" for every beam component.


def kinematics(species, E_keV, cos_cm):
    mp = m_d if species == "D" else m_t
    mt = m_t if species == "D" else m_d
    Ep = E_keV * 1e-3 + mp
    p = np.sqrt(Ep**2 - mp**2)
    s = mp**2 + mt**2 + 2 * Ep * mt
    rs = np.sqrt(s)
    En_star = (s + m_n**2 - m_a**2) / (2 * rs)
    pn_star = np.sqrt(En_star**2 - m_n**2)
    beta = p / (Ep + mt)
    gam = 1 / np.sqrt(1 - beta**2)
    En = gam * (En_star + beta * pn_star * cos_cm)
    pz = gam * (pn_star * cos_cm + beta * En_star)
    pt = pn_star * np.sqrt(1 - cos_cm**2)
    cos_lab = pz / np.sqrt(pz**2 + pt**2)
    return (En - m_n) * 1e6, cos_lab  # eV, cos


def kt_from_sigma(sig_eV, e0_eV, m_rat=5.0):
    """Invert openmc.stats.muir: std = sqrt(2 e0 kT / m_rat)."""
    return sig_eV**2 * m_rat / (2 * e0_eV)


def ballabio_std(T_eV):
    """Std [eV] of openmc.stats.fusion_neutron_spectrum(T_eV, 'DT') (Ballabio 1998)."""
    T = T_eV * 1e-3
    if T <= 40.0:
        dw = 5.1068e-4 / (1 + 7.6223e-3 * T**1.78) * T ** (2 / 3) + 8.7691e-5 * T
    else:
        dw = 2.0199e-3 + 5.9501e-5 * T
    return 177.259 * (1 + dw) * np.sqrt(T) * 1e3 / (2 * np.sqrt(2 * np.log(2)))


def ion_temp_from_sigma(sig_eV):
    """Ion temperature [eV] for fusion_neutron_spectrum with this std (bisection)."""
    lo, hi = 1e-3, 99_999.0
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if ballabio_std(mid) < sig_eV else (lo, mid)
    return np.sqrt(lo * hi)


for case, (I, V) in CASES.items():
    print("=" * 72)
    print(case)
    print("=" * 72)
    ions_per_s = I / e
    samples_E, samples_c, samples_w = [], [], []
    total = 0.0
    rows = []
    for label, sp, frac, mult in COMPONENTS:
        E0 = frac * V  # keV per nucleus
        Egrid = np.linspace(0.5, E0, 4000)
        Tamu = Egrid / mass_amu[sp]
        S = s_mol(Tamu) * 1e-15  # eV cm2 per molecule
        sig = sigma_dt(ecm(sp, Egrid)) * 1e-27  # cm2
        dfdE = 0.925 * sig / S  # per eV of slowing
        f = np.trapezoid(dfdE, Egrid * 1e3)
        # range check
        R_cm = np.trapezoid(1.0 / (S * n_ti), Egrid * 1e3)
        rate = mult * ions_per_s * f
        total += rate
        rows.append((label, E0, f, rate, R_cm * 1e4))
        # sample reacting energies for the spectrum
        N = 400_000
        pdf = dfdE / dfdE.sum()
        Es = rng.choice(Egrid, size=N, p=pdf)
        c = rng.uniform(-1, 1, N)
        En, cl = kinematics(sp, Es, c)
        samples_E.append(En)
        samples_c.append(cl)
        samples_w.append(np.full(N, rate / N))
    print(f"{'component':14s} {'E/nucleus':>10s} {'fus/ion':>10s} {'n/s':>10s} {'share':>7s} {'range um':>9s}")
    for label, E0, f, rate, R in rows:
        print(f"{label:14s} {E0:8.1f} keV {f:10.2e} {rate:10.2e} {rate/total:7.1%} {R:9.2f}")
    print(f"Total thick-target yield (ideal TiH1.85, no impurities): {total:.2e} n/s")

    E = np.concatenate(samples_E)
    c = np.concatenate(samples_c)
    w = np.concatenate(samples_w)
    mean = np.average(E, weights=w)
    sd = np.sqrt(np.average((E - mean) ** 2, weights=w))
    print(f"\n4pi spectrum: mean {mean/1e6:.4f} MeV, std {sd/1e3:.0f} keV, "
          f"min {E.min()/1e6:.3f}, max {E.max()/1e6:.3f} MeV")
    print(f"   -> Muir kT = {kt_from_sigma(sd, mean):,.1f} eV, "
          f"Ballabio ion_temp = {ion_temp_from_sigma(sd):,.1f} eV")

    print("\nBy lab angle from the beam axis:")
    for ang, half in [(0, 2.5), (45, 2.5), (90, 2.5), (90, 9.0), (135, 2.5), (180, 2.5)]:
        lo = np.cos(np.radians(min(180.0, ang + half)))
        hi = np.cos(np.radians(max(0.0, ang - half)))
        m = (c >= lo) & (c <= hi)
        mu = np.average(E[m], weights=w[m])
        s_ = np.sqrt(np.average((E[m] - mu) ** 2, weights=w[m]))
        print(f"  {ang:3d} deg +/- {half:3.1f}: mean {mu/1e6:.4f} MeV, std {s_/1e3:6.1f} keV, "
              f"Muir kT = {kt_from_sigma(s_, mu):10,.1f} eV, "
              f"Ballabio ion_temp = {ion_temp_from_sigma(s_):10,.1f} eV")
    print()