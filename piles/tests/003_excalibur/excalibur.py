#!/usr/bin/env python3
"""
Excalibur OpenMC model — coll1, coll2 & modr modes.
=======================================================

Translated from the ZKP MCNP input deck and Jeon (2025) PhD dissertation.

Three operating modes:
  "coll1" — original collimator: 17.5° slit through steel + bpoly, 2″ (5.08 cm) tall
  "coll2" — coll1 with the mouth height widened to 18.76 cm; 14 MeV beam to target
  "modr"  — steel cylinder whole; MCNP offset wedge in bpoly only

Added from the MCNP deck:
  * Source: DT neutrons emitted isotropically over 4π from the target spot
    at the origin, energy from openmc.stats.fusion_neutron_spectrum
    (requires OpenMC ≥ 0.15.4).
  * Generator channel: r = 5.1 cm, tilted 10° toward −x (MCNP cell 10),
    with the P385's SS304 housing tube (MCNP cell 635) inside it.
  * Concrete floor and walls: TFTR Test Cell shell and labyrinth walls
    (MCNP cells 21–25).  The outer face of the concrete is the boundary.

Target: salt box (configurable depth), front face 1 m from Excalibur mouth.
NB. The salt box is commented out of the geometry (2026-11-01). The salt
material below is still built, but nothing is filled with it.

Two salt systems (+ air background):
  "fluoride"  → breeder: FLiBe (Li₂BeF₄)                    + fertile: UF₄
  "chloride"  → breeder: ClLiF (69.5 mol% LiCl–30.5% LiF) + fertile: UCl₃
  "air"       → salt box filled with air   (background spectra)

Normalisation: fixed-source results are per source neutron over 4π;
multiply by the generator yield (8.2e8 n/s) for absolute rates.

Usage:
    from excalibur import Excalibur

    ex = Excalibur("coll2", salt_type="fluoride", fertile_mol_pct=2.0)
    ex.model.export_to_model_xml("model.xml")

CLI:
    python excalibur.py -p        # plan + elevation plots
    python excalibur.py -r        # run
    python excalibur.py -p -r     # both
"""

import math
import openmc


# Generator channel (MCNP cell 10, RCC 101, TRCL): tube axis tilted 10° from
# +z toward −x; tube-frame z' = 0 at the target-end cap, target face at
# z' = 12.561 cm, which sits at the origin.
GEN_TILT_DEG = 10.0
GEN_TARGET_Z = 12.561

# TFTR Test Cell concrete (MCNP surfaces 109–164)
ROOM_INNER = (-398.78, 3138.17, -336.55, 4173.22, -83.82, 1577.34)
ROOM_OUTER = (-523.78, 3263.17, -461.55, 4298.22, -233.82, 1702.34)

SALT_FACE_X = 160.96    # salt-box front face, 1 m from the mouth
EAST_WALL_X = 436.88    # labyrinth wall downstream of the salt box


class Excalibur:
    """
    Parameterised OpenMC model of the Excalibur DT-neutron source
    with a molten-salt target box.

    Parameters
    ----------
    mode : str
        'coll2' (default), 'coll1', or 'modr'
    salt_type : str
        'fluoride' (FLiBe + UF₄), 'chloride' (ClLiF + UCl₃),
        or 'air' (empty box for background spectra).
    fertile_mol_pct : float
        Mole-percent fertile compound in the salt (0 = pure breeder),
        counted per component salt (MSRE-style convention):
        fluoride → mol% UF₄ among {LiF, BeF₂, UF₄};
        chloride → mol% UCl₃ among {LiCl, LiF, UCl₃}.
    u235_enrich : float
        Atom fraction U-235 in uranium (default 0.0072 = natural).
    salt_box_length : float
        Depth of the salt box along the beam axis (X) in cm.
        Default 10.0 cm.  Front face stays at x = 160.96 cm.
    ion_temp : float
        Ion temperature [eV] passed to fusion_neutron_spectrum
        (default 10 keV).
    """

    def __init__(self, mode="coll2", salt_type="fluoride",
                 fertile_mol_pct=0.0, u235_enrich=0.0072,
                 salt_box_length=10.0, ion_temp=565.6):

        if mode not in ("coll1", "coll2", "modr"):
            raise ValueError(f"mode must be 'coll1', 'coll2', or 'modr', got {mode!r}")
        if salt_type not in ("fluoride", "chloride", "air"):
            raise ValueError(f"salt_type must be 'fluoride', 'chloride', or 'air', got {salt_type!r}")
        if not 0 < salt_box_length < EAST_WALL_X - SALT_FACE_X:
            raise ValueError(f"salt_box_length must be in (0, {EAST_WALL_X - SALT_FACE_X:.2f}) cm, "
                             f"got {salt_box_length}")

        self.mode            = mode
        self.salt_type       = salt_type
        self.fertile_mol_pct = fertile_mol_pct
        self.u235_enrich     = u235_enrich
        self.salt_box_length = salt_box_length
        self.ion_temp        = ion_temp

        self.cells = {}
        self.surfs = {}

        self._build_materials()
        self._build_geometry()
        self._build_settings()
        self._build_plots()

        self.model = openmc.Model(
            materials = self.materials,
            geometry  = self.geometry,
            settings  = self.settings,
            plots     = self.plots,
        )

    # ================================================================
    #  MATERIALS
    # ================================================================

    def _build_materials(self):

        self.air = openmc.Material(name="Air")
        self.air.set_density("atom/b-cm", 5.0269e-05)
        self.air.add_nuclide("H1",   2.5956e-07)
        self.air.add_element("C",    7.4820e-09)
        self.air.add_nuclide("N14",  3.9127e-05)
        self.air.add_nuclide("O16",  1.0642e-05)
        self.air.add_element("Ar",   2.3230e-07)

        self.steel = openmc.Material(name="Carbon Steel")
        self.steel.set_density("g/cm3", 7.85)
        self.steel.add_element("C",  0.026,  "wo")
        self.steel.add_element("Si", 0.400,  "wo")
        self.steel.add_element("P",  0.040,  "wo")
        self.steel.add_element("S",  0.050,  "wo")
        self.steel.add_element("Fe", 99.284, "wo")
        self.steel.add_element("Cu", 0.200,  "wo")

        self.bpoly = openmc.Material(name="Borated Polyethylene")
        self.bpoly.set_density("g/cm3", 1.08)
        self.bpoly.add_element("C",   0.815459, "wo")
        self.bpoly.add_nuclide("B10", 0.009950, "wo")
        self.bpoly.add_nuclide("B11", 0.040050, "wo")
        self.bpoly.add_nuclide("H1",  0.134541, "wo")
        self.bpoly.add_s_alpha_beta("c_H_in_CH2")

        # SS304, generator housing (MCNP M1005, atom fractions)
        self.ss304 = openmc.Material(name="SS304")
        self.ss304.set_density("g/cm3", 8.00)
        self.ss304.add_element("C", 0.000160)
        for nuc, ao in [("Si28", 0.000791), ("Si29", 0.000040), ("Si30", 0.000027),
                        ("P31",  0.000036), ("S32",  0.000022), ("S34",  0.000001),
                        ("Cr50", 0.000765), ("Cr52", 0.014751), ("Cr53", 0.001673),
                        ("Cr54", 0.000416), ("Mn55", 0.000877), ("Fe54", 0.003538),
                        ("Fe56", 0.055546), ("Fe57", 0.001283), ("Fe58", 0.000171),
                        ("Ni58", 0.005169), ("Ni60", 0.001991), ("Ni61", 0.000086),
                        ("Ni62", 0.000276), ("Ni64", 0.000070)]:
            self.ss304.add_nuclide(nuc, ao)

        # Regular concrete, floor and walls (MCNP M1004, atom fractions)
        self.concrete = openmc.Material(name="Concrete")
        self.concrete.set_density("g/cm3", 2.30)
        for nuc, ao in [("H1",   0.013742), ("O16",  0.046056), ("Na23", 0.001747),
                        ("Al27", 0.001745), ("Si28", 0.015327), ("Si29", 0.000779),
                        ("Si30", 0.000514), ("Ca40", 0.001474), ("Ca42", 0.000010),
                        ("Ca43", 0.000002), ("Ca44", 0.000032), ("Ca48", 0.000003),
                        ("Fe54", 0.000022), ("Fe56", 0.000339), ("Fe57", 0.000008),
                        ("Fe58", 0.000001)]:
            self.concrete.add_nuclide(nuc, ao)
        self.concrete.add_s_alpha_beta("c_H_in_H2O")

        # ---- Salt box fill ---------------------------------------------------
        #
        # Strategy: define breeder and fertile as independent Materials with
        # room-temperature solid densities, then combine them at the desired
        # molar ratio via openmc.Material.mix_materials().
        #
        # Molar → atom-fraction conversion for mix_materials('ao'):
        #   ao_i = f_i × (atoms per formula unit)_i / Σ_j f_j × (atoms)_j
        #
        if self.salt_type == "air":
            # Background case: salt box is just air
            self.salt = self.air

        else:
            f   = self.fertile_mol_pct / 100.0   # mole fraction of fertile
            enr = self.u235_enrich

            if self.salt_type == "fluoride":
                # -- Breeder: FLiBe = 66.7 mol% LiF + 33.3 mol% BeF₂
                #    Atomically identical to Li₂BeF₄ (same composition &
                #    density), but mol% is bookkept per MSRE-style
                #    component-salt convention (LiF, BeF₂, UF₄ as separate
                #    components), NOT per Li₂BeF₄ formula unit.
                breeder = openmc.Material(name="FLiBe (66.7% LiF – 33.3% BeF2)")
                breeder.set_density("g/cm3", 2.214)       # RT solid
                breeder.add_element("Li", 2.0)
                breeder.add_nuclide("Be9", 1.0)
                breeder.add_nuclide("F19", 4.0)
                # atoms per mole of component salt:
                # (2/3)·2 [LiF] + (1/3)·3 [BeF₂] = 7/3
                n_atoms_breeder = 7.0 / 3.0

                # -- Fertile: UF₄  (5 atoms/f.u.)
                fertile = openmc.Material(name="UF4")
                fertile.set_density("g/cm3", 6.70)        # RT solid
                fertile.add_nuclide("U235", enr)
                fertile.add_nuclide("U238", 1.0 - enr)
                fertile.add_nuclide("F19", 4.0)
                n_atoms_fertile = 5

            else:  # chloride
                # -- Breeder: ClLiF = 69.5 mol% LiCl + 30.5 mol% LiF
                #    (BABY eutectic, natural Cl enrichment)
                #    Both salts have 2 atoms/molecule → ao fracs = mol fracs.
                licl = openmc.Material(name="LiCl")
                licl.set_density("g/cm3", 2.068)          # RT solid
                licl.add_element("Li", 1.0)
                licl.add_element("Cl", 1.0)               # natural enrichment

                lif = openmc.Material(name="LiF")
                lif.set_density("g/cm3", 2.635)           # RT solid
                lif.add_element("Li", 1.0)
                lif.add_element("F", 1.0)

                breeder = openmc.Material.mix_materials(
                    [licl, lif], [0.695, 0.305], "ao",
                )
                breeder.name = "ClLiF (69.5% LiCl – 30.5% LiF)"
                n_atoms_breeder = 2   # both components are diatomic

                # -- Fertile: UCl₃  (4 atoms/f.u., natural Cl)
                fertile = openmc.Material(name="UCl3")
                fertile.set_density("g/cm3", 5.51)        # RT solid
                fertile.add_nuclide("U235", enr)
                fertile.add_nuclide("U238", 1.0 - enr)
                fertile.add_element("Cl", 3.0)            # natural enrichment
                n_atoms_fertile = 4

            # -- Mix breeder + fertile at the target molar ratio ----
            if f > 0:
                # Convert mol fractions → atom fractions for 'ao' mixing
                ao_breeder = (1.0 - f) * n_atoms_breeder
                ao_fertile = f * n_atoms_fertile
                ao_total   = ao_breeder + ao_fertile

                self.salt = openmc.Material.mix_materials(
                    [breeder, fertile],
                    [ao_breeder / ao_total, ao_fertile / ao_total],
                    "ao",
                )
                self.salt.name = (
                    f"{breeder.name} + "
                    f"{self.fertile_mol_pct:.1f} mol% {fertile.name}"
                )
            else:
                # Pure breeder, no fertile
                self.salt = breeder

        # Build materials list (avoid duplicates when salt is air)
        mat_list = [self.air, self.steel, self.bpoly, self.ss304, self.concrete]
        if self.salt is not self.air:
            mat_list.append(self.salt)
        self.materials = openmc.Materials(mat_list)

    # ================================================================
    #  GEOMETRY
    # ================================================================

    def _plane(self, axis, value):
        """Axis-aligned plane, reused wherever a boundary is shared."""
        key = (axis, value)
        if key not in self._planes:
            cls = {"x": openmc.XPlane, "y": openmc.YPlane, "z": openmc.ZPlane}[axis]
            self._planes[key] = cls(value)
        return self._planes[key]

    def _box(self, x0, x1, y0, y1, z0, z1):
        """MCNP-style RPP region."""
        p = self._plane
        return (+p("x", x0) & -p("x", x1) & +p("y", y0) & -p("y", y1)
                & +p("z", z0) & -p("z", z1))

    def _build_geometry(self):

        self._planes = {}
        p, box = self._plane, self._box

        # ---- Excalibur body ----
        cs_cyl      = openmc.ZCylinder(r=40.0, name="CS outer R")
        cs_cylinder = -cs_cyl & +p("z", -30.0) & -p("z", 30.0)
        bp_box      = box(-60.96, 60.96, -60.96, 60.96, -40.64, 40.64)
        bp_xhi      = p("x", 60.96)

        # ---- Salt box ----
        # tgt_xlo = openmc.XPlane(SALT_FACE_X, name="Salt box -X (face)")
        # tgt_xhi = openmc.XPlane(SALT_FACE_X + self.salt_box_length,
        #                         name="Salt box +X")
        # tgt_box = (+tgt_xlo & -tgt_xhi & +p("y", -5.0) & -p("y", 5.0)
        #            & +p("z", -5.0) & -p("z", 5.0))

        # self.surfs["salt_front"] = tgt_xlo
        # self.surfs["salt_back"]  = tgt_xhi
        self.surfs["mouth"]      = bp_xhi

        # ---- Generator channel + SS304 housing (tilted, root frame) ----
        th = math.radians(GEN_TILT_DEG)
        ax, az = -math.sin(th), math.cos(th)                  # tube axis
        x0, z0 = -GEN_TARGET_Z * ax, -GEN_TARGET_Z * az       # tube z' = 0

        def tube_cyl(r):
            return openmc.Cylinder(x0=x0, y0=0.0, z0=z0, r=r, dx=ax, dy=0.0, dz=az)

        def tube_plane(zp):                                   # plane z' = zp
            return openmc.Plane(a=ax, b=0.0, c=az, d=-GEN_TARGET_Z + zp)

        channel = -tube_cyl(5.10) & +tube_plane(-0.1) & -tube_plane(67.9)
        housing = (+tube_cyl(4.869) & -tube_cyl(5.080)
                   & +tube_plane(1.8) & -tube_plane(64.29))

        self.cells["channel"] = openmc.Cell(name="Generator channel (void)",
                                            region=channel & ~housing)
        self.cells["housing"] = openmc.Cell(name="Generator housing (SS304)",
                                            fill=self.ss304, region=housing)

        # ---- Mode-dependent aperture ----
        if self.mode in ("coll1", "coll2"):
            # 17.5° total slit through BOTH steel and bpoly
            #   coll1: 2″ (5.08 cm) tall
            #   coll2: 18.76 cm tall (18.76 × 18.76 cm at the front face)
            _slope_y = math.tan(math.radians(17.5 / 2.0))
            _half_z  = {"coll1": 2.54, "coll2": 9.38}[self.mode]

            slit_right = openmc.Plane(a=-_slope_y, b=1.0, c=0.0, d=0.0, name="Slit right")
            slit_left  = openmc.Plane(a= _slope_y, b=1.0, c=0.0, d=0.0, name="Slit left")

            slit_region = (
                -slit_right & +slit_left
                & +p("z", -_half_z) & -p("z", _half_z)
                & +p("x", 0.0) & -bp_xhi
            )

            self.cells["wedge"] = openmc.Cell(name="Collimator slit (air)", fill=self.air,
                                              region=slit_region & ~channel)
            self.cells["steel"] = openmc.Cell(name="Carbon steel", fill=self.steel,
                                              region=cs_cylinder & ~slit_region & ~channel)
            self.cells["bpoly"] = openmc.Cell(name="Borated polyethylene", fill=self.bpoly,
                                              region=bp_box & ~cs_cylinder & ~slit_region & ~channel)

        else:  # modr
            # MCNP offset-plane wedge in bpoly only; steel whole
            wedge_upper = openmc.Plane(a=0.27722, b= 1.0, c=0.0, d=41.5086,
                                       name="Mod wedge upper (MCNP 107)")
            wedge_lower = openmc.Plane(a=0.27722, b=-1.0, c=0.0, d=41.5086,
                                       name="Mod wedge lower (MCNP 108)")

            wedge_region = (
                -wedge_upper & -wedge_lower
                & +cs_cyl
                & +p("x", 10.686) & -bp_xhi
                & +p("z", -27.474) & -p("z", 27.474)
            )

            self.cells["wedge"] = openmc.Cell(name="Moderator wedge (air)", fill=self.air,
                                              region=wedge_region)
            self.cells["steel"] = openmc.Cell(name="Carbon steel", fill=self.steel,
                                              region=cs_cylinder & ~channel)
            self.cells["bpoly"] = openmc.Cell(name="Borated polyethylene", fill=self.bpoly,
                                              region=bp_box & ~cs_cylinder & ~wedge_region & ~channel)

        # ---- Salt box ----
        # self.cells["target"] = openmc.Cell(name="Salt box", fill=self.salt, region=tgt_box)

        # ---- Concrete floor and walls ----
        outer = openmc.model.RectangularParallelepiped(*ROOM_OUTER, boundary_type="vacuum")
        inner = box(*ROOM_INNER)
        self.cells["test_cell"] = openmc.Cell(
            name="TFTR Test Cell floor/walls/ceiling (MCNP 21)",
            fill=self.concrete, region=-outer & ~inner)

        zf, zt, zs = -83.82, 250.5074, 221.9325     # floor, tall & short walls
        labyrinth = (
            box(-243.84, 119.38, -214.63, -123.19, zf, zt)        # MCNP 22
            | box(-243.84, -91.44, -123.19, 269.875, zf, zt)
            | box(-91.44, 436.88, 189.23, 269.875, zf, zs)        # MCNP 23
            | box(436.88, 517.525, -214.63, 147.32, zf, zs)
            | box(240.03, 300.99, -336.55, -123.19, zf, zs)
            | box(436.88, 497.84, 147.32, 207.645, zf, zs)
            | box(375.285, 436.88, 128.27, 189.23, 38.1, zs)      # MCNP 24
            | box(354.965, 436.88, 107.95, 189.23, zf, 38.1)      # MCNP 25
        )
        self.cells["labyrinth"] = openmc.Cell(name="Labyrinth walls (MCNP 22–25)",
                                              fill=self.concrete, region=labyrinth)

        # ---- Room air ----
        self.cells["air"] = openmc.Cell(
            name="Room air", fill=self.air,
            region=inner & ~bp_box & ~channel & ~labyrinth)
            # region=inner & ~bp_box & ~channel & ~tgt_box & ~labyrinth)  # with the salt box

        # ---- Assemble ----
        root = openmc.Universe(cells=list(self.cells.values()))
        self.geometry = openmc.Geometry(root)

    # ================================================================
    #  SETTINGS
    # ================================================================

    def _build_settings(self):
        s = openmc.Settings()
        s.photon_transport = False  #  True
        s.temperature      = {"default": 294}

        # DT neutrons from the target spot at the origin, isotropic over 4π
        s.run_mode  = "fixed source"
        s.batches   = 100
        s.particles = int(1e6)      # per batch

        s.source = openmc.IndependentSource(
            space  = openmc.stats.Point((0.0, 0.0, 0.0)),
            angle  = openmc.stats.Isotropic(),
            energy = openmc.stats.fusion_neutron_spectrum(self.ion_temp, "DT"),
        )

        self.settings = s

    # ================================================================
    #  PLOTS
    # ================================================================

    def _build_plots(self):
        colors = {self.air: "lightyellow", self.steel: "slategray",
                  self.bpoly: "mediumseagreen", self.ss304: "steelblue",
                  self.concrete: "darkgray"}
        if self.salt is not self.air:
            colors[self.salt] = "darkorange"

        # Elevation (side) view — vertical XZ slice through the beam axis,
        # floor to above the generator channel
        elevation = openmc.Plot()
        elevation.filename = f"plot_elevation_{self.mode}"
        elevation.basis    = "xz"
        elevation.origin   = (55.0, 0.0, -10.0)
        elevation.width    = (350.0, 200.0)
        elevation.pixels   = (1750, 1000)
        elevation.color_by = "material"
        elevation.colors   = colors

        # Plan (top-down) view — horizontal XY slice through the beam axis
        plan = openmc.Plot()
        plan.filename = f"plot_plan_{self.mode}"
        plan.basis    = "xy"
        plan.origin   = (55.0, 0.0, 0.0)
        plan.width    = (350.0, 200.0)
        plan.pixels   = (1750, 1000)
        plan.color_by = "material"
        plan.colors   = colors

        self.plots = openmc.Plots([elevation, plan])


# ====================================================================
#  CLI
# ====================================================================

if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser(description="Excalibur OpenMC model")
    parser.add_argument("-p", "--plot", action="store_true",
                        help="generate plan and elevation plots")
    parser.add_argument("-r", "--run", action="store_true",
                        help="run the fixed-source calculation")
    args = parser.parse_args()

    if not (args.plot or args.run):
        parser.print_help()
        raise SystemExit(1)

    ex = Excalibur()
    if args.plot:
        ex.model.plot_geometry()
    if args.run:
        ex.model.run()