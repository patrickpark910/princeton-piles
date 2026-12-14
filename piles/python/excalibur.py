"""Shared Excalibur facility geometry, materials, and fixed source."""

import math

import openmc


DEFAULT_ION_TEMP_EV = 565.6

# Generator channel (MCNP cell 10, RCC 101, TRCL): tube axis tilted 10° from
# +z toward −x; tube-frame z' = 0 at the target-end cap, target face at
# z' = 12.561 cm, which sits at the origin.
GEN_TILT_DEG = 10.0
GEN_TARGET_Z = 12.561

def excalibur_materials(*, temperature=None):
    """Build fresh facility materials keyed by their role."""
    air = openmc.Material(temperature=temperature, name="Air")
    air.set_density("atom/b-cm", 5.0269e-05)
    air.add_nuclide("H1",   2.5956e-07)
    air.add_element("C",    7.4820e-09)
    air.add_nuclide("N14",  3.9127e-05)
    air.add_nuclide("O16",  1.0642e-05)
    air.add_element("Ar",   2.3230e-07)

    steel = openmc.Material(temperature=temperature, name="Carbon Steel")
    steel.set_density("g/cm3", 7.85)
    steel.add_element("C",  0.026,  "wo")
    steel.add_element("Si", 0.400,  "wo")
    steel.add_element("P",  0.040,  "wo")
    steel.add_element("S",  0.050,  "wo")
    steel.add_element("Fe", 99.284, "wo")
    steel.add_element("Cu", 0.200,  "wo")

    bpoly = openmc.Material(temperature=temperature, name="Borated Polyethylene")
    bpoly.set_density("g/cm3", 1.08)
    bpoly.add_element("C",   0.815459, "wo")
    bpoly.add_nuclide("B10", 0.009950, "wo")
    bpoly.add_nuclide("B11", 0.040050, "wo")
    bpoly.add_nuclide("H1",  0.134541, "wo")
    bpoly.add_s_alpha_beta("c_H_in_CH2")

    # SS304, generator housing (MCNP M1005, atom fractions)
    ss304 = openmc.Material(temperature=temperature, name="SS304")
    ss304.set_density("g/cm3", 8.00)
    ss304.add_element("C", 0.000160)
    for nuc, ao in [("Si28", 0.000791), ("Si29", 0.000040), ("Si30", 0.000027),
                    ("P31",  0.000036), ("S32",  0.000022), ("S34",  0.000001),
                    ("Cr50", 0.000765), ("Cr52", 0.014751), ("Cr53", 0.001673),
                    ("Cr54", 0.000416), ("Mn55", 0.000877), ("Fe54", 0.003538),
                    ("Fe56", 0.055546), ("Fe57", 0.001283), ("Fe58", 0.000171),
                    ("Ni58", 0.005169), ("Ni60", 0.001991), ("Ni61", 0.000086),
                    ("Ni62", 0.000276), ("Ni64", 0.000070)]:
        ss304.add_nuclide(nuc, ao)

    return {"air": air, "steel": steel, "bpoly": bpoly, "ss304": ss304}


def excalibur_geometry(materials, *, mode, distance=0.0, pile_region=None,
                       downstream_clearance=120.0):
    """Build facility cells, the mouth plane, and a vacuum-bounded air volume.

    The target is at x = -distance and the beam points along +X.
    Downstream clearance is measured in cm from the mouth. When a pile is
    provided, expand the air volume as needed to give it 10 cm of clearance.
    """
    planes = {}

    def plane(axis, value):
        key = axis, value
        if key not in planes:
            cls = {"x": openmc.XPlane, "y": openmc.YPlane, "z": openmc.ZPlane}[axis]
            planes[key] = cls(value - distance if axis == "x" else value)
        return planes[key]

    def box(x0, x1, y0, y1, z0, z1):
        return (+plane("x", x0) & -plane("x", x1)
                & +plane("y", y0) & -plane("y", y1)
                & +plane("z", z0) & -plane("z", z1))

    def tilted_plane(a, b, c, d, name=""):
        return openmc.Plane(a=a, b=b, c=c, d=d - a * distance, name=name)

    cs_cyl = openmc.ZCylinder(x0=-distance, r=40.0, name="CS outer R")
    cs_cylinder = -cs_cyl & +plane("z", -30.0) & -plane("z", 30.0)
    shield_half_span = 60.96
    shield_half_height = 40.64
    bp_box = box(-shield_half_span, shield_half_span, -shield_half_span, shield_half_span,
                 -shield_half_height, shield_half_height)
    mouth = plane("x", shield_half_span)

    # Generator channel and SS304 housing. The tube retains its 10-degree tilt.
    th = math.radians(GEN_TILT_DEG)
    ax, az = -math.sin(th), math.cos(th)
    target_z = GEN_TARGET_Z
    x0, z0 = -target_z * ax - distance, -target_z * az

    def tube_cyl(radius):
        return openmc.Cylinder(x0=x0, y0=0.0, z0=z0, r=radius, dx=ax, dy=0.0, dz=az)

    def tube_plane(zp):
        return tilted_plane(ax, 0.0, az, -target_z + zp)

    channel_radius = 5.10
    channel_bottom, channel_top = -0.1, 67.9
    channel = -tube_cyl(channel_radius) & +tube_plane(channel_bottom) & -tube_plane(channel_top)
    housing = (+tube_cyl(4.869) & -tube_cyl(5.080)
               & +tube_plane(1.8) & -tube_plane(64.29))
    cells = {}
    cells["channel"] = openmc.Cell(name="Generator channel (void)", region=channel & ~housing)
    cells["housing"] = openmc.Cell(name="Generator housing (SS304)", fill=materials["ss304"], region=housing)

    if mode in ("coll1", "coll2"):
        slope = math.tan(math.radians(17.5 / 2.0))
        right = tilted_plane(-slope, 1.0, 0.0, 0.0, "Slit right")
        left = tilted_plane(slope, 1.0, 0.0, 0.0, "Slit left")
        slit_footprint = -right & +left & -plane("z", 2.54) & +plane("x", 0.0) & -mouth
        steel_slit = slit_footprint & +plane("z", -2.54)
        bpoly_slit = steel_slit
        slit = steel_slit
        if mode == "coll2":
            bpoly_slit = slit_footprint & +plane("z", 2.54 - 8.00)
            slit = steel_slit | (bpoly_slit & ~cs_cylinder)
        cells["wedge"] = openmc.Cell(name="Collimator slit (air)", fill=materials["air"], region=slit & ~channel)
        cells["steel"] = openmc.Cell(name="Carbon steel", fill=materials["steel"],
                                     region=cs_cylinder & ~steel_slit & ~channel)
        cells["bpoly"] = openmc.Cell(name="Borated polyethylene", fill=materials["bpoly"],
                                     region=bp_box & ~cs_cylinder & ~bpoly_slit & ~channel)
    else:
        upper = tilted_plane(0.27722, 1.0, 0.0, 41.5086, "Mod wedge upper (MCNP 107)")
        lower = tilted_plane(0.27722, -1.0, 0.0, 41.5086, "Mod wedge lower (MCNP 108)")
        wedge = (-upper & -lower & +cs_cyl & +plane("x", 10.686) & -mouth
                 & +plane("z", -27.474) & -plane("z", 27.474))
        cells["wedge"] = openmc.Cell(name="Moderator wedge (air)", fill=materials["air"], region=wedge)
        cells["steel"] = openmc.Cell(name="Carbon steel", fill=materials["steel"], region=cs_cylinder & ~channel)
        cells["bpoly"] = openmc.Cell(name="Borated polyethylene", fill=materials["bpoly"],
                                     region=bp_box & ~cs_cylinder & ~wedge & ~channel)

    # The tilted generator channel extends above the polyethylene shield.
    channel_vertical_radius = channel_radius * abs(ax)
    channel_z_min = (channel_bottom - target_z) * az - channel_vertical_radius
    channel_z_max = (channel_top - target_z) * az + channel_vertical_radius
    lower = (-shield_half_span - 5.0 - distance, -shield_half_span - 5.0,
             min(-shield_half_height, channel_z_min) - 5.0)
    upper = (shield_half_span + downstream_clearance - distance, shield_half_span + 5.0,
             max(shield_half_height, channel_z_max) + 5.0)
    if pile_region is not None:
        pile_lower, pile_upper = pile_region.bounding_box
        lower = tuple(min(edge, pile_edge - 10.0) for edge, pile_edge in zip(lower, pile_lower))
        upper = tuple(max(edge, pile_edge + 10.0) for edge, pile_edge in zip(upper, pile_upper))
    boundary = openmc.model.RectangularParallelepiped(
        lower[0], upper[0], lower[1], upper[1], lower[2], upper[2], boundary_type="vacuum")

    air = -boundary & ~bp_box & ~channel
    if pile_region is not None:
        air &= ~pile_region
    cells["air"] = openmc.Cell(name="Enclosure air", fill=materials["air"], region=air)
    return cells, mouth, boundary


def excalibur_source(position=(0.0, 0.0, 0.0), *, ion_temp=DEFAULT_ION_TEMP_EV):
    """Build the point source at a position in cm, with ion temperature in eV."""
    # Sample 11.2% of directions within 10° of +X, as in the MCNP deck.
    # OpenMC weights the sampled directions to recover isotropic emission.
    cone_cosine = math.cos(math.radians(10.0))
    forward_probability = 0.112
    biased_mu = openmc.stats.Tabular(
        [-1.0, cone_cosine, 1.0],
        [(1.0 - forward_probability) / (cone_cosine + 1.0),
         forward_probability / (1.0 - cone_cosine)],
        interpolation="histogram",
    )
    forward_bias = openmc.stats.PolarAzimuthal(
        mu=biased_mu,
        reference_uvw=(1.0, 0.0, 0.0),
        reference_vwu=(0.0, 1.0, 0.0),
    )
    return openmc.IndependentSource(
        particle="neutron",
        space=openmc.stats.Point(position),
        angle=openmc.stats.Isotropic(bias=forward_bias),
        energy=openmc.stats.fusion_neutron_spectrum(ion_temp, "DT"),
    )
