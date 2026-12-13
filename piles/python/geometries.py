import math
import openmc

from python.parameters import *
from python.utilities  import *

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  
from plotstyle import C

class Geometry:

    def build_geometry(self):

        # if self.pile_code[0] == 'a':
        #     self.pile_face, self.pile_depth = 20.0, 50.0 # [cm]

        # elif self.pile_code[0] == 'b':
        #     self.pile_face, self.pile_depth = 40.0, 50.0 # [cm]

        pile_volume = self.pile_face**2 * self.pile_depth # [cm³]
        hl = self.pile_face / 2.0

        n_triso = round(self.fertile_kgm3 * (pile_volume/1e3) / FERTILE_MASS_IN_TRISO[self.fertile_isotope])  # [#] number of TRISO particles in pile

        # Create TRISO universe: one particle centered in its lattice element, breeder outside
        spheres = [openmc.Sphere(r=r) for r in TRISO_RADII]
        cells   = [openmc.Cell(fill=self.m_xo2,     region=-spheres[0]),
                   openmc.Cell(fill=self.m_buff,    region=+spheres[0] & -spheres[1]),
                   openmc.Cell(fill=self.m_PyC1,    region=+spheres[1] & -spheres[2]),
                   openmc.Cell(fill=self.m_SiC,     region=+spheres[2] & -spheres[3]),
                   openmc.Cell(fill=self.m_PyC2,    region=+spheres[3] & -spheres[4]),
                   openmc.Cell(fill=self.m_breeder, region=+spheres[4])]
        u_triso = openmc.Universe(cells=cells)

        
        boundary_type = "transmission" if self.pile_code[0] == "b" else "vacuum"
        boundary = openmc.model.RectangularParallelepiped(0, self.pile_depth, -hl, hl, -hl, hl, boundary_type=boundary_type)
        box = openmc.Cell(name="Pile", region=-boundary, fill=self.m_breeder)
        lower_left, upper_right = box.region.bounding_box
        self.pile_boundary = boundary
        lengths = upper_right - lower_left
        self.plot_origin = (lower_left + upper_right) / 2

        if n_triso > 0:
            
            shape = np.maximum(1, np.floor(lengths * np.cbrt(n_triso / pile_volume)).astype(int),)
            
            while np.prod(shape) < n_triso:
                shape[np.argmax(lengths / shape)] += 1

            pitch = lengths / shape
            
            if np.any(pitch < 2 * TRISO_RADII[-1]):
                raise ValueError("TRISO diameter exceeds lattice spacing.")

            # Select exactly n_triso sites across the grid (flat index in x, y, z order)
            indices = ((np.arange(n_triso) + 0.5) * np.prod(shape) / n_triso).astype(int)
            nx, ny, nz = shape
            i, rem = np.divmod(indices, ny * nz)
            j, k = np.divmod(rem, nz)

            centers = lower_left + (np.column_stack([i, j, k]) + 0.5) * pitch
            self.plot_origin = centers[np.argmin(np.linalg.norm(centers - self.plot_origin, axis=1))].copy()

            # One TRISO per lattice element; unselected sites hold only breeder.
            # OpenMC orders universes as [z][y][x], with y running from high to low.
            u_breeder = openmc.Universe(cells=[openmc.Cell(fill=self.m_breeder)])
            grid = np.full((nz, ny, nx), u_breeder, dtype=object)
            grid[k, ny - 1 - j, i] = u_triso

            lattice            = openmc.RectLattice()
            lattice.lower_left = lower_left
            lattice.pitch      = pitch
            lattice.outer      = u_breeder
            lattice.universes  = grid
            box.fill           = lattice

        vol_triso = n_triso * 4/3 * 3.1415 * TRISO_RADII[-1]**3
        print(f"{C.Y}Comment. This system uses {n_triso} TRISO particles taking up {vol_triso} cm³.{C.X}")
        
        self.n_trisos = n_triso
        self.pile_cell = box
        self.cells = [box]
        self.environment_cells = {}
        if self.pile_code[0] == "b":
            self._build_excalibur_geometry()
        self.geometry = openmc.Geometry(openmc.Universe(cells=[*self.cells, *self.environment_cells.values()]))

    def _build_excalibur_geometry(self, *, air_only=False):
        """Add Excalibur and its enclosure, translated along X toward the pile."""
        distance = self.target_dist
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
        self.excalibur_mouth = mouth

        # Generator channel and SS304 housing. The tube retains its 10-degree tilt.
        th = math.radians(10.0)
        ax, az = -math.sin(th), math.cos(th)
        target_z = 12.561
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
        cells = self.environment_cells
        cells["channel"] = openmc.Cell(name="Generator channel (void)", region=channel & ~housing)
        cells["housing"] = openmc.Cell(name="Generator housing (SS304)", fill=self.m_ss304, region=housing)

        if self.excalibur_mode == "coll":
            slope = math.tan(math.radians(17.5 / 2.0))
            right = tilted_plane(-slope, 1.0, 0.0, 0.0, "Slit right")
            left = tilted_plane(slope, 1.0, 0.0, 0.0, "Slit left")
            slit = (-right & +left & +plane("z", -2.54) & -plane("z", 2.54)
                    & +plane("x", 0.0) & -mouth)
            cells["wedge"] = openmc.Cell(name="Collimator slit (air)", fill=self.m_air, region=slit & ~channel)
            cells["steel"] = openmc.Cell(name="Carbon steel", fill=self.m_steel, region=cs_cylinder & ~slit & ~channel)
            cells["bpoly"] = openmc.Cell(name="Borated polyethylene", fill=self.m_bpoly,
                                         region=bp_box & ~cs_cylinder & ~slit & ~channel)
        else:
            upper = tilted_plane(0.27722, 1.0, 0.0, 41.5086, "Mod wedge upper (MCNP 107)")
            lower = tilted_plane(0.27722, -1.0, 0.0, 41.5086, "Mod wedge lower (MCNP 108)")
            wedge = (-upper & -lower & +cs_cyl & +plane("x", 10.686) & -mouth
                     & +plane("z", -27.474) & -plane("z", 27.474))
            cells["wedge"] = openmc.Cell(name="Moderator wedge (air)", fill=self.m_air, region=wedge)
            cells["steel"] = openmc.Cell(name="Carbon steel", fill=self.m_steel, region=cs_cylinder & ~channel)
            cells["bpoly"] = openmc.Cell(name="Borated polyethylene", fill=self.m_bpoly,
                                         region=bp_box & ~cs_cylinder & ~wedge & ~channel)

        if air_only:
            # The tilted generator channel extends above the polyethylene shield.
            channel_vertical_radius = channel_radius * abs(ax)
            channel_z_min = (channel_bottom - target_z) * az - channel_vertical_radius
            channel_z_max = (channel_top - target_z) * az + channel_vertical_radius
            self.room_boundary = openmc.model.RectangularParallelepiped(
                -shield_half_span - distance - 5.0, shield_half_span - distance + 120.0,
                -shield_half_span - 5.0, shield_half_span + 5.0,
                min(-shield_half_height, channel_z_min) - 5.0,
                max(shield_half_height, channel_z_max) + 5.0,
                boundary_type="vacuum")
            inner = -self.room_boundary
        else:
            self.room_boundary = openmc.model.RectangularParallelepiped(
                -101.44 - distance, 446.88 - distance, -133.19, 199.23, -93.82, 260.5074,
                boundary_type="vacuum")
            inner = box(-91.44, 436.88, -123.19, 189.23, -83.82, 250.5074)
            cells["concrete"] = openmc.Cell(name="Concrete enclosure (10 cm)", fill=self.m_concrete,
                                             region=-self.room_boundary & ~inner)
        cells["air"] = openmc.Cell(name="Enclosure air", fill=self.m_air,
                                    region=inner & ~bp_box & ~channel & ~self.pile_cell.region)
