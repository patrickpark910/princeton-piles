import openmc

from python.excalibur import excalibur_geometry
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

    def set_triso_volumes(self):
        # Exact volumes for the TRISO shells; the breeder fills the rest of the box
        shells  = [self.m_xo2, self.m_buff, self.m_PyC1, self.m_SiC, self.m_PyC2]
        volumes = self.n_trisos * 4 * np.pi / 3 * np.diff(np.r_[0., TRISO_RADII]**3)
        for material, volume in zip(shells, volumes):
            material.volume = float(volume)
        lower, upper = (-self.pile_boundary).bounding_box
        self.m_breeder.volume = float(np.prod(upper - lower) - volumes.sum())

    def _build_excalibur_geometry(self):
        """Add Excalibur and its enclosure, translated along X toward the pile."""
        cells, self.excalibur_mouth, self.room_boundary = excalibur_geometry(
            self._facility_materials,
            mode="coll1" if self.excalibur_mode == "coll" else "modr",
            distance=self.target_dist,
            pile_region=self.pile_cell.region,
        )
        self.environment_cells.update(cells)
