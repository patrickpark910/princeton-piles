import argparse
import csv
from decimal import Decimal, InvalidOperation
from itertools import product
import json
import math

import numpy as np
import openmc

from python.geometries import Geometry
from python.materials import Material
from python.parameters import *
from python.settings import Settings
from python.utilities import *


STANDOFFS = [2, 4, 6, 8, 10, 12]
WIDTHS    = [20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46]
HEIGHTS   = [10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36]
LOADINGS  = [1, 1000]
VOLUMES_L = [20]
N_PARTICLES = 1e5   
N_CYCLES    = 100


class PileB(Material, Geometry, Settings):
    pile_code = "b"
    excalibur_mode = "coll"
    breeder = "teflon"
    fertile_isotope = "U238"
    temp_k = 294
    n_particles = N_PARTICLES
    n_cycles = N_CYCLES

    def build_materials(self):
        super().build_materials()
        
        u235_weight = U_ENRICH
        u238_weight = 1 - U_ENRICH
        uranium_moles = (u235_weight / openmc.data.atomic_mass("U235")
                         + u238_weight / openmc.data.atomic_mass("U238"))
        oxygen_weight = 2 * uranium_moles * openmc.data.atomic_mass("O16")
        
        for nuclide in self.m_xo2.get_nuclides():
            self.m_xo2.remove_nuclide(nuclide)
        
        self.m_xo2.add_nuclide("U235", u235_weight, percent_type="wo")
        self.m_xo2.add_nuclide("U238", u238_weight, percent_type="wo")
        self.m_xo2.add_nuclide("O16", oxygen_weight, percent_type="wo")


    def build(self, args):
        self.n_particles = args.neutrons
        self.n_cycles = args.cycles

        self.target_dist = args.standoff_cm + 60.96
        
        self.build_materials()
        self.materials.cross_sections = set_xs_path()

        kernel_volume = 4 * math.pi / 3 * TRISO_RADII[0] ** 3
        particle_volume = 4 * math.pi / 3 * TRISO_RADII[-1] ** 3
        
        u238_density = self.m_xo2.get_mass_density("U238")
        u238_kg_per_particle = u238_density * kernel_volume / 1000
        
        ptfe_m3 = args.ptfe_liters / 1000
        target_u238_kg = args.loading_kg_m3 * ptfe_m3
        count = round(target_u238_kg / u238_kg_per_particle)
        
        if count < 1:
            raise ValueError("Fatal. The requested loading and PTFE volume round to zero TRISO particles.")

        face_area = args.width_cm * args.height_cm
        triso_volume = count * particle_volume
        depth = round((1000 * args.ptfe_liters + triso_volume) / face_area, 1)
        pile_volume = face_area * depth
        actual_ptfe_volume = pile_volume - triso_volume

        if actual_ptfe_volume <= 0:
            raise ValueError("Fatal. The pile depth leaves no room for PTFE.")

        boundary = openmc.model.RectangularParallelepiped(0, depth, -args.width_cm / 2, args.width_cm / 2, -args.height_cm / 2, args.height_cm / 2, boundary_type="transmission",)
        
        self.pile_cell = openmc.Cell(name="Pile", region=-boundary)
        self.environment_cells = {}
        self._build_excalibur_geometry()

        lower, upper = self.pile_cell.region.bounding_box
        room_lower, room_upper = (-self.room_boundary).bounding_box
        
        if np.any(lower < room_lower + 10) or np.any(upper > room_upper - 10):
            raise ValueError("Fatal. The pile does not fit inside the concrete enclosure.")
        
        self.pile_cell.fill = self.build_lattice(lower, upper, pile_volume, count)

        geometry = openmc.Geometry([self.pile_cell, *self.environment_cells.values()])
        
        self.build_settings()
        
        tallies = openmc.Tallies([reaction_tally("PTFE reactions", self.m_breeder, ["F19"], ["(n,gamma)", "(n,a)"]),
                                  reaction_tally("Uranium reactions", self.m_xo2, ["U235", "U238"], ["(n,gamma)", "fission"]),
                                 ])
        
        u238_kg = count * u238_kg_per_particle
        
        summary = {**vars(args),
                   "pile_volume_liters": pile_volume / 1000,
                   "actual_ptfe_liters": actual_ptfe_volume / 1000,
                   "breeder": self.breeder,
                   "temperature_K": self.temp_k,
                   "source_to_face_cm": self.target_dist,
                   "depth_cm": depth,
                   "triso_count": count,
                   "target_u238_kg": target_u238_kg,
                   "achieved_u238_kg": u238_kg,
                   "achieved_loading_kg_m3": u238_kg / (actual_ptfe_volume / 1e6),
                   "loading_basis": "kg U-238 per m³ of PTFE",
                   "source_neutrons_per_s": DT_SOURCE_RATE,
                   }

        return openmc.Model(geometry, self.materials, self.settings, tallies), summary


    def build_lattice(self, lower, upper, volume, count):
        lengths = upper - lower
        shape = np.maximum(1, np.floor(lengths * np.cbrt(count / volume)).astype(int))
        while math.prod(shape) < count:
            shape[np.argmax(lengths / shape)] += 1
        pitch = lengths / shape
        if np.any(pitch < 2 * TRISO_RADII[-1]):
            raise ValueError("TRISO diameter exceeds the lattice spacing.")

        spheres = [openmc.Sphere(r=radius) for radius in TRISO_RADII]
        layers = [self.m_xo2, self.m_buff, self.m_PyC1, self.m_SiC, self.m_PyC2]
        regions = [-spheres[0]] + [
            +inner & -outer for inner, outer in zip(spheres, spheres[1:])
        ]
        triso = openmc.Universe(cells=[
            openmc.Cell(fill=material, region=region)
            for material, region in zip(layers, regions)
        ] + [openmc.Cell(fill=self.m_breeder, region=+spheres[-1])])
        ptfe = openmc.Universe(cells=[openmc.Cell(fill=self.m_breeder)])

        site_count = math.prod(shape)
        occupied = np.zeros(site_count, dtype=bool)
        # Keep the original site selection without allocating all indices at once.
        for start in range(0, count, 1_000_000):
            particles = np.arange(start, min(start + 1_000_000, count))
            indices = ((particles + 0.5) * site_count / count).astype(int)
            occupied[indices] = True
        occupied = occupied.reshape(shape)

        block_shape = np.array([4, 4, 16])
        sx, sy, sz = block_shape
        block_pitch = pitch * block_shape
        bx, by, bz = (shape + block_shape - 1) // block_shape
        grid = np.empty((bz, by, bx), dtype=object)
        blocks = {}
        for i, j, k in product(range(bx), range(by), range(bz)):
            x, y, z = i * sx, j * sy, k * sz
            mask = occupied[x:x + sx, y:y + sy, z:z + sz]
            key = (mask.shape, mask.tobytes())
            if key not in blocks:
                # Partial edge blocks retain the origin of the full outer tile.
                sites = np.full(mask.shape[::-1], ptfe, dtype=object)
                sites[mask.transpose(2, 1, 0)[:, ::-1, :]] = triso
                tile = openmc.RectLattice()
                tile.lower_left = -block_pitch / 2
                tile.pitch = pitch
                tile.outer = ptfe
                tile.universes = sites
                blocks[key] = openmc.Universe(cells=[openmc.Cell(fill=tile)])
            grid[k, by - 1 - j, i] = blocks[key]

        lattice = openmc.RectLattice()
        lattice.lower_left = lower
        lattice.pitch = block_pitch
        lattice.outer = ptfe
        lattice.universes = grid
        return lattice


def reaction_tally(name, material, nuclides, scores):
    tally = openmc.Tally(name=name)
    tally.filters = [openmc.MaterialFilter(material), openmc.ParticleFilter(["neutron"])]
    tally.nuclides = nuclides
    tally.scores = scores
    return tally


def write_rates(statepoint, output):
    with openmc.StatePoint(statepoint, autolink=False) as sp, output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "material", "nuclide", "score", "mean_per_source_neutron",
            "std_err_per_source_neutron", "reactions_per_s", "std_err_reactions_per_s",
        ])
        for material, name in (("PTFE", "PTFE reactions"), ("UO2", "Uranium reactions")):
            tally = sp.get_tally(name=name)
            for i, nuclide in enumerate(tally.nuclides):
                for j, score in enumerate(tally.scores):
                    mean = tally.mean[0, i, j]
                    error = tally.std_dev[0, i, j]
                    writer.writerow([material, nuclide, score, mean, error,
                                     mean * DT_SOURCE_RATE, error * DT_SOURCE_RATE])


def main():

    parser = argparse.ArgumentParser(description=__doc__, add_help=False)

    # 'h' is normally reserved for 'help'
    parser.add_argument('-hh', "--help", action="help", help="Show this help message and exit")

    parser.add_argument('-s', "--standoff-cm", type=float, nargs="+", default=STANDOFFS, help="Distance from pile face. Then adds it to (DT source center to pile face) = 61 cm.")
    parser.add_argument('-f', "--loading-kg-m3", type=float, nargs="+", default=LOADINGS, help="kg of U-238 per m³ of PTFE")
    parser.add_argument('-w', "--width-cm", type=float, nargs="+", default=WIDTHS, help="Horizontal face width")
    parser.add_argument('-h', "--height-cm", type=float, nargs="+", default=HEIGHTS, help="Vertical face height")
    parser.add_argument('-v', "--ptfe-liters", type=float, nargs="+", default=VOLUMES_L, help="Actual PTFE volume in liters")
    parser.add_argument('-np', "--neutrons", type=lambda x: int(float(x)), nargs="+", default=[N_PARTICLES], help="Source neutrons per cycle")
    parser.add_argument('-nc', "--cycles", type=lambda x: int(float(x)), nargs="+", default=[N_CYCLES], help="Number of cycles")
    
    args = parser.parse_args()
    
    inputs = vars(args)
    for name, values in inputs.items():
        for value in values:
            value = float(value)
            if not math.isfinite(value) or value < 0 or (value == 0 and name != "standoff_cm"):
                parser.error(f"invalid value for --{name.replace('_', '-')}")

    for values in product(*inputs.values()):
        case = argparse.Namespace(**dict(zip(inputs, values)))
        try:
            run_case(case)
        except ValueError as exc:
            parser.error(f"{vars(case)}: {exc}")


def run_case(args):
    model, summary = PileB().build(args)

    particles = model.settings.particles
    particle_label = f"{particles:.0e}".replace("e+0", "e").replace("e+", "e")
    if int(float(particle_label)) != particles:
        particle_label = str(particles)
    run_size = f"{particle_label}x{model.settings.batches}"
    dimensions = "x".join(str(value).removesuffix(".0") for value in (args.width_cm, args.height_cm, summary["depth_cm"]))
    standoff = str(args.standoff_cm).removesuffix(".0")
    loading = f"{args.loading_kg_m3:07.3f}"
    
    if float(loading) != args.loading_kg_m3:
        loading = str(args.loading_kg_m3)
    
    folder_name = (f"b_{summary['breeder']}_{summary['temperature_K']:g}K_{PileB.fertile_isotope}_{loading}kgm3_s{standoff.zfill(2)}cm_{dimensions}cm_{run_size}")
    
    output_dir = DIR_OPENMC / folder_name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Run directory: {output_dir}", flush=True)
    print(f"Pile depth: {summary['depth_cm']:.8g} cm", flush=True)
    print(f"Achieved loading: {summary['achieved_loading_kg_m3']:.8g} kg U-238/m³ PTFE", flush=True)
    
    statepoint = output_dir / f"statepoint.{model.settings.batches}.h5"
    if statepoint.is_file():
        print(f"Reusing {statepoint.name}. Skipping OpenMC.", flush=True)
    else:
        (output_dir / "inputs.json").write_text(json.dumps(summary, indent=2) + "\n")
        model.run(cwd=output_dir)
        if not statepoint.is_file():
            raise FileNotFoundError(f"OpenMC finished without writing the final statepoint: {statepoint}")
        remove_intermediate_statepoints(output_dir, model.settings.batches)
    rates = output_dir / "reaction_rates.csv"
    
    write_rates(statepoint, rates)
    print(f"Reaction rates: {rates}")


if __name__ == "__main__":
    main()
