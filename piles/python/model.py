import openmc
import os
import numpy as np
import pandas as pd
from PIL import Image
from abc import ABC, abstractmethod

# Import helper functions
from python.parameters import *
from python.utilities  import *
from python.materials  import Material
from python.geometries import Geometry
from python.tallies    import Tally
from python.settings   import Settings
from python.postprocess import Postprocess

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  
from plotstyle import C


class Pile(Material, Geometry, Tally, Settings, Postprocess, ABC):

    def __init__(self, pile_code, breeder, 
                 temp_k=TEMP_K,
                 fertile_kgm3=0.0, 
                 fertile_isotope='U238', 
                 li_enrich=None, 
                 pile_face=PILE_FACE,
                 pile_depth=PILE_DEPTH,
                 target_dist=TARGET_DIST[PILE_FACE],
                 run_type='tallies', 
                 n_particles=N_PARTICLES, 
                 n_cycles=N_CYCLES, 
                 print_xml=True, 
                 run_openmc=True, 
                 run_debug=True,
                 excalibur_mode="coll",):

        self.excalibur_mode = excalibur_mode

        self.fertile_kgm3    = fertile_kgm3
        self.fertile_isotope = fertile_isotope
        self.fissile_isotope = FISSILE.get(fertile_isotope, None)
        self.li_enrich       = li_enrich
        self.temp_k          = temp_k
        self.breeder         = breeder

        self.pile_code   = pile_code
        self.pile_face   = pile_face
        self.pile_depth  = pile_depth
        self.target_dist = target_dist

        self.run_type    = run_type
        self.print_xml   = print_xml
        self.run_openmc  = run_openmc
        self.run_debug   = run_debug
        self.n_particles = n_particles
        self.n_cycles    = n_cycles

        run_size = f"{self.n_particles:.0e}x{self.n_cycles}".replace("+0", "").replace("+", "")
        
        self.name = f"{pile_code}_{round(pile_face)}x{round(pile_depth)}cm_{breeder}_{round(temp_k)}K_{fertile_isotope}_{fertile_kgm3:07.3f}kgm3_{run_size}"    
        start_msg = f"\n== pile {pile_code} - {pile_face}x{pile_face}x{pile_depth} - {breeder} blanket - {fertile_isotope} {fertile_kgm3:07.3f} kg/m3 - {temp_k} K =="

        if self.pile_code[0] == "b":
            self.name += f"_d{round(target_dist)}cm" # _Ti{DT_ION_EV:g}eV
            start_msg = f"\n== pile {pile_code} - {pile_face}x{pile_face}x{pile_depth} at {target_dist} cm away - {breeder} blanket - {fertile_isotope} {fertile_kgm3:07.3f} kg/m3 - {temp_k} K =="
        
        self.path = DIR_OPENMC / self.name

        
        print(f"{C.CYAN}{start_msg}{C.X}")



    def compile(self):
        
        openmc.reset_auto_ids()
        
        self.build_materials()
        self.materials.cross_sections = set_xs_path()
        self.build_geometry()
        self.build_settings()
        self.build_tallies()

        self.model = openmc.model.Model(self.geometry, self.materials, self.settings, self.tallies)

        if self.print_xml:
            self.model.export_to_model_xml(self.path)
            print(f"{C.Y}Comment.{C.X} OpenMC model XML files printed to: {self.path}")
        else:
            print(f"{C.R}Warning.{C.X} OpenMC model XML files NOT printed (print_xml=False) to: {self.path}")


    def openmc(self):

        # Calculation 03 reads the matching category's calculation 02 statepoint.
        if self.pile_code[1:] == '03':
            transport_code = f"{self.pile_code[0]}02"
            statepoint = DIR_OPENMC / self.name.replace(self.pile_code, transport_code, 1) / f"statepoint.{self.n_cycles}.h5"
            if not statepoint.is_file():
                print(f"{C.R}Warning.{C.X} Run {transport_code} first. Statepoint not found: {statepoint}")
            return statepoint if statepoint.is_file() else None

        # a04 runs no transport; it builds the passive spectrum from the TEST001 decay inventory.
        if self.pile_code[1:] == '04':
            self.save_passive_spectrum()
            return None

        statepoint = self.path / f"statepoint.{self.n_cycles}.h5"
        if self.run_openmc:
            if statepoint.is_file():
                print(f"{C.Y}Warning.{C.X} File {self.path}/statepoint.{str(self.n_cycles).zfill(2)}.h5 already exists, so this OpenMC run will be skipped...")
            else:
                statepoint = Path(self.model.run(cwd=self.path))

                # Clean up intermediate statepoint files -- KEEP UNDER THIS LAST 'ELSE'!! --ppark 2026-05-01
                for filename in sorted(os.listdir(self.path)):
                    if filename.startswith('statepoint.') and filename.endswith('.h5'):
                        try:
                            # Extract the integer batch number from the filename
                            batch_num = int(filename.split('.')[1])  
                            # Delete if it's less than the final programmed cycle
                            if batch_num < self.n_cycles:
                                print(f"{C.Y}Comment.{C.X} Removing intermediate statepoint.{batch_num}.h5 (< {self.n_cycles} cycles)...")
                                file_path = os.path.join(self.path, filename)
                                os.remove(file_path)
                        except ValueError:
                            # Safely ignore any improperly formatted statepoint files
                            pass
        else:    
            print(f"{C.R}Warning.{C.X} OpenMC calculation skipped (run_openmc=False) for: {self.path}")

        return statepoint if statepoint.is_file() else None


    def plot(self):

        if not self.run_openmc:
            print(f"{C.Y}Warning.{C.X} Geometry plotting skipped.")
            return

        self.build_materials()
        self.build_geometry()

        plot_dir = DIR_OPENMC / self.name
        plot_dir.mkdir(parents=True, exist_ok=True)

        colors = {self.m_breeder: (  0, 128, 128),    # Teal
                  self.m_buff:    (170, 170, 170),    # Light gray
                  self.m_PyC1:    ( 80,  80,  80),    # Dark gray
                  self.m_PyC2:    ( 80,  80,  80),    # Dark gray
                  self.m_SiC:     (120, 120, 120),    # Gray
                  self.m_xo2:     (255, 165,   0), }  # Orange 

        plots = openmc.Plots()

        # Pile slices use pile bounds, including when the room is present.
        lower, upper = (-self.pile_boundary).bounding_box
        for basis, axes in (("xy", (0, 1)), ("xz", (0, 2)), ("yz", (1, 2))):
            plot = openmc.SlicePlot()
            plot.basis = basis
            origin = (lower + upper) / 2
            normal_axis = ({0, 1, 2} - set(axes)).pop()
            origin[normal_axis] = self.plot_origin[normal_axis]
            plot.origin = origin
            plot.width = tuple((upper - lower)[list(axes)])
            plot.filename = basis
            plot.pixels = tuple(max(1, round(width * 100)) for width in plot.width)
            plots.append(plot)

        if self.pile_code[0] == "b":
            colors.update({self.m_air: "lightyellow", self.m_steel: "slategray",
                           self.m_bpoly: "mediumseagreen", self.m_ss304: "steelblue",
                           self.m_concrete: "darkgray"})
            for basis in ("xy", "xz"):
                facility = openmc.SlicePlot()
                facility.filename = f"excalibur_{basis}"
                facility.basis = basis
                facility.origin = (55.0 - self.target_dist, 0.0, 0.0)
                facility.width = (350.0, 200.0)
                facility.pixels = (1750, 1000)
                facility.show_overlaps = True
                plots.append(facility)

            room = openmc.SlicePlot()
            room.basis = "xy"
            room_lower, room_upper = (-self.room_boundary).bounding_box
            room_center = (room_lower + room_upper) / 2
            room_center[2] = 0.0
            room.origin = room_center
            room.width = tuple((room_upper - room_lower)[:2])
            room.filename = "room_xy"
            room.pixels = (1600, round(1600 * room.width[1] / room.width[0]))
            room.show_overlaps = True
            plots.append(room)

        # Close view to show the thin TRISO layers.
        if self.n_trisos > 0:
            zoom = openmc.SlicePlot()
            zoom.filename = "triso"
            zoom.basis = "xy"
            zoom.origin = self.plot_origin
            zoom.width = (3 * TRISO_RADII[-1],) * 2
            zoom.pixels = (800, 800)
            plots.append(zoom)

        for plot in plots:
            plot.color_by = "material"
            plot.colors = colors
            plot.background = "white"

        settings_plot = openmc.Settings()
        settings_plot.run_mode = "plot"

        model_plot = openmc.model.Model(geometry=self.geometry, materials=self.materials, settings=settings_plot, plots=plots,)
        model_plot.plot_geometry(cwd=plot_dir)

        for plot in plots:
            png_file = plot_dir / f"{plot.filename}.png"
            ppm_file = plot_dir / f"{plot.filename}.ppm"

            # Convert PPM output if OpenMC was built without PNG support.
            if not png_file.is_file() and ppm_file.is_file():
                with Image.open(ppm_file) as image:
                    image.save(png_file)

            if not png_file.is_file():
                raise FileNotFoundError(f"Plot image missing: {png_file}")

            print(f"{C.G}Comment.{C.X} Plot saved to: {png_file}")
