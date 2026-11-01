import openmc
import numpy as np
from openmc.deplete import Chain

from python.neutron_exit import build_exit_tallies
from python.parameters import *

class Tally:
    
    def build_tallies(self):

        self.tallies = openmc.Tallies()

        cell_filter       = openmc.CellFilter(self.cells)
        neutron_filter    = openmc.ParticleFilter(["neutron"])
        gamma_prod_filter = openmc.ParticleProductionFilter("photon", energies=GAMMA_EDGES)
        energy_filter     = openmc.EnergyFilter(np.r_[0.0, np.geomspace(1e-3, 20e6, 1000), 1e30])
        surface_filter    = openmc.SurfaceFilter(list(self.pile_cell.region.get_surfaces().values()))
        outward_filter    = openmc.CellFromFilter(self.pile_cell)
        mat_filter        = openmc.MaterialFilter(self.pile_materials)
        
        nuclides_in_model = sorted({n for m in self.pile_materials for n in m.get_nuclides()})

        if self.pile_code[1:] == '01':

            # Count exits from the pile, including repeated exits after room scattering.
            t_Jn        = self.make_tally("neutron current",          ["current"], filters=[surface_filter, outward_filter, neutron_filter])
            t_Jn_energy = self.make_tally("neutron current spectrum", ["current"], filters=[surface_filter, outward_filter, neutron_filter, energy_filter],)

            t_Jn.estimator        = "analog"
            t_Jn_energy.estimator = "analog"

            # Flux
            t_flux        = self.make_tally("flux", ["flux"], filters=[cell_filter, neutron_filter])
            t_flux_energy = self.make_tally("flux spectrum", ["flux"], filters=[cell_filter, neutron_filter, energy_filter],)

            # Actinide reaction rates
            nuclides = [n for n in ("U238", "U235", "Th232") if n in self.m_xo2.get_nuclides() ]
            scores   = [ "(n,gamma)", "fission", "nu-fission", "scatter", "elastic", "(n,2n)", "(n,3n)",] # "(n,na)", "(n,np)",]
            t_fertile        = self.make_tally("Fertile rxn rates",           scores, nuclides=nuclides, filters=[cell_filter, neutron_filter])
            t_fertile_energy = self.make_tally( "Fertile rxn rates spectrum", scores, nuclides=nuclides, filters=[cell_filter, energy_filter], )

            # Depth profile: 1 cm slabs along x (beam axis), each spanning the full pile face
            lower, upper = self.pile_cell.region.bounding_box
            depth_mesh = openmc.RegularMesh(name="depth slabs")
            depth_mesh.lower_left  = lower
            depth_mesh.upper_right = upper
            depth_mesh.dimension   = [int(np.ceil(upper[0] - lower[0])), 1, 1]
            depth_filter         = openmc.MeshFilter(depth_mesh)
            depth_surface_filter = openmc.MeshSurfaceFilter(depth_mesh)

            t_depth_flux     = self.make_tally("depth flux",          ["flux"], filters=[depth_filter, neutron_filter])
            t_depth_spectrum = self.make_tally("depth flux spectrum", ["flux"], filters=[depth_filter, neutron_filter, energy_filter])
            t_depth_current  = self.make_tally("depth current spectrum", ["current"], filters=[depth_surface_filter, neutron_filter, energy_filter])  # crossings of every slab face
            t_depth_fertile  = self.make_tally("depth fertile rxn rates", ["(n,gamma)", "fission"], nuclides=[self.fertile_isotope], filters=[depth_filter, neutron_filter])

            # Register every tally
            self.tallies.extend([t_Jn, t_Jn_energy, t_flux, t_flux_energy, t_fertile, t_fertile_energy])
            self.tallies.extend([t_depth_flux, t_depth_spectrum, t_depth_current, t_depth_fertile])
            self.tallies.extend(build_exit_tallies(self.pile_boundary, self.pile_cell))


        elif self.pile_code[1:] in ['02', '03', '04']:

            if self.pile_code[1:] == '02':

                chain = Chain.from_xml(CHAIN_FILE).reduce(nuclides_in_model)

                t_prompt = self.make_tally("prompt gamma production", ["events"], filters=[cell_filter, neutron_filter, gamma_prod_filter], nuclides=nuclides_in_model)
                t_prompt.estimator = "analog"

                # Flux and reaction rates per material; a03 reads these for the delayed gammas.
                # The neutron filter keeps photon tracks out of both tallies.

                t_flux  = self.make_tally("neutron flux by material", ["flux"], filters=[mat_filter, neutron_filter])
                
                # Starting nuclides only; reactions on built-up products are negligible (~sigma*fluence) over 1 hr.
                t_rates = self.make_tally("neutron microscopic reaction rates by material (micro_xs*phi)", chain.reactions, nuclides=nuclides_in_model, filters=[mat_filter, neutron_filter])
                t_rates.multiply_density = False  # microscopic rates; divided by flux to get one-group XS
                t_rates.estimator = "tracklength"

                self.tallies.extend([t_prompt, t_flux, t_rates])


    @staticmethod
    def make_tally(name, scores, filters:list=None, nuclides:list=None):
        tally = openmc.Tally(name=name)
        tally.scores = scores
        if filters is not None:
            tally.filters = filters
        if nuclides is not None:
            tally.nuclides = nuclides
        return tally
