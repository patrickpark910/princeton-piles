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
        energy_filter     = openmc.EnergyFilter(np.geomspace(1e-3, 14.2e6, 1000))
        surface_filter    = openmc.SurfaceFilter(list(self.cells[0].region.get_surfaces().values()))
        mat_filter        = openmc.MaterialFilter(self.materials)
        
        nuclides_in_model = sorted({n for m in self.materials for n in m.get_nuclides()})

        if self.pile_code == 'a01':

            # Boundary current
            t_Jn        = self.make_tally("neutron current",          ["current"], filters=[surface_filter, neutron_filter])
            t_Jn_energy = self.make_tally("neutron current spectrum", ["current"], filters=[surface_filter, neutron_filter, energy_filter],)

            t_Jn.estimator        = "analog"
            t_Jn_energy.estimator = "analog"

            # Flux
            t_flux        = self.make_tally("flux", ["flux"], filters=[cell_filter])
            t_flux_energy = self.make_tally("flux spectrum", ["flux"], filters=[cell_filter, energy_filter],)

            # Actinide reaction rates
            nuclides = [n for n in ("U238", "U235", "Th232") if n in self.m_xo2.get_nuclides() ]
            scores   = [ "(n,gamma)", "fission", "nu-fission", "scatter", "elastic", "(n,2n)", "(n,3n)",] # "(n,na)", "(n,np)",]
            t_fertile        = self.make_tally("Fertile rxn rates",           scores, nuclides=nuclides)
            t_fertile_energy = self.make_tally( "Fertile rxn rates spectrum", scores, nuclides=nuclides, filters=[cell_filter, energy_filter], )

            # Register every tally
            self.tallies.extend([t_Jn, t_Jn_energy, t_flux, t_flux_energy, t_fertile, t_fertile_energy])
            self.tallies.extend(build_exit_tallies(self.pile_boundary, self.exit_pixel_cm, self.exit_energy_bins))


        elif self.pile_code in ['a02', 'a03', 'a04']:

            if self.pile_code == 'a02':

                chain = Chain.from_xml(CHAIN_FILE).reduce(nuclides_in_model)

                t_prompt = self.make_tally("prompt gamma production", ["events"], filters=[neutron_filter, gamma_prod_filter], nuclides=nuclides_in_model)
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
