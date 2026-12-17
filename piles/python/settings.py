"""


Various settings:
  material_cell_offsets            'True' assigns/tracks a unique material for each TRISO sub-universe
                                   Turn off otherwise WSL memory will blow up! (> 50 GB @ 10 kg/m³)
  use_decay_photons                Replaces! prompt photons with direct-activation photons
  delayed_photon_scaling           Scales up gamma yield from fission to include FP-decay gammas  
  cutoff={energy_photon: <float>}  Cutoff energy for photon transport
"""

import openmc

from python.parameters import *


class Settings:
    
    def build_settings(self, *, source=None):

        self.settings = openmc.Settings()

        if source is not None or self.pile_code[0] == "b":
            if source is None:
                source = openmc.IndependentSource(
                    particle="neutron",
                    space=openmc.stats.Point((-self.target_dist, 0.0, 0.0)),
                    angle=openmc.stats.Isotropic(),
                    energy=openmc.stats.Discrete([14.07e6], [1.0]),
                )
            self.settings.source = source
            
            self.settings.temperature = {"default": 294}
            
        else:
            hl = self.pile_face / 2.0
            self.settings.source = openmc.IndependentSource(particle="neutron",
                                                            space=openmc.stats.CartesianIndependent(x=openmc.stats.Discrete([1e-6], [1.0]),
                                                                                                    y=openmc.stats.Uniform(-hl, hl),
                                                                                                    z=openmc.stats.Uniform(-hl, hl),),
                                                            angle=openmc.stats.Monodirectional((1.0, 0.0, 0.0)),
                                                            energy=openmc.stats.Discrete([14.07e6], [1.0]),)

        # Default run settings 
        self.settings.run_mode  = 'fixed source'
        self.settings.particles = int(self.n_particles)
        self.settings.batches   = int(self.n_cycles)
        save_sp_every            = 5  # Dump data to statepoint intermittently to allow restarts later 
        self.settings.statepoint = {'batches': sorted(set(range(save_sp_every, self.n_cycles + 1, save_sp_every)) | {self.n_cycles})}
        self.settings.output     = {'summary': False, 'tallies': False}
        self.settings.material_cell_offsets = False

        if self.pile_code[1:] == '02' or self.pile_code == 'c06':

            self.settings.photon_transport = True
            self.settings.use_decay_photons = False
            self.settings.delayed_photon_scaling = False
            self.settings.cutoff = {'energy_photon': 1_000.0}  # [eV] 



