import openmc
import numpy as np
import pandas as pd
from openmc.deplete import Chain

from python.parameters import *
from python.utilities  import *
from python.irradiate  import *
from python.neutron_exit import export_exit_maps

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from plotstyle import C


class Postprocess:

    def extract_tallies(self, statepoint):

        with openmc.StatePoint(statepoint, autolink=False) as sp:

            if self.pile_code == 'a01':

                for tally in sp.tallies.values():
                    # export_exit_maps() saves exit spectra as compressed arrays instead of large CSV files.
                    if tally.name.startswith("neutron exit "):
                        continue

                    name = tally.name.replace(" ", "_")
                    output = self.path / f"{tally.id:03d}_{name}.csv"
                    tally.get_pandas_dataframe().to_csv(output, index=False)

                export_exit_maps(sp, self.path / "neutron_exit", self.source_rate)

            elif self.pile_code == 'a02':
                self.save_prompt_spectrum(sp)

            elif self.pile_code == 'a03':
                save_delayed_spectra(self, sp)


    def save_prompt_spectrum(self, sp):
        """Prompt photons born per second in each energy bin, by target nuclide."""
        tally   = sp.get_tally(name="prompt gamma production")
        edges   = tally.find_filter(openmc.ParticleProductionFilter).energies
        targets = tally.nuclides
        means   = tally.mean.reshape(len(edges) - 1, len(targets)) * self.source_rate
        errors  = tally.std_dev.reshape(means.shape) * self.source_rate

        output = self.path / "prompt.csv"
        save_spectrum(output, targets, means, errors, edges)
        print(f"{C.Y}Comment.{C.X} Prompt gamma spectrum saved to: {output}")


    def save_passive_spectrum(self):
        """Passive photons born per second in each energy bin, by decaying nuclide.

        Uses the TEST001 inventory at A04_AGE_DAYS, which keeps the daughters without neutron
        data (e.g. Pa234_m1, Tl208) that materials.py leaves out. The spectrum holds for every
        a03 time: these daughters do not change over hours, and neutron burn-up is negligible.
        """
        oxide = {'U238': 'UO2', 'Th232': 'ThO2'}[self.fertile_isotope]
        table = pd.read_csv(A04_INVENTORY_DIR / f"isotopics_{oxide}.csv", index_col='time_days')
        days  = table.index.to_numpy()

        # Atoms per original U/Th atom at A04_AGE_DAYS: log-log in time between the neighboring
        # saved steps, and linear where an inventory is zero (as in test001_main.write_mats)
        k      = np.searchsorted(days, A04_AGE_DAYS)  # days[k-1] < age <= days[k]
        t0, t1 = days[k - 1], days[k]
        n0, n1 = table.iloc[k - 1].to_numpy(), table.iloc[k].to_numpy()
        linear = n0 + (n1 - n0) * (A04_AGE_DAYS - t0) / (t1 - t0)
        with np.errstate(divide='ignore', invalid='ignore'):
            loglog = n0 * (n1 / n0) ** (np.log(A04_AGE_DAYS / t0) / np.log(t1 / t0))
        per_original = pd.Series(np.where((n0 > 0.) & (n1 > 0.), loglog, linear), index=table.columns)

        # Scale to all kernels with the fertile atoms in the model, which come from the same inventory
        kernel_volume = self.n_trisos * 4. / 3. * np.pi * TRISO_RADII[0]**3  # [cm³]
        fertile_atoms = self.m_xo2.get_nuclide_atom_densities()[self.fertile_isotope] * 1e24 * kernel_volume
        atoms = per_original * fertile_atoms / per_original[self.fertile_isotope]

        chain    = Chain.from_xml(CHAIN_FILE)
        emitters = [n for n in atoms.index if atoms[n] > 0. and n in chain and 'photon' in chain[n].sources]
        values   = np.column_stack([atoms[n] * bin_spectrum(chain[n].sources['photon'], GAMMA_EDGES)
                                    for n in emitters])

        self.path.mkdir(parents=True, exist_ok=True)
        output = self.path / "passive.csv"
        save_spectrum(output, emitters, values, np.full(values.shape, np.nan), GAMMA_EDGES)
        print(f"{C.Y}Comment.{C.X} Passive gamma spectrum at {A04_AGE_DAYS:g} days saved to: {output}")
