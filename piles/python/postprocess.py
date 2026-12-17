import openmc
import numpy as np
import pandas as pd
from openmc.deplete import Chain

from python.parameters import *
from python.utilities  import *
from python.irradiate  import *
from python.neutron_exit import export_exit_maps
from python.plot_depths  import plot_depths

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from plotstyle import C


class Postprocess:

    def extract_tallies(self, statepoint):

        with openmc.StatePoint(statepoint, autolink=False) as sp:

            if self.pile_code[1:] == '01':

                for tally in sp.tallies.values():
                    # export_exit_maps() saves exit spectra as compressed arrays instead of large CSV files.
                    # The depth current spectrum (~600k bins) stays in the statepoint; save_depth_profile() keeps its front-face part.
                    if tally.name.startswith("neutron exit ") or tally.name == "depth current spectrum":
                        continue

                    name = tally.name.replace(" ", "_")
                    output = self.path / f"{tally.id:03d}_{name}.csv"
                    self.add_mid_energy(tally.get_pandas_dataframe()).to_csv(output, index=False)

                export_exit_maps(sp, self.path / "neutron_exit", DT_SOURCE_RATE)
                self.save_depth_profile(sp)
                if self.pile_code == 'b01':
                    plot_depths(self.path)

            elif self.pile_code[1:] == '02':
                self.save_prompt_spectrum(sp)

            elif self.pile_code[1:] == '03':
                save_delayed_spectra(self, sp)


    @staticmethod
    def add_mid_energy(df):
        """Insert 'energy mid [eV]' between OpenMC's 'energy low [eV]' and 'energy high [eV]' columns."""
        labels = list(df.columns.get_level_values(0))  # mesh tallies give two-level column names
        if "energy high [eV]" in labels:
            i   = labels.index("energy high [eV]")
            mid = (df.iloc[:, labels.index("energy low [eV]")] + df.iloc[:, i]) / 2
            df.insert(i, "energy mid [eV]" if df.columns.nlevels == 1 else ("energy mid [eV]", ""), mid)
        return df


    @staticmethod
    def median_energy(spectra, edges):
        """Median energy of each row of binned spectra [row, energy bin]: the bin where the running total
        reaches half, interpolated in ln E (constant per unit lethargy within that bin)."""
        lo, hi = edges[:-1], edges[1:]
        cdf  = np.hstack([np.zeros((len(spectra), 1)), np.cumsum(spectra, axis=1)]) / spectra.sum(axis=1, keepdims=True)
        k    = np.argmax(cdf[:, 1:] >= 0.5, axis=1)
        rows = np.arange(len(spectra))
        f    = (0.5 - cdf[rows, k]) / (cdf[rows, k + 1] - cdf[rows, k])
        return lo[k] * (hi[k] / lo[k])**f


    def save_depth_profile(self, sp):
        """Median neutron energies and fertile capture/fission per second in each 1 cm depth slab, and per-slab
        spectra of the neutron flux and of the neutrons entering through the slab's front (x-min) face."""
        spectrum = sp.get_tally(name="depth flux spectrum")
        current  = sp.get_tally(name="depth current spectrum")
        fertile  = sp.get_tally(name="depth fertile rxn rates")

        mesh     = spectrum.find_filter(openmc.MeshFilter).mesh
        n_slabs  = mesh.dimension[0]
        depth    = np.linspace(mesh.lower_left[0], mesh.upper_right[0], n_slabs + 1)
        energy   = np.asarray(spectrum.find_filter(openmc.EnergyFilter).values)
        lo, hi   = energy[:-1], energy[1:]
        phi      = spectrum.mean.reshape(n_slabs, -1)     # [slab, energy bin]
        phi_err  = spectrum.std_dev.reshape(n_slabs, -1)

        # Each slab's 12 crossing bins: x-min out, x-min in, x-max out, x-max in, then the same for y and z. Keep x-min in.
        j_in     = current.mean.reshape(n_slabs, 12, -1)[:, 1]     # [slab, energy bin]
        j_in_err = current.std_dev.reshape(n_slabs, 12, -1)[:, 1]

        incoming = j_in.sum(axis=1) * DT_SOURCE_RATE  # all energies [n/s]
        isotope  = fertile.nuclides[0]
        table = {"depth_lower_cm": depth[:-1], "depth_mid_cm": (depth[:-1] + depth[1:]) / 2, "depth_upper_cm": depth[1:],
                 "median_energy_eV": self.median_energy(phi, energy),
                 "median_incoming_energy_eV": self.median_energy(j_in, energy),
                 "incoming_per_s": incoming,
                 "incoming_per_cm2_s": incoming / (mesh.width[1] * mesh.width[2])}  # averaged over the front (y-z) face
        for score, label in (("(n,gamma)", "capture"), ("fission", "fission")):
            for value, suffix in (("mean", ""), ("std_dev", "_std_dev")):
                rate = fertile.get_values(scores=[score], value=value).ravel() * DT_SOURCE_RATE
                table[f"{isotope}_{label}_per_s{suffix}"] = rate

        output = self.path / "depth_profile.csv"
        pd.DataFrame(table).to_csv(output, index=False)
        print(f"{C.Y}Comment.{C.X} Depth profile saved to: {output}")

        # Per energy bin in each slab: flux [n/cm²/s] and front-face entries [crossings/s per slab]
        columns = {"depth_lower_cm":  np.repeat(depth[:-1], lo.size),
                   "depth_mid_cm":    np.repeat((depth[:-1] + depth[1:]) / 2, lo.size),
                   "depth_upper_cm":  np.repeat(depth[1:], lo.size),
                   "energy_lower_eV": np.tile(lo, n_slabs),
                   "energy_mid_eV":   np.tile((lo + hi) / 2, n_slabs),
                   "energy_upper_eV": np.tile(hi, n_slabs)}
        volume = np.prod(mesh.width)  # one slab [cm³]
        for filename, name, mean, std_dev, scale in (("depth_spectrum.csv",         "flux_per_cm2_s", phi,  phi_err,  DT_SOURCE_RATE / volume),
                                                      ("depth_current_spectrum.csv", "incoming_per_s", j_in, j_in_err, DT_SOURCE_RATE)):
            output = self.path / filename
            pd.DataFrame({**columns, name: mean.ravel() * scale, f"{name}_std_dev": std_dev.ravel() * scale}).to_csv(output, index=False)
            print(f"{C.Y}Comment.{C.X} Depth spectrum saved to: {output}")


    def save_prompt_spectrum(self, sp):
        """Prompt photons born per second in each energy bin, by target nuclide."""
        write_prompt(sp, self.path / "prompt.csv")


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
        self.path.mkdir(parents=True, exist_ok=True)
        output = self.path / "passive.csv"
        write_passive(output, chain, atoms, GAMMA_EDGES)
        print(f"{C.Y}Comment.{C.X} Passive gamma spectrum at {A04_AGE_DAYS:g} days saved to: {output}")


def write_prompt(sp, output, target_origins=None):
    """Export target-labelled prompt photon production, optionally tagged by material."""
    tally   = sp.get_tally(name="prompt gamma production")
    edges   = tally.find_filter(openmc.ParticleProductionFilter).energies
    targets = tally.nuclides
    means   = tally.mean.reshape(len(edges) - 1, len(targets)) * DT_SOURCE_RATE
    errors  = tally.std_dev.reshape(means.shape) * DT_SOURCE_RATE

    origins = [target_origins[n] for n in targets] if target_origins else None
    save_spectrum(output, targets, means, errors, edges, origins=origins)
    print(f"{C.Y}Comment.{C.X} Prompt gamma spectrum saved to: {output}")


def write_passive(output, chain, atoms, edges, origin=None):
    """Convert an inventory of atoms keyed by nuclide to a photon emission spectrum."""
    emitters = [n for n in atoms.keys() if atoms[n] > 0. and n in chain and 'photon' in chain[n].sources]
    values   = np.column_stack([atoms[n] * bin_spectrum(chain[n].sources['photon'], edges)
                                for n in emitters])

    origins = [origin] * len(emitters) if origin else None
    save_spectrum(output, emitters, values, np.full(values.shape, np.nan), edges, origins=origins)
