# Model coordinates and pile categories

All pile models use X for the beam direction and Z for vertical height.
The entrance-face center is `(0, 0, 0)` cm. The pile bounds are X = 0 to 50 cm,
Y = -10 to +10 cm, and Z = -10 to +10 cm. TRISO placement uses these bounds.

Category A is an isolated pile with vacuum boundaries. Its source covers the
entrance face at X = 1e-6 cm and emits neutrons along +X at 14.07 MeV.

Category B places the same pile in the Excalibur facility. The geometry in
`python/geometries.py` comes from `tests/003_excalibur/excalibur.py`.
Every facility X coordinate is reduced by 160.96 cm. Y and Z stay unchanged.
The source is at `(-160.96, 0, 0)` cm and the mouth is at X = -100 cm.
The pile replaces the original salt box. Its faces transmit particles; the
outside limits of the local concrete enclosure have vacuum boundaries.
The concrete is one rectangular shell, 10 cm thick on all six sides.
The inner faces follow the original nearby concrete walls. Particles stop at
the outer faces, 10 cm beyond the inner faces.

Use `b01`, `b02`, `b03`, and `b04` for the same calculations as category A.
Calculation 03 reads calculation 02 from the same category and Excalibur mode.
Gamma production and activation results include pile materials only. Facility
materials take part in particle transport.

```bash
.venv/bin/python piles/piles.py -p b01 -b flibe -i U238 -f 0.1
.venv/bin/python piles/piles.py -p b01 -b flibe -i U238 -f 0.1 --excalibur_mode modr
.venv/bin/python piles/piles.py -p b01 -b flibe -i U238 -f 0.1 -r plot
```

The B source emits isotropic DT neutrons. `--excalibur_ion_temp` sets its ion
temperature in eV (default: 10000). `--source_rate` sets total generator
emission in neutrons/s (default: 1e8). Results are per generator neutron before
rate scaling. The delayed calculation uses the spectrum mean to select the
nearest fission-yield library energy. Facility materials use 294 K; pile
material temperatures retain their existing definitions.

Output names include `xbeam_v1` to separate this coordinate system from
previous results. Category B names also include mode and ion temperature.
Plot runs produce pile plan, elevation, and transverse views. Category B also
produces Excalibur plan/elevation views and a plan view of the local enclosure.

# Neutron exit maps

Run from the repository root:

```bash
.venv/bin/python piles/piles.py -p a01 -b flibe -i U238 -f 0.1
```

Each tally run writes a `neutron_exit` directory inside its run directory in
`piles/outputs`.

- `exit_current.png`: outward neutron current density on all six faces.
- `modal_energy.png`: modal neutron energy on all six faces.
- `<face>_spectra.npz`: the full energy spectrum and statistical errors for
  every pixel. Face names are `x_min`, `x_max`, `y_min`, `y_max`, `z_min`, `z_max`.
- `<face>_pixels.csv`: pixel bounds, areas, currents, errors, and modal energies.
- `metadata.json`: units, axis order, statistical criteria, and face totals.

Pixels are at most 1 cm wide. The spectrum has 300
logarithmic bins from 1e-5 eV to 20 MeV, plus two guard bins. The guard bins
retain neutrons below and above that range. Their outer edges are 0 and
1e30 eV. The upper edge is above the energies supported by nuclear libraries.

Maps use neutrons/cm2/s, scaled with `EXCALIBUR_SOURCE_RATE` from
`python/parameters.py`. The stored spectra remain per source neutron.
The source in `settings.py` has unit strength.

Use `--no_run` with the same model arguments to make the maps
again from an existing statepoint.

## Read a pixel spectrum

```python
import numpy as np

data = np.load("PATH_TO_RUN/neutron_exit/x_min_spectra.npz")
edges = data["energy_edges_eV"]
mean = data["spectrum_mean"][v_pixel, u_pixel, :]
std_dev = data["spectrum_std_dev"][v_pixel, u_pixel, :]
```

`mean[k]` is the number of escaping neutrons in energy bin `k`, per source
neutron, integrated over that pixel. Its uncertainty is `std_dev[k]`, one
standard error of the estimated mean. Divide by `pixel_area_cm2[v_pixel,
u_pixel]` for current density. Multiply by the physical source rate for rates
per second. No energy-bin width is included in these arrays.

The array order is `[v_pixel, u_pixel, energy_bin]`. Pixel indices start at 0.
`u_axis`, `v_axis`, `u_edges_cm`, and `v_edges_cm` give the global coordinates.
Faces are not mirrored. Both x faces use y horizontally and z vertically.
Both y faces use x horizontally and z vertically. Both z faces use x
horizontally and y vertically.

The modal energy is the geometric center of the bin with the largest
`spectrum_mean / delta(ln E)`. The guard bins do not have a log-energy mode.
A pixel has no finite mode if a guard bin dominates or no neutrons were tallied.
The PNG also masks pixels when the selected bin's relative error exceeds 50%.
The unmasked estimate, its bin limits, and `mode_reliable` remain in the data.
This flag tests the selected bin's precision. It does not establish a unique
peak when competing peaks have similar heights.

Currents have a separate energy-integrated tally. Its uncertainty includes
correlations between energy bins. Do not estimate this error by adding the
individual bin errors in quadrature. Export checks each pixel's spectral sum
against its current, and each face's pixel sum against the original boundary
current tally.

Category B maps count outward pile crossings. A particle that returns from
the room and exits again contributes another crossing. Incoming crossings
are excluded. These maps describe exits from the pile, not leakage from the
outer room boundary.

These are steady fixed-source results for the current composition. They do
not assume activation saturation or simulate one hour of irradiation.

# Gamma source spectra (a02)

```bash
.venv/bin/python piles/piles.py -p a02 -b flibe -i U238 -f 0.01
```

The source definition and transport settings come from `python/settings.py`.
The current source energy is 14.07 MeV. Prompt scaling and depletion use
`pile.source_rate`, whose default is `EXCALIBUR_SOURCE_RATE` from
`python/parameters.py` (currently 1e8 n/s). OpenMC uses normal thread selection
and displays its terminal output.
`A02_IR_TIME` in `python/parameters.py` sets the irradiation time in seconds.
Its default is 3600 s (1 hr). The spectra give the emission rate at that time,
with the neutron source still on.
a02 prepares prompt, material-flux, and reaction-rate tallies, then calls
`Pile.openmc()`. That method reuses an existing final statepoint or runs
transport and deletes intermediate statepoints. Saved tallies supply the R2S
rates through OpenMC's `MicroXS` and `IndependentOperator`. `CRAM48` evolves
the inventories through the irradiation time. No leakage calculation is
performed.

`piles/outputs/<run>/` contains three spectra: `prompt.csv`,
`daughter.csv`, and `passive.csv`. Each gives `nuclide`, `E_low_keV`,
`E_high_keV`, `E_mid_keV`, `photons_per_s`, and `std_dev_photons_per_s`.
Energy bounds and midpoints are in keV. The midpoint is `(low + high) / 2`.
`total.csv` combines all rows from these three files. Its `component` column
identifies `prompt`, `passive`, or `daughter`. Rows are sorted by
`photons_per_s`, from largest to smallest.
All three use the same energy bins and can be summed. Zero bins are omitted.
Prompt labels identify neutron targets. Decay labels identify decay parents.
Passive includes initial radioactivity and its daughter chains. Daughter
includes neutron-produced radionuclides and their decay chains. Both decay
components include neutron removal during irradiation, without double counting.
The passive and daughter inventories are evolved together. Their sum equals
the full irradiated inventory. Decay uncertainties are blank; inventory
uncertainties are not calculated.

The model holds the neutron field fixed. The inventories include parent
depletion, product decay, and further activation of stable products.
The prompt spectrum uses the initial composition and neutron field.
Rates are averaged over each material. Fission yields
use the available library energy nearest the configured monoenergetic source
energy. The supplied chain and
cross-section library determine the included reaction and decay paths.

The A02 activation tally used by A03 includes all reachable chain nuclides
with neutron data. The prompt tally uses the initial nuclides. Nuclides
without neutron data remain in the chain for decay calculations.

Use `--chain_file PATH` to select a decay chain and `--gamma_energy_bins N`
to change the default 1000 logarithmic bins from 1 keV to 20 MeV. Guard bins
retain lower and higher energies. Transport files stay in the existing run
directory, with the final statepoint named `statepoint.<batches>.h5`.
Each call regenerates the CSV files from the returned statepoint. Thus, CSV
format changes do not require another transport run. `--no_run` uses an
existing final statepoint; if none exists, a02 returns without processing.
The saved prompt tally supplies its nuclide labels and photon energy bins.
No metadata file or additional output subdirectory is created.

All pile codes use the same `50 x 20 x 20` cm target in X, Y, Z order.
The TRISO lattice shape depends on the loading. The radii and material layers
are unchanged.

