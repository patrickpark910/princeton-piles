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


## Pile C photon measurements

The shared geometry in `python/pile_c.py` keeps C01's 2 cm outer plates.
C02–C04 use `python/c_gamma.py` for the 9a layout, coll2, a 10 cm mouth-to-face
gap, and 2.54 cm PTFE plates on all six faces. The 30.48 cm cube contains nine
5.08 cm DU cubes and PTFE at 294 K. The generator emits 5 × 10⁸ neutrons/s.
The normalization is per generator neutron, including neutrons that miss the pile.

From the repository root, prepare the inputs without launching transport with

```bash
.venv/bin/python piles/pileC02.py --export-only
```

For the full workflow, run the following commands in order. Only the first
command launches transport. C04 can also run independently.

```bash
.venv/bin/python piles/pileC02.py
.venv/bin/python piles/pileC03.py
.venv/bin/python piles/pileC04.py
.venv/bin/python piles/plot_pileC_gammas.py
```

For Slurm, submit `sbatch batch_pileC02.sh` from the `piles/` directory in
place of the first command. Set `OPENMC_CHAIN_FILE` or pass `--chain-file`
to C02–C04 if the fast chain is elsewhere. The batch script defaults to
`/scratch/gpfs/RJG/data/chain_endfb81_fast.xml`. When moving C02 results
between systems, copy the entire case directory, including `inputs.json`
and `c02/model.xml`. C03 uses the saved material IDs, compositions and
volumes. The scripts check the chain file by content.

The default case is `outputs/c/ptfe_294K_coll2_du9a_s10cm_p2.54cm_1e5x100/`
under `piles/`. All four commands accept `--case-dir` for a different location.

- **C02** writes the C01 front-face neutron spectrum, U-238 and U-235
  fission rates, prompt photon spectrum and statepoint. The statepoint
  contains material flux and microscopic reaction rates for C03. Prompt
  production excludes delayed fission photon scaling. The enclosure and
  collimators participate in transport but are excluded from emission totals.
- **C03** assumes a fixed neutron field for one hour and the same 14 MeV
  fission-yield selection as A03. It uses neutron reactions on starting
  nuclides only. Fission births and their descendants are tracked separately
  from other DU activation and PTFE activation. Each cooling time has a
  `delayed_t+XXXXXXs.csv` labelled by origin and decay parent.
- **C04** balances the short-lived U-238 and U-235 daughters through
  Th-234, Pa-234m, its Pa-234 branch, and Th-231. It writes
  `passive_inventory.csv` and `passive.csv`. No equilibrium is assumed for
  the remaining long-lived decay series.

The analysis writes four CSVs and the two booktabs tables in
`analysis/tables/pile_c_tables.tex` inside the case. It saves both plots as
PDF and PNG files under `piles/figures/`. The `pile_c_` prefix identifies
the wide versions and `_1col` identifies the single-column versions.
Set `--figures-dir` to isolate the plots for another case. Both widths
use the Pile A TEST002 plotting conventions. The shaded band spans 5–10 min
for this protocol. The axes extend through 48 h and include the late F-18
and PTFE rates relevant to the comparison.

For a two-page report on the reference case, compile `pile_c_results.tex`
from `piles/` after regenerating the tables and figures. The discussion
describes this particular run. For a dissertation, include the generated
table file with `\input` and load `booktabs` in the preamble.

Rates are photons emitted per second in the pile.
They exclude self-attenuation, detector efficiency, pulse pile-up and
energy resolution. Only prompt spectra carry Monte Carlo standard errors.
`above_2MeV.csv` includes the exact 2 MeV boundary and reports the
FP-only rate separately from total DU emission. The beam-on row includes
prompt emission at the end of irradiation. The 0 s beam-off row excludes it.
`dominant_signals.csv` ranks the strongest bin per emitter within each
origin and includes a separate aggregate for FP photons ≥2 MeV. The
high-energy plot omits rates below 10⁻⁶ photons/s. `pa234m_vs_f18.csv` uses a 1 eV bin centered at 1,001.03 keV to
isolate the Pa line. `crossover_times.csv` uses log-linear interpolation
between samples for the 511 keV to Pa line ratios of 1 and 0.01.
These ratios describe source strengths, not the detector's 1,022 keV sum peak.

Run the input and synthetic analysis tests without transport using
`.venv/bin/python piles/tests/009_pile_c_gammas/test_c_gamma.py`.

### Offline Pile C visualizer

Open [Gamma emissions](figures/pile_c_gammas.html) in a browser. The HTML embeds
the case data and works without a server. Select a time on either cooling
curve to inspect the corresponding photon spectrum. The spectrum view also
includes the pre-irradiation and beam-on samples. The neutron view switches
between incident current and face-averaged flux. Export CSV downloads the
current dataset, including series hidden in the legend.

After regenerating the C02–C04 spectra and analysis tables, refresh the HTML
from the repository root with `.venv/bin/python piles/visualize_pileC.py`.
Use `--case-dir` and `--output` to save another case separately. This command
only reads saved results and writes HTML.

### C05 neutron flux and spatial activation

C05 reuses the C02 source, collimator 2, 10 cm gap and 30.48 cm PTFE pile
with DU layout 9a. One neutron-only run scores total flux, energy-resolved
flux and nuclide-specific reaction rates. C05 runs independently of C02–C04
and requires no depletion chain. Use the OpenMC 0.16.0 Python package and matching
executable with the C02 neutron and photon data library (`OPENMC_CROSS_SECTIONS`).
The shared biased source uses features missing in 0.15.2.

From `piles/`, choose the appropriate command.

```sh
python pileC05.py --export-only   # Inspect XML and JSON without transport
python pileC05.py                 # Run locally and analyze
sbatch batch_pileC05.sh           # Cluster alternative to the local run
python pileC05.py --analyze-only  # Regenerate arrays and plots from saved results
```

The default case is the same as C02, with all C05 files isolated under
`outputs/c/ptfe_294K_coll2_du9a_s10cm_p2.54cm_1e5x100/c05/`.
Pass `--case-dir DIR` to use `DIR/c05/`. Existing statepoints block a new
run or export in that directory. The pilot uses 100 batches of 100,000
source neutrons and writes only the final statepoint to limit disk usage.

C05 and C06 use a 40 × 40 × 40 field mesh with 1.27 cm (½ inch) pixels.
It starts at the collimator exit and spans x = −10 to 40.80 cm and
y,z = ±25.40 cm. This preserves the 10 cm gap and provides 10.32 cm of
downstream coverage and 10.16 cm on the sides. The axis lies on voxel
edges. The near-axis profile uses y = z = +0.635 cm, and the XY cooling
animation uses the slice centered at z = +0.635 cm. Each voxel averages over all materials it intersects.
Each flux mean and standard error is multiplied by 5 × 10⁸ source neutrons/s and divided by voxel volume.

- `flux.npz` stores `flux` and `flux_std_err` in (x,y,z) order and
  `spectrum` and `spectrum_std_err` in (x,y,z,energy) order, all in n/cm²/s.
  Coordinates are `x_edges_cm`, `y_edges_cm`, `z_edges_cm`, and `energy_edges_eV`.
  Spectra are integrated per bin. The 100 log bins from 10⁻⁵ eV to 20 MeV
  are split at group edges and around the D–T peak, with guard bins at both
  ends. Analysis checks the bin sum against the independent total tally.
- `total.png`, `relative_error.png`, `thermal.png`, `epithermal.png`,
  `fast.png`, and `high.png` show central XY, XZ, YZ slices and a YZ slice
  through the first DU layer. Group boundaries are 0.625 eV, 100 keV and
  13 MeV. Energy alone does not identify neutron origin. Relative errors
  use the total tally's own standard error. Blank error pixels have zero flux.
- `beam_axis.png` shows the axial profile and five spectra per unit lethargy
  (bin flux divided by Δln E, excluding guard bins). Check the bin errors
  in the archive before interpreting sparse spectra.

The pile-only 24³ activation and photon source mesh has 1.27 cm spacing. Its cells align
with the DU boundaries, with 4³ cells in each cube. `activation.npz`
contains `reactions_per_s` and `std_err_per_s` in (x,y,z,nuclide,reaction)
order and the corresponding `nuclides` and `reactions` labels. Rates are
integrated per voxel. C06 requires half-inch C05 results on both grids.
Use a fresh `--case-dir` for both steps if you have an older run.

### C06 beam-off gamma field

Run C05 first. C06 reads `c05/inputs.json` and `c05/activation.npz`.
Use the same neutron and photon data library as C02. Set `OPENMC_CHAIN_FILE`
to the C03 fast depletion chain XML or supply `--chain-file PATH`.
No C02–C04 output files are required. From `piles/`:

```sh
python pileC06.py --export-only     # Optional input inspection after C05
python pileC06.py                   # All 18 photon runs and the cooling summary
python pileC06.py --time-s 0        # Alternatively, a single time in seconds
python pileC06.py --analyze-only    # Reprocess all saved C06 statepoints
python pileC06.py --summarize-only  # Rebuild the time series from flux archives
```

On the cluster, submit `sbatch batch_pileC06.sh` after C05 completes.
Each array task handles one cooling time. Once all tasks finish, run
`python pileC06.py --summarize-only` in the same case. Local and array
runs use 100 batches of 100,000 photon histories per time. Each time has
its own final statepoint under `c06/t+XXXXXXs/`. A matching existing
statepoint is reused. Changed inputs require a fresh case directory.

C06 uses the C03 one-hour irradiation and 18 cooling snapshots at 0, 10,
60, 300, 450, 600, 900 and 1800 seconds, then 1, 2, 4, 8, 12, 17, 24, 29,
36 and 48 hours. The 0 s snapshot is immediately after shutdown. The D–T
source and prompt field are absent.

For each initial target and reaction, a constant unit production rate
feeds its products during irradiation. CRAM48 evolves the products and
descendants during irradiation and subsequent decay, using the C03
14 MeV fission-yield selection. Multiplying this response by the C05
reaction rates gives the local source for that channel. This fixed-rate
approximation neglects target depletion and further neutron reactions on
products. Daughters stay in their birth voxel. The passive DU component
uses C04 equilibrium uniformly over the nine cubes. Facility activation
and ambient background are excluded.

Sources sample voxel positions uniformly within each contributing cell.
Photon energies use emission bin midpoints from the C03 grid refined at
the two comparison windows. The 1 keV transport cutoff applies. Each
`inputs.json` records photon emission rates by channel and their total.
The source probabilities sum to one. Flux normalization uses the total
photons/s at that time and the field voxel volume. Reported uncertainties
cover photon transport only. Inspect C05 reaction uncertainties separately.

#### Comparing detector locations

- `c06/cooling.csv` and `cooling.png` compare six voxel centers near the
  face centers about 5 cm outside the pile. The CSV includes coordinates,
  total flux, its standard error and three energy bands. `cooling.gif`
  shows the near-central XY plane using a common color scale. Each frame is
  one snapshot and the time intervals vary.
- Each time folder contains `flux.npz` in the C05 field format, in
  photons/cm²/s, plus maps for total flux, uncertainty, four broad bands
  separated at 500 keV, 1 MeV and 2 MeV, and two narrow windows.
  `beam_axis.png` shows the axial profile and five spectra.
- In C05 and each C06 time folder, `faces.png` and `faces_error.png`
  show slices about 5 cm outside all six faces. Each panel labels the
  actual coordinate and outlines the pile projection. The top row shows
  −x, −y and −z, the bottom row +x, +y and +z. The source side is −x.
- `air_flux.csv` lists all wholly external voxels with centers in cm,
  flux and standard error, and relative error in percent. Zero flux has
  undefined relative error (`nan`). Use zero-based `i,j,k` to extract
  `spectrum[i,j,k,:]`. C06 adds integrated flux in 510–512 keV,
  1000.03–1002.03 keV and ≥2 MeV. These windows include scattered photons
  and any overlapping emissions. Detector geometry, efficiency, shielding
  and energy resolution are outside this field calculation.

Run `python tests/010_pile_c_flux/test_c_flux.py` for XML, synthetic
activation, decay and field-analysis checks without transport.
