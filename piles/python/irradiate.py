import openmc
import numpy as np
from openmc.deplete import Chain, IndependentOperator, MicroXS
from openmc.deplete.cram import CRAM48
from scipy.sparse import bmat, diags

from python.parameters import *
from python.utilities  import *

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from plotstyle import C


def save_delayed_spectra(pile, sp):
    """Delayed photons per second at each A03_DECAY_TIMES after A03_IR_TIME of irradiation.

    Rates come from the a02 flux and reaction-rate tallies, held fixed. Only
    neutron-produced atoms and their decay chains are counted; the passive
    inventory belongs to a04. One CSV per time, labelled by decay parent.
    """
    pile.set_triso_volumes()
    chain, initial, rates, _ = activation_inputs(sp, pile.pile_materials, CHAIN_FILE)
    produced = np.zeros(len(chain))
    for i, inventory in enumerate(initial):
        matrix = chain.form_matrix(rates[i], chain.fission_yields[i])
        produced += irradiate(chain, matrix, inventory, A03_IR_TIME)[:, 1]
    write_delayed(pile.path, chain, {None: produced}, A03_DECAY_TIMES, GAMMA_EDGES)


def activation_inputs(sp, materials, chain_file):
    """Collapse transport tallies to one group and return rates in operator material order."""
    flux_tally = sp.get_tally(name="neutron flux by material")
    rate_tally = sp.get_tally(name="neutron microscopic reaction rates by material (micro_xs*phi)")
    nuclides, reactions = rate_tally.nuclides, rate_tally.scores
    fluxes = flux_tally.mean.reshape(len(materials))
    rates  = rate_tally.mean.reshape(len(materials), len(nuclides), len(reactions))
    xs     = np.divide(rates, fluxes[:, None, None], out=np.zeros_like(rates), where=fluxes[:, None, None] > 0.)
    micros = [MicroXS(x[..., None], nuclides, reactions) for x in xs]

    for material in materials:
        material.depletable = True

    targets  = sorted({n for m in materials for n in m.get_nuclides()})
    operator = IndependentOperator(materials, [np.array([f]) for f in fluxes], micros,
                                   chain_file=Chain.from_xml(chain_file).reduce(targets),
                                   normalization_mode='source-rate',
                                   fission_yield_opts={'energy': A03_FISSION_YIELD_EV})
    initial = operator.initial_condition()
    rates   = operator(initial, DT_SOURCE_RATE).rates
    return operator.chain, initial, rates, [int(m) for m in operator.local_mats]


def write_delayed(path, chain, inventories, times, edges):
    """Decay each origin separately. Bin each parent's spectrum only once."""
    names, origins, columns, populations = [], [], [], []
    spectra = {}
    for origin, produced in inventories.items():
        atoms = np.column_stack([produced if t == 0 else CRAM48(chain.decay_matrix, produced, float(t))
                                 for t in times])
        if not np.isfinite(atoms).all():
            raise ValueError("Nonfinite decay inventory.")
        for i, n in enumerate(chain.nuclides):
            if 'photon' not in n.sources or not np.any(atoms[i] > 0.):
                continue
            if i not in spectra:
                spectra[i] = bin_spectrum(n.sources['photon'], edges)
            names.append(n.name)
            origins.append(origin)
            columns.append(spectra[i])
            populations.append(np.maximum(atoms[i], 0.))

    per_atom = np.column_stack(columns) if columns else np.empty((len(edges) - 1, 0))
    populations = np.asarray(populations).reshape(len(names), len(times))
    path.mkdir(parents=True, exist_ok=True)
    for k, t in enumerate(times):
        values = per_atom * populations[:, k]
        output = path / f"delayed_t+{t:06.0f}s.csv"
        save_spectrum(output, names, values, np.full(values.shape, np.nan), edges,
                      origins=None if None in inventories else origins)
        print(f"{C.Y}Comment.{C.X} Delayed gamma spectrum at t = +{t:g} s saved to: {output}")


def irradiate(chain, matrix, initial, time_s, *, without_yields=None):
    """Evolve passive and neutron-produced atoms with the source on.

    Passive atoms follow decay paths and can be removed by neutron reactions.
    Atoms produced by neutron reactions enter the daughter inventory, which
    follows the full reaction and decay chain. Their sum solves dN/dt = A N.
    Use a coupled solve to avoid subtraction of nearly equal inventories.
    Returns atoms[nuclide, (passive, daughter)]. With a second matrix retaining
    fission losses but no fission yields, returns (passive, activation, FP).
    A fission from either of the first two inventories feeds the FP inventory.
    """
    if not np.isfinite(time_s) or time_s < 0.:
        raise ValueError('Irradiation time must be finite and nonnegative.')
    if time_s == 0.:
        atoms = np.zeros((len(chain), 2 if without_yields is None else 3))
        atoms[:, 0] = initial
        return atoms
    reactions = matrix - chain.decay_matrix
    removal = diags(reactions.diagonal())
    passive = chain.decay_matrix + removal
    production = reactions - removal
    if without_yields is None:
        blocks = [[passive, None], [production, matrix]]
    else:
        fp = matrix - without_yields
        blocks = [[passive, None, None],
                  [without_yields - passive, without_yields, None],
                  [fp, fp, matrix]]
    coupled = bmat(blocks, format='csc')
    start = np.zeros(coupled.shape[0])
    start[:len(chain)] = initial
    atoms = CRAM48(coupled, start, float(time_s)).reshape(len(blocks), len(chain)).T
    if not np.isfinite(atoms).all():
        raise ValueError('The irradiation calculation produced nonfinite inventories.')
    return np.maximum(atoms, 0.)


def bin_spectrum(distribution, edges):
    """Integrate native OpenMC decay distributions on the photon energy grid."""
    if isinstance(distribution, openmc.stats.Discrete):
        return np.histogram(distribution.x, edges, weights=distribution.p)[0]
    if isinstance(distribution, openmc.stats.Mixture):
        return sum(weight * bin_spectrum(part, edges)
                   for weight, part in zip(distribution.probability, distribution.distribution))
    if isinstance(distribution, openmc.stats.Tabular):
        nodes = np.unique(np.r_[distribution.x,
            edges[(edges > distribution.x[0]) & (edges < distribution.x[-1])]])
        values = np.array([distribution.evaluate(float(x)) for x in nodes])
        # Restore exact knots; evaluate() returns zero at support boundaries.
        values[np.searchsorted(nodes, distribution.x[:len(distribution.p)])] = distribution.p
        values[-1] = distribution.p[-1]
        expanded = openmc.stats.Tabular(nodes, values, distribution.interpolation)
        return np.maximum(0., np.diff(np.interp(
            edges, nodes, expanded.cdf(), left=0., right=expanded.integral())))
    raise TypeError(f'Unsupported photon spectrum: {type(distribution).__name__}')
