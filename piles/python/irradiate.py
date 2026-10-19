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
    # One-group cross sections per material; the a02 tallies are binned in pile.materials order
    flux_tally = sp.get_tally(name="neutron flux by material")
    rate_tally = sp.get_tally(name="neutron microscopic reaction rates by material (micro_xs*phi)")
    materials  = pile.materials
    nuclides, reactions = rate_tally.nuclides, rate_tally.scores
    fluxes = flux_tally.mean.reshape(len(materials))
    rates  = rate_tally.mean.reshape(len(materials), len(nuclides), len(reactions))
    xs     = np.divide(rates, fluxes[:, None, None], out=np.zeros_like(rates), where=fluxes[:, None, None] > 0.)
    micros = [MicroXS(x[..., None], nuclides, reactions) for x in xs]

    # Exact volumes for the TRISO shells; the breeder fills the rest of the box
    shells  = [pile.m_xo2, pile.m_buff, pile.m_PyC1, pile.m_SiC, pile.m_PyC2]
    volumes = pile.n_trisos * 4 * np.pi / 3 * np.diff(np.r_[0., TRISO_RADII]**3)
    for material, volume in zip(shells, volumes):
        material.volume = float(volume)
    lower, upper = (-pile.pile_boundary).bounding_box
    pile.m_breeder.volume = float(np.prod(upper - lower) - volumes.sum())
    for material in materials:
        material.depletable = True

    targets  = sorted({n for m in materials for n in m.get_nuclides()})
    operator = IndependentOperator(materials, [np.array([f]) for f in fluxes], micros,
                                   chain_file=Chain.from_xml(CHAIN_FILE).reduce(targets),
                                   normalization_mode='source-rate',
                                   fission_yield_opts={'energy': float(pile.settings.source[0].energy.x[0])})
    initial = operator.initial_condition()
    rates   = operator(initial, pile.source_rate).rates
    chain   = operator.chain

    # Neutron-produced atoms at shutoff (t = 0), summed over materials
    produced = np.zeros(len(chain))
    for i, inventory in enumerate(initial):
        matrix = chain.form_matrix(rates[i], chain.fission_yields[i])
        produced += irradiate(chain, matrix, inventory, A03_IR_TIME)[:, 1]

    # Source off: decay only. atoms[nuclide, time]
    atoms = np.column_stack([produced if t == 0 else CRAM48(chain.decay_matrix, produced, float(t))
                             for t in A03_DECAY_TIMES])
    atoms = np.maximum(atoms, 0.)

    # Photons/s per atom, binned once per parent; scaled by the atoms at each time
    parents = [(i, n) for i, n in enumerate(chain.nuclides)
               if 'photon' in n.sources and np.any(atoms[i] > 0.)]
    names    = [n.name for _, n in parents]
    per_atom = np.zeros((len(GAMMA_EDGES) - 1, len(parents)))
    for j, (_, n) in enumerate(parents):
        per_atom[:, j] = bin_spectrum(n.sources['photon'], GAMMA_EDGES)
    index = [i for i, _ in parents]

    pile.path.mkdir(parents=True, exist_ok=True)
    for k, t in enumerate(A03_DECAY_TIMES):
        values = per_atom * atoms[index, k]
        output = pile.path / f"delayed_t+{t:06.0f}s.csv"
        save_spectrum(output, names, values, np.full(values.shape, np.nan), GAMMA_EDGES)
        print(f"{C.Y}Comment.{C.X} Delayed gamma spectrum at t = +{t:g} s saved to: {output}")


def irradiate(chain, matrix, initial, time_s):
    """Evolve passive and neutron-produced atoms with the source on.

    Passive atoms follow decay paths and can be removed by neutron reactions.
    Atoms produced by neutron reactions enter the daughter inventory, which
    follows the full reaction and decay chain. Their sum solves dN/dt = A N.
    Use a coupled solve to avoid subtraction of nearly equal inventories.
    Returns atoms[nuclide, (passive, daughter)].
    """
    if not np.isfinite(time_s) or time_s < 0.:
        raise ValueError('Irradiation time must be finite and nonnegative.')
    if time_s == 0.:
        return np.column_stack([initial, np.zeros_like(initial)])
    reactions = matrix - chain.decay_matrix
    removal = diags(reactions.diagonal())
    passive = chain.decay_matrix + removal
    production = reactions - removal
    coupled = bmat([[passive, None], [production, matrix]], format='csc')
    start = np.r_[initial, np.zeros_like(initial)]
    atoms = CRAM48(coupled, start, float(time_s)).reshape(2, len(chain)).T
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
