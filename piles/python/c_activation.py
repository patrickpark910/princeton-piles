"""Spatial reaction rates and beam-off photon sources for C05/C06."""

import numpy as np
import openmc
from openmc.deplete import ReactionRates
from openmc.deplete.cram import CRAM48
from openmc.deplete.helpers import ConstantFissionYieldHelper
from scipy.sparse import bmat, csc_matrix

from python.c_gamma import EDGES, IR_TIME, PA_EV
from python.irradiate import bin_spectrum
from python.parameters import A03_FISSION_YIELD_EV


PITCH_CM = 1.27  # Half an inch for both the field and activation meshes.
ACTIVATION = "C05 spatial reaction rates"
# Reaction set of the C02 fast chain. C06 checks coverage against its chain.
REACTIONS = ["(n,2n)", "(n,3n)", "(n,4n)", "(n,a)", "(n,gamma)", "(n,p)", "fission"]
WINDOWS = {"511keV": (510e3, 512e3), "1001keV": (PA_EV - 1e3, PA_EV + 1e3)}
# Bin native emissions separately from the coarser transported spectrum.
SOURCE_EDGES = np.unique(np.r_[EDGES, *WINDOWS.values()])


def activation_mesh(summary):
    mesh = openmc.RegularMesh()
    mesh.lower_left = (0., -summary["width_cm"] / 2, -summary["height_cm"] / 2)
    mesh.upper_right = (summary["depth_cm"], summary["width_cm"] / 2, summary["height_cm"] / 2)
    mesh.dimension = tuple(summary["activation_shape_xyz"])
    return mesh


def du_mask(mesh, summary):
    """Ensure every source cell is wholly DU or wholly PTFE."""
    mask = np.zeros(mesh.dimension, dtype=bool)
    for center in summary["cube_centers_xyz_cm"]:
        bounds = np.array(center) + np.array([[-0.5], [0.5]]) * summary["cube_edge_cm"]
        indices = (bounds - mesh.lower_left) / mesh.width
        if not np.allclose(indices, np.rint(indices), atol=1e-8, rtol=0):
            raise ValueError("Activation mesh must align with DU boundaries")
        lo, hi = np.rint(indices).astype(int)
        mask[tuple(slice(a, b) for a, b in zip(lo, hi))] = True
    return mask


def activation_tally(pile, summary):
    # The pile-only mesh starts at the front face and aligns with every DU cube.
    summary["activation_shape_xyz"] = [round(summary[k + "_cm"] / PITCH_CM)
                                       for k in ("depth", "width", "height")]
    mesh = activation_mesh(summary)
    du_mask(mesh, summary)
    tally = openmc.Tally(name=ACTIVATION)
    tally.filters = [openmc.MeshFilter(mesh), pile.neutron_filter]
    tally.nuclides = sorted({n for m in pile.pile_materials for n in m.get_nuclides()})
    tally.scores = REACTIONS
    tally.estimator = "tracklength"
    tally.multiply_density = True
    return tally


def save_rates(sp, summary, path):
    tally = sp.get_tally(name=ACTIVATION)
    mesh = tally.find_filter(openmc.MeshFilter).mesh
    expected = activation_mesh(summary)
    if (list(mesh.dimension) != list(expected.dimension)
            or not np.allclose(mesh.lower_left, expected.lower_left)
            or not np.allclose(mesh.upper_right, expected.upper_right)):
        raise ValueError("Activation mesh differs from C05 inputs")
    # Volumetrically integrated reaction counts. Do not divide by voxel volume.
    def rates(value):
        return tally.get_reshaped_data(value=value, expand_dims=True)[..., 0, :, :] * summary["source_neutrons_per_s"]

    np.savez_compressed(path / "activation.npz", nuclides=tally.nuclides, reactions=tally.scores,
                        reactions_per_s=rates("mean"), std_err_per_s=rates("std_dev"))


def channel_spectra(chain, channels, times):
    """Photons/s per reaction/s for each target and reaction, including descendants.

    With fixed target abundances, decay is linear. Solve once per reaction
    channel and reuse that spectrum with the channel's own spatial weights.
    """
    yields = ConstantFissionYieldHelper(chain.nuclides, energy=A03_FISSION_YIELD_EV).weighted_yields()
    decay = chain.decay_matrix
    emission = csc_matrix(np.stack([
        bin_spectrum(n.sources["photon"], SOURCE_EDGES) if "photon" in n.sources
        else np.zeros(len(SOURCE_EDGES) - 1) for n in chain.nuclides
    ], axis=1))
    for target, reaction in channels:
        rates = ReactionRates(["1"], [target], chain.reactions)
        rates.set("1", target, reaction, 1.)
        column = chain.nuclide_dict[target]
        production = chain.form_rxn_matrix(rates[0], yields)[:, [column]].toarray()
        production[column] += 1.  # remove target loss from this unit feed
        # Last component stays at one during irradiation, feeding the daughters.
        system = bmat([[decay, csc_matrix(production)], [None, csc_matrix((1, 1))]], format="csc")
        initial = np.zeros(len(chain) + 1)
        initial[-1] = 1.
        shutdown = CRAM48(system, initial, IR_TIME)[:-1]
        populations = np.stack([CRAM48(decay, shutdown, float(t)) if t else shutdown
                                for t in times])
        spectra = (emission @ np.maximum(populations, 0.).T).T
        if not np.isfinite(spectra).all():
            raise ValueError(f"Nonfinite photon response for {target} {reaction}")
        yield spectra


def source_components(chain, pile, summary, archive, times):
    """Return (origin, relative voxel weights, time-by-energy photons/s)."""
    from pileC04 import equilibrium

    mesh = activation_mesh(summary)
    du = du_mask(mesh, summary)
    nuclides, reactions = archive["nuclides"].tolist(), archive["reactions"].tolist()
    rates = archive["reactions_per_s"]
    targets = sorted({n for m in pile.pile_materials for n in m.get_nuclides()})
    if nuclides != targets or rates.shape != (*mesh.dimension, len(targets), len(reactions)):
        raise ValueError("C05 reaction archive does not match the pile")
    if not np.isfinite(rates).all() or np.any(rates < 0):
        raise ValueError("Invalid C05 reaction rates")
    reduced = chain.reduce(targets)
    channels = {}
    for i, name in enumerate(targets):
        if name not in reduced:
            continue
        for reaction in sorted({r.type for r in reduced[name].reactions}):
            if reaction not in reactions:
                raise ValueError(f"C05 lacks {name} {reaction} for this chain")
            weights = rates[..., i, reactions.index(reaction)]
            allowed = du if name in pile.m_du.get_nuclides() else ~du
            weights = np.where(allowed, weights, 0.)
            if weights.sum() > 0:
                channels[name, reaction] = weights
    if not channels:
        raise ValueError("No activation channels scored")
    components = []
    for (key, weights), spectra in zip(channels.items(), channel_spectra(reduced, channels, times), strict=True):
        if np.any(spectra):
            components.append((" ".join(key), weights, weights.sum() * spectra))

    # Same passive equilibrium as C04, uniformly distributed in the nine cubes.
    atoms, _ = equilibrium(chain, pile.m_du.get_nuclide_atoms())
    passive = np.zeros(len(SOURCE_EDGES) - 1)
    for name, count in atoms.items():
        if "photon" in chain[name].sources:
            passive += count * bin_spectrum(chain[name].sources["photon"], SOURCE_EDGES)
    components.append(("du_passive", du.astype(float), np.broadcast_to(passive, (len(times), len(passive)))))
    return mesh, components


def photon_sources(mesh, components, index):
    """Use unit-sum source probabilities and apply the physical rate only in analysis."""
    centers = (SOURCE_EDGES[:-1] + SOURCE_EDGES[1:]) / 2
    sources, strengths = [], {}
    for label, weights, spectra in components:
        values = spectra[index]
        keep = (values > 0) & (centers >= 1e3)
        total = float(values[keep].sum())
        if total == 0:
            continue
        space = openmc.stats.MeshSpatial(mesh, strengths=weights.ravel(order="F") / weights.sum(),
                                         volume_normalized=False)
        energy = openmc.stats.Discrete(centers[keep], values[keep] / total)
        sources.append(openmc.IndependentSource(particle="photon", space=space, energy=energy))
        strengths[label] = total
    rate = sum(strengths.values())
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError("No finite photon source above cutoff")
    for source, strength in zip(sources, strengths.values(), strict=True):
        source.strength = strength / rate
    return sources, strengths
