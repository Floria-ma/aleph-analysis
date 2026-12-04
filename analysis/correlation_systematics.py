"""
Data/MC hemisphere-correlation systematic for the Rb measurement.

Implements the differential correlation rho_f^{I,J}(v) used in the ALEPH Rb
papers to check how well simulation reproduces the hemisphere-hemisphere
tagging correlations (A measurement of Rb using a lifetime-mass tag, Eq. 4;
A measurement of Rb using mutually exclusive tags, Section 6.3 / Table 7),
for the variables in VARIABLES.

Real data has no truth flavor (genEventType == -1), so the data-side rho(v) is
estimated on soft-tag samples: both hemispheres must pass a per-jet B/C score
cut (SOFT_TAG_CUTS). The remaining non-target-flavor contamination is handled
in two ways, following correlation_uncertainty.py:
- method 1: subtract the unweighted MC background histograms, scaled by one
  data/MC factor (soft-tag-selected data hemispheres / MC hemispheres);
- method 2: weight each data event by the MC purity of its bins.
The soft-tag cuts are independent of the hard-tag working points
(analysis.categorization._assign_tag_indices); the hard tags (Q/S/L/C/X)
label the rho pairs.

delta_rho = rho_data(v) - rho_mc(v) (method 1) is propagated to Rb as in the
papers, with impacts: delta_Rb/Rb = sqrt(sum_v (sum_{f,I,J} I_f^{I,J} delta_rho_{f,v}^{I,J})^2),
where I_f^{I,J} = (dRb/Rb)/drho_f^{I,J} comes from refits with one rho shifted.
A full refit per variable, with every rho shifted at once, is kept as a
cross-check.
"""

import itertools
import os
import warnings
from typing import NamedTuple

import numpy as np
import awkward as ak

from analysis.categorization import TAG_LABELS, TAG_INDEX, _assign_tag_indices, _weights_for_mask
from analysis.Rb_fit import TAG_ORDER, FLAVORS, iter_fit_pairs, canonical_category
from analysis.Rb_fit import build_fixed_rho, run_rb_fit, rb_shift, quadrature, get_rb_value, rho_variation

# Soft-tag flavor isolation for the data, as per-jet cuts on the (B, C, UDG)
# scores; an event enters a soft-tag sample if both jets pass. The samples may
# overlap (separate rho estimates; the MC truth labels stay exclusive).
SOFT_TAG_CUTS = {
    "b": lambda b, c, udg: b > 0.4,
    "c": lambda b, c, udg: (c > 0.5) & (b < 0.5),
    "x": lambda b, c, udg: (b < 0.7) & (c < 0.3),
}

# Flavor order used for histograms and plot rows (MC stacks are drawn x, c, b
# from bottom to top).
FLAVOR_ORDER = ("x", "c", "b")

# Hard tags drawn per (pseudo-)flavor in the efficiency / raw-histogram plots.
SOFT_TAG_PLOT_TAGS = {f: ("Q", "S", "L", "C", "X") for f in SOFT_TAG_CUTS}

# Tag-pair order and labels of the rho-summary x-axis, matching
# correlation_uncertainty.py: pairs are enumerated with
# combinations_with_replacement over RHO_SUMMARY_ENUM_ORDER, and each label
# prints its two tags in RHO_SUMMARY_LABEL_RANK order.
RHO_SUMMARY_ENUM_ORDER = ("Q", "S", "L", "X", "C")
RHO_SUMMARY_LABEL_RANK = {t: i for i, t in enumerate(("C", "L", "Q", "S", "X"))}


# ---------------------------------------------------------------------------
# Variables
# ---------------------------------------------------------------------------

def _per_jet(selected, field):
    """Per-jet field as an (n_events, 2) numpy array."""
    return ak.to_numpy(ak.flatten(selected[field], axis=None)).reshape(-1, 2)


def _two_jet_mask(events, extra_fields=()):
    mask = (ak.num(events["Jets_score_isB"]) == 2) & (ak.num(events["Jets_score_isC"]) == 2)
    for field in extra_fields:
        mask = mask & (ak.num(events[field]) == 2)
    return mask


def _hemisphere_tags(events, mask):
    selected = events[mask]
    return selected, _assign_tag_indices(_per_jet(selected, "Jets_score_isB"),
                                         _per_jet(selected, "Jets_score_isC"))


def _jet_momentum_variable(events):
    mask = _two_jet_mask(events, extra_fields=("Jets_pt", "Jets_pz"))
    selected, tags = _hemisphere_tags(events, mask)
    v = np.sqrt(_per_jet(selected, "Jets_pt") ** 2 + _per_jet(selected, "Jets_pz") ** 2)
    return mask, selected, tags, v


def _cos_theta_variable(events):
    mask = _two_jet_mask(events, extra_fields=("Jets_pt", "Jets_theta"))
    selected, tags = _hemisphere_tags(events, mask)
    v = np.cos(_per_jet(selected, "Jets_theta"))
    return mask, selected, tags, v


def _cos_theta_thrust_variable(events):
    """
    Signed cos(theta_thrust) per hemisphere: the thrust axis oriented into that
    hemisphere. Jet 0 gets +|cos| if it points forward (pz >= 0), else -|cos|;
    jet 1, in the opposite thrust hemisphere, gets the opposite sign.
    """
    mask = _two_jet_mask(events, extra_fields=("Jets_pt", "Jets_pz"))
    selected, tags = _hemisphere_tags(events, mask)
    abs_cos = np.abs(ak.to_numpy(selected["Event_costhrust"]))
    v0 = np.where(_per_jet(selected, "Jets_pz")[:, 0] >= 0, abs_cos, -abs_cos)
    return mask, selected, tags, np.stack([v0, -v0], axis=1)


def _event_level_variable(compute):
    """Variable builder for an event-level quantity, duplicated to both hemispheres."""
    def variable(events):
        mask = _two_jet_mask(events, extra_fields=("Jets_pt",))
        selected, tags = _hemisphere_tags(events, mask)
        value = compute(selected)
        return mask, selected, tags, np.stack([value, value], axis=1)
    return variable


VARIABLES = {
    "jet_momentum": _jet_momentum_variable,
    "cos_theta_thrust": _cos_theta_thrust_variable,
    "phi_thrust": _event_level_variable(
        lambda s: ak.to_numpy(s["Event_thrust_phi"])),
    "y3": _event_level_variable(
        lambda s: ak.to_numpy(s["Event_dmerge2"] / np.square(91.2))),
   # "cos_theta": _cos_theta_variable,
}
# cos_theta (per jet) is left out: in two-jet events it duplicates cos_theta_thrust,
# so adding both in quadrature would double-count the polar-angle effect.
DEFAULT_VARIABLES = tuple(v for v in VARIABLES if v != "cos_theta")

# Per-variable binning, matching correlation_uncertainty.VARIABLES. Only
# jet_momentum (no hard upper cut) ignores the outer 1% tails when placing the
# inner edges.
BIN_CONFIG = {
    "jet_momentum": {"nbins": 8, "outlier_quantile": 0.01},
    "cos_theta_thrust": {"nbins": 8, "outlier_quantile": 0.0},
    "phi_thrust": {"nbins": 8, "outlier_quantile": 0.0},
    "y3": {"nbins": 8, "outlier_quantile": 0.0},
   # "cos_theta": {"nbins": 8, "outlier_quantile": 0.0},
}

AXIS_TITLES = {
    "jet_momentum": ("jet momentum", "GeV"),
    "cos_theta_thrust": (r"$\cos\theta_{\mathrm{thrust}}$", None),
    "phi_thrust": (r"$\phi_{\mathrm{thrust}}$", "rad"),
    "y3": (r"$y_3$", None),
   # "cos_theta": (r"$\cos\theta$", None),
}


def default_bins(values, nbins=6, outlier_quantile=0.0):
    """
    Quantile (equal-population) bin edges, matching
    correlation_uncertainty.compute_quantile_bins. With outlier_quantile > 0 the
    inner edges come from the quantiles between outlier_quantile and
    1 - outlier_quantile, while the outer edges stay at the true min/max.
    """
    values = np.asarray(values, dtype=float)
    if outlier_quantile > 0:
        inner_quantiles = np.linspace(outlier_quantile, 1.0 - outlier_quantile, nbins - 1)
        inner_edges = np.quantile(values, inner_quantiles)
        edges = np.concatenate([[values.min()], inner_edges, [values.max()]])
    else:
        edges = np.quantile(values, np.linspace(0.0, 1.0, nbins + 1))
    edges = np.unique(edges)
    if len(edges) < 3:
        lo, hi = float(np.min(values)), float(np.max(values))
        edges = np.linspace(lo, hi if hi > lo else lo + 1.0, nbins + 1)
    return edges


def _nbins_for_variable(variable, nbins=None):
    """nbins if given, else the BIN_CONFIG value (8 for unknown variables)."""
    return nbins if nbins is not None else BIN_CONFIG.get(variable, {}).get("nbins", 8)


def _bins_for_variable(values, variable, nbins=None):
    """Quantile bin edges with the variable's BIN_CONFIG; nbins overrides its nbins."""
    return default_bins(values, nbins=_nbins_for_variable(variable, nbins),
                        outlier_quantile=BIN_CONFIG.get(variable, {}).get("outlier_quantile", 0.0))


class DerivedVariableData(NamedTuple):
    """Output of VARIABLES[variable](events) plus event weights, derived once per sample."""
    selected: object
    hemi_tags: np.ndarray
    v: np.ndarray
    weights: np.ndarray


def _derive_variable_data(events, weights, variable):
    mask, selected, hemi_tags, v = VARIABLES[variable](events)
    return DerivedVariableData(selected, hemi_tags, v, _weights_for_mask(weights, mask, len(selected)))


def _pool_hemispheres(v):
    """Flatten an (n_events, 2) array to (2*n_events,): all jet-0 values, then all jet-1."""
    if len(v) == 0:
        return np.zeros(0)
    return np.concatenate([v[:, 0], v[:, 1]])


def _event_flavor_labels(derived):
    """MC truth flavor per event: b (genEventType 5), c (4) or x (anything else)."""
    gen_types = ak.to_numpy(derived.selected["genEventType"])
    labels = np.full(len(gen_types), "x", dtype=object)
    labels[gen_types == 5] = "b"
    labels[gen_types == 4] = "c"
    return labels


# ---------------------------------------------------------------------------
# Histograms and rho
# ---------------------------------------------------------------------------

def _hemisphere_records(tags, v, weights):
    """Flatten per-event (2 hemispheres) arrays into per-hemisphere records."""
    own_tag = np.concatenate([tags[:, 0], tags[:, 1]])
    opp_tag = np.concatenate([tags[:, 1], tags[:, 0]])
    v_flat = np.concatenate([v[:, 0], v[:, 1]])
    w_flat = np.concatenate([weights, weights])
    return own_tag, opp_tag, v_flat, w_flat


def _build_histograms(v, own_tag, opp_tag, weights, bins, n_tags=len(TAG_LABELS)):
    """(hist_all, hist_same[tag], hist_opp[tag]) for per-hemisphere records."""
    hist_all, _ = np.histogram(v, bins=bins, weights=weights)
    hist_same = np.zeros((n_tags, len(bins) - 1))
    hist_opp = np.zeros((n_tags, len(bins) - 1))
    for t in range(n_tags):
        m_same = own_tag == t
        if np.any(m_same):
            hist_same[t], _ = np.histogram(v[m_same], bins=bins, weights=weights[m_same])
        m_opp = opp_tag == t
        if np.any(m_opp):
            hist_opp[t], _ = np.histogram(v[m_opp], bins=bins, weights=weights[m_opp])
    return hist_all, hist_same, hist_opp


def _event_histograms(derived, event_mask, weights, bins):
    """_build_histograms for the selected events of a derived sample."""
    own_tag, opp_tag, v_flat, w_flat = _hemisphere_records(
        derived.hemi_tags[event_mask], derived.v[event_mask], weights)
    return _build_histograms(v_flat, own_tag, opp_tag, w_flat, bins)


def _efficiency(hist_tag, hist_all):
    """Per-bin tagging efficiency hist_tag / hist_all, zero where hist_all <= 0."""
    return np.divide(hist_tag, hist_all, out=np.zeros_like(hist_all), where=hist_all > 0)


def _rho_from_histograms(hist_all, hist_same, hist_opp, tag_i, tag_j):
    """
    Bin-integrated rho_f^{I,J} = sum_v f(v) (eps_same,I eps_opp,J + eps_same,J eps_opp,I)
    / (2 eps_I eps_J) - 1. The I == J case needs no special treatment (it reduces
    to Eq. 4 of the lifetime-mass-tag paper). Returns (rho, eps_I, eps_J); rho is
    None if the sample or the denominator is empty.
    """
    i, j = TAG_INDEX[tag_i], TAG_INDEX[tag_j]
    n_f = float(np.sum(hist_all))
    if n_f <= 0:
        return None, None, None

    eps_i = float(np.sum(hist_same[i])) / n_f
    eps_j = float(np.sum(hist_same[j])) / n_f

    # per bin, f(v) * eps_same * eps_opp = n_same * n_opp / n_all / n_f
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.divide(
            hist_same[i] * hist_opp[j] + hist_same[j] * hist_opp[i],
            hist_all,
            out=np.zeros_like(hist_all),
            where=hist_all > 0,
        )
    numerator = float(np.sum(term)) / n_f

    denom = 2.0 * eps_i * eps_j
    if denom <= 0:
        return None, eps_i, eps_j
    return numerator / denom - 1.0, eps_i, eps_j


def _rho_by_flavor(histograms, tags=TAG_ORDER):
    """
    rho^{I,J} for every fit pair, per entry of a {flavor: histograms or None}
    dict. A None entry (empty soft-tag sample) gives None for every pair.
    Returns (rho, eps), each {flavor: {...}}.
    """
    rho = {}
    eps = {}
    for f, entry in histograms.items():
        rho[f] = {}
        eps[f] = {}
        for tag1, tag2 in iter_fit_pairs(tags):
            pair = canonical_category(tag1, tag2)
            if entry is None:
                rho[f][pair] = None
                continue
            value, eps_i, eps_j = _rho_from_histograms(*entry, tag1, tag2)
            rho[f][pair] = value
            eps[f][tag1] = eps_i
            eps[f][tag2] = eps_j
    return rho, eps


def _delta_rho(rho_data, rho_mc, flavors, tags):
    """rho_data - rho_mc per (flavor, pair); None where either side is None."""
    delta = {f: {} for f in flavors}
    for f in flavors:
        for tag1, tag2 in iter_fit_pairs(tags):
            pair = canonical_category(tag1, tag2)
            rd = rho_data.get(f, {}).get(pair)
            rm = rho_mc[f].get(pair)
            delta[f][pair] = (rd - rm) if (rd is not None and rm is not None) else None
    return delta


def _flavor_histograms_mc(derived, bins, flavors=FLAVOR_ORDER):
    """Per-truth-flavor histograms from simulation, with the MC weights."""
    labels = _event_flavor_labels(derived)
    return {f: _event_histograms(derived, labels == f, derived.weights[labels == f], bins)
            for f in flavors}


# ---------------------------------------------------------------------------
# Soft-tag samples (data)
# ---------------------------------------------------------------------------

def _soft_tag_event_mask(derived, pseudo_flavor):
    """Events where both hemispheres pass SOFT_TAG_CUTS[pseudo_flavor]."""
    passes = SOFT_TAG_CUTS[pseudo_flavor](_per_jet(derived.selected, "Jets_score_isB"),
                                          _per_jet(derived.selected, "Jets_score_isC"),
                                          _per_jet(derived.selected, "Jets_score_isUDG"))
    return passes[:, 0] & passes[:, 1]


def _soft_tag_flavor_counts(sim_derived, bins, pseudo_flavor):
    """
    Unweighted pooled-hemisphere MC counts per truth flavor in the
    soft-tag(pseudo_flavor) selection: {flavor: 1D array over bins}.
    """
    soft_mask = _soft_tag_event_mask(sim_derived, pseudo_flavor)
    labels = _event_flavor_labels(sim_derived)
    return {
        f: np.histogram(_pool_hemispheres(sim_derived.v[soft_mask & (labels == f)]),
                        bins=bins)[0].astype(float)
        for f in FLAVOR_ORDER
    }


def _flavor_histograms_data(data_derived, sim_derived, bins):
    """
    Method 1 (correlation_uncertainty.compute_correlation_curves_subtracted):
    soft-tag-selected data histograms minus the unweighted MC non-target-flavor
    histograms, scaled by norm_factor = soft-tag data hemispheres / MC
    hemispheres (all flavors, unweighted). hist_all is clipped at zero against
    negative fluctuations in low-population bins.

    Returns (histograms, norm_factors), each {flavor: value or None}; None if
    the data soft-tag sample is empty.
    """
    sim_labels = _event_flavor_labels(sim_derived)
    histograms = {}
    norm_factors = {}
    for pseudo_flavor in SOFT_TAG_CUTS:
        soft_mask = _soft_tag_event_mask(data_derived, pseudo_flavor)
        if not np.any(soft_mask):
            histograms[pseudo_flavor] = None
            norm_factors[pseudo_flavor] = None
            continue
        hist_all, hist_same, hist_opp = _event_histograms(
            data_derived, soft_mask, data_derived.weights[soft_mask], bins)

        # unit MC weights, since norm_factor is built from unweighted counts
        sim_soft_mask = _soft_tag_event_mask(sim_derived, pseudo_flavor)
        is_background = sim_soft_mask & (sim_labels != pseudo_flavor)
        bkg_all, bkg_same, bkg_opp = _event_histograms(
            sim_derived, is_background, np.ones(int(np.sum(is_background))), bins)

        n_mc_total = 2.0 * float(np.sum(sim_soft_mask))
        n_data_total = 2.0 * float(np.sum(soft_mask))
        norm_factor = n_data_total / n_mc_total if n_mc_total > 0 else 0.0

        sub_all = np.clip(hist_all - norm_factor * bkg_all, a_min=0.0, a_max=None)
        sub_same = hist_same - norm_factor * bkg_same
        sub_opp = hist_opp - norm_factor * bkg_opp
        histograms[pseudo_flavor] = (sub_all, sub_same, sub_opp)
        norm_factors[pseudo_flavor] = norm_factor
    return histograms, norm_factors


def _flavor_histograms_data_purity(data_derived, sim_derived, bins):
    """
    Method 2 (correlation_uncertainty.compute_purity_weights): soft-tag-selected
    data, each event weighted by the mean of its two hemispheres' bin purities.
    The purity per bin is the target-flavor fraction of the soft-tag-selected,
    unweighted, pooled MC hemispheres. As in the reference, this is the only
    event weight (the data weights are not applied).

    Returns (histograms, purity_per_bin), each {flavor: value or None}; None if
    the data soft-tag sample is empty.
    """
    histograms = {}
    purities = {}
    for pseudo_flavor in SOFT_TAG_CUTS:
        soft_mask = _soft_tag_event_mask(data_derived, pseudo_flavor)
        if not np.any(soft_mask):
            histograms[pseudo_flavor] = None
            purities[pseudo_flavor] = None
            continue

        counts_by_flavor = _soft_tag_flavor_counts(sim_derived, bins, pseudo_flavor)
        total = sum(counts_by_flavor.values())
        purity = np.divide(counts_by_flavor[pseudo_flavor], total,
                           out=np.zeros_like(total), where=total > 0)

        bin_ids = np.clip(np.digitize(data_derived.v[soft_mask], bins) - 1, 0, len(purity) - 1)
        event_purity = 0.5 * (purity[bin_ids[:, 0]] + purity[bin_ids[:, 1]])
        histograms[pseudo_flavor] = _event_histograms(data_derived, soft_mask, event_purity, bins)
        purities[pseudo_flavor] = purity
    return histograms, purities


# ---------------------------------------------------------------------------
# Results and systematic
# ---------------------------------------------------------------------------

def compute_correlation_results(
    sim_events,
    sim_weights,
    data_events=None,
    data_weights=None,
    variables=DEFAULT_VARIABLES,
    nbins=None,
    tags=TAG_ORDER,
    flavors=FLAVOR_ORDER,
):
    """
    Single computation pass shared by the systematic and all plotters. Per
    variable: derive the variable, build quantile bins from the pooled sim
    hemispheres, the MC truth histograms and, with data, the data histograms of
    both methods, plus the resulting rho and delta_rho.

    Returns {variable: entry}, entry holding: sim_derived, data_derived, bins,
    mc_histograms, rho_mc, and (data only) data_histograms, norm_factor,
    rho_data, delta_rho (method 1), data_histograms_purity, purity_per_bin,
    rho_data_purity, delta_rho_purity (method 2).
    """
    results = {}
    for variable in variables:
        sim_derived = _derive_variable_data(sim_events, sim_weights, variable)
        bins = _bins_for_variable(_pool_hemispheres(sim_derived.v), variable, nbins)
        mc_histograms = _flavor_histograms_mc(sim_derived, bins, flavors=flavors)
        rho_mc, _ = _rho_by_flavor(mc_histograms, tags=tags)
        entry = {
            "sim_derived": sim_derived,
            "data_derived": None,
            "bins": bins,
            "mc_histograms": mc_histograms,
            "rho_mc": rho_mc,
        }

        if data_events is not None:
            data_derived = _derive_variable_data(data_events, data_weights, variable)
            data_histograms, norm_factor = _flavor_histograms_data(data_derived, sim_derived, bins)
            rho_data, _ = _rho_by_flavor(data_histograms, tags=tags)
            data_histograms_purity, purity_per_bin = _flavor_histograms_data_purity(
                data_derived, sim_derived, bins)
            rho_data_purity, _ = _rho_by_flavor(data_histograms_purity, tags=tags)
            entry.update({
                "data_derived": data_derived,
                "data_histograms": data_histograms,
                "norm_factor": norm_factor,
                "rho_data": rho_data,
                "delta_rho": _delta_rho(rho_data, rho_mc, flavors, tags),
                "data_histograms_purity": data_histograms_purity,
                "purity_per_bin": purity_per_bin,
                "rho_data_purity": rho_data_purity,
                "delta_rho_purity": _delta_rho(rho_data_purity, rho_mc, flavors, tags),
            })
        results[variable] = entry
    return results


def _nominal_start_values(nominal_result):
    """Fitted parameter values of the nominal fit, used to start the refits there."""
    minuit = nominal_result.minuit
    return {name: float(minuit.values[name]) for name in minuit.parameters}


def _warn_if_invalid(result):
    if not result.minuit.valid:
        warnings.warn(f"Rb fit '{result.label}' did not converge "
                      f"(edm = {result.minuit.fmin.edm:.3g}); its delta_Rb is unreliable")


def compute_rho_impacts(nominal_result, rb_inputs, rho_unc, Rc=0.172):
    """
    Impact of each fitted rho entry on Rb, I_f^{I,J} = (dRb/Rb) / drho_f^{I,J}
    (mutually-exclusive-tags paper, Section 6.3): two refits per entry of
    rb_inputs["fixed_rho"], with only that entry shifted by +-1 sigma
    (rho_unc[flavor][pair], the bootstrap uncertainty), started from the nominal
    fit values; I = (Rb_up - Rb_down) / (2 sigma Rb). Entries with no sigma are skipped.
    Returns {flavor: {pair: impact}}.
    """
    rb_nominal = get_rb_value(nominal_result)
    start_values = _nominal_start_values(nominal_result)
    fixed_rho = rb_inputs["fixed_rho"]
    sigmas = {}
    for key in fixed_rho:
        flavor, tag1, tag2 = key
        sigma = rho_unc.get(flavor, {}).get(canonical_category(tag1, tag2))
        if sigma:
            sigmas[key] = sigma
    fixed_rho_up = {key: fixed_rho[key] + s for key, s in sigmas.items()}
    fixed_rho_down = {key: fixed_rho[key] - s for key, s in sigmas.items()}

    impacts = {}
    for key, sigma in sigmas.items():
        flavor, tag1, tag2 = key
        rb_varied = {}
        for direction in ("up", "down"):
            result = run_rb_fit(
                events=rb_inputs["events"],
                fixed_e=rb_inputs["fixed_e"],
                fixed_rho=rho_variation(fixed_rho, fixed_rho_up, fixed_rho_down, key, direction),
                label=f"rho_impact_{flavor}_{tag1}{tag2}_{direction}",
                Rc=Rc,
                start_values=start_values,
                do_minos=False,
            )
            _warn_if_invalid(result)
            rb_varied[direction] = get_rb_value(result)
        impacts.setdefault(flavor, {})[canonical_category(tag1, tag2)] = (
            (rb_varied["up"] - rb_varied["down"]) / (2 * sigma) / rb_nominal)
    return impacts


def run_correlation_systematic(
    nominal_result,
    rb_inputs,
    metadata,
    sim_events,
    sim_weights,
    data_events,
    data_weights,
    Rc=0.172,
    variables=DEFAULT_VARIABLES,
    nbins=None,
    do_minos=False,
    correlation_results=None,
):
    """
    Data/MC hemisphere-correlation systematic on Rb, from the method-1 delta_rho.

    Main result, as in the ALEPH papers: impacts I_f^{I,J} = (dRb/Rb) / drho_f^{I,J}
    (compute_rho_impacts), then per variable delta_Rb = Rb * sum_{f,I,J} I * delta_rho,
    combined in quadrature over variables.

    Cross-check: per variable, all rho entries are shifted by their delta_rho at
    once and the fit is redone; the two agree where the fit is linear in rho.
    The method-2 delta_rho is returned alongside but not propagated.

    correlation_results: optional output of compute_correlation_results to
    reuse (e.g. shared with the plotters); computed here if None.
    """
    nominal_rho = metadata["rho"]
    if correlation_results is None:
        correlation_results = compute_correlation_results(
            sim_events, sim_weights, data_events, data_weights,
            variables=variables, nbins=nbins,
        )

    rb_nominal = get_rb_value(nominal_result)
    impacts = compute_rho_impacts(nominal_result, rb_inputs, metadata["rho_boot_unc"], Rc=Rc)

    # impact method: per-entry contributions Rb * I * delta_rho, summed linearly per variable
    contributions_by_variable = {}
    for variable, entry in correlation_results.items():
        contributions_by_variable[variable] = {
            f: {pair: rb_nominal * impacts[f][pair] * delta
                for pair, delta in pairs.items()
                if delta is not None and nominal_rho[f].get(pair) is not None
                and pair in impacts.get(f, {})}
            for f, pairs in entry["delta_rho"].items()
        }
    delta_rb_by_variable = {
        variable: float(sum(sum(c.values()) for c in contributions.values()))
        for variable, contributions in contributions_by_variable.items()
    }

    # cross-check: full refit with every delta_rho applied at once
    delta_rb_refit_by_variable = {}
    for variable, entry in correlation_results.items():
        varied_rho = {f: dict(pairs) for f, pairs in nominal_rho.items()}
        for f, pairs in entry["delta_rho"].items():
            for pair, delta in pairs.items():
                if delta is None or nominal_rho[f].get(pair) is None:
                    continue
                varied_rho[f][pair] = nominal_rho[f][pair] + delta

        result = run_rb_fit(
            events=rb_inputs["events"],
            fixed_e=rb_inputs["fixed_e"],
            fixed_rho=build_fixed_rho(varied_rho),
            label=f"rho_datamc_{variable}",
            Rc=Rc,
            start_values=_nominal_start_values(nominal_result),
            do_minos=do_minos,
        )
        _warn_if_invalid(result)
        delta_rb_refit_by_variable[variable] = rb_shift(nominal_result, result)

    def _per_variable(key):
        return {k: v[key] for k, v in correlation_results.items()}

    return {
        "total": quadrature(delta_rb_by_variable.values()),
        "delta_rb_by_variable": delta_rb_by_variable,
        "delta_rb_contributions_by_variable": contributions_by_variable,
        "impacts": impacts,
        "total_refit": quadrature(delta_rb_refit_by_variable.values()),
        "delta_rb_refit_by_variable": delta_rb_refit_by_variable,
        "delta_rho_by_variable": _per_variable("delta_rho"),
        "rho_mc_by_variable": _per_variable("rho_mc"),
        "rho_data_by_variable": _per_variable("rho_data"),
        "norm_factor_by_variable": _per_variable("norm_factor"),
        "delta_rho_purity_by_variable": _per_variable("delta_rho_purity"),
        "rho_data_purity_by_variable": _per_variable("rho_data_purity"),
        "purity_per_bin_by_variable": {
            k: {f: (p.tolist() if p is not None else None) for f, p in v["purity_per_bin"].items()}
            for k, v in correlation_results.items()
        },
        "bins_by_variable": {k: v["bins"].tolist() for k, v in correlation_results.items()},
    }


def print_correlation_systematic_report(correlation_systematic, n_top=3):
    """Per variable: impact-method and refit delta_Rb, plus the largest pair contributions."""
    cs = correlation_systematic
    print("=== Data/MC hemisphere-correlation systematic on Rb ===")
    print(f"  {'variable':<18}{'impact method':>16}{'refit':>16}")
    for variable, delta_rb in cs["delta_rb_by_variable"].items():
        print(f"  {variable:<18}{delta_rb:>16.6g}{cs['delta_rb_refit_by_variable'][variable]:>16.6g}")
        contributions = sorted(
            ((f, pair, c) for f, pairs in cs["delta_rb_contributions_by_variable"][variable].items()
             for pair, c in pairs.items()),
            key=lambda item: -abs(item[2]))
        for f, pair, c in contributions[:n_top]:
            print(f"      {f} {pair}: I = {cs['impacts'][f][pair]:+.4g}, "
                  f"delta_rho = {cs['delta_rho_by_variable'][variable][f][pair]:+.4g}, "
                  f"delta_Rb = {c:+.4g}")
    print(f"  {'total (quadrature)':<18}{cs['total']:>16.6g}{cs['total_refit']:>16.6g}")


# ---------------------------------------------------------------------------
# Plots (diagnostics ported from correlation_uncertainty.py / plot_efficiencies.py,
# reading the entries of compute_correlation_results)
# ---------------------------------------------------------------------------

# truth-flavor colors, matching the uncertainty script's palette
FLAVOR_COLORS = {"b": "darkorchid", "c": "slateblue", "x": "paleturquoise"}


def _axis_label(variable):
    axtitle, unit = AXIS_TITLES.get(variable, (variable, None))
    return f"{axtitle} [{unit}]" if unit else axtitle


def _save_figure(fig, figpath, **savefig_kwargs):
    """Save fig as both .png and .pdf next to figpath, close it, return figpath."""
    import matplotlib.pyplot as plt
    stem = os.path.splitext(figpath)[0]
    for ext in (".png", ".pdf"):
        fig.savefig(stem + ext, **savefig_kwargs)
    plt.close(fig)
    return figpath


def _binomial_error(eff, n):
    """Rough binomial error on an efficiency, sqrt(eff*(1-eff)/n); 0 where n<=0."""
    eff = np.asarray(eff, dtype=float)
    n = np.asarray(n, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        err = np.where(n > 0, np.sqrt(np.clip(eff * (1.0 - eff), 0.0, None) / np.where(n > 0, n, 1.0)), 0.0)
    return err


def plot_correlation_raw_histograms(
    correlation_results,
    outputdir=".",
    logy=False,
    xlim=None,
    quantile_bins=True,
    nbins=None,
):
    """
    Raw histograms feeding the rho calculation, MC vs method-1 data, with a
    Data/MC ratio pad: one figure per (variable, flavor, tag, side) with
    side = same (hist_same[T]) or opp (hist_opp[T]), and the MC hist_all as a
    grey reference. Saves <outputdir>/correlation_raw_<variable>_<flavor>_<tag>_<side>.{pdf,png}
    and returns {variable: {flavor: {tag: {side: pdf path}}}}.

    The histograms in correlation_results are reused unless another binning is
    requested, in which case they are rebuilt:
    - quantile_bins=False: equal-width bins (nbins, or the BIN_CONFIG nbins)
      over the MC range, or over xlim[variable] if given;
    - xlim[variable] with quantile_bins=True: quantile edges of the values
      clipped to that range.
    """
    from tools.variabletools import HistogramVariable
    from plotting.plot import plot as plot_data_mc

    os.makedirs(outputdir, exist_ok=True)
    figpaths = {}
    for variable, entry in correlation_results.items():
        sim_derived = entry["sim_derived"]
        this_xlim = (xlim or {}).get(variable)
        if quantile_bins and this_xlim is None:
            bins = entry["bins"]
            mc_histograms = entry["mc_histograms"]
            data_histograms = entry["data_histograms"]
        else:
            all_v = _pool_hemispheres(sim_derived.v)
            if quantile_bins:
                bins = _bins_for_variable(np.clip(all_v, this_xlim[0], this_xlim[1]), variable, nbins)
            else:
                xmin, xmax = this_xlim if this_xlim is not None else (float(np.min(all_v)), float(np.max(all_v)))
                bins = np.linspace(xmin, xmax, _nbins_for_variable(variable, nbins) + 1)
            mc_histograms = _flavor_histograms_mc(sim_derived, bins)
            data_histograms, _ = _flavor_histograms_data(entry["data_derived"], sim_derived, bins)

        axtitle, unit = AXIS_TITLES.get(variable, (variable, None))
        hist_variable = HistogramVariable(
            variable, variable, len(bins) - 1, float(bins[0]), float(bins[-1]),
            axtitle=axtitle, unit=unit, bins=bins,
        )

        figpaths[variable] = {}
        for flavor, group in SOFT_TAG_PLOT_TAGS.items():
            mc_all, mc_same, mc_opp = mc_histograms[flavor]
            mc_tagged = {"same": mc_same, "opp": mc_opp}
            data_entry = data_histograms[flavor]
            data_tagged = None if data_entry is None else {"same": data_entry[1], "opp": data_entry[2]}

            figpaths[variable][flavor] = {}
            for tag in group:
                t = TAG_INDEX[tag]
                figpaths[variable][flavor][tag] = {}
                for side in ("same", "opp"):
                    mc_tag_hist = mc_tagged[side][t]
                    bkg = {"mc_all": (mc_all, np.zeros_like(mc_all)),
                           "mc": (mc_tag_hist, np.zeros_like(mc_tag_hist))}
                    labeldict = {"mc_all": "MC, all hemispheres",
                                 "mc": f"MC, {side}-side {tag}",
                                 "data": f"Data, {side}-side {tag}"}

                    data = None
                    ratios, ratio_yaxtitles = [], []
                    if data_tagged is not None:
                        data_tag_hist = data_tagged[side][t]
                        data = {"data": (data_tag_hist, np.zeros_like(data_tag_hist))}
                        ratios = [["data", ["mc"]]]
                        ratio_yaxtitles = ["Data / MC"]

                    fig, axs = plot_data_mc(
                        bkg=bkg,
                        data=data,
                        variable=hist_variable,
                        colordict={"mc_all": "lightgrey", "mc": "steelblue"},
                        labeldict=labeldict,
                        styledict={"mc_all": "fill", "mc": "step"},
                        logscale=logy,
                        yaxtitle="weighted hemispheres",
                        dolegend=True,
                        ratios=ratios,
                        ratio_yaxtitles=ratio_yaxtitles,
                    )
                    axs[0].set_title(f"flavor={flavor}, tag={tag}, {side}-side")
                    fig.tight_layout()
                    figpaths[variable][flavor][tag][side] = _save_figure(fig, os.path.join(
                        outputdir, f"correlation_raw_{variable}_{flavor}_{tag}_{side}.pdf"))
    return figpaths


def plot_variable_distributions_native(
    correlation_results,
    outputdir=".",
    n_fine_bins=40,
):
    """
    Per-truth-flavor pooled-hemisphere MC distributions of each variable (ported
    from correlation_uncertainty.plot_variable_distributions), with the analysis
    bin edges as dashed lines and the per-bin entries annotated, to check the
    binning and the statistics. Saves <outputdir>/distribution_<variable>.{png,pdf}
    and returns {variable: png path}.
    """
    import matplotlib.pyplot as plt

    os.makedirs(outputdir, exist_ok=True)
    figpaths = {}
    for variable, entry in correlation_results.items():
        sim_derived, bins = entry["sim_derived"], entry["bins"]
        fine_bins = np.linspace(bins[0], bins[-1], n_fine_bins + 1)
        centers = 0.5 * (bins[:-1] + bins[1:])
        labels = _event_flavor_labels(sim_derived)

        fig, axs = plt.subplots(nrows=1, ncols=len(FLAVORS),
                                figsize=(4.5 * len(FLAVORS), 4), squeeze=False)
        for col_idx, flavor in enumerate(FLAVORS):
            ax = axs[0, col_idx]
            v_pooled = _pool_hemispheres(sim_derived.v[labels == flavor])

            ax.hist(v_pooled, bins=fine_bins, color=FLAVOR_COLORS.get(flavor, "grey"), alpha=0.6,
                    label=f"MC {flavor}-jets ({len(v_pooled)} entries)")
            for edge in bins:
                ax.axvline(x=edge, color="black", linestyle="dashed", linewidth=0.7)

            n_bin, _ = np.histogram(v_pooled, bins=bins)
            barmax = ax.get_ylim()[1]
            ax.set_ylim(0, barmax * 1.5)
            for c, n in zip(centers, n_bin):
                ax.text(c, barmax * 1.03, str(int(n)), ha="center", va="bottom", fontsize=7, rotation=90)

            ax.set_xlabel(_axis_label(variable), fontsize=11)
            ax.set_ylabel("Jets", fontsize=11)
            ax.legend(fontsize=9, loc="upper right")
            ax.tick_params(labelsize=9)

        fig.tight_layout()
        figpaths[variable] = _save_figure(
            fig, os.path.join(outputdir, f"distribution_{variable}.png"), bbox_inches="tight")
    return figpaths


def plot_soft_tag_control_plots(
    correlation_results,
    outputdir=".",
):
    """
    Soft-tag-selected data vs MC stacked by truth flavor (x, c, b from the
    bottom), one panel per soft tag (ported from
    correlation_uncertainty.plot_soft_tag_control_plots). The MC is scaled by
    the method-1 norm_factor. Shows the target-flavor purity and the
    statistics of each sample. Saves <outputdir>/controlplot_<variable>.{png,pdf}
    and returns {variable: png path}.
    """
    import matplotlib.pyplot as plt

    os.makedirs(outputdir, exist_ok=True)
    figpaths = {}
    for variable, entry in correlation_results.items():
        sim_derived, data_derived, bins = entry["sim_derived"], entry["data_derived"], entry["bins"]
        centers = 0.5 * (bins[:-1] + bins[1:])
        widths = bins[1:] - bins[:-1]

        soft_flavors = list(SOFT_TAG_CUTS)
        fig, axs = plt.subplots(nrows=1, ncols=len(soft_flavors),
                                figsize=(4.5 * len(soft_flavors), 4.5), squeeze=False)
        for col_idx, soft_flavor in enumerate(soft_flavors):
            ax = axs[0, col_idx]

            data_soft_mask = _soft_tag_event_mask(data_derived, soft_flavor)
            n_data, _ = np.histogram(_pool_hemispheres(data_derived.v[data_soft_mask]), bins=bins)
            data_err = np.sqrt(np.clip(n_data.astype(float), a_min=0.0, a_max=None))

            # norm_factor is None if the data soft-tag sample is empty
            counts_by_flavor = _soft_tag_flavor_counts(sim_derived, bins, soft_flavor)
            norm_factor = entry["norm_factor"][soft_flavor] or 0.0

            bottom = np.zeros(len(centers))
            for flavor in FLAVOR_ORDER:
                n_mc_scaled = counts_by_flavor[flavor] * norm_factor
                label = f"{flavor}-jets" + (" (target)" if flavor == soft_flavor else "")
                ax.bar(centers, n_mc_scaled, width=widths, bottom=bottom,
                       color=FLAVOR_COLORS.get(flavor, "grey"), alpha=0.8, label=label, align="center")
                bottom += n_mc_scaled

            ax.errorbar(centers, n_data, yerr=data_err, linestyle="None", marker="o",
                        color="black", markersize=4, label="data")

            ax.set_xlabel(_axis_label(variable), fontsize=11)
            if col_idx == 0:
                ax.set_ylabel("Jets", fontsize=11)
            ax.legend(fontsize=9)
            ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
            ax.text(0.05, 0.95, f"{soft_flavor} soft selection", ha="left", va="top",
                    fontsize=13, transform=ax.transAxes)
            ax.tick_params(labelsize=9)

        fig.tight_layout()
        figpaths[variable] = _save_figure(
            fig, os.path.join(outputdir, f"controlplot_{variable}.png"), bbox_inches="tight")
    return figpaths


def plot_curves(
    correlation_results,
    outputdir=".",
    mc_only=False,
):
    """
    eps_same = hist_same[T]/hist_all and eps_opp = hist_opp[T]/hist_all vs each
    variable, one row per flavor and one column per tag in SOFT_TAG_PLOT_TAGS
    (ported from plot_efficiencies.plot_curves). MC truth curves are solid with
    a rough binomial band; unless mc_only, data method 1 (background-subtracted,
    dotted) and method 2 (purity-reweighted, dash-dot) are overlaid. The dashed
    grey line is the bin-integrated MC efficiency. A flat eps_opp(v) means no
    correlation via that variable. Saves <outputdir>/curves[_mc]_<variable>.{png,pdf}
    and returns {variable: png path}.
    """
    import matplotlib.pyplot as plt

    os.makedirs(outputdir, exist_ok=True)

    def draw_stairs(ax, values, err, bins, color, **kwargs):
        ax.stairs(values, edges=bins, color=color, linewidth=1.5, **kwargs)
        ax.stairs(values + err, baseline=values - err, edges=bins, fill=True, color=color, alpha=0.2)

    def draw_efficiencies(ax, histograms, t, bins, colors, label, **kwargs):
        hist_all, hist_same, hist_opp = histograms
        for side, hist_tag, color in (("same", hist_same, colors[0]), ("opposite", hist_opp, colors[1])):
            eff = _efficiency(hist_tag[t], hist_all)
            draw_stairs(ax, eff, _binomial_error(eff, hist_all), bins, color,
                        label=f"{label}, {side}", **kwargs)

    # (entry key, label, (same color, opposite color), linestyle)
    data_series = [] if mc_only else [
        ("data_histograms", "data (background-subtracted)", ("skyblue", "violet"), "dotted"),
        ("data_histograms_purity", "data (purity-reweighted)", ("orange", "saddlebrown"), "dashdot"),
    ]

    figpaths = {}
    for variable, entry in correlation_results.items():
        bins = entry["bins"]
        flavors = list(SOFT_TAG_PLOT_TAGS)
        nrows, ncols = len(flavors), max(len(g) for g in SOFT_TAG_PLOT_TAGS.values())
        fig, axs = plt.subplots(nrows=nrows, ncols=ncols,
                                figsize=(3.2 * ncols, 3 * nrows), squeeze=False)

        for row_idx, flavor in enumerate(flavors):
            group = SOFT_TAG_PLOT_TAGS[flavor]
            mc_all, mc_same, mc_opp = entry["mc_histograms"][flavor]

            for col_idx in range(ncols):
                ax = axs[row_idx, col_idx]
                if col_idx >= len(group):
                    ax.axis("off")
                    continue
                tag = group[col_idx]
                t = TAG_INDEX[tag]

                own = _efficiency(mc_same[t], mc_all)
                oppo = _efficiency(mc_opp[t], mc_all)
                mean_eff = float(np.sum(mc_same[t])) / float(np.sum(mc_all)) if np.sum(mc_all) > 0 else 0.0
                ax.axhline(y=mean_eff, color="grey", linestyle="dashed", linewidth=1)
                draw_stairs(ax, own, _binomial_error(own, mc_all), bins, "limegreen",
                            label="MC, same hemisphere")
                draw_stairs(ax, oppo, _binomial_error(oppo, mc_all), bins, "red",
                            label="MC, opposite hemisphere")

                for key, label, colors, linestyle in data_series:
                    histograms = (entry.get(key) or {}).get(flavor)
                    if histograms is not None:
                        draw_efficiencies(ax, histograms, t, bins, colors, label, linestyle=linestyle)

                ax.set_title(tag, fontsize=14)
                if col_idx == 0:
                    ax.set_ylabel(f"{flavor}\nefficiency", fontsize=11)
                if row_idx == nrows - 1:
                    ax.set_xlabel(_axis_label(variable), fontsize=11)
                ax.tick_params(labelsize=9)
                if row_idx == 0 and col_idx == ncols - 1:
                    ax.legend(fontsize=11, loc="upper left", bbox_to_anchor=(1.02, 1.0))

        suptitle = f"Same vs. opposite hemisphere efficiency vs. {variable}"
        if mc_only:
            suptitle += " (simulation only)"
        fig.suptitle(suptitle, fontsize=14)
        fig.tight_layout()
        figname = f"curves_mc_{variable}.png" if mc_only else f"curves_{variable}.png"
        figpaths[variable] = _save_figure(fig, os.path.join(outputdir, figname), bbox_inches="tight")
    return figpaths


def _rho_summary_pairs():
    """
    Bar labels and canonical_category keys of the rho-summary x-axis, in the
    reference order and labelling (see RHO_SUMMARY_*).
    """
    pair_labels = []
    pair_keys = []
    for tagI, tagJ in itertools.combinations_with_replacement(RHO_SUMMARY_ENUM_ORDER, 2):
        a, b = sorted((tagI, tagJ), key=lambda t: RHO_SUMMARY_LABEL_RANK[t])
        pair_labels.append(f"{a}{b}")
        pair_keys.append(canonical_category(tagI, tagJ))
    return pair_labels, pair_keys


def plot_rho_summary(
    correlation_results,
    outputdir=".",
    mc_only=False,
):
    """
    Bin-integrated rho per tag pair, one panel per flavor (ported from
    plot_efficiencies.plot_rho_summary): MC and, unless mc_only, data method 2
    (purity-reweighted) and method 1 (background-subtracted). Missing (None)
    rho values are drawn as zero. Saves <outputdir>/rho_summary[_mc]_<variable>.{png,pdf}
    and returns {variable: png path}.
    """
    import matplotlib.pyplot as plt

    os.makedirs(outputdir, exist_ok=True)
    pair_labels, pair_keys = _rho_summary_pairs()

    figpaths = {}
    for variable, entry in correlation_results.items():
        series = [("MC", "grey", entry["rho_mc"])]
        if not mc_only:
            series.append(("data (purity-reweighted)", "orange", entry.get("rho_data_purity")))
            series.append(("data (background-subtracted)", "blue", entry.get("rho_data")))
        series = [s for s in series if s[2] is not None]

        fig, axs = plt.subplots(nrows=len(FLAVOR_ORDER), ncols=1,
                                figsize=(10, 3 * len(FLAVOR_ORDER)), squeeze=False)
        x = np.arange(len(pair_keys))
        width = 0.8 / len(series)
        for row_idx, flavor in enumerate(FLAVOR_ORDER):
            ax = axs[row_idx, 0]
            for s_idx, (label, color, rho) in enumerate(series):
                if flavor not in rho:
                    continue
                vals = [(rho[flavor].get(k) or 0.0) for k in pair_keys]
                offset = (s_idx - (len(series) - 1) / 2) * width
                ax.bar(x + offset, vals, width=width, color=color, label=label)

            ax.axhline(y=0, color="black", linewidth=0.8)
            ax.set_xticks(x, labels=pair_labels, rotation=90, fontsize=8)
            ax.set_ylabel(f"{flavor}\nrho", fontsize=11)
            if row_idx == 0:
                ax.legend(fontsize=9)

        suptitle = f"Aggregate correlation per tag pair, variable: {variable}"
        if mc_only:
            suptitle += " (simulation only)"
        fig.suptitle(suptitle, fontsize=14)
        fig.tight_layout()
        figname = f"rho_summary_mc_{variable}.png" if mc_only else f"rho_summary_{variable}.png"
        figpaths[variable] = _save_figure(fig, os.path.join(outputdir, figname), bbox_inches="tight")
    return figpaths


def plot_impact_summary(impacts, outputdir="."):
    """
    Impact I_f^{I,J} = (dRb/Rb) / drho_f^{I,J} of each fitted rho on Rb, one
    panel per flavor with the same tag-pair axis as plot_rho_summary.
    impacts: run_correlation_systematic(...)["impacts"] (or compute_rho_impacts).
    Pairs without an impact are drawn as zero. Saves
    <outputdir>/rho_impact_summary.{png,pdf} and returns the png path.
    """
    import matplotlib.pyplot as plt

    os.makedirs(outputdir, exist_ok=True)
    pair_labels, pair_keys = _rho_summary_pairs()
    x = np.arange(len(pair_keys))

    fig, axs = plt.subplots(nrows=len(FLAVOR_ORDER), ncols=1,
                            figsize=(10, 3 * len(FLAVOR_ORDER)), squeeze=False)
    for row_idx, flavor in enumerate(FLAVOR_ORDER):
        ax = axs[row_idx, 0]
        vals = [(impacts.get(flavor, {}).get(k) or 0.0) for k in pair_keys]
        ax.bar(x, vals, width=0.8, color="grey", label="impact")
        ax.axhline(y=0, color="black", linewidth=0.8)
        ax.set_xticks(x, labels=pair_labels, rotation=90, fontsize=8)
        ax.set_ylabel(f"{flavor}\nimpact", fontsize=11)

    fig.suptitle(r"Impact on $R_b$ per tag pair, $I = (\Delta R_b/R_b)\,/\,\Delta\rho$", fontsize=14)
    fig.tight_layout()
    return _save_figure(fig, os.path.join(outputdir, "rho_impact_summary.png"), bbox_inches="tight")
