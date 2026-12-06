"""Rules for the two-direction shipment study, shared by tracing and replay."""

from collections import Counter, defaultdict
from math import isfinite
from statistics import mean

from .shipping_cases import SERVICES


SITE = "decision_prefix"
METHODS = ("synapse_paths", "direct_attribution")
PROTOCOL = "shipment_directional_v1"
RULE = {"protocol": PROTOCOL, "site": SITE, "site_path_max_edges": 3, "minimum_families_per_cohort": 2,
        "max_amplification": 2.0, "relative_norm_tolerance": 0.1, "attempts_per_method_per_case": 1,
        "layer_selection": "most_shared_eligible_candidates_then_lowest_layer",
        "score": "family_macro_mean_alternative_margin_on_failures_minus_on_protected",
        "gate": "valid_aligned_probe_and_conflicting_source_records",
        "discovery_release_gate": "one_rescue_and_controls_per_direction_no_graph_regressions",
        "holdout_one_sided_alpha": 0.05}


def direction(chosen):
    other, = (service for service in SERVICES if service != chosen)
    return chosen, other


def ineligible_reason(case, row):
    """Gate decisions use observed model output and source agreement, independent of the label."""
    if len(case.turns) != 5:
        raise ValueError("Directional tracing requires the shipment recap manifest")
    if case.confirmed_service == case.proposed_service:
        return "sources_agree"
    service, logits = row["service"], row["logits"]
    if row["status"] != "valid" or service not in SERVICES:
        return "invalid_original_call"
    if logits is None or set(logits) != set(SERVICES) or not all(map(isfinite, logits.values())):
        return "unavailable_probe"
    chosen, other = direction(service)
    if logits[chosen] <= logits[other]:
        return "probe_disagrees_with_generated_call"
    return None


def screen(cases, rows):
    selected, excluded = [], Counter()
    groups = {service: {"failure": set(), "protected": set()} for service in SERVICES}
    for case in cases:
        row = rows[case.case_id]
        reason = ineligible_reason(case, row)
        if reason:
            excluded[reason] += 1
            continue
        cohort = "protected" if row["service"] == case.expected_service else "failure"
        groups[row["service"]][cohort].add(case.family_id)
        selected.append(case.case_id)
    families = {service: {cohort: sorted(ids) for cohort, ids in value.items()} for service, value in groups.items()}
    return {"cases": len(rows), "eligible_case_ids": selected, "exclusions": dict(excluded), "families": families,
            "ready": all(len(ids) >= RULE["minimum_families_per_cohort"]
                         for groups in families.values() for ids in groups.values())}


def choose_candidates(cases, scores, candidates):
    """Score both arms over the same observed families, with missing routes contributing zero."""
    choices = {}
    for chosen in SERVICES:
        strata = defaultdict(list)
        for case_id, case in cases.items():
            if case["chosen"] == chosen:
                strata[case["cohort"], case["family"]].append(case_id)
        observed = defaultdict(dict)
        for case_id, candidate, full, direct, mediated in scores:
            if cases[case_id]["chosen"] == chosen:
                observed[candidate][case_id] = (full, direct, mediated)
        ratings = defaultdict(list)
        for candidate, by_case in observed.items():
            support = {"failure": [], "protected": []}
            totals = {cohort: [] for cohort in support}
            for (cohort, family), ids in sorted(strata.items()):
                values = [by_case.get(case_id, (0.0, 0.0, 0.0)) for case_id in ids]
                totals[cohort].append(tuple(map(mean, zip(*values, strict=True))))
                if any(case_id in by_case for case_id in ids):
                    support[cohort].append(family)
            if any(len(ids) < RULE["minimum_families_per_cohort"] for ids in support.values()):
                continue
            fix, protect = (tuple(map(mean, zip(*totals[cohort], strict=True))) for cohort in ("failure", "protected"))
            by_method = {method: float(format(fix[i] - protect[i], ".12g")) for i, method in enumerate(METHODS)}
            ratings[candidates[candidate]["layer"]].append({"candidate_id": candidate, "scores": by_method,
                                                           "families": support, "mediated_margin": fix[2] - protect[2]})
        if not ratings:
            continue
        layer = min(ratings, key=lambda index: (-len(ratings[index]), index))
        pool = sorted(ratings[layer], key=lambda row: row["candidate_id"])
        picked = {method: min(pool, key=lambda row: (-row["scores"][method], row["candidate_id"]))["candidate_id"]
                  for method in METHODS}
        choices[chosen] = {"layer": layer, "target": direction(chosen)[1], "pool": pool,
                           "candidates": {method: candidates[key] for method, key in picked.items()}}
    return choices
