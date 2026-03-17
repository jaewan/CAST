"""Phase 3: Structural evaluation scoring.

Scores each kernel (StructuralMapping) by Gentner's systematicity principle:
prefer mappings that preserve higher-order relational structure.

The exponential order weighting is the core theoretical insight from
Structure-Mapping Theory — a kernel preserving one second-order relation
is preferred over one preserving two unconnected first-order relations.

Reference: Falkenhainer, Forbus & Gentner (1989), Section 4.
           Phase 3 pseudocode in docs/phase1a_spec.md
"""

from __future__ import annotations

import math

from cast_sme.representations import Case, MatchHypothesis, StructuralMapping

# Exponential order weights implementing Gentner's systematicity principle.
# Second-order relations receive 3× the weight of first-order; third-order
# receives 9×. This ensures deep structural matches dominate shallow ones.
ORDER_WEIGHTS: dict[int, float] = {
    1: 1.0,
    2: 3.0,
    3: 9.0,
}


def order_weight(order: int) -> float:
    """Return the systematicity weight for a given relational order.

    Uses exponential scaling: weight = 3^(order-1).
    Orders 1-3 use the pre-computed ORDER_WEIGHTS table;
    higher orders fall back to the exponential formula.
    """
    return ORDER_WEIGHTS.get(order, 3 ** (order - 1))


def geometric_mean(a: float, b: float) -> float:
    """Return the geometric mean of two non-negative values.

    Used to combine base and target relation confidences into a single
    factor that down-weights MHs where either side has low confidence.
    """
    return math.sqrt(a * b)


def mh_score(mh: MatchHypothesis, base: Case, target: Case) -> float:
    """Compute the systematicity-weighted contribution of a single match hypothesis.

    score = match_score × order_weight × geometric_mean(base_conf, target_conf)

    This formula implements three principles simultaneously:
    - Fuzzy matches contribute less (match_score < 1.0)
    - Higher-order matches contribute exponentially more (order_weight)
    - Low-confidence extractions are down-weighted (confidence geometric mean)
    """
    base_conf = base.relations[mh.base_relation_id].confidence
    target_conf = target.relations[mh.target_relation_id].confidence
    confidence = geometric_mean(base_conf, target_conf)
    return mh.match_score * order_weight(mh.order) * confidence


def structural_eval_score(mapping: StructuralMapping, base: Case, target: Case) -> float:
    """Compute the systematicity-weighted structural evaluation score for a kernel.

    Sums the individual MH scores across all match hypotheses in the mapping.
    This is the primary ranking criterion for SME output: higher scores
    indicate deeper, more systematic structural correspondences.
    """
    return sum(mh_score(mh, base, target) for mh in mapping.match_hypotheses)
