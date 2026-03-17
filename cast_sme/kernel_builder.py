"""Phase 2: Kernel construction with consistency checking.

Groups match hypotheses into maximally consistent sets (kernels) by enforcing:
1. One-to-one entity mapping (bijective)
2. One-to-one relation mapping (bijective)
3. Parallel connectivity (entity mappings consistent across all MHs)
4. Tiered consistency (higher-order MHs require compatible lower-order MHs)

The greedy expansion with systematicity-weighted scoring ensures that
higher-order structural matches are preferred over locally tempting
first-order matches — the core insight from Gentner's Structure-Mapping
Theory (Falkenhainer, Forbus & Gentner, 1989).

Reference: Phase 2 pseudocode in docs/phase1a_spec.md
"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass, field

from cast_sme.representations import (
    Case,
    MatchHypothesis,
    StructuralMapping,
)

# Exponential order weights implementing Gentner's systematicity principle.
ORDER_WEIGHTS: dict[int, float] = {
    1: 1.0,
    2: 3.0,
    3: 9.0,
}


def _order_weight(order: int) -> float:
    """Return the systematicity weight for a given relational order."""
    return ORDER_WEIGHTS.get(order, 3 ** (order - 1))


def _geometric_mean(a: float, b: float) -> float:
    """Return the geometric mean of two non-negative values."""
    return math.sqrt(a * b)


@dataclass
class _Kernel:
    """Internal mutable kernel representation used during construction.

    Tracks the growing set of match hypotheses and the consolidated
    entity/relation mappings for efficient consistency checking.
    """

    match_hypotheses: list[MatchHypothesis] = field(default_factory=list)
    entity_mapping: dict[str, str] = field(default_factory=dict)
    reverse_entity_mapping: dict[str, str] = field(default_factory=dict)
    mapped_base_relations: set[str] = field(default_factory=set)
    mapped_target_relations: set[str] = field(default_factory=set)
    relation_mapping: dict[str, str] = field(default_factory=dict)
    reverse_relation_mapping: dict[str, str] = field(default_factory=dict)

    def add(self, mh: MatchHypothesis) -> None:
        """Add a match hypothesis, updating all internal indices."""
        self.match_hypotheses.append(mh)
        for base_id, target_id in mh.entity_mapping.items():
            self.entity_mapping[base_id] = target_id
            self.reverse_entity_mapping[target_id] = base_id
        self.mapped_base_relations.add(mh.base_relation_id)
        self.mapped_target_relations.add(mh.target_relation_id)
        self.relation_mapping[mh.base_relation_id] = mh.target_relation_id
        self.reverse_relation_mapping[mh.target_relation_id] = mh.base_relation_id

    def copy(self) -> _Kernel:
        """Return a deep copy for branching during kernel construction."""
        return deepcopy(self)


def is_consistent(
    kernel: _Kernel,
    candidate_mh: MatchHypothesis,
    base: Case,
    target: Case,
) -> bool:
    """Check whether adding *candidate_mh* to *kernel* preserves all consistency rules.

    Enforces:
    - One-to-one entity mapping (no base entity mapped to two targets, no
      target entity mapped from two bases)
    - One-to-one relation mapping
    - Tiered consistency for higher-order candidates (implied relation
      mappings must not conflict with existing kernel mappings)
    """
    # --- One-to-one relation mapping ---
    if candidate_mh.base_relation_id in kernel.mapped_base_relations:
        return False
    if candidate_mh.target_relation_id in kernel.mapped_target_relations:
        return False

    # --- One-to-one entity mapping ---
    for base_id, target_id in candidate_mh.entity_mapping.items():
        if base_id in kernel.entity_mapping:
            if kernel.entity_mapping[base_id] != target_id:
                return False
        if target_id in kernel.reverse_entity_mapping:
            if kernel.reverse_entity_mapping[target_id] != base_id:
                return False

    # --- Tiered consistency for higher-order MHs ---
    if candidate_mh.order >= 2:
        base_rel = base.relations[candidate_mh.base_relation_id]
        target_rel = target.relations[candidate_mh.target_relation_id]
        for b_arg, t_arg in zip(base_rel.arguments, target_rel.arguments):
            # Check relation-to-relation mapping consistency
            if b_arg in kernel.mapped_base_relations:
                if kernel.relation_mapping[b_arg] != t_arg:
                    return False
            if t_arg in kernel.mapped_target_relations:
                if kernel.reverse_relation_mapping[t_arg] != b_arg:
                    return False

    return True


def _compute_score_delta(
    mh: MatchHypothesis,
    base: Case,
    target: Case,
) -> float:
    """Compute the systematicity-weighted score contribution of a single MH.

    Uses exponential order weighting and confidence geometric mean, matching
    the structural_eval_score formula from the spec.
    """
    base_conf = base.relations[mh.base_relation_id].confidence
    target_conf = target.relations[mh.target_relation_id].confidence
    confidence = _geometric_mean(base_conf, target_conf)
    return mh.match_score * _order_weight(mh.order) * confidence


def _filter_valid_higher_order(
    match_hypotheses: list[MatchHypothesis],
    base: Case,
    target: Case,
) -> list[MatchHypothesis]:
    """Discard higher-order MHs whose implied lower-order mappings don't exist in the pool.

    A second-order MH mapping R2(R_a, R_b) -> R2'(R_a', R_b') requires that
    first-order MHs mapping R_a->R_a' and R_b->R_b' exist in the pool.
    Without them, the second-order MH can never be part of a valid kernel
    (tiered consistency would be violated).
    """
    # Build lookup: (base_rel_id, target_rel_id) -> MH for first-order
    first_order_pairs: set[tuple[str, str]] = set()
    for mh in match_hypotheses:
        if mh.order == 1:
            first_order_pairs.add((mh.base_relation_id, mh.target_relation_id))

    valid: list[MatchHypothesis] = []
    for mh in match_hypotheses:
        if mh.order == 1:
            valid.append(mh)
        elif mh.order >= 2:
            base_rel = base.relations[mh.base_relation_id]
            target_rel = target.relations[mh.target_relation_id]
            all_implied_exist = True
            for b_arg, t_arg in zip(base_rel.arguments, target_rel.arguments):
                # Arguments could be entities (for mixed-order) or relations
                b_is_relation = b_arg in base.relations
                t_is_relation = t_arg in target.relations
                if b_is_relation and t_is_relation:
                    if (b_arg, t_arg) not in first_order_pairs:
                        all_implied_exist = False
                        break
            if all_implied_exist:
                valid.append(mh)
    return valid


def _find_implied_first_order_mhs(
    seed_mh: MatchHypothesis,
    valid_mhs: list[MatchHypothesis],
    base: Case,
    target: Case,
) -> list[MatchHypothesis]:
    """Find the first-order MHs implied by a higher-order seed.

    When a second-order MH maps R2(R_a, R_b) -> R2'(R_a', R_b'),
    the first-order MHs R_a->R_a' and R_b->R_b' must be added to
    the kernel to maintain tiered consistency.
    """
    implied: list[MatchHypothesis] = []
    base_rel = base.relations[seed_mh.base_relation_id]
    target_rel = target.relations[seed_mh.target_relation_id]
    for b_arg, t_arg in zip(base_rel.arguments, target_rel.arguments):
        b_is_relation = b_arg in base.relations
        t_is_relation = t_arg in target.relations
        if b_is_relation and t_is_relation:
            for mh in valid_mhs:
                if mh.base_relation_id == b_arg and mh.target_relation_id == t_arg:
                    implied.append(mh)
                    break
    return implied


def _initialize_kernel(seed_mh: MatchHypothesis) -> _Kernel:
    """Create a new kernel containing only the seed match hypothesis."""
    kernel = _Kernel()
    kernel.add(seed_mh)
    return kernel


def _kernels_equal(a: _Kernel, b: _Kernel) -> bool:
    """Check if two kernels contain the same set of relation mappings."""
    return a.relation_mapping == b.relation_mapping


def remove_subset_kernels(kernels: list[_Kernel]) -> list[_Kernel]:
    """Remove any kernel whose mapping is a strict subset of another kernel's.

    A kernel K1 is a subset of K2 if K1's entity mapping entries are all
    present in K2 and K1 has the same or fewer relation mappings, all of
    which appear in K2.
    """
    if not kernels:
        return []

    # Deduplicate exact duplicates first
    unique: list[_Kernel] = []
    for k in kernels:
        if not any(_kernels_equal(k, u) for u in unique):
            unique.append(k)

    # Remove strict subsets
    result: list[_Kernel] = []
    for i, k1 in enumerate(unique):
        is_subset = False
        k1_rel_set = set(k1.relation_mapping.items())
        for j, k2 in enumerate(unique):
            if i == j:
                continue
            k2_rel_set = set(k2.relation_mapping.items())
            if k1_rel_set < k2_rel_set:  # strict subset
                is_subset = True
                break
        if not is_subset:
            result.append(k1)
    return result


def build_kernels(
    match_hypotheses: list[MatchHypothesis],
    base: Case,
    target: Case,
    top_k: int = 5,
) -> list[StructuralMapping]:
    """Build maximally consistent kernels from a pool of match hypotheses.

    Implements the kernel construction algorithm from Phase 2 of SME:
    1. Filter out invalid higher-order MHs (tiered consistency pre-check)
    2. Seed a kernel from each MH and greedily expand
    3. Deduplicate and remove subset kernels
    4. Score, rank, and return top-k as StructuralMapping objects

    Args:
        match_hypotheses: All valid MHs from Phase 1 (local match identification).
        base: The base Case being aligned.
        target: The target Case being aligned.
        top_k: Maximum number of kernels to return.

    Returns:
        List of StructuralMapping objects ranked by structural_eval_score
        (highest first), up to top_k.
    """
    if not match_hypotheses:
        return []

    # Step 1: Validate higher-order MHs
    valid_mhs = _filter_valid_higher_order(match_hypotheses, base, target)

    if not valid_mhs:
        return []

    # Step 2: Build kernels from each seed
    raw_kernels: list[_Kernel] = []
    for seed_mh in valid_mhs:
        kernel = _initialize_kernel(seed_mh)

        # If seed is higher-order, add implied lower-order MHs
        if seed_mh.order >= 2:
            implied = _find_implied_first_order_mhs(
                seed_mh, valid_mhs, base, target
            )
            for imp_mh in implied:
                if is_consistent(kernel, imp_mh, base, target):
                    kernel.add(imp_mh)

        # Greedy expansion
        remaining = [mh for mh in valid_mhs if mh not in kernel.match_hypotheses]
        changed = True
        while changed:
            changed = False
            best_mh: MatchHypothesis | None = None
            best_delta = 0.0

            for candidate_mh in remaining:
                if is_consistent(kernel, candidate_mh, base, target):
                    delta = _compute_score_delta(candidate_mh, base, target)
                    if delta > best_delta:
                        best_delta = delta
                        best_mh = candidate_mh
                    elif delta == best_delta and best_mh is not None:
                        # Tie-breaking: prefer higher order
                        if candidate_mh.order > best_mh.order:
                            best_mh = candidate_mh
                        elif candidate_mh.order == best_mh.order:
                            # Then prefer higher match_score
                            if candidate_mh.match_score > best_mh.match_score:
                                best_mh = candidate_mh
                            elif candidate_mh.match_score == best_mh.match_score:
                                # Then alphabetical by base_relation_id
                                if candidate_mh.base_relation_id < best_mh.base_relation_id:
                                    best_mh = candidate_mh

            if best_mh is not None and best_delta > 0:
                kernel.add(best_mh)
                remaining.remove(best_mh)
                changed = True

        raw_kernels.append(kernel)

    # Step 3: Deduplicate
    deduplicated = remove_subset_kernels(raw_kernels)

    # Step 4: Score and rank
    scored: list[tuple[_Kernel, float]] = []
    for k in deduplicated:
        score = sum(
            _compute_score_delta(mh, base, target) for mh in k.match_hypotheses
        )
        scored.append((k, score))
    scored.sort(key=lambda x: x[1], reverse=True)

    # Step 5: Convert to StructuralMapping and return top-k
    total_base_relations = len(base.relations)
    results: list[StructuralMapping] = []
    for kernel, score in scored[:top_k]:
        mapped_base_ids = set(kernel.relation_mapping.keys())
        unmapped = [
            rid for rid in base.relations if rid not in mapped_base_ids
        ]
        coverage = len(mapped_base_ids) / total_base_relations if total_base_relations > 0 else 0.0
        max_order = max(
            (mh.order for mh in kernel.match_hypotheses), default=0
        )
        results.append(
            StructuralMapping(
                match_hypotheses=list(kernel.match_hypotheses),
                entity_mapping=dict(kernel.entity_mapping),
                structural_eval_score=score,
                coverage=coverage,
                max_order_matched=max_order,
                unmapped_base_relations=unmapped,
            )
        )
    return results
