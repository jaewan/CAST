"""Phase 1: Local match identification.

Finds all pairs of relations — one from the base case, one from the target
case — that could correspond structurally.

Two relations can match if:
1. They have compatible relation types (match score > 0.0)
2. They have the same arity (number of arguments)
3. They have the same order (first-order matches first-order, etc.)

For each matching pair a MatchHypothesis is created recording:
- The base and target relation IDs
- The implied entity mapping (base_arg[i] → target_arg[i] for entity args)
- The match score (1.0 exact, reduced for fuzzy)
- The match type ("exact" or "fuzzy")
- The relational order

For higher-order relations, only entity-valued argument positions contribute
to the entity_mapping; relation-valued arguments are validated later by
Phase 2 (kernel_builder) via the tiered consistency check.

Reference: Phase 1 pseudocode in docs/phase1a_spec.md
"""

from __future__ import annotations

from cast_sme.ontology import get_match_score
from cast_sme.representations import Case, MatchHypothesis


def find_match_hypotheses(base: Case, target: Case) -> list[MatchHypothesis]:
    """Find all local match hypotheses between base and target cases.

    For each compatible pair of relations (same order, same arity, compatible
    relation type), creates a MatchHypothesis recording the implied entity
    correspondences and match quality.

    For second-order relations whose arguments are other relations, the
    entity_mapping contains only those argument positions whose base argument
    is an entity. Relation-to-relation argument correspondences are enforced
    by Phase 2 (kernel_builder) via tiered consistency.

    Args:
        base: The base Case.
        target: The target Case.

    Returns:
        List of MatchHypothesis objects for all compatible relation pairs,
        in order of (ascending order, base relation id, target relation id).
    """
    mhs: list[MatchHypothesis] = []

    if not base.relations or not target.relations:
        return mhs

    max_order = max(base.get_max_order(), target.get_max_order())

    for order in range(1, max_order + 1):
        base_rels = base.get_relations_by_order(order)
        target_rels = target.get_relations_by_order(order)

        for base_rel in base_rels:
            for target_rel in target_rels:
                # Same arity required
                if len(base_rel.arguments) != len(target_rel.arguments):
                    continue

                # Compatible relation types required
                score = get_match_score(
                    base_rel.relation_type, target_rel.relation_type
                )
                if score == 0.0:
                    continue

                # Build entity mapping: only entity arguments contribute here.
                # Relation arguments are validated separately in Phase 2.
                entity_mapping: dict[str, str] = {}
                for b_arg, t_arg in zip(base_rel.arguments, target_rel.arguments):
                    if b_arg in base.entities:
                        entity_mapping[b_arg] = t_arg

                mhs.append(
                    MatchHypothesis(
                        base_relation_id=base_rel.id,
                        target_relation_id=target_rel.id,
                        entity_mapping=entity_mapping,
                        match_score=score,
                        match_type="exact" if score == 1.0 else "fuzzy",
                        order=order,
                    )
                )

    return mhs
