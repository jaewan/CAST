"""Phase 4: Candidate inference generation from unmapped base relations.

When a base relation has no counterpart in the target but ALL of its
arguments DO have counterparts (via the entity/relation mapping), the
analogy predicts the target should contain an analogous relation. These
predictions are how structural analogies generate scientific hypotheses.

Relations where some arguments lack counterparts cannot produce fully
specified inferences and are recorded in unmapped_base_relations for
diagnostic purposes.

Reference: Phase 4 pseudocode in docs/phase1a_spec.md
"""

from __future__ import annotations

from cast_sme.representations import (
    Case,
    CandidateInference,
    StructuralMapping,
)


def generate_inferences(
    base: Case,
    target: Case,
    top_mapping: StructuralMapping,
) -> list[CandidateInference]:
    """Generate candidate inferences from unmapped base relations.

    For each unmapped base relation, checks whether ALL of its arguments
    have counterparts in the target (entities via entity_mapping, relations
    via the relation mapping derived from match hypotheses). If so, a
    CandidateInference is created predicting the target should have an
    analogous relation.

    Args:
        base: The base Case.
        target: The target Case.
        top_mapping: The highest-ranked StructuralMapping from Phase 2/3.

    Returns:
        List of CandidateInference objects for unmapped relations whose
        arguments are all mapped.
    """
    entity_map = top_mapping.entity_mapping
    relation_map = {
        mh.base_relation_id: mh.target_relation_id
        for mh in top_mapping.match_hypotheses
    }

    inferences: list[CandidateInference] = []

    for rel_id in top_mapping.unmapped_base_relations:
        rel = base.relations[rel_id]

        predicted_args: list[str] = []
        all_args_mapped = True

        for arg_id in rel.arguments:
            if rel.order == 1:
                # First-order: arguments are entities
                if arg_id in entity_map:
                    predicted_args.append(entity_map[arg_id])
                else:
                    all_args_mapped = False
                    break
            else:
                # Higher-order: arguments may be relations or entities
                if arg_id in relation_map:
                    predicted_args.append(relation_map[arg_id])
                elif arg_id in entity_map:
                    predicted_args.append(entity_map[arg_id])
                else:
                    all_args_mapped = False
                    break

        if all_args_mapped:
            explanation = _format_inference_explanation(
                base, target, rel_id, entity_map, relation_map, predicted_args
            )
            inferences.append(
                CandidateInference(
                    source_relation_id=rel_id,
                    source_relation_type=rel.relation_type,
                    predicted_target_arguments=tuple(predicted_args),
                    predicted_relation_type=rel.relation_type,
                    supporting_mapping=dict(entity_map),
                    explanation=explanation,
                )
            )

    return inferences


def _format_inference_explanation(
    base: Case,
    target: Case,
    rel_id: str,
    entity_map: dict[str, str],
    relation_map: dict[str, str],
    predicted_args: list[str],
) -> str:
    """Produce a human-readable explanation of a candidate inference.

    Describes what base relation is unmapped, how its arguments map to the
    target, and what the predicted target relation would look like.
    """
    rel = base.relations[rel_id]
    arg_labels = []
    for arg_id in rel.arguments:
        if arg_id in base.entities:
            arg_labels.append(base.entities[arg_id].label)
        elif arg_id in base.relations:
            arg_labels.append(f"relation {arg_id}")
        else:
            arg_labels.append(arg_id)

    pred_labels = []
    for pred_id in predicted_args:
        if pred_id in target.entities:
            pred_labels.append(target.entities[pred_id].label)
        elif pred_id in target.relations:
            pred_labels.append(f"relation {pred_id}")
        else:
            pred_labels.append(pred_id)

    base_desc = f"{rel.relation_type}({', '.join(arg_labels)})"
    target_desc = f"{rel.relation_type}({', '.join(pred_labels)})"

    return (
        f"The base domain has relation '{base_desc}' (id={rel_id}) with no "
        f"counterpart in the target. Based on the structural mapping, this "
        f"predicts the target domain should have: '{target_desc}'."
    )
