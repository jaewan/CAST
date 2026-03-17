"""Metrics for comparing LLM-extracted Cases against hand-crafted ground truth."""

from cast_sme.representations import Case
from cast_sme.ontology import get_match_score


def _labels_match(label_a: str, label_b: str) -> bool:
    """Return True if two entity labels are semantically close.

    Lenient matching: one label is a substring of the other (case-insensitive),
    or they share at least one significant word (length >= 4 characters).
    """
    a, b = label_a.lower(), label_b.lower()
    if a in b or b in a:
        return True
    words_a = {w for w in a.split() if len(w) >= 4}
    words_b = {w for w in b.split() if len(w) >= 4}
    return bool(words_a & words_b)


# Broad type categories used to bridge GT vocabulary vs extractor vocabulary.
# GT uses domain-specific types (body, force, container, gradient, population,
# rate, stimulus, conduit, substance) while the extractor uses generic types
# (agent, process, quantity, state, event, resource, parameter, unknown).
# Two entity types are compatible if they fall in the same broad category.
_TYPE_GROUPS: list[frozenset[str]] = [
    frozenset({
        "body", "agent", "container", "conduit", "stimulus",
        "population", "collection", "object",
    }),  # physical things / actors
    frozenset({
        # Dynamic processes, states, and transitions are all "dynamical"
        # concepts that may be classified differently by GT vs extractor.
        # e.g., GT "process" may be extracted as "state" (stable orbit → orbital path state).
        "process", "event", "force", "rate", "state",
    }),  # dynamic processes / states / transitions
    frozenset({
        "quantity", "gradient", "parameter", "resource",
    }),  # measurable / scalar quantities
]


def _types_compatible(type_a: str, type_b: str) -> bool:
    """Return True if two entity types belong to the same broad category.

    Exact match is always compatible.  Otherwise checks the broad groups above.
    "unknown" is treated as compatible with any type (label matching takes over).
    This bridges the vocabulary gap between hand-crafted GT types and the
    LLM extractor's generic type set.
    """
    if type_a == type_b:
        return True
    if "unknown" in (type_a, type_b):
        return True
    for group in _TYPE_GROUPS:
        if type_a in group and type_b in group:
            return True
    return False


def match_entities(extracted: Case, ground_truth: Case) -> dict:
    """Match extracted entities to ground truth entities.

    Matching criteria (both must hold):
    - Same entity_type
    - Label similarity (see _labels_match)

    Returns a dict with keys:
        matches:           list of (extracted_id, gt_id) tuples
        unmatched_extracted: list of extracted entity IDs with no GT match
        unmatched_gt:      list of GT entity IDs not covered by extraction
        precision:         len(matches) / len(extracted.entities)
        recall:            len(matches) / len(ground_truth.entities)
        entity_id_mapping: {extracted_id: gt_id} for matched pairs
    """
    matches = []
    used_gt_ids = set()

    for ext_id, ext_ent in extracted.entities.items():
        for gt_id, gt_ent in ground_truth.entities.items():
            if gt_id in used_gt_ids:
                continue
            if _types_compatible(ext_ent.entity_type, gt_ent.entity_type) and \
               _labels_match(ext_ent.label, gt_ent.label):
                matches.append((ext_id, gt_id))
                used_gt_ids.add(gt_id)
                break

    matched_ext = {m[0] for m in matches}
    unmatched_extracted = [i for i in extracted.entities if i not in matched_ext]
    unmatched_gt = [i for i in ground_truth.entities if i not in used_gt_ids]

    n_ext = len(extracted.entities)
    n_gt = len(ground_truth.entities)

    return {
        "matches": matches,
        "unmatched_extracted": unmatched_extracted,
        "unmatched_gt": unmatched_gt,
        "precision": len(matches) / n_ext if n_ext > 0 else 0.0,
        "recall":    len(matches) / n_gt  if n_gt  > 0 else 0.0,
        "entity_id_mapping": {ext_id: gt_id for ext_id, gt_id in matches},
    }


def match_relations(extracted: Case, ground_truth: Case,
                    entity_id_mapping: dict[str, str]) -> dict:
    """Match extracted relations to ground truth relations.

    Matching criteria (all must hold):
    - Compatible relation types: get_match_score > 0
    - Same relational order
    - Each argument maps to the correct GT argument via entity_id_mapping
      (for order-1 relations) or via a matched relation (for order-2)

    For order-2 relations: arguments are relation IDs. A match exists if
    the referenced relations are themselves matched.

    Returns a dict with keys:
        matches:             list of (extracted_id, gt_id, match_type) tuples
                             match_type is "exact" or "fuzzy"
        unmatched_extracted: list of extracted relation IDs with no GT match
        unmatched_gt:        list of GT relation IDs not covered
        precision:           float
        recall:              float
        relation_id_mapping: {extracted_id: gt_id} for matched pairs
    """
    # First pass: match order-1 relations (depend only on entity_id_mapping)
    matches = []
    used_gt_ids = set()
    relation_id_mapping = {}

    def try_match_order1(ext_rel, gt_rel):
        if ext_rel.order != 1 or gt_rel.order != 1:
            return False
        score = get_match_score(ext_rel.relation_type, gt_rel.relation_type)
        if score == 0.0:
            return False
        if len(ext_rel.arguments) != len(gt_rel.arguments):
            return False
        for ext_arg, gt_arg in zip(ext_rel.arguments, gt_rel.arguments):
            if entity_id_mapping.get(ext_arg) != gt_arg:
                return False
        return True

    for ext_id, ext_rel in extracted.relations.items():
        if ext_rel.order != 1:
            continue
        for gt_id, gt_rel in ground_truth.relations.items():
            if gt_id in used_gt_ids or gt_rel.order != 1:
                continue
            if try_match_order1(ext_rel, gt_rel):
                score = get_match_score(ext_rel.relation_type, gt_rel.relation_type)
                match_type = "exact" if score == 1.0 else "fuzzy"
                matches.append((ext_id, gt_id, match_type))
                used_gt_ids.add(gt_id)
                relation_id_mapping[ext_id] = gt_id
                break

    # Second pass: match order-2 relations (depend on relation_id_mapping)
    for ext_id, ext_rel in extracted.relations.items():
        if ext_rel.order != 2:
            continue
        for gt_id, gt_rel in ground_truth.relations.items():
            if gt_id in used_gt_ids or gt_rel.order != 2:
                continue
            score = get_match_score(ext_rel.relation_type, gt_rel.relation_type)
            if score == 0.0:
                continue
            if len(ext_rel.arguments) != len(gt_rel.arguments):
                continue
            args_match = all(
                relation_id_mapping.get(ext_arg) == gt_arg
                for ext_arg, gt_arg in zip(ext_rel.arguments, gt_rel.arguments)
            )
            if args_match:
                match_type = "exact" if score == 1.0 else "fuzzy"
                matches.append((ext_id, gt_id, match_type))
                used_gt_ids.add(gt_id)
                relation_id_mapping[ext_id] = gt_id
                break

    matched_ext = {m[0] for m in matches}
    unmatched_extracted = [i for i in extracted.relations if i not in matched_ext]
    unmatched_gt = [i for i in ground_truth.relations if i not in used_gt_ids]

    n_ext = len(extracted.relations)
    n_gt = len(ground_truth.relations)

    return {
        "matches": matches,
        "unmatched_extracted": unmatched_extracted,
        "unmatched_gt": unmatched_gt,
        "precision": len(matches) / n_ext if n_ext > 0 else 0.0,
        "recall":    len(matches) / n_gt  if n_gt  > 0 else 0.0,
        "relation_id_mapping": relation_id_mapping,
    }


def structural_fidelity(entity_results: dict, relation_results: dict,
                        ground_truth: Case) -> int:
    """Score structural fidelity on 0-2 scale.

    2 = Correct pattern, correct relations:
        entity_recall >= 0.8 AND relation_recall >= 0.6
        AND if GT has order-2 relations, at least one is matched
    1 = Correct pattern, significant errors:
        entity_recall >= 0.6 AND relation_recall >= 0.3
    0 = Wrong pattern or unrecognizable:
        below thresholds on entity or relation recall
    """
    ent_r = entity_results["recall"]
    rel_r = relation_results["recall"]

    gt_has_order2 = any(
        r.order >= 2 for r in ground_truth.relations.values()
    )
    matched_order2 = sum(
        1 for ext_id, gt_id, _ in relation_results["matches"]
        if ground_truth.relations[gt_id].order >= 2
    ) if gt_has_order2 else None

    if ent_r >= 0.8 and rel_r >= 0.6:
        if gt_has_order2 and matched_order2 == 0:
            return 1  # Missed all higher-order structure → downgrade
        return 2
    elif ent_r >= 0.6 and rel_r >= 0.3:
        return 1
    return 0


def evaluate_single_extraction(extracted: Case, ground_truth: Case) -> dict:
    """Full evaluation of a single extraction against ground truth.

    Returns a dict with all metrics and the ID mappings needed for
    downstream alignment evaluation.
    """
    entity_results  = match_entities(extracted, ground_truth)
    relation_results = match_relations(
        extracted, ground_truth, entity_results["entity_id_mapping"]
    )
    fidelity = structural_fidelity(entity_results, relation_results, ground_truth)

    return {
        "entity_precision":    entity_results["precision"],
        "entity_recall":       entity_results["recall"],
        "relation_precision":  relation_results["precision"],
        "relation_recall":     relation_results["recall"],
        "structural_fidelity": fidelity,
        "entity_id_mapping":   entity_results["entity_id_mapping"],
        "relation_id_mapping": relation_results["relation_id_mapping"],
        "unmatched_gt_entities":   entity_results["unmatched_gt"],
        "unmatched_gt_relations":  relation_results["unmatched_gt"],
        "entity_matches":   entity_results["matches"],
        "relation_matches": relation_results["matches"],
    }
