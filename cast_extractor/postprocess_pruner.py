"""Post-processing pruner for LLM-extracted Cases.

Reduces noisy LLM-extracted Cases (13-24 entities) to a density
suitable for SME alignment (4-10 entities) through five sequential
pruning steps.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Any

from cast_sme.representations import Case, Entity, Relation

# ---------------------------------------------------------------------------
# Pruning report
# ---------------------------------------------------------------------------

@dataclass
class PruningReport:
    """Documents every pruning action for debugging and analysis."""
    original_entity_count: int
    original_relation_count: int
    pruned_entity_count: int
    pruned_relation_count: int
    orphans_removed: list[str] = field(default_factory=list)
    attributes_merged: list[tuple[str, str]] = field(default_factory=list)
    duplicates_collapsed: list[tuple[str, str]] = field(default_factory=list)
    low_connectivity_removed: list[str] = field(default_factory=list)
    cap_removed: list[str] = field(default_factory=list)
    relations_removed_by_pruning: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ATTRIBUTE_LIKE_TYPES: frozenset[str] = frozenset({
    "quantity", "rate", "property", "attribute", "parameter",
    "measurement", "value", "metric", "coefficient", "factor",
    "characteristic", "feature",
})

STOP_WORDS: frozenset[str] = frozenset({
    "with", "from", "that", "this", "into", "than", "between",
    "through", "about", "under", "over",
})


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _tokenize(label: str) -> list[str]:
    """Split label into lowercase tokens on spaces, underscores, and hyphens."""
    return [t.lower() for t in re.split(r"[ _\-]+", label) if t]


def _significant_tokens(label: str) -> set[str]:
    """Return tokens of length >= 4 that are not stop words."""
    return {t for t in _tokenize(label) if len(t) >= 4 and t not in STOP_WORDS}


def _connectivity(case: Case) -> dict[str, int]:
    """Return a dict mapping entity_id -> number of relations it appears in."""
    counts: dict[str, int] = {eid: 0 for eid in case.entities}
    for rel in case.relations.values():
        for arg in rel.arguments:
            if arg in counts:
                counts[arg] += 1
    return counts


def _entity_sort_key(entity: Entity) -> tuple:
    """Sort key: (connectivity desc, confidence desc, label_len asc, id asc).

    Connectivity must be passed separately; this returns (conf, label_len, id).
    Used as a tiebreak after connectivity is handled externally.
    """
    return (-entity.confidence, len(entity.label), entity.id)


def _remove_entities_and_cascade(
    case: Case,
    to_remove: set[str],
    removed_relations: list[str],
) -> Case:
    """Remove entities and all relations that reference them, cascading upward."""
    new_entities = {eid: e for eid, e in case.entities.items() if eid not in to_remove}

    # Iteratively remove relations that reference removed entities/relations
    new_relations = dict(case.relations)
    changed = True
    while changed:
        changed = False
        for rid, rel in list(new_relations.items()):
            for arg in rel.arguments:
                if arg not in new_entities and arg not in new_relations:
                    if rid not in removed_relations:
                        removed_relations.append(rid)
                    del new_relations[rid]
                    changed = True
                    break

    return Case(name=case.name, entities=new_entities, relations=new_relations)


def _remove_selfloops_and_duplicates(case: Case, removed_relations: list[str]) -> Case:
    """Remove self-loop relations and exact-duplicate relations."""
    new_relations: dict[str, Relation] = {}
    seen: set[tuple] = set()
    for rid, rel in case.relations.items():
        # Self-loop: same entity appears multiple times in arguments
        args = rel.arguments
        if len(set(args)) < len(args):
            if rid not in removed_relations:
                removed_relations.append(rid)
            continue
        # Exact duplicate: same type + same arguments
        sig = (rel.relation_type, rel.arguments)
        if sig in seen:
            if rid not in removed_relations:
                removed_relations.append(rid)
            continue
        seen.add(sig)
        new_relations[rid] = rel
    return Case(name=case.name, entities=dict(case.entities), relations=new_relations)


# ---------------------------------------------------------------------------
# Main pruner
# ---------------------------------------------------------------------------

class ExtractionPruner:
    """Prunes noisy LLM-extracted Cases to a density SME can handle.

    The LLM extraction pipeline produces Cases with 13-24 entities where
    SME works best with 4-10. This pruner reduces entity count through
    five sequential steps: orphan removal, attribute merging, duplicate
    collapse, low-connectivity pruning, and hard cap enforcement.

    Each step is independently testable and logs its actions to a
    PruningReport for diagnostic analysis.
    """

    def __init__(self, max_entities: int = 10, min_connectivity: int = 1) -> None:
        """
        Args:
            max_entities: Hard cap on entity count after all pruning steps.
            min_connectivity: Minimum number of relations an entity must
                participate in to survive Step 4. Default 1 means only
                complete orphans (0 relations) are removed; set to 2 to
                also remove entities appearing in only 1 relation.
        """
        self.max_entities = max_entities
        self.min_connectivity = min_connectivity

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def prune(self, case: Case) -> tuple[Case, PruningReport]:
        """Apply all pruning steps sequentially. Return (pruned_case, report)."""
        report = PruningReport(
            original_entity_count=len(case.entities),
            original_relation_count=len(case.relations),
            pruned_entity_count=0,
            pruned_relation_count=0,
        )
        case, report = self.step1_remove_orphans(case, report)
        case, report = self.step2_merge_attributes(case, report)
        case, report = self.step3_collapse_duplicates(case, report)
        case, report = self.step4_remove_low_connectivity(case, report)
        case, report = self.step5_enforce_cap(case, report)

        report.pruned_entity_count = len(case.entities)
        report.pruned_relation_count = len(case.relations)

        errors = case.validate()
        for err in errors:
            report.warnings.append(err)

        return case, report

    # ------------------------------------------------------------------
    # Step 1: Remove orphan entities
    # ------------------------------------------------------------------

    def step1_remove_orphans(self, case: Case, report: PruningReport) -> tuple[Case, PruningReport]:
        """Remove entities not referenced by any relation."""
        referenced: set[str] = set()
        for rel in case.relations.values():
            for arg in rel.arguments:
                if arg in case.entities:
                    referenced.add(arg)

        new_entities: dict[str, Entity] = {}
        for eid, ent in case.entities.items():
            if eid in referenced:
                new_entities[eid] = ent
            else:
                report.orphans_removed.append(eid)

        return Case(name=case.name, entities=new_entities,
                    relations=dict(case.relations)), report

    # ------------------------------------------------------------------
    # Step 2: Merge attribute-entities into their parent
    # ------------------------------------------------------------------

    def step2_merge_attributes(self, case: Case, report: PruningReport) -> tuple[Case, PruningReport]:
        """Merge attribute-like entities into their parent entities."""
        changed = True
        while changed:
            changed = False
            merge = self._find_attribute_merge(case)
            if merge is not None:
                attr_id, parent_id = merge
                case = self._do_attribute_merge(case, attr_id, parent_id, report)
                changed = True
        return case, report

    def _find_attribute_merge(self, case: Case) -> tuple[str, str] | None:
        """Find one attribute-entity merge candidate. Returns (attr_id, parent_id) or None."""
        # For tie-breaking: prefer parent with highest connectivity
        conn = _connectivity(case)

        candidates: list[tuple[str, str]] = []
        for attr_id, attr in case.entities.items():
            if attr.entity_type not in ATTRIBUTE_LIKE_TYPES:
                continue
            attr_tokens = _tokenize(attr.label)
            attr_sig_tokens = _significant_tokens(attr.label)

            for parent_id, parent in case.entities.items():
                if parent_id == attr_id:
                    continue
                if parent.entity_type in ATTRIBUTE_LIKE_TYPES:
                    # Only merge into non-attribute-like parents
                    # (but allow if parent is clearly structural)
                    pass  # we allow it — spec doesn't restrict

                parent_tokens = _tokenize(parent.label)

                # Condition (b): token-level subsequence or shared significant word
                label_match = (
                    _is_subsequence(attr_tokens, parent_tokens)
                    or _is_subsequence(parent_tokens, attr_tokens)
                    or bool(attr_sig_tokens & _significant_tokens(parent.label))
                )

                # Condition (c): relation connects them OR attr label starts with parent label/id
                rel_connected = self._are_relation_connected(case, attr_id, parent_id)
                prefix_match = (
                    attr.label.lower().startswith(parent.label.lower())
                    or attr.id.lower().startswith(parent.id.lower())
                )

                if label_match and (rel_connected or prefix_match):
                    candidates.append((attr_id, parent_id))

        if not candidates:
            return None

        # Choose the merge with highest-connectivity parent, then shorter parent label
        def candidate_key(pair: tuple[str, str]) -> tuple:
            attr_id, parent_id = pair
            return (-conn.get(parent_id, 0), len(case.entities[parent_id].label), parent_id)

        candidates.sort(key=candidate_key)
        return candidates[0]

    def _are_relation_connected(self, case: Case, id_a: str, id_b: str) -> bool:
        """Return True if any relation has both id_a and id_b in its arguments."""
        for rel in case.relations.values():
            args = rel.arguments
            if id_a in args and id_b in args:
                return True
        return False

    def _do_attribute_merge(
        self, case: Case, attr_id: str, parent_id: str, report: PruningReport
    ) -> Case:
        """Merge entity attr_id into parent_id. Modifies case in-place equivalent."""
        attr = case.entities[attr_id]
        parent = case.entities[parent_id]

        # 1. Create new parent entity with attr's label as attribute
        new_attrs = {**parent.attributes, attr.label: attr.entity_type}
        new_parent = replace(parent, attributes=new_attrs)

        # 2. Build new entities dict
        new_entities = dict(case.entities)
        new_entities[parent_id] = new_parent
        del new_entities[attr_id]

        # 3. Update relations: replace attr_id with parent_id
        new_relations: dict[str, Relation] = {}
        for rid, rel in case.relations.items():
            if attr_id in rel.arguments:
                new_args = tuple(
                    parent_id if a == attr_id else a for a in rel.arguments
                )
                new_rel = Relation(
                    id=rel.id, relation_type=rel.relation_type,
                    arguments=new_args, order=rel.order,
                    level=rel.level, confidence=rel.confidence,
                )
                new_relations[rid] = new_rel
            else:
                new_relations[rid] = rel

        # 4. Remove self-loops and duplicates
        result = Case(name=case.name, entities=new_entities, relations=new_relations)
        result = _remove_selfloops_and_duplicates(result, report.relations_removed_by_pruning)

        # 5. Log
        report.attributes_merged.append((attr_id, parent_id))

        return result

    # ------------------------------------------------------------------
    # Step 3: Collapse near-duplicate entities
    # ------------------------------------------------------------------

    def step3_collapse_duplicates(self, case: Case, report: PruningReport) -> tuple[Case, PruningReport]:
        """Merge near-duplicate entities with same type and similar labels."""
        changed = True
        while changed:
            changed = False
            pair = self._find_duplicate_pair(case)
            if pair is not None:
                keep_id, remove_id = pair
                case = self._do_collapse(case, keep_id, remove_id, report)
                changed = True
        return case, report

    def _find_duplicate_pair(self, case: Case) -> tuple[str, str] | None:
        """Find one near-duplicate pair. Returns (keep_id, remove_id) or None."""
        entities = list(case.entities.values())

        for i in range(len(entities)):
            for j in range(i + 1, len(entities)):
                a = entities[i]
                b = entities[j]

                # Condition (a): same entity_type
                if a.entity_type != b.entity_type:
                    continue

                # Condition (b): share at least one significant word
                sig_a = _significant_tokens(a.label)
                sig_b = _significant_tokens(b.label)
                if not (sig_a & sig_b):
                    continue

                # Condition (c): structurally similar relations
                if not self._are_structurally_similar(case, a.id, b.id):
                    continue

                # Determine which to keep: higher confidence, shorter label, alpha id
                keep, remove = _pick_survivor(a, b)
                return keep.id, remove.id

        return None

    def _are_structurally_similar(self, case: Case, id_a: str, id_b: str) -> bool:
        """Return True if a and b participate in relations of same type to same/similar entity."""
        # Build: for each entity, set of (relation_type, other_entity_type_or_id) pairs
        def rel_signatures(eid: str) -> set[tuple[str, str]]:
            sigs = set()
            for rel in case.relations.values():
                args = list(rel.arguments)
                if eid not in args:
                    continue
                for other in args:
                    if other != eid and other in case.entities:
                        other_type = case.entities[other].entity_type
                        sigs.add((rel.relation_type, other))
                        sigs.add((rel.relation_type, other_type))
            return sigs

        sigs_a = rel_signatures(id_a)
        sigs_b = rel_signatures(id_b)
        return bool(sigs_a & sigs_b)

    def _do_collapse(
        self, case: Case, keep_id: str, remove_id: str, report: PruningReport
    ) -> Case:
        """Collapse remove_id into keep_id."""
        keep = case.entities[keep_id]
        remove = case.entities[remove_id]

        # Merge attributes: keep's values take precedence
        merged_attrs = {**remove.attributes, **keep.attributes}
        new_keep = replace(keep, attributes=merged_attrs)

        new_entities = dict(case.entities)
        new_entities[keep_id] = new_keep
        del new_entities[remove_id]

        # Update relations
        new_relations: dict[str, Relation] = {}
        for rid, rel in case.relations.items():
            if remove_id in rel.arguments:
                new_args = tuple(
                    keep_id if a == remove_id else a for a in rel.arguments
                )
                new_rel = Relation(
                    id=rel.id, relation_type=rel.relation_type,
                    arguments=new_args, order=rel.order,
                    level=rel.level, confidence=rel.confidence,
                )
                new_relations[rid] = new_rel
            else:
                new_relations[rid] = rel

        result = Case(name=case.name, entities=new_entities, relations=new_relations)
        result = _remove_selfloops_and_duplicates(result, report.relations_removed_by_pruning)

        report.duplicates_collapsed.append((remove_id, keep_id))
        return result

    # ------------------------------------------------------------------
    # Step 4: Remove low-connectivity entities
    # ------------------------------------------------------------------

    def step4_remove_low_connectivity(self, case: Case, report: PruningReport) -> tuple[Case, PruningReport]:
        """Remove entities with connectivity below threshold."""
        protected = self._protected_entities(case)
        conn = _connectivity(case)

        to_remove: list[str] = []
        for eid in sorted(case.entities.keys()):
            if eid in protected:
                continue
            if conn.get(eid, 0) < self.min_connectivity:
                to_remove.append(eid)

        for eid in to_remove:
            conn = _connectivity(case)
            protected = self._protected_entities(case)
            if eid not in case.entities:
                continue
            if eid in protected:
                continue
            if conn.get(eid, 0) >= self.min_connectivity:
                continue

            removed_rels: list[str] = []
            case = _remove_entities_and_cascade(case, {eid}, removed_rels)
            report.low_connectivity_removed.append(eid)
            for rid in removed_rels:
                if rid not in report.relations_removed_by_pruning:
                    report.relations_removed_by_pruning.append(rid)

        return case, report

    def _protected_entities(self, case: Case) -> set[str]:
        """Return entity IDs protected from low-connectivity removal.

        An entity is protected if:
        1. It is an argument of a relation that is itself an argument of a
           higher-order (order>=2) relation — the direct backbone.
        2. It shares a relation with any already-protected entity — transitively
           connected to the structural backbone. This prevents step 4 from
           dismantling the relational neighbourhood that gives the backbone meaning.
        """
        # Seed: find relations that are arguments of higher-order relations
        higher_order_arg_rels: set[str] = set()
        for rel in case.relations.values():
            if rel.order >= 2:
                for arg in rel.arguments:
                    if arg in case.relations:
                        higher_order_arg_rels.add(arg)

        # Directly protected: entities in those seed relations
        protected: set[str] = set()
        for rid in higher_order_arg_rels:
            for arg in case.relations[rid].arguments:
                if arg in case.entities:
                    protected.add(arg)

        # Transitively extend: any entity sharing a relation with a protected entity
        changed = True
        while changed:
            changed = False
            for rel in case.relations.values():
                entity_args = [a for a in rel.arguments if a in case.entities]
                if any(a in protected for a in entity_args):
                    for a in entity_args:
                        if a not in protected:
                            protected.add(a)
                            changed = True

        return protected

    # ------------------------------------------------------------------
    # Step 5: Enforce hard cap on entity count
    # ------------------------------------------------------------------

    def step5_enforce_cap(self, case: Case, report: PruningReport) -> tuple[Case, PruningReport]:
        """If entity count still exceeds max, keep most-connected."""
        if len(case.entities) <= self.max_entities:
            return case, report

        conn = _connectivity(case)

        def rank_key(eid: str) -> tuple:
            e = case.entities[eid]
            return (-conn.get(eid, 0), -e.confidence, len(e.label), e.id)

        ranked = sorted(case.entities.keys(), key=rank_key)
        to_remove = set(ranked[self.max_entities:])

        removed_rels: list[str] = []
        case = _remove_entities_and_cascade(case, to_remove, removed_rels)

        for eid in sorted(to_remove):
            report.cap_removed.append(eid)
        for rid in removed_rels:
            if rid not in report.relations_removed_by_pruning:
                report.relations_removed_by_pruning.append(rid)

        return case, report


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def _is_subsequence(sub: list[str], seq: list[str]) -> bool:
    """Return True if sub is a token-level subsequence of seq."""
    if not sub:
        return True
    it = iter(seq)
    return all(token in it for token in sub)


def _pick_survivor(a: Entity, b: Entity) -> tuple[Entity, Entity]:
    """Return (keep, remove) based on confidence > shorter label > alpha id."""
    if a.confidence != b.confidence:
        return (a, b) if a.confidence > b.confidence else (b, a)
    if len(a.label) != len(b.label):
        return (a, b) if len(a.label) < len(b.label) else (b, a)
    return (a, b) if a.id <= b.id else (b, a)
