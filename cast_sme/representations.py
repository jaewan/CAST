"""Core data structures for the Structure-Mapping Engine (SME).

This module defines the representational primitives used throughout CAST.
Entities and Relations form directed labeled graphs (Cases) that SME aligns.
The remaining dataclasses capture intermediate and final SME outputs.

Reference: Falkenhainer, Forbus & Gentner (1989), "The Structure-Mapping
Engine: Algorithm and Examples", Artificial Intelligence 41(1):1-63.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Entity:
    """A concrete object, agent, or quantity in a domain.

    Entities are the base elements that relations connect.
    In the solar system analogy: sun, planet, gravitational_force.

    Frozen so entities can serve as dict keys and be safely shared
    across multiple Cases without accidental mutation.
    """

    id: str
    label: str                       # human-readable name
    entity_type: str                 # controlled vocabulary (e.g., "agent", "process")
    attributes: dict[str, Any]       # key-value properties
    level: int                       # extraction level (0-3); 0 = concrete entity
    confidence: float                # 0.0-1.0, extractor confidence


@dataclass(frozen=True)
class Relation:
    """A typed, directed relationship between entities or other relations.

    First-order relations (order=1) connect entities.
    Higher-order relations (order>=2) connect other relations,
    enabling representation of structural patterns like
    'the regulation of X modulates the effect of Y'.

    Higher-order relations are the key to Gentner's systematicity principle:
    they encode causal/functional structure rather than surface features,
    and are preferentially weighted in structural evaluation.

    Frozen for the same reasons as Entity.
    """

    id: str
    relation_type: str               # from RELATION_ONTOLOGY
    arguments: tuple[str, ...]       # ids of entities or other relations (ordered)
    order: int                       # 1 = between entities, 2 = between relations, etc.
    level: int                       # extraction level that produced this
    confidence: float                # 0.0-1.0


@dataclass
class Case:
    """A complete relational representation of a domain.

    Contains entities and the relations among them, forming a
    directed labeled graph that SME operates on.

    A Case is the unit of analogy: SME aligns two Cases (base and target)
    to discover structural correspondences across domains.
    """

    name: str
    entities: dict[str, Entity]
    relations: dict[str, Relation]

    def get_relations_by_order(self, order: int) -> list[Relation]:
        """Return all relations of a given order.

        Used during Phase 1 (local match identification) to find candidate
        pairs of relations that could correspond — only same-order relations
        can be matched (first-order to first-order, second-order to second-order).
        """
        return [r for r in self.relations.values() if r.order == order]

    def get_max_order(self) -> int:
        """Return the highest relational order present.

        A Case with only first-order relations has max_order=1.
        Cases with second-order relations (connecting relations) have max_order=2.
        Higher max_order implies richer structural information for alignment.
        """
        if not self.relations:
            return 0
        return max(r.order for r in self.relations.values())

    def validate(self) -> list[str]:
        """Check structural integrity. Return list of error messages (empty = valid).

        Checks:
        - All relation arguments reference existing entities or relations
        - Relation order is consistent: order-1 args must be entities;
          order-k (k>=2) args must be entities OR order-(k-1) relations
        - No self-referential relations (a relation cannot list itself as an arg)
        - Confidence values in [0.0, 1.0] for all entities and relations

        This validation is critical for downstream correctness: SME's
        Phase 2 (kernel construction) assumes referential integrity when
        traversing argument chains to check tiered consistency.
        """
        errors: list[str] = []

        # --- Confidence bounds ---
        for eid, entity in self.entities.items():
            if not (0.0 <= entity.confidence <= 1.0):
                errors.append(
                    f"Entity '{eid}' has confidence {entity.confidence} "
                    f"outside [0.0, 1.0]"
                )

        for rid, rel in self.relations.items():
            if not (0.0 <= rel.confidence <= 1.0):
                errors.append(
                    f"Relation '{rid}' has confidence {rel.confidence} "
                    f"outside [0.0, 1.0]"
                )

        # --- Per-relation structural checks ---
        all_ids: set[str] = set(self.entities.keys()) | set(self.relations.keys())

        for rid, rel in self.relations.items():
            # Self-referential check
            if rid in rel.arguments:
                errors.append(
                    f"Relation '{rid}' is self-referential "
                    f"(lists itself in its own arguments)"
                )

            for arg_id in rel.arguments:
                # Referential integrity: argument must exist
                if arg_id not in all_ids:
                    errors.append(
                        f"Relation '{rid}' argument '{arg_id}' is not defined "
                        f"in this Case's entities or relations"
                    )
                    continue  # skip order check for missing args

                # Order consistency
                if rel.order == 1:
                    # First-order relations must connect entities only
                    if arg_id in self.relations:
                        errors.append(
                            f"Relation '{rid}' (order=1) has argument '{arg_id}' "
                            f"which is a relation, not an entity; "
                            f"first-order relations must connect entities"
                        )
                else:
                    # Higher-order (order k >= 2): args must be entities
                    # OR relations of order k-1
                    if arg_id in self.relations:
                        arg_rel = self.relations[arg_id]
                        expected_order = rel.order - 1
                        if arg_rel.order != expected_order:
                            errors.append(
                                f"Relation '{rid}' (order={rel.order}) has argument "
                                f"'{arg_id}' which is a relation of order "
                                f"{arg_rel.order}, but expected order "
                                f"{expected_order} (one level lower)"
                            )
                    # If arg_id is an entity, that is always valid (entities
                    # can appear as arguments at any relational order)

        return errors


@dataclass
class MatchHypothesis:
    """A single relation-to-relation correspondence between base and target.

    Records which base relation maps to which target relation,
    the implied entity correspondences, and the match quality.

    MatchHypotheses are the currency of Phase 1 (local match identification).
    Each MH represents a candidate structural correspondence; later phases
    select consistent subsets and evaluate them globally.
    """

    base_relation_id: str
    target_relation_id: str
    entity_mapping: dict[str, str]   # base_entity_id -> target_entity_id
    match_score: float               # 1.0 for exact type match, reduced for fuzzy
    match_type: str                  # "exact" or "fuzzy"
    order: int                       # relational order of the matched relations


@dataclass
class StructuralMapping:
    """A complete structural mapping (kernel) between two cases.

    Contains a set of mutually consistent match hypotheses,
    the consolidated entity mapping, and quality metrics.

    Kernels are the output of Phase 2 (kernel construction). A good kernel
    covers many base relations with high-order, high-confidence matches —
    the structural_eval_score captures this via exponential order weighting
    (Gentner's systematicity principle).
    """

    match_hypotheses: list[MatchHypothesis]
    entity_mapping: dict[str, str]           # consolidated base -> target
    structural_eval_score: float
    coverage: float                          # fraction of base relations covered
    max_order_matched: int                   # highest relational order in mapping
    unmapped_base_relations: list[str]       # relation ids not covered


@dataclass
class CandidateInference:
    """A prediction about the target domain generated by the analogy.

    When a base relation has no counterpart in the target but its
    entities DO have counterparts, the analogy predicts the target
    should contain an analogous relation. This is how structural
    analogies generate scientific hypotheses.

    This is the core scientific discovery mechanism in CAST: the analogy
    between natural selection and gradient descent, for instance, predicts
    that gradient descent should have a mechanism analogous to environmental
    change (i.e., curriculum learning / loss scheduling) — a historically
    validated prediction.
    """

    source_relation_id: str                       # the unmapped base relation
    source_relation_type: str
    predicted_target_arguments: tuple[str, ...]   # target entity/relation ids
    predicted_relation_type: str                  # same type as source
    supporting_mapping: dict[str, str]            # the entity mapping used
    explanation: str                              # human-readable description


@dataclass
class SMEResult:
    """Complete output of SME alignment between two cases.

    Bundles the ranked structural mappings, candidate inferences generated
    from the top mapping, and the full MatchHypothesis pool for debugging.

    Mappings are ranked by structural_eval_score (highest first).
    The top mapping is the best structural analogy SME found between
    the base and target cases.
    """

    base_case_name: str
    target_case_name: str
    mappings: list[StructuralMapping]            # ranked by structural_eval_score
    candidate_inferences: list[CandidateInference]
    all_match_hypotheses: list[MatchHypothesis]  # for debugging


@dataclass
class ExpectedAlignment:
    """Ground-truth expected output for a test case.

    Used in test-driven development to verify SME produces
    correct results on known analogies.

    Each test case defines an ExpectedAlignment that the SME implementation
    must reproduce. This enables regression testing: changes to the algorithm
    must not break any of the nine canonical test cases.
    """

    entity_mapping: dict[str, str]
    relation_mapping: dict[str, str]
    expected_min_score: float
    expected_max_order: int
    expected_coverage: float
    candidate_inferences: list[str]   # human-readable descriptions
    notes: str
