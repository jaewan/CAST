"""Test Case 8: Partial Match Tolerance (Synthetic).

Tests that SME handles incomplete target cases where some base relations
have no counterpart, and correctly records unmapped relations.

The base has 5 relations; the target covers only 3 of them (r1, r2, r4).
Base relations r3 (inhibits(p3,p4)) and r5 (regulates(p4,r1)) have no
counterpart because p4 has no target equivalent.

Coverage = 3/5 = 0.6, which exactly meets the minimum threshold.

Unmapped relation analysis:
  r3: inhibits(p3, p4) — p3 IS mapped (->q3) but p4 is NOT mapped.
      Cannot generate a fully specified candidate inference.
  r5: regulates(p4, r1) — p4 is NOT mapped; r1 IS mapped (->r1t).
      Cannot generate a fully specified candidate inference.

Both r3 and r5 should appear in unmapped_base_relations (not as
candidate inferences with predicted_target_arguments, since a required
argument lacks a counterpart).
"""

from cast_sme.representations import Case, Entity, ExpectedAlignment, Relation

partial_base = Case(
    name="partial_test_base",
    entities={
        "p1": Entity(
            id="p1", label="P1", entity_type="node",
            attributes={}, level=0, confidence=1.0
        ),
        "p2": Entity(
            id="p2", label="P2", entity_type="node",
            attributes={}, level=0, confidence=1.0
        ),
        "p3": Entity(
            id="p3", label="P3", entity_type="node",
            attributes={}, level=0, confidence=1.0
        ),
        "p4": Entity(
            id="p4", label="P4", entity_type="node",
            attributes={}, level=0, confidence=1.0
        ),
    },
    relations={
        "r1": Relation(
            id="r1", relation_type="causes",
            arguments=("p1", "p2"), order=1, level=1, confidence=1.0
        ),
        "r2": Relation(
            id="r2", relation_type="causes",
            arguments=("p2", "p3"), order=1, level=1, confidence=1.0
        ),
        "r3": Relation(
            id="r3", relation_type="inhibits",
            arguments=("p3", "p4"), order=1, level=1, confidence=1.0
        ),
        "r4": Relation(
            id="r4", relation_type="causes",
            arguments=("r1", "r2"), order=2, level=2, confidence=1.0
        ),
        "r5": Relation(
            id="r5", relation_type="regulates",
            arguments=("p4", "r1"), order=2, level=2, confidence=1.0
        ),
    }
)

partial_target = Case(
    name="partial_test_target",
    entities={
        "q1": Entity(
            id="q1", label="Q1", entity_type="node",
            attributes={}, level=0, confidence=1.0
        ),
        "q2": Entity(
            id="q2", label="Q2", entity_type="node",
            attributes={}, level=0, confidence=1.0
        ),
        "q3": Entity(
            id="q3", label="Q3", entity_type="node",
            attributes={}, level=0, confidence=1.0
        ),
        # No q4 equivalent
    },
    relations={
        "r1t": Relation(
            id="r1t", relation_type="causes",
            arguments=("q1", "q2"), order=1, level=1, confidence=1.0
        ),
        "r2t": Relation(
            id="r2t", relation_type="causes",
            arguments=("q2", "q3"), order=1, level=1, confidence=1.0
        ),
        # No r3t (inhibits), no r5t (regulates)
        "r4t": Relation(
            id="r4t", relation_type="causes",
            arguments=("r1t", "r2t"), order=2, level=2, confidence=1.0
        ),
    }
)

expected = ExpectedAlignment(
    entity_mapping={"p1": "q1", "p2": "q2", "p3": "q3"},
    relation_mapping={"r1": "r1t", "r2": "r2t", "r4": "r4t"},
    expected_min_score=5.0,
    expected_max_order=2,
    expected_coverage=3 / 5,   # 3 of 5 base relations mapped = 0.6
    candidate_inferences=[
        "Target should have an entity analogous to p4 and relations "
        "analogous to r3 (p3 inhibits p4) and r5 (p4 regulates r1). "
        "This predicts a feedback mechanism where downstream consequences "
        "regulate the upstream cause."
    ],
    notes=(
        "Tests partial match tolerance. Coverage = 0.6, which meets "
        "the minimum threshold. Unmapped relations (r3, r5) should "
        "generate candidate inferences. r5 is higher-order but its "
        "argument r1 IS mapped — however p4 is not mapped, so r5 "
        "cannot generate a fully specified inference. r3 has p3 mapped "
        "but p4 not mapped, so it also cannot generate a fully specified "
        "inference. Record both as 'unmappable base relations' with "
        "partial inference descriptions."
    )
)


def _validate_all() -> None:
    for case in (partial_base, partial_target):
        errors = case.validate()
        assert errors == [], f"Case '{case.name}' failed validation: {errors}"


_validate_all()
