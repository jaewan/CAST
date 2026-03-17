"""Test Case 6: One-to-One Constraint Verification (Synthetic).

Verifies SME does not greedily commit to a match that prevents a higher-scoring
structural alignment.

The target contains a distractor relation r4t (causes(b4, b2)). A greedy
algorithm might map r1(a1,a2) -> r4t(b4,b2), giving a1->b4. But this
prevents the second-order match r3->r3t, which requires r1->r1t (a1->b1).
The systematicity principle must force the algorithm to prefer the
second-order coherent mapping a1->b1 over the locally tempting a1->b4.

This test validates the core tension in SME: local greedy matches vs.
globally optimal structural coherence.
"""

from cast_sme.representations import Case, Entity, ExpectedAlignment, Relation

constraint_base = Case(
    name="constraint_test_base",
    entities={
        "a1": Entity(
            id="a1", label="A1", entity_type="node",
            attributes={}, level=0, confidence=1.0
        ),
        "a2": Entity(
            id="a2", label="A2", entity_type="node",
            attributes={}, level=0, confidence=1.0
        ),
        "a3": Entity(
            id="a3", label="A3", entity_type="node",
            attributes={}, level=0, confidence=1.0
        ),
    },
    relations={
        "r1": Relation(
            id="r1", relation_type="causes",
            arguments=("a1", "a2"), order=1, level=1, confidence=1.0
        ),
        "r2": Relation(
            id="r2", relation_type="causes",
            arguments=("a2", "a3"), order=1, level=1, confidence=1.0
        ),
        "r3": Relation(
            id="r3", relation_type="causes",
            arguments=("r1", "r2"), order=2, level=2, confidence=1.0
        ),
    }
)

constraint_target = Case(
    name="constraint_test_target",
    entities={
        "b1": Entity(
            id="b1", label="B1", entity_type="node",
            attributes={}, level=0, confidence=1.0
        ),
        "b2": Entity(
            id="b2", label="B2", entity_type="node",
            attributes={}, level=0, confidence=1.0
        ),
        "b3": Entity(
            id="b3", label="B3", entity_type="node",
            attributes={}, level=0, confidence=1.0
        ),
        "b4": Entity(
            id="b4", label="B4", entity_type="node",
            attributes={}, level=0, confidence=1.0
        ),
    },
    relations={
        "r1t": Relation(
            id="r1t", relation_type="causes",
            arguments=("b1", "b2"), order=1, level=1, confidence=1.0
        ),
        "r2t": Relation(
            id="r2t", relation_type="causes",
            arguments=("b2", "b3"), order=1, level=1, confidence=1.0
        ),
        "r3t": Relation(
            id="r3t", relation_type="causes",
            arguments=("r1t", "r2t"), order=2, level=2, confidence=1.0
        ),
        # Distractor: b4->b2. Tempts greedy to map a1->b4 (extra match),
        # but this breaks consistency with r3t which requires r1t(b1,b2).
        "r4t": Relation(
            id="r4t", relation_type="causes",
            arguments=("b4", "b2"), order=1, level=1, confidence=1.0
        ),
    }
)

expected = ExpectedAlignment(
    entity_mapping={"a1": "b1", "a2": "b2", "a3": "b3"},
    relation_mapping={"r1": "r1t", "r2": "r2t", "r3": "r3t"},
    expected_min_score=5.0,
    expected_max_order=2,
    expected_coverage=1.0,
    candidate_inferences=[],
    notes=(
        "A greedy algorithm choosing r4t for r1 (mapping a1->b4) gains "
        "a first-order match but LOSES the second-order match r3->r3t "
        "(which requires r1->r1t). Systematicity must force a1->b1."
    )
)


def _validate_all() -> None:
    for case in (constraint_base, constraint_target):
        errors = case.validate()
        assert errors == [], f"Case '{case.name}' failed validation: {errors}"


_validate_all()
