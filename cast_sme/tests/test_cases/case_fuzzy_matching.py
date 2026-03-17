"""Test Case 7: Fuzzy Matching Verification (Synthetic).

Verifies that compatible but non-identical relation types are matched with
reduced scores. Without fuzzy matching, NO alignment would be found because
all relation types differ between base and target. With fuzzy matching, the
correct structural alignment is found with reduced scores reflecting the
COMPATIBILITY_MATRIX values.

Expected: match_type='fuzzy' on both MHs; scores reflect compatibility
values (not 1.0):
  r1 (causes) ~ r1t (enables): score = 0.7
  r2 (inhibits) ~ r2t (regulates): score = 0.6
  Total structural eval = 0.7 + 0.6 = 1.3 >= expected_min_score of 1.0
"""

from cast_sme.representations import Case, Entity, ExpectedAlignment, Relation

fuzzy_base = Case(
    name="fuzzy_test_base",
    entities={
        "x1": Entity(
            id="x1", label="X1", entity_type="agent",
            attributes={}, level=0, confidence=1.0
        ),
        "x2": Entity(
            id="x2", label="X2", entity_type="process",
            attributes={}, level=0, confidence=1.0
        ),
        "x3": Entity(
            id="x3", label="X3", entity_type="outcome",
            attributes={}, level=0, confidence=1.0
        ),
    },
    relations={
        "r1": Relation(
            id="r1", relation_type="causes",
            arguments=("x1", "x2"), order=1, level=1, confidence=1.0
        ),
        "r2": Relation(
            id="r2", relation_type="inhibits",
            arguments=("x2", "x3"), order=1, level=1, confidence=1.0
        ),
    }
)

fuzzy_target = Case(
    name="fuzzy_test_target",
    entities={
        "y1": Entity(
            id="y1", label="Y1", entity_type="agent",
            attributes={}, level=0, confidence=1.0
        ),
        "y2": Entity(
            id="y2", label="Y2", entity_type="process",
            attributes={}, level=0, confidence=1.0
        ),
        "y3": Entity(
            id="y3", label="Y3", entity_type="outcome",
            attributes={}, level=0, confidence=1.0
        ),
    },
    relations={
        "r1t": Relation(
            id="r1t", relation_type="enables",
            arguments=("y1", "y2"), order=1, level=1, confidence=1.0
        ),
        "r2t": Relation(
            id="r2t", relation_type="regulates",
            arguments=("y2", "y3"), order=1, level=1, confidence=1.0
        ),
    }
)

expected = ExpectedAlignment(
    entity_mapping={"x1": "y1", "x2": "y2", "x3": "y3"},
    relation_mapping={"r1": "r1t", "r2": "r2t"},
    expected_min_score=1.0,   # 0.7 (causes~enables) + 0.6 (inhibits~regulates) = 1.3
    expected_max_order=1,
    expected_coverage=1.0,
    candidate_inferences=[],
    notes=(
        "Without fuzzy matching, NO alignment would be found (types differ). "
        "With fuzzy matching, correct alignment is found with reduced scores. "
        "Verify match_type='fuzzy' on both MHs and scores reflect compatibility values."
    )
)


def _validate_all() -> None:
    for case in (fuzzy_base, fuzzy_target):
        errors = case.validate()
        assert errors == [], f"Case '{case.name}' failed validation: {errors}"


_validate_all()
