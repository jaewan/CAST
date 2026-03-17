"""Test Case 9: False Positive Rejection (Synthetic).

Verifies that SME does NOT produce a high-scoring alignment when two domains
share surface features (same entity types, similar relation types) but have
structurally incompatible dynamics.

Base: Negative feedback loop — A causes B, B causes C, C inhibits A.
Target: Positive amplification cascade — X causes Y, Y causes Z, Z enables X.

Both are 3-entity cycles. Both have a second-order modulation relation.
But "inhibits" and "enables" have compatibility 0.0 in COMPATIBILITY_MATRIX
(inhibition is the OPPOSITE of enablement). This means:
  - r3 (inhibits) cannot match r3t (enables) → score = 0.0
  - r4 (modulates(r3,r1)) cannot match r4t (modulates(r3t,r1t)) because
    the required first-order mapping r3->r3t has score 0.0 and does not
    exist in the MH pool

Maximum achievable alignment: r1->r1t, r2->r2t (2/4 = 0.5 coverage).
0.5 < 0.6 minimum threshold → SME must return EMPTY mappings list.

This test validates that SME does not hallucinate structural correspondences
where the key structural feature (feedback polarity) differs — the most
important false-positive guard in CAST.
"""

from cast_sme.representations import Case, Entity, ExpectedAlignment, Relation

false_pos_base = Case(
    name="negative_feedback",
    entities={
        "sensor": Entity(
            id="sensor", label="Sensor", entity_type="agent",
            attributes={"role": "detector"}, level=0, confidence=1.0
        ),
        "controller": Entity(
            id="controller", label="Controller",
            entity_type="agent",
            attributes={"role": "regulator"},
            level=0, confidence=1.0
        ),
        "error": Entity(
            id="error", label="Error signal", entity_type="signal",
            attributes={"role": "target"}, level=0, confidence=1.0
        ),
    },
    relations={
        "r1": Relation(
            id="r1", relation_type="causes",
            arguments=("sensor", "controller"),
            order=1, level=1, confidence=1.0
        ),
        "r2": Relation(
            id="r2", relation_type="causes",
            arguments=("controller", "error"),
            order=1, level=1, confidence=1.0
        ),
        "r3": Relation(
            id="r3", relation_type="inhibits",
            arguments=("error", "sensor"),
            order=1, level=1, confidence=1.0
        ),
        "r4": Relation(
            id="r4", relation_type="modulates",
            arguments=("r3", "r1"),
            order=2, level=2, confidence=1.0
        ),
    }
)

false_pos_target = Case(
    name="positive_cascade",
    entities={
        "initiator": Entity(
            id="initiator", label="Initiator",
            entity_type="agent",
            attributes={"role": "detector"},
            level=0, confidence=1.0
        ),
        "amplifier": Entity(
            id="amplifier", label="Amplifier",
            entity_type="agent",
            attributes={"role": "regulator"},
            level=0, confidence=1.0
        ),
        "output": Entity(
            id="output", label="Amplified output",
            entity_type="signal",
            attributes={"role": "target"},
            level=0, confidence=1.0
        ),
    },
    relations={
        "r1t": Relation(
            id="r1t", relation_type="causes",
            arguments=("initiator", "amplifier"),
            order=1, level=1, confidence=1.0
        ),
        "r2t": Relation(
            id="r2t", relation_type="causes",
            arguments=("amplifier", "output"),
            order=1, level=1, confidence=1.0
        ),
        "r3t": Relation(
            id="r3t", relation_type="enables",
            arguments=("output", "initiator"),
            order=1, level=1, confidence=1.0
        ),
        "r4t": Relation(
            id="r4t", relation_type="modulates",
            arguments=("r3t", "r1t"),
            order=2, level=2, confidence=1.0
        ),
    }
)

expected = ExpectedAlignment(
    entity_mapping={},       # No valid mapping expected
    relation_mapping={},     # No valid mapping expected
    expected_min_score=0.0,  # No mapping should pass coverage threshold
    expected_max_order=0,
    expected_coverage=0.0,
    candidate_inferences=[],
    notes=(
        "FALSE POSITIVE test. Domains share entity types (agent, agent, "
        "signal) and have similar topology (3-entity cycle with "
        "second-order modulation). But r3 (inhibits) cannot match r3t "
        "(enables) — compatibility is 0.0. This means the second-order "
        "match r4->r4t is also invalid (it depends on r3->r3t). "
        "Maximum achievable alignment: r1->r1t, r2->r2t (2/4 = 0.5 "
        "coverage, below 0.6 threshold). SME should return EMPTY "
        "mappings list. This validates that SME does not hallucinate "
        "structural correspondences where the key structural feature "
        "(feedback polarity) differs."
    )
)


def _validate_all() -> None:
    for case in (false_pos_base, false_pos_target):
        errors = case.validate()
        assert errors == [], f"Case '{case.name}' failed validation: {errors}"


_validate_all()
