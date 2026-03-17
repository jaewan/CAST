"""Pair 2: Fire-Adapted Seed Bank ↔ Circuit Breaker Pattern.

Structural pattern: dormant reserve activated specifically by primary
system destruction, with the intact primary system suppressing activation.

Order-2 relations:
  r5: r1 triggers germination — canopy destruction is what triggers germination
      (the destruction event, not fire per se, is the activating signal)
  r6: canopy modulates r1 — intact canopy dampens wildfire's inhibitory effect
"""

from cast_sme.representations import Case, Entity, ExpectedAlignment, Relation

seed_bank_base = Case(
    name="seed_bank",
    entities={
        "canopy": Entity(
            id="canopy", label="Forest canopy", entity_type="agent",
            attributes={"role": "primary_system"}, level=0, confidence=1.0
        ),
        "seed_bank": Entity(
            id="seed_bank", label="Soil seed bank", entity_type="resource",
            attributes={"role": "dormant_reserve"}, level=0, confidence=1.0
        ),
        "wildfire": Entity(
            id="wildfire", label="Wildfire disturbance", entity_type="stimulus",
            attributes={"type": "periodic_disturbance"}, level=0, confidence=1.0
        ),
        "germination": Entity(
            id="germination", label="Seed germination", entity_type="process",
            attributes={"type": "reserve_activation"}, level=0, confidence=1.0
        ),
        "forest_recovery": Entity(
            id="forest_recovery", label="Forest recovery", entity_type="quantity",
            attributes={"type": "restored_function"}, level=0, confidence=1.0
        ),
    },
    relations={
        "r1": Relation(
            id="r1", relation_type="inhibits",
            arguments=("wildfire", "canopy"),
            order=1, level=1, confidence=1.0
        ),
        "r2": Relation(
            id="r2", relation_type="enables",
            arguments=("seed_bank", "germination"),
            order=1, level=1, confidence=1.0
        ),
        "r3": Relation(
            id="r3", relation_type="causes",
            arguments=("germination", "forest_recovery"),
            order=1, level=1, confidence=1.0
        ),
        "r4": Relation(
            id="r4", relation_type="enables",
            arguments=("forest_recovery", "canopy"),
            order=1, level=1, confidence=1.0
        ),
        "r5": Relation(
            id="r5", relation_type="triggers",
            arguments=("r1", "germination"),
            order=2, level=2, confidence=1.0
        ),
        "r6": Relation(
            id="r6", relation_type="modulates",
            arguments=("canopy", "r1"),
            order=2, level=2, confidence=1.0
        ),
    }
)

circuit_breaker_target = Case(
    name="circuit_breaker",
    entities={
        "primary_service": Entity(
            id="primary_service", label="Primary service", entity_type="agent",
            attributes={"role": "primary_system"}, level=0, confidence=1.0
        ),
        "fallback_handler": Entity(
            id="fallback_handler", label="Fallback handler", entity_type="resource",
            attributes={"role": "dormant_reserve"}, level=0, confidence=1.0
        ),
        "failure_cascade": Entity(
            id="failure_cascade", label="Failure cascade", entity_type="stimulus",
            attributes={"type": "repeated_errors"}, level=0, confidence=1.0
        ),
        "circuit_open": Entity(
            id="circuit_open", label="Circuit open state", entity_type="process",
            attributes={"type": "breaker_activation"}, level=0, confidence=1.0
        ),
        "service_recovery": Entity(
            id="service_recovery", label="Service recovery", entity_type="quantity",
            attributes={"type": "restored_function"}, level=0, confidence=1.0
        ),
    },
    relations={
        "r1t": Relation(
            id="r1t", relation_type="inhibits",
            arguments=("failure_cascade", "primary_service"),
            order=1, level=1, confidence=1.0
        ),
        "r2t": Relation(
            id="r2t", relation_type="enables",
            arguments=("fallback_handler", "circuit_open"),
            order=1, level=1, confidence=1.0
        ),
        "r3t": Relation(
            id="r3t", relation_type="causes",
            arguments=("circuit_open", "service_recovery"),
            order=1, level=1, confidence=1.0
        ),
        "r4t": Relation(
            id="r4t", relation_type="enables",
            arguments=("service_recovery", "primary_service"),
            order=1, level=1, confidence=1.0
        ),
        "r5t": Relation(
            id="r5t", relation_type="triggers",
            arguments=("r1t", "circuit_open"),
            order=2, level=2, confidence=1.0
        ),
        "r6t": Relation(
            id="r6t", relation_type="modulates",
            arguments=("primary_service", "r1t"),
            order=2, level=2, confidence=1.0
        ),
    }
)

expected = ExpectedAlignment(
    entity_mapping={
        "canopy":           "primary_service",
        "seed_bank":        "fallback_handler",
        "wildfire":         "failure_cascade",
        "germination":      "circuit_open",
        "forest_recovery":  "service_recovery",
    },
    relation_mapping={
        "r1": "r1t", "r2": "r2t", "r3": "r3t",
        "r4": "r4t", "r5": "r5t", "r6": "r6t",
    },
    expected_min_score=8.0,
    expected_max_order=2,
    expected_coverage=1.0,
    candidate_inferences=[],
    notes=(
        "Reserve activated by primary system failure. "
        "r5 (r1 triggers germination) encodes that the destruction event itself "
        "is the activation signal — not fire in general but canopy loss specifically. "
        "r6 (canopy modulates r1) encodes that an intact primary system suppresses "
        "its own failure event."
    )
)


def _validate_all() -> None:
    for case in (seed_bank_base, circuit_breaker_target):
        errors = case.validate()
        assert errors == [], f"Case '{case.name}' failed validation: {errors}"


_validate_all()
