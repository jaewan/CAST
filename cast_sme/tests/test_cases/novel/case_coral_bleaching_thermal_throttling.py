"""Pair 1: Coral Bleaching ↔ Semiconductor Thermal Throttling.

Structural pattern: stress-induced protective degradation with positive
feedback toward collapse. A stressor triggers a protective response that
undermines the resource enabling system health; meanwhile system health
feeds back to amplify the stressor's effect.

Order-2 relations:
  r5: r2 modulates r3 — symbiont loss undermines the energy-supply relationship
  r6: reef_health regulates r1 — weakened reef is more susceptible to thermal stress
"""

from cast_sme.representations import Case, Entity, ExpectedAlignment, Relation

coral_bleaching_base = Case(
    name="coral_bleaching",
    entities={
        "coral_host": Entity(
            id="coral_host", label="Coral host organism", entity_type="agent",
            attributes={"role": "structural_host"}, level=0, confidence=1.0
        ),
        "zooxanthellae": Entity(
            id="zooxanthellae", label="Zooxanthellae symbionts", entity_type="agent",
            attributes={"role": "energy_provider"}, level=0, confidence=1.0
        ),
        "thermal_stress": Entity(
            id="thermal_stress", label="Thermal stress", entity_type="stimulus",
            attributes={"type": "temperature_excess"}, level=0, confidence=1.0
        ),
        "bleaching_response": Entity(
            id="bleaching_response", label="Bleaching response", entity_type="process",
            attributes={"type": "symbiont_expulsion"}, level=0, confidence=1.0
        ),
        "reef_health": Entity(
            id="reef_health", label="Reef ecosystem health", entity_type="quantity",
            attributes={"type": "overall_function"}, level=0, confidence=1.0
        ),
    },
    relations={
        "r1": Relation(
            id="r1", relation_type="triggers",
            arguments=("thermal_stress", "bleaching_response"),
            order=1, level=1, confidence=1.0
        ),
        "r2": Relation(
            id="r2", relation_type="inhibits",
            arguments=("bleaching_response", "zooxanthellae"),
            order=1, level=1, confidence=1.0
        ),
        "r3": Relation(
            id="r3", relation_type="enables",
            arguments=("zooxanthellae", "reef_health"),
            order=1, level=1, confidence=1.0
        ),
        "r4": Relation(
            id="r4", relation_type="depends_on",
            arguments=("reef_health", "coral_host"),
            order=1, level=1, confidence=1.0
        ),
        "r5": Relation(
            id="r5", relation_type="modulates",
            arguments=("r2", "r3"),
            order=2, level=2, confidence=1.0
        ),
        "r6": Relation(
            id="r6", relation_type="regulates",
            arguments=("reef_health", "r1"),
            order=2, level=2, confidence=1.0
        ),
    }
)

thermal_throttling_target = Case(
    name="thermal_throttling",
    entities={
        "processor": Entity(
            id="processor", label="Processor", entity_type="agent",
            attributes={"role": "compute_host"}, level=0, confidence=1.0
        ),
        "clock_speed": Entity(
            id="clock_speed", label="Clock speed", entity_type="agent",
            attributes={"role": "performance_provider"}, level=0, confidence=1.0
        ),
        "thermal_load": Entity(
            id="thermal_load", label="Thermal load", entity_type="stimulus",
            attributes={"type": "temperature_excess"}, level=0, confidence=1.0
        ),
        "throttle_response": Entity(
            id="throttle_response", label="Throttle response", entity_type="process",
            attributes={"type": "frequency_reduction"}, level=0, confidence=1.0
        ),
        "system_performance": Entity(
            id="system_performance", label="System performance", entity_type="quantity",
            attributes={"type": "computational_throughput"}, level=0, confidence=1.0
        ),
    },
    relations={
        "r1t": Relation(
            id="r1t", relation_type="triggers",
            arguments=("thermal_load", "throttle_response"),
            order=1, level=1, confidence=1.0
        ),
        "r2t": Relation(
            id="r2t", relation_type="inhibits",
            arguments=("throttle_response", "clock_speed"),
            order=1, level=1, confidence=1.0
        ),
        "r3t": Relation(
            id="r3t", relation_type="enables",
            arguments=("clock_speed", "system_performance"),
            order=1, level=1, confidence=1.0
        ),
        "r4t": Relation(
            id="r4t", relation_type="depends_on",
            arguments=("system_performance", "processor"),
            order=1, level=1, confidence=1.0
        ),
        "r5t": Relation(
            id="r5t", relation_type="modulates",
            arguments=("r2t", "r3t"),
            order=2, level=2, confidence=1.0
        ),
        "r6t": Relation(
            id="r6t", relation_type="regulates",
            arguments=("system_performance", "r1t"),
            order=2, level=2, confidence=1.0
        ),
    }
)

expected = ExpectedAlignment(
    entity_mapping={
        "coral_host":        "processor",
        "zooxanthellae":     "clock_speed",
        "thermal_stress":    "thermal_load",
        "bleaching_response": "throttle_response",
        "reef_health":       "system_performance",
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
        "Stress-induced degradation with positive feedback. "
        "r5 (r2 modulates r3) captures how the protective response undermines "
        "the resource that maintains health. r6 (reef_health regulates r1) "
        "captures how weakened health amplifies further stress response."
    )
)


def _validate_all() -> None:
    for case in (coral_bleaching_base, thermal_throttling_target):
        errors = case.validate()
        assert errors == [], f"Case '{case.name}' failed validation: {errors}"


_validate_all()
