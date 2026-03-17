"""Pair 9: Phage-Bacteria Red Queen ↔ Adversarial ML Arms Race.

Structural pattern: escalating mutual adaptation where each party's
improvement becomes the other's selection pressure; the defense
response modulates the coevolutionary rate.

Order-2 relation:
  r6: r2 modulates r4 — the defense/update response is what creates
      the selection pressure that drives counter-adaptation
"""

from cast_sme.representations import Case, Entity, ExpectedAlignment, Relation

phage_bacteria_base = Case(
    name="phage_bacteria_coevolution",
    entities={
        "phage_population": Entity(
            id="phage_population", label="Phage population", entity_type="agent",
            attributes={"role": "attacker"}, level=0, confidence=1.0
        ),
        "bacterial_population": Entity(
            id="bacterial_population", label="Bacterial population", entity_type="agent",
            attributes={"role": "defender"}, level=0, confidence=1.0
        ),
        "infection_pressure": Entity(
            id="infection_pressure", label="Infection pressure", entity_type="quantity",
            attributes={"type": "attack_success_rate"}, level=0, confidence=1.0
        ),
        "resistance_mutation": Entity(
            id="resistance_mutation", label="Resistance mutation", entity_type="process",
            attributes={"type": "defensive_adaptation"}, level=0, confidence=1.0
        ),
        "coevolutionary_rate": Entity(
            id="coevolutionary_rate", label="Coevolutionary rate", entity_type="quantity",
            attributes={"type": "arms_race_speed"}, level=0, confidence=1.0
        ),
    },
    relations={
        "r1": Relation(
            id="r1", relation_type="causes",
            arguments=("phage_population", "infection_pressure"),
            order=1, level=1, confidence=1.0
        ),
        "r2": Relation(
            id="r2", relation_type="triggers",
            arguments=("infection_pressure", "resistance_mutation"),
            order=1, level=1, confidence=1.0
        ),
        "r3": Relation(
            id="r3", relation_type="inhibits",
            arguments=("resistance_mutation", "infection_pressure"),
            order=1, level=1, confidence=1.0
        ),
        "r4": Relation(
            id="r4", relation_type="causes",
            arguments=("resistance_mutation", "coevolutionary_rate"),
            order=1, level=1, confidence=1.0
        ),
        "r5": Relation(
            id="r5", relation_type="inhibits",
            arguments=("infection_pressure", "bacterial_population"),
            order=1, level=1, confidence=1.0
        ),
        "r6": Relation(
            id="r6", relation_type="modulates",
            arguments=("r2", "r4"),
            order=2, level=2, confidence=1.0
        ),
    }
)

adversarial_ml_target = Case(
    name="adversarial_ml_arms_race",
    entities={
        "attack_methods": Entity(
            id="attack_methods", label="Attack methods", entity_type="agent",
            attributes={"role": "attacker"}, level=0, confidence=1.0
        ),
        "defense_models": Entity(
            id="defense_models", label="Defense models", entity_type="agent",
            attributes={"role": "defender"}, level=0, confidence=1.0
        ),
        "attack_success_rate": Entity(
            id="attack_success_rate", label="Attack success rate", entity_type="quantity",
            attributes={"type": "attack_effectiveness"}, level=0, confidence=1.0
        ),
        "defense_update": Entity(
            id="defense_update", label="Defense update", entity_type="process",
            attributes={"type": "model_hardening"}, level=0, confidence=1.0
        ),
        "arms_race_velocity": Entity(
            id="arms_race_velocity", label="Arms race velocity", entity_type="quantity",
            attributes={"type": "iteration_speed"}, level=0, confidence=1.0
        ),
    },
    relations={
        "r1t": Relation(
            id="r1t", relation_type="causes",
            arguments=("attack_methods", "attack_success_rate"),
            order=1, level=1, confidence=1.0
        ),
        "r2t": Relation(
            id="r2t", relation_type="triggers",
            arguments=("attack_success_rate", "defense_update"),
            order=1, level=1, confidence=1.0
        ),
        "r3t": Relation(
            id="r3t", relation_type="inhibits",
            arguments=("defense_update", "attack_success_rate"),
            order=1, level=1, confidence=1.0
        ),
        "r4t": Relation(
            id="r4t", relation_type="causes",
            arguments=("defense_update", "arms_race_velocity"),
            order=1, level=1, confidence=1.0
        ),
        "r5t": Relation(
            id="r5t", relation_type="inhibits",
            arguments=("attack_success_rate", "defense_models"),
            order=1, level=1, confidence=1.0
        ),
        "r6t": Relation(
            id="r6t", relation_type="modulates",
            arguments=("r2t", "r4t"),
            order=2, level=2, confidence=1.0
        ),
    }
)

expected = ExpectedAlignment(
    entity_mapping={
        "phage_population":    "attack_methods",
        "bacterial_population": "defense_models",
        "infection_pressure":  "attack_success_rate",
        "resistance_mutation": "defense_update",
        "coevolutionary_rate": "arms_race_velocity",
    },
    relation_mapping={
        "r1": "r1t", "r2": "r2t", "r3": "r3t",
        "r4": "r4t", "r5": "r5t", "r6": "r6t",
    },
    expected_min_score=6.0,
    expected_max_order=2,
    expected_coverage=1.0,
    candidate_inferences=[],
    notes=(
        "Escalating mutual adaptation arms race. "
        "r6 (r2 modulates r4) is the key: the defense-triggering relationship "
        "is what determines the rate of counter-adaptation, capturing that "
        "defenses are what drives the evolutionary arms race."
    )
)


def _validate_all() -> None:
    for case in (phage_bacteria_base, adversarial_ml_target):
        errors = case.validate()
        assert errors == [], f"Case '{case.name}' failed validation: {errors}"


_validate_all()
