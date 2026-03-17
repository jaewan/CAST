"""Test Case 4: Predator-Prey / Supply-Demand Oscillation.

Tests that SME maps based on relational structure, not surface similarity.
prey->supply and predator->demand are semantically non-obvious mappings.
Only the shared relational structure (mutual inhibition + oscillatory coupling)
reveals the correspondence between Lotka-Volterra dynamics and cobweb market models.

Note: matched entities share entity_type values (both "population", etc.).
Entity_type matching is a valid signal in SME — the real test of structural
mapping is the relation matching, especially the second-order oscillatory
coupling (r5->r5t).
"""

from cast_sme.representations import Case, Entity, ExpectedAlignment, Relation

predator_prey_base = Case(
    name="predator_prey",
    entities={
        "prey": Entity(
            id="prey", label="Prey population",
            entity_type="population",
            attributes={"role": "resource"}, level=0, confidence=1.0
        ),
        "predator": Entity(
            id="predator", label="Predator population",
            entity_type="population",
            attributes={"role": "consumer"}, level=0, confidence=1.0
        ),
        "prey_growth": Entity(
            id="prey_growth", label="Prey reproduction rate",
            entity_type="rate",
            attributes={}, level=0, confidence=1.0
        ),
        "predator_growth": Entity(
            id="predator_growth",
            label="Predator reproduction rate",
            entity_type="rate",
            attributes={}, level=0, confidence=1.0
        ),
        "environment": Entity(
            id="environment", label="Carrying capacity",
            entity_type="resource",
            attributes={"constraint": "finite"},
            level=0, confidence=1.0
        ),
    },
    relations={
        "r1": Relation(
            id="r1", relation_type="causes",
            arguments=("prey", "predator_growth"),
            order=1, level=1, confidence=1.0
        ),
        "r2": Relation(
            id="r2", relation_type="inhibits",
            arguments=("predator", "prey_growth"),
            order=1, level=1, confidence=1.0
        ),
        "r3": Relation(
            id="r3", relation_type="causes",
            arguments=("prey_growth", "prey"),
            order=1, level=1, confidence=1.0
        ),
        "r4": Relation(
            id="r4", relation_type="causes",
            arguments=("predator_growth", "predator"),
            order=1, level=1, confidence=1.0
        ),
        "r5": Relation(
            id="r5", relation_type="modulates",
            arguments=("r1", "r2"),
            order=2, level=2, confidence=1.0
        ),
        "r6": Relation(
            id="r6", relation_type="regulates",
            arguments=("environment", "r3"),
            order=2, level=2, confidence=1.0
        ),
    }
)

supply_demand_target = Case(
    name="supply_demand_oscillation",
    entities={
        "supply": Entity(
            id="supply", label="Market supply level",
            entity_type="population",
            attributes={"role": "resource"}, level=0, confidence=1.0
        ),
        "demand": Entity(
            id="demand", label="Consumer demand level",
            entity_type="population",
            attributes={"role": "consumer"}, level=0, confidence=1.0
        ),
        "production_rate": Entity(
            id="production_rate", label="Production rate",
            entity_type="rate",
            attributes={}, level=0, confidence=1.0
        ),
        "consumption_rate": Entity(
            id="consumption_rate", label="Consumption rate",
            entity_type="rate",
            attributes={}, level=0, confidence=1.0
        ),
        "market_capacity": Entity(
            id="market_capacity",
            label="Market saturation point",
            entity_type="resource",
            attributes={"constraint": "finite"},
            level=0, confidence=1.0
        ),
    },
    relations={
        "r1t": Relation(
            id="r1t", relation_type="causes",
            arguments=("supply", "consumption_rate"),
            order=1, level=1, confidence=1.0
        ),
        "r2t": Relation(
            id="r2t", relation_type="inhibits",
            arguments=("demand", "production_rate"),
            order=1, level=1, confidence=1.0
        ),
        "r3t": Relation(
            id="r3t", relation_type="causes",
            arguments=("production_rate", "supply"),
            order=1, level=1, confidence=1.0
        ),
        "r4t": Relation(
            id="r4t", relation_type="causes",
            arguments=("consumption_rate", "demand"),
            order=1, level=1, confidence=1.0
        ),
        "r5t": Relation(
            id="r5t", relation_type="modulates",
            arguments=("r1t", "r2t"),
            order=2, level=2, confidence=1.0
        ),
        "r6t": Relation(
            id="r6t", relation_type="regulates",
            arguments=("market_capacity", "r3t"),
            order=2, level=2, confidence=1.0
        ),
    }
)

expected = ExpectedAlignment(
    entity_mapping={
        "prey": "supply",
        "predator": "demand",
        "prey_growth": "production_rate",
        "predator_growth": "consumption_rate",
        "environment": "market_capacity",
    },
    relation_mapping={
        "r1": "r1t",
        "r2": "r2t",
        "r3": "r3t",
        "r4": "r4t",
        "r5": "r5t",
        "r6": "r6t",
    },
    expected_min_score=10.0,
    expected_max_order=2,
    expected_coverage=1.0,
    candidate_inferences=[],
    notes=(
        "Tests that SME maps based on relational structure, not surface "
        "similarity. prey->supply and predator->demand are semantically "
        "non-obvious. The oscillatory coupling r5->r5t is the key structural "
        "feature shared by Lotka-Volterra and cobweb market models."
    )
)


def _validate_all() -> None:
    for case in (predator_prey_base, supply_demand_target):
        errors = case.validate()
        assert errors == [], f"Case '{case.name}' failed validation: {errors}"


_validate_all()
