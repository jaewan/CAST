"""Test Case 2: Water Flow / Heat Flow.

Tests larger graph structure (6 entities, 6 relations per case) and a
second-order modulation relation: the pipe/bar regulates flow rate, and
that regulation modulates the driving-force-to-flow-rate causal chain.

Reference: Gentner (1983), "Structure-Mapping: A Theoretical Framework
for Analogy", Cognitive Science 7(2):155-170.
"""

from cast_sme.representations import Case, Entity, ExpectedAlignment, Relation

water_flow_base = Case(
    name="water_flow",
    entities={
        "beaker": Entity(
            id="beaker", label="Beaker", entity_type="container",
            attributes={"role": "source"}, level=0, confidence=1.0
        ),
        "vial": Entity(
            id="vial", label="Vial", entity_type="container",
            attributes={"role": "destination"}, level=0, confidence=1.0
        ),
        "water": Entity(
            id="water", label="Water", entity_type="substance",
            attributes={}, level=0, confidence=1.0
        ),
        "pipe": Entity(
            id="pipe", label="Pipe", entity_type="conduit",
            attributes={}, level=0, confidence=1.0
        ),
        "pressure_diff": Entity(
            id="pressure_diff", label="Pressure differential",
            entity_type="gradient",
            attributes={"type": "driving_force"},
            level=0, confidence=1.0
        ),
        "flow_rate": Entity(
            id="flow_rate", label="Flow rate", entity_type="quantity",
            attributes={}, level=0, confidence=1.0
        ),
    },
    relations={
        "r1": Relation(
            id="r1", relation_type="contains",
            arguments=("beaker", "water"), order=1, level=1, confidence=1.0
        ),
        "r2": Relation(
            id="r2", relation_type="contains",
            arguments=("vial", "water"), order=1, level=1, confidence=1.0
        ),
        "r3": Relation(
            id="r3", relation_type="causes",
            arguments=("pressure_diff", "flow_rate"),
            order=1, level=1, confidence=1.0
        ),
        "r4": Relation(
            id="r4", relation_type="transforms",
            arguments=("water", "flow_rate"), order=1, level=1, confidence=1.0
        ),
        "r5": Relation(
            id="r5", relation_type="regulates",
            arguments=("pipe", "flow_rate"), order=1, level=1, confidence=1.0
        ),
        "r6": Relation(
            id="r6", relation_type="modulates",
            arguments=("r5", "r3"), order=2, level=2, confidence=1.0
        ),
    }
)

heat_flow_target = Case(
    name="heat_flow",
    entities={
        "coffee": Entity(
            id="coffee", label="Hot coffee", entity_type="container",
            attributes={"role": "source"}, level=0, confidence=1.0
        ),
        "ice_cube": Entity(
            id="ice_cube", label="Ice cube", entity_type="container",
            attributes={"role": "destination"}, level=0, confidence=1.0
        ),
        "heat": Entity(
            id="heat", label="Heat energy", entity_type="substance",
            attributes={}, level=0, confidence=1.0
        ),
        "bar": Entity(
            id="bar", label="Metal bar", entity_type="conduit",
            attributes={}, level=0, confidence=1.0
        ),
        "temp_diff": Entity(
            id="temp_diff", label="Temperature differential",
            entity_type="gradient",
            attributes={"type": "driving_force"},
            level=0, confidence=1.0
        ),
        "heat_flow_rate": Entity(
            id="heat_flow_rate", label="Heat flow rate",
            entity_type="quantity",
            attributes={}, level=0, confidence=1.0
        ),
    },
    relations={
        "r1t": Relation(
            id="r1t", relation_type="contains",
            arguments=("coffee", "heat"), order=1, level=1, confidence=1.0
        ),
        "r2t": Relation(
            id="r2t", relation_type="contains",
            arguments=("ice_cube", "heat"), order=1, level=1, confidence=1.0
        ),
        "r3t": Relation(
            id="r3t", relation_type="causes",
            arguments=("temp_diff", "heat_flow_rate"),
            order=1, level=1, confidence=1.0
        ),
        "r4t": Relation(
            id="r4t", relation_type="transforms",
            arguments=("heat", "heat_flow_rate"),
            order=1, level=1, confidence=1.0
        ),
        "r5t": Relation(
            id="r5t", relation_type="regulates",
            arguments=("bar", "heat_flow_rate"),
            order=1, level=1, confidence=1.0
        ),
        "r6t": Relation(
            id="r6t", relation_type="modulates",
            arguments=("r5t", "r3t"), order=2, level=2, confidence=1.0
        ),
    }
)

expected = ExpectedAlignment(
    entity_mapping={
        "beaker": "coffee",
        "vial": "ice_cube",
        "water": "heat",
        "pipe": "bar",
        "pressure_diff": "temp_diff",
        "flow_rate": "heat_flow_rate",
    },
    relation_mapping={
        "r1": "r1t",
        "r2": "r2t",
        "r3": "r3t",
        "r4": "r4t",
        "r5": "r5t",
        "r6": "r6t",
    },
    expected_min_score=8.0,
    expected_max_order=2,
    expected_coverage=1.0,
    candidate_inferences=[],
    notes=(
        "Richer structure than Test Case 1: 6 entities, 6 relations. "
        "Second-order modulation (r6->r6t: resistance modulates driving-force effect) "
        "must be preserved."
    )
)


def _validate_all() -> None:
    for case in (water_flow_base, heat_flow_target):
        errors = case.validate()
        assert errors == [], f"Case '{case.name}' failed validation: {errors}"


_validate_all()
