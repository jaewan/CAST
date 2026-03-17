"""Pair 4: Mangrove Hydraulic Redistribution ↔ RAID Stripe Reconstruction.

Structural pattern: healthy nodes in a network redistribute resources to
a damaged node; network infrastructure constrains how effectively the
redistribution reaches the damaged node.

Order-2 relation:
  r5: r3 modulates r1 — network capacity constrains how effectively
      healthy nodes can supply the damaged one
"""

from cast_sme.representations import Case, Entity, ExpectedAlignment, Relation

mangrove_base = Case(
    name="mangrove_hydraulic",
    entities={
        "healthy_trees": Entity(
            id="healthy_trees", label="Healthy mangrove trees", entity_type="agent",
            attributes={"role": "source"}, level=0, confidence=1.0
        ),
        "stressed_tree": Entity(
            id="stressed_tree", label="Drought-stressed tree", entity_type="agent",
            attributes={"role": "damaged_node"}, level=0, confidence=1.0
        ),
        "root_network": Entity(
            id="root_network", label="Interconnected root network", entity_type="resource",
            attributes={"type": "redistribution_medium"}, level=0, confidence=1.0
        ),
        "water_redistribution": Entity(
            id="water_redistribution", label="Water redistribution", entity_type="process",
            attributes={"type": "passive_hydraulic_flow"}, level=0, confidence=1.0
        ),
        "stand_survival": Entity(
            id="stand_survival", label="Stand survival", entity_type="quantity",
            attributes={"type": "forest_viability"}, level=0, confidence=1.0
        ),
    },
    relations={
        "r1": Relation(
            id="r1", relation_type="causes",
            arguments=("healthy_trees", "water_redistribution"),
            order=1, level=1, confidence=1.0
        ),
        "r2": Relation(
            id="r2", relation_type="enables",
            arguments=("water_redistribution", "stressed_tree"),
            order=1, level=1, confidence=1.0
        ),
        "r3": Relation(
            id="r3", relation_type="regulates",
            arguments=("root_network", "water_redistribution"),
            order=1, level=1, confidence=1.0
        ),
        "r4": Relation(
            id="r4", relation_type="depends_on",
            arguments=("stand_survival", "stressed_tree"),
            order=1, level=1, confidence=1.0
        ),
        "r5": Relation(
            id="r5", relation_type="modulates",
            arguments=("r3", "r1"),
            order=2, level=2, confidence=1.0
        ),
    }
)

raid_target = Case(
    name="raid_reconstruction",
    entities={
        "surviving_disks": Entity(
            id="surviving_disks", label="Surviving disks", entity_type="agent",
            attributes={"role": "source"}, level=0, confidence=1.0
        ),
        "failed_disk": Entity(
            id="failed_disk", label="Failed disk", entity_type="agent",
            attributes={"role": "damaged_node"}, level=0, confidence=1.0
        ),
        "raid_controller": Entity(
            id="raid_controller", label="RAID controller", entity_type="resource",
            attributes={"type": "redistribution_medium"}, level=0, confidence=1.0
        ),
        "stripe_reconstruction": Entity(
            id="stripe_reconstruction", label="Stripe reconstruction", entity_type="process",
            attributes={"type": "parity_rebuild"}, level=0, confidence=1.0
        ),
        "array_integrity": Entity(
            id="array_integrity", label="Array integrity", entity_type="quantity",
            attributes={"type": "raid_health"}, level=0, confidence=1.0
        ),
    },
    relations={
        "r1t": Relation(
            id="r1t", relation_type="causes",
            arguments=("surviving_disks", "stripe_reconstruction"),
            order=1, level=1, confidence=1.0
        ),
        "r2t": Relation(
            id="r2t", relation_type="enables",
            arguments=("stripe_reconstruction", "failed_disk"),
            order=1, level=1, confidence=1.0
        ),
        "r3t": Relation(
            id="r3t", relation_type="regulates",
            arguments=("raid_controller", "stripe_reconstruction"),
            order=1, level=1, confidence=1.0
        ),
        "r4t": Relation(
            id="r4t", relation_type="depends_on",
            arguments=("array_integrity", "failed_disk"),
            order=1, level=1, confidence=1.0
        ),
        "r5t": Relation(
            id="r5t", relation_type="modulates",
            arguments=("r3t", "r1t"),
            order=2, level=2, confidence=1.0
        ),
    }
)

expected = ExpectedAlignment(
    entity_mapping={
        "healthy_trees":       "surviving_disks",
        "stressed_tree":       "failed_disk",
        "root_network":        "raid_controller",
        "water_redistribution": "stripe_reconstruction",
        "stand_survival":      "array_integrity",
    },
    relation_mapping={
        "r1": "r1t", "r2": "r2t", "r3": "r3t",
        "r4": "r4t", "r5": "r5t",
    },
    expected_min_score=5.0,
    expected_max_order=2,
    expected_coverage=1.0,
    candidate_inferences=[],
    notes=(
        "Network redistribution to damaged node, constrained by infrastructure. "
        "r5 (r3 modulates r1) captures that the network's regulatory capacity "
        "constrains how effectively sources can supply the damaged node."
    )
)


def _validate_all() -> None:
    for case in (mangrove_base, raid_target):
        errors = case.validate()
        assert errors == [], f"Case '{case.name}' failed validation: {errors}"


_validate_all()
