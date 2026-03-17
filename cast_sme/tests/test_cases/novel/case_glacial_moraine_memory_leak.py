"""Pair 10: Glacial Moraine Damming ↔ Memory Leak Accumulation.

Structural pattern: gradual accumulation blocks flow until catastrophic
release; the accumulation rate modulates when the threshold is crossed.

Order-2 relation:
  r5: r1 modulates r3 — the deposition/allocation rate determines dam
      strength / how quickly the threshold is approached
"""

from cast_sme.representations import Case, Entity, ExpectedAlignment, Relation

glacial_moraine_base = Case(
    name="glacial_moraine",
    entities={
        "glacial_advance": Entity(
            id="glacial_advance", label="Glacial advance", entity_type="process",
            attributes={"type": "debris_deposition"}, level=0, confidence=1.0
        ),
        "moraine_deposit": Entity(
            id="moraine_deposit", label="Moraine deposit", entity_type="collection",
            attributes={"type": "accumulated_debris"}, level=0, confidence=1.0
        ),
        "meltwater_lake": Entity(
            id="meltwater_lake", label="Meltwater lake", entity_type="quantity",
            attributes={"type": "impounded_water"}, level=0, confidence=1.0
        ),
        "dam_breach": Entity(
            id="dam_breach", label="Dam breach", entity_type="process",
            attributes={"type": "catastrophic_failure"}, level=0, confidence=1.0
        ),
        "outburst_flood": Entity(
            id="outburst_flood", label="Outburst flood", entity_type="outcome",
            attributes={"type": "sudden_release"}, level=0, confidence=1.0
        ),
    },
    relations={
        "r1": Relation(
            id="r1", relation_type="causes",
            arguments=("glacial_advance", "moraine_deposit"),
            order=1, level=1, confidence=1.0
        ),
        "r2": Relation(
            id="r2", relation_type="causes",
            arguments=("moraine_deposit", "meltwater_lake"),
            order=1, level=1, confidence=1.0
        ),
        "r3": Relation(
            id="r3", relation_type="triggers",
            arguments=("meltwater_lake", "dam_breach"),
            order=1, level=1, confidence=1.0
        ),
        "r4": Relation(
            id="r4", relation_type="causes",
            arguments=("dam_breach", "outburst_flood"),
            order=1, level=1, confidence=1.0
        ),
        "r5": Relation(
            id="r5", relation_type="modulates",
            arguments=("r1", "r3"),
            order=2, level=2, confidence=1.0
        ),
    }
)

memory_leak_target = Case(
    name="memory_leak",
    entities={
        "allocation_pattern": Entity(
            id="allocation_pattern", label="Allocation pattern", entity_type="process",
            attributes={"type": "repeated_allocation"}, level=0, confidence=1.0
        ),
        "leaked_objects": Entity(
            id="leaked_objects", label="Leaked objects", entity_type="collection",
            attributes={"type": "unfreed_memory"}, level=0, confidence=1.0
        ),
        "memory_pressure": Entity(
            id="memory_pressure", label="Memory pressure", entity_type="quantity",
            attributes={"type": "available_memory_shrinking"}, level=0, confidence=1.0
        ),
        "oom_kill": Entity(
            id="oom_kill", label="OOM kill", entity_type="process",
            attributes={"type": "process_termination"}, level=0, confidence=1.0
        ),
        "service_crash": Entity(
            id="service_crash", label="Service crash", entity_type="outcome",
            attributes={"type": "application_failure"}, level=0, confidence=1.0
        ),
    },
    relations={
        "r1t": Relation(
            id="r1t", relation_type="causes",
            arguments=("allocation_pattern", "leaked_objects"),
            order=1, level=1, confidence=1.0
        ),
        "r2t": Relation(
            id="r2t", relation_type="causes",
            arguments=("leaked_objects", "memory_pressure"),
            order=1, level=1, confidence=1.0
        ),
        "r3t": Relation(
            id="r3t", relation_type="triggers",
            arguments=("memory_pressure", "oom_kill"),
            order=1, level=1, confidence=1.0
        ),
        "r4t": Relation(
            id="r4t", relation_type="causes",
            arguments=("oom_kill", "service_crash"),
            order=1, level=1, confidence=1.0
        ),
        "r5t": Relation(
            id="r5t", relation_type="modulates",
            arguments=("r1t", "r3t"),
            order=2, level=2, confidence=1.0
        ),
    }
)

expected = ExpectedAlignment(
    entity_mapping={
        "glacial_advance":  "allocation_pattern",
        "moraine_deposit":  "leaked_objects",
        "meltwater_lake":   "memory_pressure",
        "dam_breach":       "oom_kill",
        "outburst_flood":   "service_crash",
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
        "Gradual accumulation → threshold breach → catastrophic release. "
        "r5 (r1 modulates r3) captures that the accumulation rate determines "
        "dam strength / how quickly the breach threshold is approached."
    )
)


def _validate_all() -> None:
    for case in (glacial_moraine_base, memory_leak_target):
        errors = case.validate()
        assert errors == [], f"Case '{case.name}' failed validation: {errors}"


_validate_all()
