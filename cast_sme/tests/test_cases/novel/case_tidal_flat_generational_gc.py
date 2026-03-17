"""Pair 3: Tidal Flat Sedimentation ↔ Generational Garbage Collection.

Structural pattern: periodic disturbance classifies items by persistence,
promoting survivors to a more stable tier. The disturbance determines
which items survive long enough to be promoted.

Order-2 relation:
  r5: r2 modulates r3 — the tidal/GC cycle is what determines which items
      persist long enough to qualify for promotion
"""

from cast_sme.representations import Case, Entity, ExpectedAlignment, Relation

tidal_flat_base = Case(
    name="tidal_flat",
    entities={
        "sediment_input": Entity(
            id="sediment_input", label="Sediment input", entity_type="stimulus",
            attributes={"type": "new_particles"}, level=0, confidence=1.0
        ),
        "surface_layer": Entity(
            id="surface_layer", label="Surface sediment layer", entity_type="collection",
            attributes={"stability": "low"}, level=0, confidence=1.0
        ),
        "deep_layer": Entity(
            id="deep_layer", label="Deep sediment layer", entity_type="collection",
            attributes={"stability": "high"}, level=0, confidence=1.0
        ),
        "tidal_cycle": Entity(
            id="tidal_cycle", label="Tidal cycle", entity_type="process",
            attributes={"type": "periodic_reworking"}, level=0, confidence=1.0
        ),
        "grain_persistence": Entity(
            id="grain_persistence", label="Grain persistence", entity_type="quantity",
            attributes={"type": "survival_duration"}, level=0, confidence=1.0
        ),
    },
    relations={
        "r1": Relation(
            id="r1", relation_type="causes",
            arguments=("sediment_input", "surface_layer"),
            order=1, level=1, confidence=1.0
        ),
        "r2": Relation(
            id="r2", relation_type="transforms",
            arguments=("tidal_cycle", "surface_layer"),
            order=1, level=1, confidence=1.0
        ),
        "r3": Relation(
            id="r3", relation_type="enables",
            arguments=("grain_persistence", "deep_layer"),
            order=1, level=1, confidence=1.0
        ),
        "r4": Relation(
            id="r4", relation_type="inhibits",
            arguments=("deep_layer", "tidal_cycle"),
            order=1, level=1, confidence=1.0
        ),
        "r5": Relation(
            id="r5", relation_type="modulates",
            arguments=("r2", "r3"),
            order=2, level=2, confidence=1.0
        ),
    }
)

generational_gc_target = Case(
    name="generational_gc",
    entities={
        "new_allocations": Entity(
            id="new_allocations", label="New object allocations", entity_type="stimulus",
            attributes={"type": "new_objects"}, level=0, confidence=1.0
        ),
        "young_generation": Entity(
            id="young_generation", label="Young generation heap", entity_type="collection",
            attributes={"stability": "low"}, level=0, confidence=1.0
        ),
        "old_generation": Entity(
            id="old_generation", label="Old generation heap", entity_type="collection",
            attributes={"stability": "high"}, level=0, confidence=1.0
        ),
        "gc_cycle": Entity(
            id="gc_cycle", label="GC collection cycle", entity_type="process",
            attributes={"type": "periodic_sweep"}, level=0, confidence=1.0
        ),
        "object_survival_count": Entity(
            id="object_survival_count", label="Object survival count",
            entity_type="quantity",
            attributes={"type": "survival_duration"}, level=0, confidence=1.0
        ),
    },
    relations={
        "r1t": Relation(
            id="r1t", relation_type="causes",
            arguments=("new_allocations", "young_generation"),
            order=1, level=1, confidence=1.0
        ),
        "r2t": Relation(
            id="r2t", relation_type="transforms",
            arguments=("gc_cycle", "young_generation"),
            order=1, level=1, confidence=1.0
        ),
        "r3t": Relation(
            id="r3t", relation_type="enables",
            arguments=("object_survival_count", "old_generation"),
            order=1, level=1, confidence=1.0
        ),
        "r4t": Relation(
            id="r4t", relation_type="inhibits",
            arguments=("old_generation", "gc_cycle"),
            order=1, level=1, confidence=1.0
        ),
        "r5t": Relation(
            id="r5t", relation_type="modulates",
            arguments=("r2t", "r3t"),
            order=2, level=2, confidence=1.0
        ),
    }
)

expected = ExpectedAlignment(
    entity_mapping={
        "sediment_input":    "new_allocations",
        "surface_layer":     "young_generation",
        "deep_layer":        "old_generation",
        "tidal_cycle":       "gc_cycle",
        "grain_persistence": "object_survival_count",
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
        "Periodic disturbance promotes survivors to a stable tier. "
        "r5 (r2 modulates r3) is the key: the cycle's transformation of the "
        "unstable tier is what determines which items have the persistence "
        "needed for promotion to the stable tier."
    )
)


def _validate_all() -> None:
    for case in (tidal_flat_base, generational_gc_target):
        errors = case.validate()
        assert errors == [], f"Case '{case.name}' failed validation: {errors}"


_validate_all()
