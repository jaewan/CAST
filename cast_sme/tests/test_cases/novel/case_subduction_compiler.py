"""Pair 5: Subduction Zone Magma Generation ↔ Compiler Optimization Pipeline.

Structural pattern: input material passes through staged transformations;
the processing environment constrains what transformations are possible,
and the nature of the input determines what the first stage produces,
which controls what the second stage can do.

Order-2 relations:
  r5: mantle_wedge/ir_representation regulates r2 — environment constrains
      what the second transformation can produce
  r6: r1 modulates r2 — input composition determines first-stage output,
      which controls second-stage behavior
"""

from cast_sme.representations import Case, Entity, ExpectedAlignment, Relation

subduction_base = Case(
    name="subduction_zone",
    entities={
        "oceanic_plate": Entity(
            id="oceanic_plate", label="Oceanic plate", entity_type="stimulus",
            attributes={"role": "input_material"}, level=0, confidence=1.0
        ),
        "dehydration_zone": Entity(
            id="dehydration_zone", label="Dehydration zone", entity_type="process",
            attributes={"stage": "first"}, level=0, confidence=1.0
        ),
        "partial_melting": Entity(
            id="partial_melting", label="Partial melting", entity_type="process",
            attributes={"stage": "second"}, level=0, confidence=1.0
        ),
        "mantle_wedge": Entity(
            id="mantle_wedge", label="Mantle wedge", entity_type="resource",
            attributes={"role": "processing_environment"}, level=0, confidence=1.0
        ),
        "volcanic_output": Entity(
            id="volcanic_output", label="Volcanic output", entity_type="outcome",
            attributes={"type": "erupted_material"}, level=0, confidence=1.0
        ),
    },
    relations={
        "r1": Relation(
            id="r1", relation_type="causes",
            arguments=("oceanic_plate", "dehydration_zone"),
            order=1, level=1, confidence=1.0
        ),
        "r2": Relation(
            id="r2", relation_type="causes",
            arguments=("dehydration_zone", "partial_melting"),
            order=1, level=1, confidence=1.0
        ),
        "r3": Relation(
            id="r3", relation_type="enables",
            arguments=("mantle_wedge", "partial_melting"),
            order=1, level=1, confidence=1.0
        ),
        "r4": Relation(
            id="r4", relation_type="causes",
            arguments=("partial_melting", "volcanic_output"),
            order=1, level=1, confidence=1.0
        ),
        "r5": Relation(
            id="r5", relation_type="regulates",
            arguments=("mantle_wedge", "r2"),
            order=2, level=2, confidence=1.0
        ),
        "r6": Relation(
            id="r6", relation_type="modulates",
            arguments=("r1", "r2"),
            order=2, level=2, confidence=1.0
        ),
    }
)

compiler_target = Case(
    name="compiler_pipeline",
    entities={
        "source_code": Entity(
            id="source_code", label="Source code", entity_type="stimulus",
            attributes={"role": "input_material"}, level=0, confidence=1.0
        ),
        "lexing_parsing": Entity(
            id="lexing_parsing", label="Lexing and parsing", entity_type="process",
            attributes={"stage": "first"}, level=0, confidence=1.0
        ),
        "optimization_passes": Entity(
            id="optimization_passes", label="Optimization passes", entity_type="process",
            attributes={"stage": "second"}, level=0, confidence=1.0
        ),
        "ir_representation": Entity(
            id="ir_representation", label="Intermediate representation",
            entity_type="resource",
            attributes={"role": "processing_environment"}, level=0, confidence=1.0
        ),
        "compiled_output": Entity(
            id="compiled_output", label="Compiled output", entity_type="outcome",
            attributes={"type": "executable_binary"}, level=0, confidence=1.0
        ),
    },
    relations={
        "r1t": Relation(
            id="r1t", relation_type="causes",
            arguments=("source_code", "lexing_parsing"),
            order=1, level=1, confidence=1.0
        ),
        "r2t": Relation(
            id="r2t", relation_type="causes",
            arguments=("lexing_parsing", "optimization_passes"),
            order=1, level=1, confidence=1.0
        ),
        "r3t": Relation(
            id="r3t", relation_type="enables",
            arguments=("ir_representation", "optimization_passes"),
            order=1, level=1, confidence=1.0
        ),
        "r4t": Relation(
            id="r4t", relation_type="causes",
            arguments=("optimization_passes", "compiled_output"),
            order=1, level=1, confidence=1.0
        ),
        "r5t": Relation(
            id="r5t", relation_type="regulates",
            arguments=("ir_representation", "r2t"),
            order=2, level=2, confidence=1.0
        ),
        "r6t": Relation(
            id="r6t", relation_type="modulates",
            arguments=("r1t", "r2t"),
            order=2, level=2, confidence=1.0
        ),
    }
)

expected = ExpectedAlignment(
    entity_mapping={
        "oceanic_plate":   "source_code",
        "dehydration_zone": "lexing_parsing",
        "partial_melting": "optimization_passes",
        "mantle_wedge":    "ir_representation",
        "volcanic_output": "compiled_output",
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
        "Staged pipeline where environment constrains transformations. "
        "r5 (environment regulates r2) and r6 (r1 modulates r2) together capture "
        "that both the processing environment and the input's first-stage output "
        "jointly determine what the second stage can do."
    )
)


def _validate_all() -> None:
    for case in (subduction_base, compiler_target):
        errors = case.validate()
        assert errors == [], f"Case '{case.name}' failed validation: {errors}"


_validate_all()
