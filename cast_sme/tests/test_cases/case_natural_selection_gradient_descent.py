"""Test Case 5: Natural Selection / Gradient Descent.

Tests asymmetric mapping that generates candidate inferences — the core
scientific discovery mechanism of CAST.

The base (natural selection) contains env_change (environmental change)
with no counterpart in the target (gradient descent). The structural
alignment maps 5/6 base relations and leaves r6 (modulates(env_change, r2))
unmapped. Since env_change has no target counterpart, r6 cannot generate a
fully specified candidate inference, but must be recorded in
unmapped_base_relations.

Historical validation: the analogy between natural selection and gradient
descent DID inspire curriculum learning and loss scheduling — real ML
techniques that play the role of "environmental change" (shifting the
fitness landscape during training).
"""

from cast_sme.representations import Case, Entity, ExpectedAlignment, Relation

natural_selection_base = Case(
    name="natural_selection",
    entities={
        "population": Entity(
            id="population", label="Population of organisms",
            entity_type="collection",
            attributes={"role": "candidate_pool"},
            level=0, confidence=1.0
        ),
        "variation": Entity(
            id="variation",
            label="Genetic variation (mutation)",
            entity_type="process",
            attributes={"role": "perturbation"},
            level=0, confidence=1.0
        ),
        "fitness": Entity(
            id="fitness",
            label="Fitness (survival/reproduction)",
            entity_type="quantity",
            attributes={"role": "objective"},
            level=0, confidence=1.0
        ),
        "selection": Entity(
            id="selection", label="Natural selection pressure",
            entity_type="process",
            attributes={"role": "filtering"},
            level=0, confidence=1.0
        ),
        "next_gen": Entity(
            id="next_gen", label="Next generation",
            entity_type="collection",
            attributes={"role": "updated_pool"},
            level=0, confidence=1.0
        ),
        "env_change": Entity(
            id="env_change", label="Environmental change",
            entity_type="process",
            attributes={"role": "landscape_shift"},
            level=0, confidence=1.0
        ),
    },
    relations={
        "r1": Relation(
            id="r1", relation_type="transforms",
            arguments=("variation", "population"),
            order=1, level=1, confidence=1.0
        ),
        "r2": Relation(
            id="r2", relation_type="causes",
            arguments=("fitness", "selection"),
            order=1, level=1, confidence=1.0
        ),
        "r3": Relation(
            id="r3", relation_type="causes",
            arguments=("selection", "next_gen"),
            order=1, level=1, confidence=1.0
        ),
        "r4": Relation(
            id="r4", relation_type="optimizes",
            arguments=("selection", "fitness"),
            order=1, level=1, confidence=1.0
        ),
        "r5": Relation(
            id="r5", relation_type="modulates",
            arguments=("r1", "r4"),
            order=2, level=2, confidence=1.0
        ),
        "r6": Relation(
            id="r6", relation_type="modulates",
            arguments=("env_change", "r2"),
            order=2, level=2, confidence=1.0
        ),
    }
)

gradient_descent_target = Case(
    name="gradient_descent",
    entities={
        "parameters": Entity(
            id="parameters", label="Model parameters (weights)",
            entity_type="collection",
            attributes={"role": "candidate_pool"},
            level=0, confidence=1.0
        ),
        "noise": Entity(
            id="noise",
            label="Gradient noise / learning rate perturbation",
            entity_type="process",
            attributes={"role": "perturbation"},
            level=0, confidence=1.0
        ),
        "loss": Entity(
            id="loss", label="Loss function value",
            entity_type="quantity",
            attributes={"role": "objective"},
            level=0, confidence=1.0
        ),
        "update": Entity(
            id="update", label="Parameter update step",
            entity_type="process",
            attributes={"role": "filtering"},
            level=0, confidence=1.0
        ),
        "new_params": Entity(
            id="new_params", label="Updated parameters",
            entity_type="collection",
            attributes={"role": "updated_pool"},
            level=0, confidence=1.0
        ),
        # NOTE: No equivalent of env_change in target.
    },
    relations={
        "r1t": Relation(
            id="r1t", relation_type="transforms",
            arguments=("noise", "parameters"),
            order=1, level=1, confidence=1.0
        ),
        "r2t": Relation(
            id="r2t", relation_type="causes",
            arguments=("loss", "update"),
            order=1, level=1, confidence=1.0
        ),
        "r3t": Relation(
            id="r3t", relation_type="causes",
            arguments=("update", "new_params"),
            order=1, level=1, confidence=1.0
        ),
        "r4t": Relation(
            id="r4t", relation_type="optimizes",
            arguments=("update", "loss"),
            order=1, level=1, confidence=1.0
        ),
        "r5t": Relation(
            id="r5t", relation_type="modulates",
            arguments=("r1t", "r4t"),
            order=2, level=2, confidence=1.0
        ),
        # NOTE: No r6t — env_change has no counterpart.
    }
)

expected = ExpectedAlignment(
    entity_mapping={
        "population": "parameters",
        "variation": "noise",
        "fitness": "loss",
        "selection": "update",
        "next_gen": "new_params",
    },
    relation_mapping={
        "r1": "r1t",
        "r2": "r2t",
        "r3": "r3t",
        "r4": "r4t",
        "r5": "r5t",
    },
    expected_min_score=7.0,
    expected_max_order=2,
    expected_coverage=5 / 6,   # 5 of 6 base relations mapped
    # No fully specified CandidateInference can be generated for r6.
    # r6 = modulates(env_change, r2): env_change has no target counterpart,
    # so predicted_target_arguments cannot be filled in.
    # r6 must appear in the top mapping's unmapped_base_relations instead.
    # The verification script checks for exactly this: "r6" in unmapped_base_relations.
    candidate_inferences=[],
    notes=(
        "MOST IMPORTANT test case for scientific discovery capability. "
        "The asymmetry (env_change has no counterpart) means r6 "
        "(modulates(env_change, r2)) cannot produce a fully specified "
        "CandidateInference — env_change maps to nothing, so "
        "predicted_target_arguments is indeterminate. "
        "r6 must appear in unmapped_base_relations of the top mapping. "
        "SME must: (1) correctly map 5/6 relations, (2) record r6 in "
        "unmapped_base_relations. "
        "Conceptual prediction (not machine-verifiable here): the analogy "
        "suggests gradient descent should have a mechanism analogous to "
        "environmental change that dynamically shifts what the loss function "
        "measures — corresponding to curriculum learning, loss scheduling, "
        "or domain randomization. This prediction is historically validated."
    )
)


def _validate_all() -> None:
    for case in (natural_selection_base, gradient_descent_target):
        errors = case.validate()
        assert errors == [], f"Case '{case.name}' failed validation: {errors}"


_validate_all()
