"""Pair 7: River Meander Formation ↔ Gradient Descent with Momentum.

Structural pattern: small perturbation amplified by positive feedback
into oscillation, damped by an environmental resistance.

Order-2 relations:
  r6: r3 modulates r1 — the positive feedback (curvature amplifies
      perturbation) modulates the perturbation-to-erosion cycle
  r7: substrate_resistance regulates r3 — resistance dampens the
      curvature-to-perturbation amplification feedback
"""

from cast_sme.representations import Case, Entity, ExpectedAlignment, Relation

river_meander_base = Case(
    name="river_meander",
    entities={
        "flow_perturbation": Entity(
            id="flow_perturbation", label="Flow perturbation", entity_type="stimulus",
            attributes={"type": "current_asymmetry"}, level=0, confidence=1.0
        ),
        "outer_bank_erosion": Entity(
            id="outer_bank_erosion", label="Outer bank erosion", entity_type="process",
            attributes={"type": "erosive_deepening"}, level=0, confidence=1.0
        ),
        "channel_curvature": Entity(
            id="channel_curvature", label="Channel curvature", entity_type="quantity",
            attributes={"type": "bend_degree"}, level=0, confidence=1.0
        ),
        "substrate_resistance": Entity(
            id="substrate_resistance", label="Substrate resistance", entity_type="resource",
            attributes={"type": "rock_hardness"}, level=0, confidence=1.0
        ),
        "meander_amplitude": Entity(
            id="meander_amplitude", label="Meander amplitude", entity_type="quantity",
            attributes={"type": "oscillation_magnitude"}, level=0, confidence=1.0
        ),
    },
    relations={
        "r1": Relation(
            id="r1", relation_type="causes",
            arguments=("flow_perturbation", "outer_bank_erosion"),
            order=1, level=1, confidence=1.0
        ),
        "r2": Relation(
            id="r2", relation_type="causes",
            arguments=("outer_bank_erosion", "channel_curvature"),
            order=1, level=1, confidence=1.0
        ),
        "r3": Relation(
            id="r3", relation_type="causes",
            arguments=("channel_curvature", "flow_perturbation"),
            order=1, level=1, confidence=1.0
        ),
        "r4": Relation(
            id="r4", relation_type="inhibits",
            arguments=("substrate_resistance", "outer_bank_erosion"),
            order=1, level=1, confidence=1.0
        ),
        "r5": Relation(
            id="r5", relation_type="causes",
            arguments=("channel_curvature", "meander_amplitude"),
            order=1, level=1, confidence=1.0
        ),
        "r6": Relation(
            id="r6", relation_type="modulates",
            arguments=("r3", "r1"),
            order=2, level=2, confidence=1.0
        ),
        "r7": Relation(
            id="r7", relation_type="regulates",
            arguments=("substrate_resistance", "r3"),
            order=2, level=2, confidence=1.0
        ),
    }
)

momentum_gd_target = Case(
    name="momentum_gradient_descent",
    entities={
        "gradient_noise": Entity(
            id="gradient_noise", label="Gradient noise", entity_type="stimulus",
            attributes={"type": "stochastic_perturbation"}, level=0, confidence=1.0
        ),
        "momentum_accumulation": Entity(
            id="momentum_accumulation", label="Momentum accumulation", entity_type="process",
            attributes={"type": "velocity_buildup"}, level=0, confidence=1.0
        ),
        "parameter_displacement": Entity(
            id="parameter_displacement", label="Parameter displacement", entity_type="quantity",
            attributes={"type": "distance_from_optimum"}, level=0, confidence=1.0
        ),
        "friction_coefficient": Entity(
            id="friction_coefficient", label="Friction coefficient", entity_type="resource",
            attributes={"type": "momentum_decay"}, level=0, confidence=1.0
        ),
        "oscillation_amplitude": Entity(
            id="oscillation_amplitude", label="Oscillation amplitude", entity_type="quantity",
            attributes={"type": "parameter_oscillation"}, level=0, confidence=1.0
        ),
    },
    relations={
        "r1t": Relation(
            id="r1t", relation_type="causes",
            arguments=("gradient_noise", "momentum_accumulation"),
            order=1, level=1, confidence=1.0
        ),
        "r2t": Relation(
            id="r2t", relation_type="causes",
            arguments=("momentum_accumulation", "parameter_displacement"),
            order=1, level=1, confidence=1.0
        ),
        "r3t": Relation(
            id="r3t", relation_type="causes",
            arguments=("parameter_displacement", "gradient_noise"),
            order=1, level=1, confidence=1.0
        ),
        "r4t": Relation(
            id="r4t", relation_type="inhibits",
            arguments=("friction_coefficient", "momentum_accumulation"),
            order=1, level=1, confidence=1.0
        ),
        "r5t": Relation(
            id="r5t", relation_type="causes",
            arguments=("parameter_displacement", "oscillation_amplitude"),
            order=1, level=1, confidence=1.0
        ),
        "r6t": Relation(
            id="r6t", relation_type="modulates",
            arguments=("r3t", "r1t"),
            order=2, level=2, confidence=1.0
        ),
        "r7t": Relation(
            id="r7t", relation_type="regulates",
            arguments=("friction_coefficient", "r3t"),
            order=2, level=2, confidence=1.0
        ),
    }
)

expected = ExpectedAlignment(
    entity_mapping={
        "flow_perturbation":   "gradient_noise",
        "outer_bank_erosion":  "momentum_accumulation",
        "channel_curvature":   "parameter_displacement",
        "substrate_resistance": "friction_coefficient",
        "meander_amplitude":   "oscillation_amplitude",
    },
    relation_mapping={
        "r1": "r1t", "r2": "r2t", "r3": "r3t",
        "r4": "r4t", "r5": "r5t", "r6": "r6t", "r7": "r7t",
    },
    expected_min_score=9.0,
    expected_max_order=2,
    expected_coverage=1.0,
    candidate_inferences=[],
    notes=(
        "Positive feedback amplified oscillation, damped by resistance. "
        "r3 (curvature → perturbation) is the feedback loop. "
        "r6 (r3 modulates r1) is the higher-order encoding of how that "
        "feedback amplifies the base perturbation→erosion cycle. "
        "r7 (substrate_resistance regulates r3) encodes damping of the feedback."
    )
)


def _validate_all() -> None:
    for case in (river_meander_base, momentum_gd_target):
        errors = case.validate()
        assert errors == [], f"Case '{case.name}' failed validation: {errors}"


_validate_all()
