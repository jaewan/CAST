"""Pair 6: Termite Mound Thermoregulation ↔ Kubernetes Pod Autoscaling.

Structural pattern: distributed workers generate load that triggers
infrastructure scaling; the infrastructure capacity feeds back to
constrain how much load the workers can generate.

Order-2 relation:
  r5: r4 modulates r1 — ventilation/pod capacity constraining worker
      population feeds back to how much load is generated
"""

from cast_sme.representations import Case, Entity, ExpectedAlignment, Relation

termite_base = Case(
    name="termite_mound",
    entities={
        "colony": Entity(
            id="colony", label="Termite colony", entity_type="agent",
            attributes={"role": "load_generator"}, level=0, confidence=1.0
        ),
        "mound_ventilation": Entity(
            id="mound_ventilation", label="Mound ventilation system", entity_type="agent",
            attributes={"role": "infrastructure"}, level=0, confidence=1.0
        ),
        "metabolic_heat": Entity(
            id="metabolic_heat", label="Metabolic heat", entity_type="stimulus",
            attributes={"type": "cumulative_thermal_output"}, level=0, confidence=1.0
        ),
        "ventilation_remodeling": Entity(
            id="ventilation_remodeling", label="Ventilation remodeling", entity_type="process",
            attributes={"type": "tunnel_adjustment"}, level=0, confidence=1.0
        ),
        "colony_capacity": Entity(
            id="colony_capacity", label="Colony capacity", entity_type="quantity",
            attributes={"type": "max_sustainable_population"}, level=0, confidence=1.0
        ),
    },
    relations={
        "r1": Relation(
            id="r1", relation_type="causes",
            arguments=("colony", "metabolic_heat"),
            order=1, level=1, confidence=1.0
        ),
        "r2": Relation(
            id="r2", relation_type="triggers",
            arguments=("metabolic_heat", "ventilation_remodeling"),
            order=1, level=1, confidence=1.0
        ),
        "r3": Relation(
            id="r3", relation_type="enables",
            arguments=("ventilation_remodeling", "mound_ventilation"),
            order=1, level=1, confidence=1.0
        ),
        "r4": Relation(
            id="r4", relation_type="regulates",
            arguments=("mound_ventilation", "colony_capacity"),
            order=1, level=1, confidence=1.0
        ),
        "r5": Relation(
            id="r5", relation_type="modulates",
            arguments=("r4", "r1"),
            order=2, level=2, confidence=1.0
        ),
    }
)

kubernetes_target = Case(
    name="kubernetes_autoscaling",
    entities={
        "workload": Entity(
            id="workload", label="Incoming workload", entity_type="agent",
            attributes={"role": "load_generator"}, level=0, confidence=1.0
        ),
        "pod_fleet": Entity(
            id="pod_fleet", label="Pod fleet", entity_type="agent",
            attributes={"role": "infrastructure"}, level=0, confidence=1.0
        ),
        "cpu_utilization": Entity(
            id="cpu_utilization", label="CPU utilization", entity_type="stimulus",
            attributes={"type": "resource_consumption"}, level=0, confidence=1.0
        ),
        "autoscaler_action": Entity(
            id="autoscaler_action", label="Autoscaler action", entity_type="process",
            attributes={"type": "pod_scaling"}, level=0, confidence=1.0
        ),
        "cluster_capacity": Entity(
            id="cluster_capacity", label="Cluster capacity", entity_type="quantity",
            attributes={"type": "max_pods"}, level=0, confidence=1.0
        ),
    },
    relations={
        "r1t": Relation(
            id="r1t", relation_type="causes",
            arguments=("workload", "cpu_utilization"),
            order=1, level=1, confidence=1.0
        ),
        "r2t": Relation(
            id="r2t", relation_type="triggers",
            arguments=("cpu_utilization", "autoscaler_action"),
            order=1, level=1, confidence=1.0
        ),
        "r3t": Relation(
            id="r3t", relation_type="enables",
            arguments=("autoscaler_action", "pod_fleet"),
            order=1, level=1, confidence=1.0
        ),
        "r4t": Relation(
            id="r4t", relation_type="regulates",
            arguments=("pod_fleet", "cluster_capacity"),
            order=1, level=1, confidence=1.0
        ),
        "r5t": Relation(
            id="r5t", relation_type="modulates",
            arguments=("r4t", "r1t"),
            order=2, level=2, confidence=1.0
        ),
    }
)

expected = ExpectedAlignment(
    entity_mapping={
        "colony":               "workload",
        "mound_ventilation":    "pod_fleet",
        "metabolic_heat":       "cpu_utilization",
        "ventilation_remodeling": "autoscaler_action",
        "colony_capacity":      "cluster_capacity",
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
        "Load-generator/infrastructure feedback loop. "
        "r5 (r4 modulates r1) captures the key feedback: the infrastructure's "
        "capacity-regulation constrains how much load the workers can produce."
    )
)


def _validate_all() -> None:
    for case in (termite_base, kubernetes_target):
        errors = case.validate()
        assert errors == [], f"Case '{case.name}' failed validation: {errors}"


_validate_all()
