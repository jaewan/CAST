"""Pair 8: Lichen Symbiosis ↔ GAN Training Dynamics.

Structural pattern: two dissimilar partners in competitive cooperation —
one drives the shared process, one enables it — where imbalance causes
system collapse, and system health feeds back to regulate the process.

Order-2 relations:
  r5: r1 competes_with r2 — the two partners' contributions must balance
  r6: lichen_viability regulates r3 — system health stabilises the exchange

Entity asymmetry (disambiguating):
  mycobiont CAUSES resource_exchange (driver)
  photobiont ENABLES resource_exchange (provider)
  → maps to: generator CAUSES adversarial_training, discriminator ENABLES it
"""

from cast_sme.representations import Case, Entity, ExpectedAlignment, Relation

lichen_base = Case(
    name="lichen_symbiosis",
    entities={
        "mycobiont": Entity(
            id="mycobiont", label="Mycobiont fungal partner", entity_type="agent",
            attributes={"role": "structure_provider"}, level=0, confidence=1.0
        ),
        "photobiont": Entity(
            id="photobiont", label="Photobiont algal partner", entity_type="agent",
            attributes={"role": "energy_provider"}, level=0, confidence=1.0
        ),
        "resource_exchange": Entity(
            id="resource_exchange", label="Resource exchange", entity_type="process",
            attributes={"type": "bidirectional_nutrient_flow"}, level=0, confidence=1.0
        ),
        "symbiotic_balance": Entity(
            id="symbiotic_balance", label="Symbiotic balance", entity_type="quantity",
            attributes={"type": "partner_equilibrium"}, level=0, confidence=1.0
        ),
        "lichen_viability": Entity(
            id="lichen_viability", label="Lichen viability", entity_type="quantity",
            attributes={"type": "organism_health"}, level=0, confidence=1.0
        ),
    },
    relations={
        "r1": Relation(
            id="r1", relation_type="causes",
            arguments=("mycobiont", "resource_exchange"),
            order=1, level=1, confidence=1.0
        ),
        "r2": Relation(
            id="r2", relation_type="enables",
            arguments=("photobiont", "resource_exchange"),
            order=1, level=1, confidence=1.0
        ),
        "r3": Relation(
            id="r3", relation_type="causes",
            arguments=("resource_exchange", "symbiotic_balance"),
            order=1, level=1, confidence=1.0
        ),
        "r4": Relation(
            id="r4", relation_type="causes",
            arguments=("symbiotic_balance", "lichen_viability"),
            order=1, level=1, confidence=1.0
        ),
        "r5": Relation(
            id="r5", relation_type="competes_with",
            arguments=("r1", "r2"),
            order=2, level=2, confidence=1.0
        ),
        "r6": Relation(
            id="r6", relation_type="regulates",
            arguments=("lichen_viability", "r3"),
            order=2, level=2, confidence=1.0
        ),
    }
)

gan_target = Case(
    name="gan_training",
    entities={
        "generator": Entity(
            id="generator", label="Generator network", entity_type="agent",
            attributes={"role": "sample_producer"}, level=0, confidence=1.0
        ),
        "discriminator": Entity(
            id="discriminator", label="Discriminator network", entity_type="agent",
            attributes={"role": "objective_provider"}, level=0, confidence=1.0
        ),
        "adversarial_training": Entity(
            id="adversarial_training", label="Adversarial training", entity_type="process",
            attributes={"type": "alternating_optimization"}, level=0, confidence=1.0
        ),
        "nash_equilibrium": Entity(
            id="nash_equilibrium", label="Nash equilibrium", entity_type="quantity",
            attributes={"type": "balance_point"}, level=0, confidence=1.0
        ),
        "output_quality": Entity(
            id="output_quality", label="Output quality", entity_type="quantity",
            attributes={"type": "generation_quality"}, level=0, confidence=1.0
        ),
    },
    relations={
        "r1t": Relation(
            id="r1t", relation_type="causes",
            arguments=("generator", "adversarial_training"),
            order=1, level=1, confidence=1.0
        ),
        "r2t": Relation(
            id="r2t", relation_type="enables",
            arguments=("discriminator", "adversarial_training"),
            order=1, level=1, confidence=1.0
        ),
        "r3t": Relation(
            id="r3t", relation_type="causes",
            arguments=("adversarial_training", "nash_equilibrium"),
            order=1, level=1, confidence=1.0
        ),
        "r4t": Relation(
            id="r4t", relation_type="causes",
            arguments=("nash_equilibrium", "output_quality"),
            order=1, level=1, confidence=1.0
        ),
        "r5t": Relation(
            id="r5t", relation_type="competes_with",
            arguments=("r1t", "r2t"),
            order=2, level=2, confidence=1.0
        ),
        "r6t": Relation(
            id="r6t", relation_type="regulates",
            arguments=("output_quality", "r3t"),
            order=2, level=2, confidence=1.0
        ),
    }
)

expected = ExpectedAlignment(
    entity_mapping={
        "mycobiont":        "generator",
        "photobiont":       "discriminator",
        "resource_exchange": "adversarial_training",
        "symbiotic_balance": "nash_equilibrium",
        "lichen_viability": "output_quality",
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
        "Competitive cooperation — imbalance causes collapse. "
        "Mycobiont/generator CAUSES the shared process (asymmetric driver); "
        "photobiont/discriminator ENABLES it (provider). This disambiguates "
        "the mapping. r5 (r1 competes_with r2) is the competitive balance. "
        "r6 (viability/quality regulates the process) is health-based feedback."
    )
)


def _validate_all() -> None:
    for case in (lichen_base, gan_target):
        errors = case.validate()
        assert errors == [], f"Case '{case.name}' failed validation: {errors}"


_validate_all()
