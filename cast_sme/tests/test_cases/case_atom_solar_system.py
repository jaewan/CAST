"""Test Case 1: Solar System / Rutherford-Bohr Atom.

The classic analogy from the original SME paper (Falkenhainer et al. 1989).
Validates core algorithm correctness and systematicity preference:
the second-order relation r4 (causes(r1, r2)) must make the full mapping
score dramatically higher than any first-order-only mapping.
"""

from cast_sme.representations import Case, Entity, ExpectedAlignment, Relation

solar_system_base = Case(
    name="solar_system",
    entities={
        "sun": Entity(
            id="sun", label="Sun", entity_type="body",
            attributes={"mass": "large", "role": "central"},
            level=0, confidence=1.0
        ),
        "planet": Entity(
            id="planet", label="Planet", entity_type="body",
            attributes={"mass": "small", "role": "orbiting"},
            level=0, confidence=1.0
        ),
        "gravity": Entity(
            id="gravity", label="Gravitational force", entity_type="force",
            attributes={"type": "attractive"}, level=0, confidence=1.0
        ),
        "orbit": Entity(
            id="orbit", label="Orbital motion", entity_type="process",
            attributes={"type": "periodic"}, level=0, confidence=1.0
        ),
    },
    relations={
        "r1": Relation(
            id="r1", relation_type="causes",
            arguments=("sun", "gravity"),
            order=1, level=1, confidence=1.0
        ),
        "r2": Relation(
            id="r2", relation_type="causes",
            arguments=("gravity", "orbit"),
            order=1, level=1, confidence=1.0
        ),
        "r3": Relation(
            id="r3", relation_type="depends_on",
            arguments=("orbit", "planet"),
            order=1, level=1, confidence=1.0
        ),
        "r4": Relation(
            id="r4", relation_type="causes",
            arguments=("r1", "r2"),
            order=2, level=2, confidence=1.0
        ),
    }
)

atom_target = Case(
    name="rutherford_atom",
    entities={
        "nucleus": Entity(
            id="nucleus", label="Atomic nucleus", entity_type="body",
            attributes={"charge": "positive", "role": "central"},
            level=0, confidence=1.0
        ),
        "electron": Entity(
            id="electron", label="Electron", entity_type="body",
            attributes={"charge": "negative", "role": "orbiting"},
            level=0, confidence=1.0
        ),
        "electrostatic": Entity(
            id="electrostatic", label="Electrostatic force",
            entity_type="force",
            attributes={"type": "attractive"}, level=0, confidence=1.0
        ),
        "electron_orbit": Entity(
            id="electron_orbit", label="Electron orbital motion",
            entity_type="process",
            attributes={"type": "periodic"}, level=0, confidence=1.0
        ),
    },
    relations={
        "r1t": Relation(
            id="r1t", relation_type="causes",
            arguments=("nucleus", "electrostatic"),
            order=1, level=1, confidence=1.0
        ),
        "r2t": Relation(
            id="r2t", relation_type="causes",
            arguments=("electrostatic", "electron_orbit"),
            order=1, level=1, confidence=1.0
        ),
        "r3t": Relation(
            id="r3t", relation_type="depends_on",
            arguments=("electron_orbit", "electron"),
            order=1, level=1, confidence=1.0
        ),
        "r4t": Relation(
            id="r4t", relation_type="causes",
            arguments=("r1t", "r2t"),
            order=2, level=2, confidence=1.0
        ),
    }
)

expected = ExpectedAlignment(
    entity_mapping={
        "sun": "nucleus",
        "planet": "electron",
        "gravity": "electrostatic",
        "orbit": "electron_orbit",
    },
    relation_mapping={
        "r1": "r1t",
        "r2": "r2t",
        "r3": "r3t",
        "r4": "r4t",
    },
    expected_min_score=6.0,
    expected_max_order=2,
    expected_coverage=1.0,
    candidate_inferences=[],
    notes=(
        "Classic test case. The second-order match (r4->r4t) must make "
        "this mapping score much higher than any first-order-only mapping. "
        "SME must rank this alignment #1."
    )
)

# --- Systematicity preference verification ---
# Shallow version of the target has no second-order relation.
# SME must score the full target HIGHER than the shallow target.
# Verification: align(base, atom_target).score > 2.0 * align(base, atom_target_shallow).score

atom_target_shallow = Case(
    name="rutherford_atom_shallow",
    entities=dict(atom_target.entities),
    relations={
        "r1t": atom_target.relations["r1t"],
        "r2t": atom_target.relations["r2t"],
        "r3t": atom_target.relations["r3t"],
        # No r4t — no second-order relation
    }
)


def _validate_all() -> None:
    """Assert all Cases pass structural validation."""
    for case in (solar_system_base, atom_target, atom_target_shallow):
        errors = case.validate()
        assert errors == [], f"Case '{case.name}' failed validation: {errors}"


_validate_all()
