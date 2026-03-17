"""Test Case 3: Adaptive Immune System / Cache Eviction Policy.

The primary target application for CAST. Zero surface vocabulary overlap
between biology and computer science — the mapping is revealed entirely
by relational structure.

Two second-order matches (r5->r5t: resource regulates allocation;
r6->r6t: cached-record modulates triggering) provide strong systematicity
signal. All 7 relations should map.
"""

from cast_sme.representations import Case, Entity, ExpectedAlignment, Relation

immune_base = Case(
    name="adaptive_immune_system",
    entities={
        "pathogen": Entity(
            id="pathogen", label="Novel pathogen",
            entity_type="stimulus",
            attributes={"role": "trigger"}, level=0, confidence=1.0
        ),
        "immune_cell": Entity(
            id="immune_cell", label="Naive immune cell",
            entity_type="agent",
            attributes={"role": "responder"}, level=0, confidence=1.0
        ),
        "memory_cell": Entity(
            id="memory_cell", label="Memory cell",
            entity_type="agent",
            attributes={"role": "retention_record"},
            level=0, confidence=1.0
        ),
        "response": Entity(
            id="response", label="Immune response",
            entity_type="process",
            attributes={}, level=0, confidence=1.0
        ),
        "resource_pool": Entity(
            id="resource_pool", label="Immune resource budget",
            entity_type="resource",
            attributes={"constraint": "finite"},
            level=0, confidence=1.0
        ),
    },
    relations={
        "r1": Relation(
            id="r1", relation_type="triggers",
            arguments=("pathogen", "response"),
            order=1, level=1, confidence=1.0
        ),
        "r2": Relation(
            id="r2", relation_type="allocates",
            arguments=("response", "resource_pool"),
            order=1, level=1, confidence=1.0
        ),
        "r3": Relation(
            id="r3", relation_type="transforms",
            arguments=("immune_cell", "memory_cell"),
            order=1, level=1, confidence=1.0
        ),
        "r4": Relation(
            id="r4", relation_type="causes",
            arguments=("memory_cell", "response"),
            order=1, level=1, confidence=1.0
        ),
        "r5": Relation(
            id="r5", relation_type="regulates",
            arguments=("resource_pool", "r2"),
            order=2, level=2, confidence=1.0
        ),
        "r6": Relation(
            id="r6", relation_type="modulates",
            arguments=("r4", "r1"),
            order=2, level=2, confidence=1.0
        ),
        "r7": Relation(
            id="r7", relation_type="competes_with",
            arguments=("memory_cell", "immune_cell"),
            order=1, level=1, confidence=1.0
        ),
    }
)

cache_target = Case(
    name="cache_eviction_policy",
    entities={
        "data_request": Entity(
            id="data_request", label="Data access request",
            entity_type="stimulus",
            attributes={"role": "trigger"},
            level=0, confidence=1.0
        ),
        "cache_line": Entity(
            id="cache_line", label="Cache line",
            entity_type="agent",
            attributes={"role": "responder"},
            level=0, confidence=1.0
        ),
        "freq_counter": Entity(
            id="freq_counter",
            label="Frequency/recency metadata",
            entity_type="agent",
            attributes={"role": "retention_record"},
            level=0, confidence=1.0
        ),
        "cache_lookup": Entity(
            id="cache_lookup", label="Cache lookup process",
            entity_type="process",
            attributes={}, level=0, confidence=1.0
        ),
        "cache_capacity": Entity(
            id="cache_capacity", label="Cache capacity",
            entity_type="resource",
            attributes={"constraint": "finite"},
            level=0, confidence=1.0
        ),
    },
    relations={
        "r1t": Relation(
            id="r1t", relation_type="triggers",
            arguments=("data_request", "cache_lookup"),
            order=1, level=1, confidence=1.0
        ),
        "r2t": Relation(
            id="r2t", relation_type="allocates",
            arguments=("cache_lookup", "cache_capacity"),
            order=1, level=1, confidence=1.0
        ),
        "r3t": Relation(
            id="r3t", relation_type="transforms",
            arguments=("cache_line", "freq_counter"),
            order=1, level=1, confidence=1.0
        ),
        "r4t": Relation(
            id="r4t", relation_type="causes",
            arguments=("freq_counter", "cache_lookup"),
            order=1, level=1, confidence=1.0
        ),
        "r5t": Relation(
            id="r5t", relation_type="regulates",
            arguments=("cache_capacity", "r2t"),
            order=2, level=2, confidence=1.0
        ),
        "r6t": Relation(
            id="r6t", relation_type="modulates",
            arguments=("r4t", "r1t"),
            order=2, level=2, confidence=1.0
        ),
        "r7t": Relation(
            id="r7t", relation_type="competes_with",
            arguments=("freq_counter", "cache_line"),
            order=1, level=1, confidence=1.0
        ),
    }
)

expected = ExpectedAlignment(
    entity_mapping={
        "pathogen": "data_request",
        "immune_cell": "cache_line",
        "memory_cell": "freq_counter",
        "response": "cache_lookup",
        "resource_pool": "cache_capacity",
    },
    relation_mapping={
        "r1": "r1t",
        "r2": "r2t",
        "r3": "r3t",
        "r4": "r4t",
        "r5": "r5t",
        "r6": "r6t",
        "r7": "r7t",
    },
    expected_min_score=11.0,
    expected_max_order=2,
    expected_coverage=1.0,
    candidate_inferences=[],
    notes=(
        "Most important test case for CAST's target application. "
        "Zero surface vocabulary overlap between biology and CS. "
        "Two second-order matches (r5->r5t, r6->r6t) provide strong "
        "systematicity signal. All 7 relations should map."
    )
)


def _validate_all() -> None:
    for case in (immune_base, cache_target):
        errors = case.validate()
        assert errors == [], f"Case '{case.name}' failed validation: {errors}"


_validate_all()
