"""Tests for ExtractionPruner in postprocess_pruner.py."""

import pytest

from cast_sme.representations import Case, Entity, Relation
from cast_extractor.postprocess_pruner import ExtractionPruner, PruningReport


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _report() -> PruningReport:
    return PruningReport(original_entity_count=0, original_relation_count=0,
                         pruned_entity_count=0, pruned_relation_count=0)


# ---------------------------------------------------------------------------
# Test 1: Orphan removal — basic
# ---------------------------------------------------------------------------

def test_step1_removes_orphans():
    """Entities not in any relation are removed."""
    case = Case(
        name="test_orphans",
        entities={
            "a": Entity(id="a", label="Alpha", entity_type="agent",
                        attributes={}, level=0, confidence=1.0),
            "b": Entity(id="b", label="Beta", entity_type="process",
                        attributes={}, level=0, confidence=1.0),
            "c": Entity(id="c", label="Gamma", entity_type="agent",
                        attributes={}, level=0, confidence=1.0),
            "orphan1": Entity(id="orphan1", label="Orphan One",
                              entity_type="quantity", attributes={},
                              level=0, confidence=1.0),
            "orphan2": Entity(id="orphan2", label="Orphan Two",
                              entity_type="property", attributes={},
                              level=0, confidence=1.0),
        },
        relations={
            "r1": Relation(id="r1", relation_type="causes",
                           arguments=("a", "b"), order=1, level=1,
                           confidence=1.0),
            "r2": Relation(id="r2", relation_type="causes",
                           arguments=("b", "c"), order=1, level=1,
                           confidence=1.0),
        }
    )
    pruner = ExtractionPruner()
    report = PruningReport(original_entity_count=5, original_relation_count=2,
                           pruned_entity_count=0, pruned_relation_count=0)
    result, report = pruner.step1_remove_orphans(case, report)

    assert set(result.entities.keys()) == {"a", "b", "c"}
    assert "orphan1" in report.orphans_removed
    assert "orphan2" in report.orphans_removed
    assert len(report.orphans_removed) == 2
    assert len(result.relations) == 2  # relations untouched


# ---------------------------------------------------------------------------
# Test 2: Attribute merging — basic
# ---------------------------------------------------------------------------

def test_step2_merges_attribute_entity():
    """Entity 'prey_growth' (type=rate) merges into 'prey' (type=population)."""
    case = Case(
        name="test_attr_merge",
        entities={
            "prey": Entity(id="prey", label="Prey population",
                           entity_type="population", attributes={},
                           level=0, confidence=1.0),
            "prey_growth": Entity(id="prey_growth", label="Prey growth rate",
                                  entity_type="rate", attributes={},
                                  level=0, confidence=0.8),
            "predator": Entity(id="predator", label="Predator population",
                               entity_type="population", attributes={},
                               level=0, confidence=1.0),
        },
        relations={
            "r1": Relation(id="r1", relation_type="causes",
                           arguments=("prey", "prey_growth"),
                           order=1, level=1, confidence=1.0),
            "r2": Relation(id="r2", relation_type="inhibits",
                           arguments=("predator", "prey_growth"),
                           order=1, level=1, confidence=1.0),
        }
    )
    pruner = ExtractionPruner()
    report = PruningReport(original_entity_count=3, original_relation_count=2,
                           pruned_entity_count=0, pruned_relation_count=0)
    result, report = pruner.step2_merge_attributes(case, report)

    assert "prey_growth" not in result.entities
    assert "prey" in result.entities
    # prey_growth merged into prey as attribute
    assert "Prey growth rate" in result.entities["prey"].attributes
    # r1 becomes causes(prey, prey) → self-loop → removed
    # r2 becomes inhibits(predator, prey) → kept
    assert any(r.relation_type == "inhibits" and
               r.arguments == ("predator", "prey")
               for r in result.relations.values())
    assert ("prey_growth", "prey") in report.attributes_merged


# ---------------------------------------------------------------------------
# Test 3: Near-duplicate collapse
# ---------------------------------------------------------------------------

def test_step3_collapses_duplicates():
    """'response' and 'reaction' (same type, shared word) merge."""
    case = Case(
        name="test_dup_collapse",
        entities={
            "response": Entity(id="response", label="Immune response",
                               entity_type="process", attributes={},
                               level=0, confidence=0.9),
            "reaction": Entity(id="reaction", label="Immune reaction",
                               entity_type="process", attributes={},
                               level=0, confidence=0.8),
            "pathogen": Entity(id="pathogen", label="Pathogen",
                               entity_type="agent", attributes={},
                               level=0, confidence=1.0),
        },
        relations={
            "r1": Relation(id="r1", relation_type="triggers",
                           arguments=("pathogen", "response"),
                           order=1, level=1, confidence=1.0),
            "r2": Relation(id="r2", relation_type="triggers",
                           arguments=("pathogen", "reaction"),
                           order=1, level=1, confidence=1.0),
        }
    )
    pruner = ExtractionPruner()
    report = PruningReport(original_entity_count=3, original_relation_count=2,
                           pruned_entity_count=0, pruned_relation_count=0)
    result, report = pruner.step3_collapse_duplicates(case, report)

    # One of response/reaction should be removed (keep higher confidence = response)
    assert len(result.entities) == 2
    assert "response" in result.entities  # higher confidence
    assert "reaction" not in result.entities
    assert ("reaction", "response") in report.duplicates_collapsed


# ---------------------------------------------------------------------------
# Test 4: Low-connectivity removal
# ---------------------------------------------------------------------------

def test_step4_removes_low_connectivity():
    """Entity in only 1 relation (below min_connectivity=2) is removed."""
    case = Case(
        name="test_low_conn",
        entities={
            "core1": Entity(id="core1", label="Core One", entity_type="agent",
                            attributes={}, level=0, confidence=1.0),
            "core2": Entity(id="core2", label="Core Two", entity_type="process",
                            attributes={}, level=0, confidence=1.0),
            "core3": Entity(id="core3", label="Core Three", entity_type="agent",
                            attributes={}, level=0, confidence=1.0),
            "peripheral": Entity(id="peripheral", label="Peripheral Thing",
                                 entity_type="quantity", attributes={},
                                 level=0, confidence=0.5),
        },
        relations={
            "r1": Relation(id="r1", relation_type="causes",
                           arguments=("core1", "core2"),
                           order=1, level=1, confidence=1.0),
            "r2": Relation(id="r2", relation_type="causes",
                           arguments=("core2", "core3"),
                           order=1, level=1, confidence=1.0),
            "r3": Relation(id="r3", relation_type="causes",
                           arguments=("core1", "core3"),
                           order=1, level=1, confidence=1.0),
            "r_periph": Relation(id="r_periph", relation_type="depends_on",
                                 arguments=("peripheral", "core1"),
                                 order=1, level=1, confidence=0.5),
        }
    )
    pruner = ExtractionPruner(min_connectivity=2)
    report = PruningReport(original_entity_count=4, original_relation_count=4,
                           pruned_entity_count=0, pruned_relation_count=0)
    result, report = pruner.step4_remove_low_connectivity(case, report)

    assert "peripheral" not in result.entities
    assert "r_periph" not in result.relations
    assert "peripheral" in report.low_connectivity_removed
    assert len(result.entities) == 3


# ---------------------------------------------------------------------------
# Test 5: Hard cap enforcement
# ---------------------------------------------------------------------------

def test_step5_enforces_cap():
    """With max_entities=3 and 5 entities, keep the 3 most connected."""
    entities = {}
    for i in range(5):
        entities[f"e{i}"] = Entity(
            id=f"e{i}", label=f"Entity {i}", entity_type="agent",
            attributes={}, level=0, confidence=1.0)

    # e0 in 4 relations, e1 in 3, e2 in 2, e3 in 1, e4 in 1
    relations = {
        "r01": Relation(id="r01", relation_type="causes",
                        arguments=("e0", "e1"), order=1, level=1, confidence=1.0),
        "r02": Relation(id="r02", relation_type="causes",
                        arguments=("e0", "e2"), order=1, level=1, confidence=1.0),
        "r03": Relation(id="r03", relation_type="causes",
                        arguments=("e0", "e3"), order=1, level=1, confidence=1.0),
        "r12": Relation(id="r12", relation_type="causes",
                        arguments=("e1", "e2"), order=1, level=1, confidence=1.0),
        "r14": Relation(id="r14", relation_type="causes",
                        arguments=("e1", "e4"), order=1, level=1, confidence=1.0),
    }
    case = Case(name="test_cap", entities=entities, relations=relations)
    pruner = ExtractionPruner(max_entities=3)
    report = PruningReport(original_entity_count=5, original_relation_count=5,
                           pruned_entity_count=0, pruned_relation_count=0)
    result, report = pruner.step5_enforce_cap(case, report)

    assert set(result.entities.keys()) == {"e0", "e1", "e2"}
    assert "e3" in report.cap_removed
    assert "e4" in report.cap_removed
    assert "r03" not in result.relations
    assert "r14" not in result.relations
    assert "r01" in result.relations
    assert "r02" in result.relations
    assert "r12" in result.relations


# ---------------------------------------------------------------------------
# Test 6: Preserves order-2 relations
# ---------------------------------------------------------------------------

def test_step4_preserves_order2_chain():
    """Do NOT remove an entity that is part of an order-2 relation chain."""
    case = Case(
        name="test_order2_preserve",
        entities={
            "a": Entity(id="a", label="A", entity_type="agent",
                        attributes={}, level=0, confidence=1.0),
            "b": Entity(id="b", label="B", entity_type="process",
                        attributes={}, level=0, confidence=1.0),
            "c": Entity(id="c", label="C", entity_type="agent",
                        attributes={}, level=0, confidence=1.0),
        },
        relations={
            "r1": Relation(id="r1", relation_type="causes",
                           arguments=("a", "b"),
                           order=1, level=1, confidence=1.0),
            "r2": Relation(id="r2", relation_type="causes",
                           arguments=("b", "c"),
                           order=1, level=1, confidence=1.0),
            "r3": Relation(id="r3", relation_type="modulates",
                           arguments=("r1", "r2"),
                           order=2, level=2, confidence=1.0),
        }
    )
    pruner = ExtractionPruner(min_connectivity=2)
    report = PruningReport(original_entity_count=3, original_relation_count=3,
                           pruned_entity_count=0, pruned_relation_count=0)
    result, report = pruner.step4_remove_low_connectivity(case, report)

    assert "a" in result.entities
    assert "b" in result.entities
    assert "c" in result.entities
    assert len(result.relations) == 3
    assert len(report.low_connectivity_removed) == 0


# ---------------------------------------------------------------------------
# Test 7: Full pipeline — realistic noisy extraction
# ---------------------------------------------------------------------------

def test_full_prune_solar_system_noisy():
    """Simulate a noisy LLM extraction of the solar system domain."""
    case = Case(
        name="solar_system_noisy",
        entities={
            "sun": Entity(id="sun", label="Sun", entity_type="body",
                          attributes={}, level=0, confidence=0.95),
            "planet": Entity(id="planet", label="Planet", entity_type="body",
                             attributes={}, level=0, confidence=0.95),
            "gravity": Entity(id="gravity", label="Gravitational force",
                              entity_type="force", attributes={},
                              level=0, confidence=0.9),
            "orbit": Entity(id="orbit", label="Orbital motion",
                            entity_type="process", attributes={},
                            level=0, confidence=0.9),
            "solar_mass": Entity(id="solar_mass", label="Solar mass",
                                 entity_type="quantity", attributes={},
                                 level=0, confidence=0.7),
            "mass_concentration": Entity(id="mass_concentration",
                                         label="Mass concentration",
                                         entity_type="property",
                                         attributes={},
                                         level=0, confidence=0.6),
            "grav_field": Entity(id="grav_field",
                                 label="Gravitational field",
                                 entity_type="property", attributes={},
                                 level=0, confidence=0.65),
            "tang_velocity": Entity(id="tang_velocity",
                                    label="Tangential velocity",
                                    entity_type="quantity", attributes={},
                                    level=0, confidence=0.6),
            "orbital_period": Entity(id="orbital_period",
                                     label="Orbital period",
                                     entity_type="quantity", attributes={},
                                     level=0, confidence=0.55),
            "orbital_trajectory": Entity(id="orbital_trajectory",
                                         label="Orbital trajectory",
                                         entity_type="property",
                                         attributes={},
                                         level=0, confidence=0.5),
            "solar_system": Entity(id="solar_system",
                                   label="Solar system",
                                   entity_type="system", attributes={},
                                   level=0, confidence=0.4),
            "kepler_laws": Entity(id="kepler_laws",
                                  label="Kepler's laws",
                                  entity_type="concept", attributes={},
                                  level=0, confidence=0.3),
            "grav_attraction": Entity(id="grav_attraction",
                                      label="Gravitational attraction",
                                      entity_type="force", attributes={},
                                      level=0, confidence=0.7),
        },
        relations={
            "r1": Relation(id="r1", relation_type="causes",
                           arguments=("sun", "gravity"),
                           order=1, level=1, confidence=0.9),
            "r2": Relation(id="r2", relation_type="causes",
                           arguments=("gravity", "orbit"),
                           order=1, level=1, confidence=0.9),
            "r3": Relation(id="r3", relation_type="depends_on",
                           arguments=("orbit", "planet"),
                           order=1, level=1, confidence=0.85),
            "r4": Relation(id="r4", relation_type="causes",
                           arguments=("r1", "r2"),
                           order=2, level=2, confidence=0.8),
            "r_mass": Relation(id="r_mass", relation_type="causes",
                               arguments=("solar_mass", "gravity"),
                               order=1, level=1, confidence=0.6),
            "r_mc": Relation(id="r_mc", relation_type="depends_on",
                             arguments=("solar_mass", "mass_concentration"),
                             order=1, level=1, confidence=0.5),
            "r_field": Relation(id="r_field", relation_type="causes",
                                arguments=("gravity", "grav_field"),
                                order=1, level=1, confidence=0.5),
            "r_vel": Relation(id="r_vel", relation_type="depends_on",
                              arguments=("orbit", "tang_velocity"),
                              order=1, level=1, confidence=0.5),
            "r_period": Relation(id="r_period", relation_type="depends_on",
                                 arguments=("orbit", "orbital_period"),
                                 order=1, level=1, confidence=0.45),
            "r_traj": Relation(id="r_traj", relation_type="depends_on",
                               arguments=("orbit", "orbital_trajectory"),
                               order=1, level=1, confidence=0.4),
            "r_grav2": Relation(id="r_grav2", relation_type="causes",
                                arguments=("sun", "grav_attraction"),
                                order=1, level=1, confidence=0.65),
        }
    )

    pruner = ExtractionPruner(max_entities=7, min_connectivity=2)
    result, report = pruner.prune(case)

    assert "sun" in result.entities
    assert "planet" in result.entities
    assert ("gravity" in result.entities or "grav_attraction" in result.entities)
    assert "orbit" in result.entities

    assert "solar_system" not in result.entities
    assert "kepler_laws" not in result.entities

    assert len(result.entities) <= 7

    has_order2 = any(r.order >= 2 for r in result.relations.values())
    assert has_order2, "Order-2 relation was destroyed by pruning!"

    assert report.original_entity_count == 13
    assert report.pruned_entity_count <= 7
    total_pruned = (len(report.orphans_removed) +
                    len(report.attributes_merged) +
                    len(report.duplicates_collapsed) +
                    len(report.low_connectivity_removed) +
                    len(report.cap_removed))
    assert total_pruned >= 6


# ---------------------------------------------------------------------------
# Test 8: Full pipeline — clean case passes through unchanged
# ---------------------------------------------------------------------------

def test_full_prune_clean_case_unchanged():
    """A Case with 4 well-connected entities should pass through unchanged."""
    case = Case(
        name="clean_case",
        entities={
            "a": Entity(id="a", label="Agent", entity_type="agent",
                        attributes={}, level=0, confidence=1.0),
            "b": Entity(id="b", label="Process", entity_type="process",
                        attributes={}, level=0, confidence=1.0),
            "c": Entity(id="c", label="Result", entity_type="outcome",
                        attributes={}, level=0, confidence=1.0),
            "d": Entity(id="d", label="Control", entity_type="agent",
                        attributes={}, level=0, confidence=1.0),
        },
        relations={
            "r1": Relation(id="r1", relation_type="causes",
                           arguments=("a", "b"), order=1, level=1,
                           confidence=1.0),
            "r2": Relation(id="r2", relation_type="causes",
                           arguments=("b", "c"), order=1, level=1,
                           confidence=1.0),
            "r3": Relation(id="r3", relation_type="regulates",
                           arguments=("d", "b"), order=1, level=1,
                           confidence=1.0),
            "r4": Relation(id="r4", relation_type="modulates",
                           arguments=("r3", "r1"), order=2, level=2,
                           confidence=1.0),
        }
    )
    pruner = ExtractionPruner(max_entities=10)
    result, report = pruner.prune(case)

    assert set(result.entities.keys()) == {"a", "b", "c", "d"}
    assert set(result.relations.keys()) == {"r1", "r2", "r3", "r4"}
    assert report.pruned_entity_count == 4
    assert len(report.orphans_removed) == 0
    assert len(report.attributes_merged) == 0
    assert len(report.duplicates_collapsed) == 0


# ---------------------------------------------------------------------------
# Test 9: step2 prefix match — no direct relation needed
# ---------------------------------------------------------------------------

def test_step2_prefix_match_no_direct_relation():
    """Attribute entity merges into parent via id prefix match even without direct relation."""
    case = Case(
        name="test_prefix",
        entities={
            "prey": Entity(id="prey", label="Prey", entity_type="population",
                           attributes={}, level=0, confidence=1.0),
            "prey_growth": Entity(id="prey_growth", label="prey growth",
                                  entity_type="rate", attributes={},
                                  level=0, confidence=0.7),
            "predator": Entity(id="predator", label="Predator",
                               entity_type="population", attributes={},
                               level=0, confidence=1.0),
        },
        relations={
            "r1": Relation(id="r1", relation_type="inhibits",
                           arguments=("predator", "prey"),
                           order=1, level=1, confidence=1.0),
            "r2": Relation(id="r2", relation_type="depends_on",
                           arguments=("prey_growth", "predator"),
                           order=1, level=1, confidence=0.8),
        }
    )
    pruner = ExtractionPruner()
    report = _report()
    result, report = pruner.step2_merge_attributes(case, report)

    assert "prey_growth" not in result.entities
    assert ("prey_growth", "prey") in report.attributes_merged


# ---------------------------------------------------------------------------
# Test 10: step5 cap respects order-2 chain when cascading
# ---------------------------------------------------------------------------

def test_step5_cascade_removes_higher_order_relation():
    """When cap removes an entity, relations referencing it cascade upward."""
    entities = {
        f"e{i}": Entity(id=f"e{i}", label=f"E{i}", entity_type="agent",
                        attributes={}, level=0, confidence=1.0)
        for i in range(4)
    }
    # e0: 3 relations, e1: 2, e2: 2, e3: 1
    relations = {
        "r01": Relation(id="r01", relation_type="causes",
                        arguments=("e0", "e1"), order=1, level=1, confidence=1.0),
        "r02": Relation(id="r02", relation_type="causes",
                        arguments=("e0", "e2"), order=1, level=1, confidence=1.0),
        "r12": Relation(id="r12", relation_type="causes",
                        arguments=("e1", "e2"), order=1, level=1, confidence=1.0),
        "r03": Relation(id="r03", relation_type="causes",
                        arguments=("e0", "e3"), order=1, level=1, confidence=1.0),
        # order-2 relation using r03
        "r_ho": Relation(id="r_ho", relation_type="modulates",
                         arguments=("r01", "r03"), order=2, level=2, confidence=0.9),
    }
    case = Case(name="test_cascade_cap", entities=entities, relations=relations)
    pruner = ExtractionPruner(max_entities=3)
    report = _report()
    result, report = pruner.step5_enforce_cap(case, report)

    # e3 removed (lowest connectivity)
    assert "e3" in report.cap_removed
    # r03 must also be removed (references e3)
    assert "r03" not in result.relations
    # r_ho must also be removed (referenced r03 which is gone)
    assert "r_ho" not in result.relations
