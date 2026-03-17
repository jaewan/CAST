"""End-to-end integration tests for the full SME pipeline.

Tests all 9 canonical test cases against expected alignments, the
systematicity preference, and candidate inference tracking.
"""

from __future__ import annotations

import pytest

from cast_sme.sme import SME
from cast_sme.representations import StructuralMapping
from cast_sme.tests.test_cases import (
    case_atom_solar_system as tc1,
    case_heat_water_flow as tc2,
    case_immune_cache as tc3,
    case_predator_prey_supply_demand as tc4,
    case_natural_selection_gradient_descent as tc5,
    case_constraint_verification as tc6,
    case_fuzzy_matching as tc7,
    case_partial_match as tc8,
    case_false_positive as tc9,
)


def _relation_mapping(mapping: StructuralMapping) -> dict[str, str]:
    """Derive relation_mapping from a StructuralMapping's match hypotheses."""
    return {
        mh.base_relation_id: mh.target_relation_id
        for mh in mapping.match_hypotheses
    }


@pytest.fixture(scope="module")
def sme() -> SME:
    return SME()


# ---------------------------------------------------------------------------
# Test Case 1: Solar System / Rutherford-Bohr Atom
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def result_tc1(sme):
    return sme.align(tc1.solar_system_base, tc1.atom_target)


def test_tc1_has_mapping(result_tc1):
    assert result_tc1.mappings, "TC1: expected non-empty mappings"


def test_tc1_entity_mapping(result_tc1):
    top = result_tc1.mappings[0]
    assert top.entity_mapping == tc1.expected.entity_mapping


def test_tc1_relation_mapping(result_tc1):
    top = result_tc1.mappings[0]
    assert _relation_mapping(top) == tc1.expected.relation_mapping


def test_tc1_score(result_tc1):
    top = result_tc1.mappings[0]
    assert top.structural_eval_score >= tc1.expected.expected_min_score


def test_tc1_max_order(result_tc1):
    top = result_tc1.mappings[0]
    assert top.max_order_matched >= tc1.expected.expected_max_order


def test_tc1_coverage(result_tc1):
    top = result_tc1.mappings[0]
    assert abs(top.coverage - tc1.expected.expected_coverage) < 0.05


# ---------------------------------------------------------------------------
# Test Case 2: Water Flow / Heat Flow
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def result_tc2(sme):
    return sme.align(tc2.water_flow_base, tc2.heat_flow_target)


def test_tc2_has_mapping(result_tc2):
    assert result_tc2.mappings, "TC2: expected non-empty mappings"


def test_tc2_entity_mapping(result_tc2):
    top = result_tc2.mappings[0]
    assert top.entity_mapping == tc2.expected.entity_mapping


def test_tc2_relation_mapping(result_tc2):
    top = result_tc2.mappings[0]
    assert _relation_mapping(top) == tc2.expected.relation_mapping


def test_tc2_score(result_tc2):
    top = result_tc2.mappings[0]
    assert top.structural_eval_score >= tc2.expected.expected_min_score


def test_tc2_max_order(result_tc2):
    top = result_tc2.mappings[0]
    assert top.max_order_matched >= tc2.expected.expected_max_order


def test_tc2_coverage(result_tc2):
    top = result_tc2.mappings[0]
    assert abs(top.coverage - tc2.expected.expected_coverage) < 0.05


# ---------------------------------------------------------------------------
# Test Case 3: Adaptive Immune System / Cache Eviction Policy
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def result_tc3(sme):
    return sme.align(tc3.immune_base, tc3.cache_target)


def test_tc3_has_mapping(result_tc3):
    assert result_tc3.mappings, "TC3: expected non-empty mappings"


def test_tc3_entity_mapping(result_tc3):
    top = result_tc3.mappings[0]
    assert top.entity_mapping == tc3.expected.entity_mapping


def test_tc3_relation_mapping(result_tc3):
    top = result_tc3.mappings[0]
    assert _relation_mapping(top) == tc3.expected.relation_mapping


def test_tc3_score(result_tc3):
    top = result_tc3.mappings[0]
    assert top.structural_eval_score >= tc3.expected.expected_min_score


def test_tc3_max_order(result_tc3):
    top = result_tc3.mappings[0]
    assert top.max_order_matched >= tc3.expected.expected_max_order


def test_tc3_coverage(result_tc3):
    top = result_tc3.mappings[0]
    assert abs(top.coverage - tc3.expected.expected_coverage) < 0.05


# ---------------------------------------------------------------------------
# Test Case 4: Predator-Prey / Supply-Demand Oscillation
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def result_tc4(sme):
    return sme.align(tc4.predator_prey_base, tc4.supply_demand_target)


def test_tc4_has_mapping(result_tc4):
    assert result_tc4.mappings, "TC4: expected non-empty mappings"


def test_tc4_entity_mapping(result_tc4):
    top = result_tc4.mappings[0]
    assert top.entity_mapping == tc4.expected.entity_mapping


def test_tc4_relation_mapping(result_tc4):
    top = result_tc4.mappings[0]
    assert _relation_mapping(top) == tc4.expected.relation_mapping


def test_tc4_score(result_tc4):
    top = result_tc4.mappings[0]
    assert top.structural_eval_score >= tc4.expected.expected_min_score


def test_tc4_max_order(result_tc4):
    top = result_tc4.mappings[0]
    assert top.max_order_matched >= tc4.expected.expected_max_order


def test_tc4_coverage(result_tc4):
    top = result_tc4.mappings[0]
    assert abs(top.coverage - tc4.expected.expected_coverage) < 0.05


# ---------------------------------------------------------------------------
# Test Case 5: Natural Selection / Gradient Descent
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def result_tc5(sme):
    return sme.align(tc5.natural_selection_base, tc5.gradient_descent_target)


def test_tc5_has_mapping(result_tc5):
    assert result_tc5.mappings, "TC5: expected non-empty mappings"


def test_tc5_entity_mapping(result_tc5):
    top = result_tc5.mappings[0]
    assert top.entity_mapping == tc5.expected.entity_mapping


def test_tc5_relation_mapping(result_tc5):
    top = result_tc5.mappings[0]
    assert _relation_mapping(top) == tc5.expected.relation_mapping


def test_tc5_score(result_tc5):
    top = result_tc5.mappings[0]
    assert top.structural_eval_score >= tc5.expected.expected_min_score


def test_tc5_max_order(result_tc5):
    top = result_tc5.mappings[0]
    assert top.max_order_matched >= tc5.expected.expected_max_order


def test_tc5_coverage(result_tc5):
    top = result_tc5.mappings[0]
    assert abs(top.coverage - tc5.expected.expected_coverage) < 0.05


def test_tc5_r6_in_unmapped_base_relations(result_tc5):
    """r6 (modulates(env_change, r2)) must be tracked as unmapped.

    env_change has no target counterpart, so no fully specified
    CandidateInference can be generated. r6 must appear in
    unmapped_base_relations instead.
    """
    top = result_tc5.mappings[0]
    assert "r6" in top.unmapped_base_relations, (
        "r6 should be in unmapped_base_relations because env_change "
        "has no target counterpart"
    )


# ---------------------------------------------------------------------------
# Test Case 6: One-to-One Constraint Verification
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def result_tc6(sme):
    return sme.align(tc6.constraint_base, tc6.constraint_target)


def test_tc6_has_mapping(result_tc6):
    assert result_tc6.mappings, "TC6: expected non-empty mappings"


def test_tc6_entity_mapping(result_tc6):
    top = result_tc6.mappings[0]
    assert top.entity_mapping == tc6.expected.entity_mapping


def test_tc6_relation_mapping(result_tc6):
    top = result_tc6.mappings[0]
    assert _relation_mapping(top) == tc6.expected.relation_mapping


def test_tc6_score(result_tc6):
    top = result_tc6.mappings[0]
    assert top.structural_eval_score >= tc6.expected.expected_min_score


def test_tc6_max_order(result_tc6):
    top = result_tc6.mappings[0]
    assert top.max_order_matched >= tc6.expected.expected_max_order


def test_tc6_coverage(result_tc6):
    top = result_tc6.mappings[0]
    assert abs(top.coverage - tc6.expected.expected_coverage) < 0.05


# ---------------------------------------------------------------------------
# Test Case 7: Fuzzy Matching Verification
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def result_tc7(sme):
    return sme.align(tc7.fuzzy_base, tc7.fuzzy_target)


def test_tc7_has_mapping(result_tc7):
    assert result_tc7.mappings, "TC7: expected non-empty mappings"


def test_tc7_entity_mapping(result_tc7):
    top = result_tc7.mappings[0]
    assert top.entity_mapping == tc7.expected.entity_mapping


def test_tc7_relation_mapping(result_tc7):
    top = result_tc7.mappings[0]
    assert _relation_mapping(top) == tc7.expected.relation_mapping


def test_tc7_score(result_tc7):
    top = result_tc7.mappings[0]
    assert top.structural_eval_score >= tc7.expected.expected_min_score


def test_tc7_max_order(result_tc7):
    top = result_tc7.mappings[0]
    assert top.max_order_matched >= tc7.expected.expected_max_order


def test_tc7_coverage(result_tc7):
    top = result_tc7.mappings[0]
    assert abs(top.coverage - tc7.expected.expected_coverage) < 0.05


def test_tc7_all_mhs_are_fuzzy(result_tc7):
    """All MHs in the top mapping must be fuzzy (no exact type matches)."""
    top = result_tc7.mappings[0]
    for mh in top.match_hypotheses:
        assert mh.match_type == "fuzzy", (
            f"Expected match_type='fuzzy' for MH "
            f"{mh.base_relation_id}->{mh.target_relation_id}, "
            f"got '{mh.match_type}'"
        )


# ---------------------------------------------------------------------------
# Test Case 8: Partial Match Tolerance
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def result_tc8(sme):
    return sme.align(tc8.partial_base, tc8.partial_target)


def test_tc8_has_mapping(result_tc8):
    assert result_tc8.mappings, "TC8: expected non-empty mappings"


def test_tc8_entity_mapping(result_tc8):
    top = result_tc8.mappings[0]
    assert top.entity_mapping == tc8.expected.entity_mapping


def test_tc8_relation_mapping(result_tc8):
    top = result_tc8.mappings[0]
    assert _relation_mapping(top) == tc8.expected.relation_mapping


def test_tc8_score(result_tc8):
    top = result_tc8.mappings[0]
    assert top.structural_eval_score >= tc8.expected.expected_min_score


def test_tc8_max_order(result_tc8):
    top = result_tc8.mappings[0]
    assert top.max_order_matched >= tc8.expected.expected_max_order


def test_tc8_coverage(result_tc8):
    top = result_tc8.mappings[0]
    assert abs(top.coverage - tc8.expected.expected_coverage) < 0.05


def test_tc8_r3_in_unmapped_base_relations(result_tc8):
    """r3 (inhibits(p3, p4)) must be in unmapped_base_relations.

    p4 has no target counterpart, so r3 cannot generate a fully specified
    candidate inference.
    """
    top = result_tc8.mappings[0]
    assert "r3" in top.unmapped_base_relations


def test_tc8_r5_in_unmapped_base_relations(result_tc8):
    """r5 (regulates(p4, r1)) must be in unmapped_base_relations.

    p4 has no target counterpart, so r5 cannot generate a fully specified
    candidate inference even though r1 IS mapped.
    """
    top = result_tc8.mappings[0]
    assert "r5" in top.unmapped_base_relations


# ---------------------------------------------------------------------------
# Test Case 9: False Positive Rejection
# ---------------------------------------------------------------------------

def test_tc9_false_positive_empty_mappings(sme):
    """SME must return empty mappings for structurally incompatible domains.

    Maximum achievable coverage is 2/4 = 0.5, below the 0.6 threshold.
    The incompatibility (inhibits vs enables, score=0.0) prevents the
    second-order match and limits total coverage below acceptance threshold.
    """
    result = sme.align(tc9.false_pos_base, tc9.false_pos_target)
    assert result.mappings == [], (
        f"TC9 should return empty mappings, got {len(result.mappings)} mapping(s) "
        f"with top score {result.mappings[0].structural_eval_score:.2f}"
        if result.mappings else
        "TC9 should return empty mappings"
    )


# ---------------------------------------------------------------------------
# Systematicity preference
# ---------------------------------------------------------------------------

def test_systematicity_deep_beats_shallow(sme):
    """Deep structural mapping must score > 2× the shallow (first-order only) mapping.

    The second-order relation r4 (causes(r1, r2)) in atom_target provides
    3× the weight of a first-order match. Without it (atom_target_shallow),
    the total score must be less than half the deep score.
    """
    result_deep = sme.align(tc1.solar_system_base, tc1.atom_target)
    result_shallow = sme.align(tc1.solar_system_base, tc1.atom_target_shallow)

    assert result_deep.mappings, "Deep alignment must produce mappings"
    assert result_shallow.mappings, "Shallow alignment must produce mappings"

    deep_score = result_deep.mappings[0].structural_eval_score
    shallow_score = result_shallow.mappings[0].structural_eval_score

    assert deep_score >= 2.0 * shallow_score, (
        f"Systematicity violated: deep score {deep_score:.2f} should be "
        f">= 2× shallow score {shallow_score:.2f} (2× = {2.0 * shallow_score:.2f})"
    )
