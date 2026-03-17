"""Tests for Phase 2: kernel construction with consistency checking.

Verifies:
- One-to-one entity mapping enforcement
- One-to-one relation mapping enforcement
- Parallel connectivity
- Tiered consistency (higher-order requires compatible lower-order)
- Greedy trap avoidance (Test Case 6)
- False positive rejection (Test Case 9)
- Subset kernel removal
- Correct scoring and ranking
"""

from __future__ import annotations

import pytest

from cast_sme.kernel_builder import (
    _Kernel,
    _compute_score_delta,
    _filter_valid_higher_order,
    build_kernels,
    is_consistent,
    remove_subset_kernels,
)
from cast_sme.representations import Case, Entity, MatchHypothesis, Relation
from cast_sme.tests.test_cases import (
    case_constraint_verification as tc6,
    case_false_positive as tc9,
)


# ---------------------------------------------------------------------------
# Helpers: minimal cases and MHs for unit tests
# ---------------------------------------------------------------------------

def _make_entity(eid: str) -> Entity:
    return Entity(id=eid, label=eid, entity_type="node",
                  attributes={}, level=0, confidence=1.0)


def _make_relation(rid: str, rtype: str, args: tuple[str, ...],
                   order: int = 1, confidence: float = 1.0) -> Relation:
    return Relation(id=rid, relation_type=rtype, arguments=args,
                    order=order, level=order, confidence=confidence)


def _simple_base_target():
    """Two simple 2-entity, 1-relation cases for basic tests."""
    base = Case(
        name="base",
        entities={"a": _make_entity("a"), "b": _make_entity("b")},
        relations={"r1": _make_relation("r1", "causes", ("a", "b"))},
    )
    target = Case(
        name="target",
        entities={"x": _make_entity("x"), "y": _make_entity("y")},
        relations={"r1t": _make_relation("r1t", "causes", ("x", "y"))},
    )
    mh = MatchHypothesis(
        base_relation_id="r1", target_relation_id="r1t",
        entity_mapping={"a": "x", "b": "y"},
        match_score=1.0, match_type="exact", order=1,
    )
    return base, target, mh


# ---------------------------------------------------------------------------
# is_consistent tests
# ---------------------------------------------------------------------------

class TestIsConsistent:
    def test_empty_kernel_accepts_any_mh(self):
        base, target, mh = _simple_base_target()
        kernel = _Kernel()
        assert is_consistent(kernel, mh, base, target) is True

    def test_duplicate_base_relation_rejected(self):
        base, target, mh = _simple_base_target()
        kernel = _Kernel()
        kernel.add(mh)
        # Same base relation, different target
        target2 = Case(
            name="target2",
            entities={"x": _make_entity("x"), "y": _make_entity("y"),
                       "z": _make_entity("z")},
            relations={
                "r1t": _make_relation("r1t", "causes", ("x", "y")),
                "r2t": _make_relation("r2t", "causes", ("x", "z")),
            },
        )
        mh2 = MatchHypothesis(
            base_relation_id="r1", target_relation_id="r2t",
            entity_mapping={"a": "x", "b": "z"},
            match_score=1.0, match_type="exact", order=1,
        )
        assert is_consistent(kernel, mh2, base, target2) is False

    def test_duplicate_target_relation_rejected(self):
        base, target, mh = _simple_base_target()
        kernel = _Kernel()
        kernel.add(mh)
        mh2 = MatchHypothesis(
            base_relation_id="r2", target_relation_id="r1t",
            entity_mapping={"a": "x", "b": "y"},
            match_score=1.0, match_type="exact", order=1,
        )
        assert is_consistent(kernel, mh2, base, target) is False

    def test_entity_conflict_base_maps_two_targets(self):
        """Base entity 'a' mapped to 'x' in kernel, candidate maps 'a' to 'z'."""
        base = Case(
            name="base",
            entities={"a": _make_entity("a"), "b": _make_entity("b"),
                       "c": _make_entity("c")},
            relations={
                "r1": _make_relation("r1", "causes", ("a", "b")),
                "r2": _make_relation("r2", "causes", ("a", "c")),
            },
        )
        target = Case(
            name="target",
            entities={"x": _make_entity("x"), "y": _make_entity("y"),
                       "z": _make_entity("z"), "w": _make_entity("w")},
            relations={
                "r1t": _make_relation("r1t", "causes", ("x", "y")),
                "r2t": _make_relation("r2t", "causes", ("z", "w")),
            },
        )
        mh1 = MatchHypothesis(
            base_relation_id="r1", target_relation_id="r1t",
            entity_mapping={"a": "x", "b": "y"},
            match_score=1.0, match_type="exact", order=1,
        )
        mh2 = MatchHypothesis(
            base_relation_id="r2", target_relation_id="r2t",
            entity_mapping={"a": "z", "c": "w"},  # a->z conflicts with a->x
            match_score=1.0, match_type="exact", order=1,
        )
        kernel = _Kernel()
        kernel.add(mh1)
        assert is_consistent(kernel, mh2, base, target) is False

    def test_entity_conflict_target_from_two_bases(self):
        """Target entity 'x' mapped from 'a' in kernel, candidate maps 'c' to 'x'."""
        base = Case(
            name="base",
            entities={"a": _make_entity("a"), "b": _make_entity("b"),
                       "c": _make_entity("c"), "d": _make_entity("d")},
            relations={
                "r1": _make_relation("r1", "causes", ("a", "b")),
                "r2": _make_relation("r2", "causes", ("c", "d")),
            },
        )
        target = Case(
            name="target",
            entities={"x": _make_entity("x"), "y": _make_entity("y"),
                       "w": _make_entity("w")},
            relations={
                "r1t": _make_relation("r1t", "causes", ("x", "y")),
                "r2t": _make_relation("r2t", "causes", ("x", "w")),
            },
        )
        mh1 = MatchHypothesis(
            base_relation_id="r1", target_relation_id="r1t",
            entity_mapping={"a": "x", "b": "y"},
            match_score=1.0, match_type="exact", order=1,
        )
        mh2 = MatchHypothesis(
            base_relation_id="r2", target_relation_id="r2t",
            entity_mapping={"c": "x", "d": "w"},  # x already from 'a'
            match_score=1.0, match_type="exact", order=1,
        )
        kernel = _Kernel()
        kernel.add(mh1)
        assert is_consistent(kernel, mh2, base, target) is False

    def test_consistent_entity_mapping_accepted(self):
        """Two MHs sharing an entity with the same mapping are consistent."""
        base = Case(
            name="base",
            entities={"a": _make_entity("a"), "b": _make_entity("b"),
                       "c": _make_entity("c")},
            relations={
                "r1": _make_relation("r1", "causes", ("a", "b")),
                "r2": _make_relation("r2", "causes", ("b", "c")),
            },
        )
        target = Case(
            name="target",
            entities={"x": _make_entity("x"), "y": _make_entity("y"),
                       "z": _make_entity("z")},
            relations={
                "r1t": _make_relation("r1t", "causes", ("x", "y")),
                "r2t": _make_relation("r2t", "causes", ("y", "z")),
            },
        )
        mh1 = MatchHypothesis(
            base_relation_id="r1", target_relation_id="r1t",
            entity_mapping={"a": "x", "b": "y"},
            match_score=1.0, match_type="exact", order=1,
        )
        mh2 = MatchHypothesis(
            base_relation_id="r2", target_relation_id="r2t",
            entity_mapping={"b": "y", "c": "z"},  # b->y consistent
            match_score=1.0, match_type="exact", order=1,
        )
        kernel = _Kernel()
        kernel.add(mh1)
        assert is_consistent(kernel, mh2, base, target) is True

    def test_tiered_consistency_relation_conflict(self):
        """Second-order MH conflicts with existing relation mapping in kernel."""
        base = Case(
            name="base",
            entities={"a": _make_entity("a"), "b": _make_entity("b"),
                       "c": _make_entity("c"), "d": _make_entity("d")},
            relations={
                "r1": _make_relation("r1", "causes", ("a", "b")),
                "r2": _make_relation("r2", "causes", ("c", "d")),
                "r3": _make_relation("r3", "causes", ("r1", "r2"), order=2),
            },
        )
        target = Case(
            name="target",
            entities={"x": _make_entity("x"), "y": _make_entity("y"),
                       "w": _make_entity("w"), "z": _make_entity("z")},
            relations={
                "r1t": _make_relation("r1t", "causes", ("x", "y")),
                "r2t": _make_relation("r2t", "causes", ("w", "z")),
                "r3t": _make_relation("r3t", "causes", ("r2t", "r1t"), order=2),
                # r3t maps r2t->first arg, r1t->second arg
                # So r3 implies r1->r2t, r2->r1t
            },
        )
        # Kernel already has r1->r1t
        mh_r1 = MatchHypothesis(
            base_relation_id="r1", target_relation_id="r1t",
            entity_mapping={"a": "x", "b": "y"},
            match_score=1.0, match_type="exact", order=1,
        )
        # Second-order MH wants r3->r3t, which implies r1->r2t (conflict!)
        mh_r3 = MatchHypothesis(
            base_relation_id="r3", target_relation_id="r3t",
            entity_mapping={},  # higher-order, entity mapping via sub-relations
            match_score=1.0, match_type="exact", order=2,
        )
        kernel = _Kernel()
        kernel.add(mh_r1)
        assert is_consistent(kernel, mh_r3, base, target) is False


# ---------------------------------------------------------------------------
# _filter_valid_higher_order tests
# ---------------------------------------------------------------------------

class TestFilterValidHigherOrder:
    def test_first_order_always_kept(self):
        base, target, mh = _simple_base_target()
        result = _filter_valid_higher_order([mh], base, target)
        assert result == [mh]

    def test_second_order_kept_when_first_order_exists(self):
        base = Case(
            name="base",
            entities={"a": _make_entity("a"), "b": _make_entity("b"),
                       "c": _make_entity("c"), "d": _make_entity("d")},
            relations={
                "r1": _make_relation("r1", "causes", ("a", "b")),
                "r2": _make_relation("r2", "causes", ("c", "d")),
                "r3": _make_relation("r3", "causes", ("r1", "r2"), order=2),
            },
        )
        target = Case(
            name="target",
            entities={"x": _make_entity("x"), "y": _make_entity("y"),
                       "w": _make_entity("w"), "z": _make_entity("z")},
            relations={
                "r1t": _make_relation("r1t", "causes", ("x", "y")),
                "r2t": _make_relation("r2t", "causes", ("w", "z")),
                "r3t": _make_relation("r3t", "causes", ("r1t", "r2t"), order=2),
            },
        )
        mh1 = MatchHypothesis(
            base_relation_id="r1", target_relation_id="r1t",
            entity_mapping={"a": "x", "b": "y"},
            match_score=1.0, match_type="exact", order=1,
        )
        mh2 = MatchHypothesis(
            base_relation_id="r2", target_relation_id="r2t",
            entity_mapping={"c": "w", "d": "z"},
            match_score=1.0, match_type="exact", order=1,
        )
        mh3 = MatchHypothesis(
            base_relation_id="r3", target_relation_id="r3t",
            entity_mapping={},
            match_score=1.0, match_type="exact", order=2,
        )
        result = _filter_valid_higher_order([mh1, mh2, mh3], base, target)
        assert len(result) == 3

    def test_second_order_discarded_when_first_order_missing(self):
        base = Case(
            name="base",
            entities={"a": _make_entity("a"), "b": _make_entity("b"),
                       "c": _make_entity("c"), "d": _make_entity("d")},
            relations={
                "r1": _make_relation("r1", "causes", ("a", "b")),
                "r2": _make_relation("r2", "causes", ("c", "d")),
                "r3": _make_relation("r3", "causes", ("r1", "r2"), order=2),
            },
        )
        target = Case(
            name="target",
            entities={"x": _make_entity("x"), "y": _make_entity("y"),
                       "w": _make_entity("w"), "z": _make_entity("z")},
            relations={
                "r1t": _make_relation("r1t", "causes", ("x", "y")),
                "r2t": _make_relation("r2t", "causes", ("w", "z")),
                "r3t": _make_relation("r3t", "causes", ("r1t", "r2t"), order=2),
            },
        )
        # Only have r1->r1t, missing r2->r2t
        mh1 = MatchHypothesis(
            base_relation_id="r1", target_relation_id="r1t",
            entity_mapping={"a": "x", "b": "y"},
            match_score=1.0, match_type="exact", order=1,
        )
        mh3 = MatchHypothesis(
            base_relation_id="r3", target_relation_id="r3t",
            entity_mapping={},
            match_score=1.0, match_type="exact", order=2,
        )
        result = _filter_valid_higher_order([mh1, mh3], base, target)
        assert len(result) == 1  # Only mh1 kept
        assert result[0].base_relation_id == "r1"


# ---------------------------------------------------------------------------
# remove_subset_kernels tests
# ---------------------------------------------------------------------------

class TestRemoveSubsetKernels:
    def test_empty_list(self):
        assert remove_subset_kernels([]) == []

    def test_no_subsets(self):
        k1 = _Kernel()
        k1.relation_mapping = {"r1": "r1t"}
        k2 = _Kernel()
        k2.relation_mapping = {"r2": "r2t"}
        result = remove_subset_kernels([k1, k2])
        assert len(result) == 2

    def test_strict_subset_removed(self):
        k1 = _Kernel()
        k1.relation_mapping = {"r1": "r1t"}
        k2 = _Kernel()
        k2.relation_mapping = {"r1": "r1t", "r2": "r2t"}
        result = remove_subset_kernels([k1, k2])
        assert len(result) == 1
        assert result[0].relation_mapping == {"r1": "r1t", "r2": "r2t"}

    def test_exact_duplicate_deduplicated(self):
        k1 = _Kernel()
        k1.relation_mapping = {"r1": "r1t"}
        k2 = _Kernel()
        k2.relation_mapping = {"r1": "r1t"}
        result = remove_subset_kernels([k1, k2])
        assert len(result) == 1


# ---------------------------------------------------------------------------
# build_kernels basic tests
# ---------------------------------------------------------------------------

class TestBuildKernels:
    def test_empty_mhs_returns_empty(self):
        base, target, _ = _simple_base_target()
        result = build_kernels([], base, target)
        assert result == []

    def test_single_mh_produces_single_kernel(self):
        base, target, mh = _simple_base_target()
        result = build_kernels([mh], base, target)
        assert len(result) == 1
        mapping = result[0]
        assert mapping.entity_mapping == {"a": "x", "b": "y"}
        assert mapping.coverage == 1.0
        assert mapping.max_order_matched == 1

    def test_two_consistent_mhs_merged_into_one_kernel(self):
        base = Case(
            name="base",
            entities={"a": _make_entity("a"), "b": _make_entity("b"),
                       "c": _make_entity("c")},
            relations={
                "r1": _make_relation("r1", "causes", ("a", "b")),
                "r2": _make_relation("r2", "causes", ("b", "c")),
            },
        )
        target = Case(
            name="target",
            entities={"x": _make_entity("x"), "y": _make_entity("y"),
                       "z": _make_entity("z")},
            relations={
                "r1t": _make_relation("r1t", "causes", ("x", "y")),
                "r2t": _make_relation("r2t", "causes", ("y", "z")),
            },
        )
        mh1 = MatchHypothesis(
            base_relation_id="r1", target_relation_id="r1t",
            entity_mapping={"a": "x", "b": "y"},
            match_score=1.0, match_type="exact", order=1,
        )
        mh2 = MatchHypothesis(
            base_relation_id="r2", target_relation_id="r2t",
            entity_mapping={"b": "y", "c": "z"},
            match_score=1.0, match_type="exact", order=1,
        )
        result = build_kernels([mh1, mh2], base, target)
        # Should produce one kernel with both MHs (after dedup)
        best = result[0]
        assert len(best.match_hypotheses) == 2
        assert best.entity_mapping == {"a": "x", "b": "y", "c": "z"}
        assert best.coverage == 1.0

    def test_second_order_seed_includes_first_order_mhs(self):
        """Seeding from a second-order MH should pull in implied first-order MHs."""
        base = Case(
            name="base",
            entities={"a": _make_entity("a"), "b": _make_entity("b"),
                       "c": _make_entity("c"), "d": _make_entity("d")},
            relations={
                "r1": _make_relation("r1", "causes", ("a", "b")),
                "r2": _make_relation("r2", "causes", ("c", "d")),
                "r3": _make_relation("r3", "causes", ("r1", "r2"), order=2),
            },
        )
        target = Case(
            name="target",
            entities={"x": _make_entity("x"), "y": _make_entity("y"),
                       "w": _make_entity("w"), "z": _make_entity("z")},
            relations={
                "r1t": _make_relation("r1t", "causes", ("x", "y")),
                "r2t": _make_relation("r2t", "causes", ("w", "z")),
                "r3t": _make_relation("r3t", "causes", ("r1t", "r2t"), order=2),
            },
        )
        mh1 = MatchHypothesis(
            base_relation_id="r1", target_relation_id="r1t",
            entity_mapping={"a": "x", "b": "y"},
            match_score=1.0, match_type="exact", order=1,
        )
        mh2 = MatchHypothesis(
            base_relation_id="r2", target_relation_id="r2t",
            entity_mapping={"c": "w", "d": "z"},
            match_score=1.0, match_type="exact", order=1,
        )
        mh3 = MatchHypothesis(
            base_relation_id="r3", target_relation_id="r3t",
            entity_mapping={},
            match_score=1.0, match_type="exact", order=2,
        )
        result = build_kernels([mh1, mh2, mh3], base, target)
        best = result[0]
        assert len(best.match_hypotheses) == 3
        assert best.max_order_matched == 2
        assert best.structural_eval_score >= 5.0  # 1+1+3

    def test_scoring_prefers_higher_order(self):
        """A kernel with a second-order MH should score higher than first-order-only."""
        base = Case(
            name="base",
            entities={"a": _make_entity("a"), "b": _make_entity("b"),
                       "c": _make_entity("c"), "d": _make_entity("d")},
            relations={
                "r1": _make_relation("r1", "causes", ("a", "b")),
                "r2": _make_relation("r2", "causes", ("c", "d")),
                "r3": _make_relation("r3", "causes", ("r1", "r2"), order=2),
            },
        )
        target = Case(
            name="target",
            entities={"x": _make_entity("x"), "y": _make_entity("y"),
                       "w": _make_entity("w"), "z": _make_entity("z")},
            relations={
                "r1t": _make_relation("r1t", "causes", ("x", "y")),
                "r2t": _make_relation("r2t", "causes", ("w", "z")),
                "r3t": _make_relation("r3t", "causes", ("r1t", "r2t"), order=2),
            },
        )
        mh1 = MatchHypothesis(
            base_relation_id="r1", target_relation_id="r1t",
            entity_mapping={"a": "x", "b": "y"},
            match_score=1.0, match_type="exact", order=1,
        )
        mh2 = MatchHypothesis(
            base_relation_id="r2", target_relation_id="r2t",
            entity_mapping={"c": "w", "d": "z"},
            match_score=1.0, match_type="exact", order=1,
        )
        mh3 = MatchHypothesis(
            base_relation_id="r3", target_relation_id="r3t",
            entity_mapping={},
            match_score=1.0, match_type="exact", order=2,
        )
        # Full kernel (with second-order)
        full = build_kernels([mh1, mh2, mh3], base, target)
        # First-order only
        first_only = build_kernels([mh1, mh2], base, target)
        assert full[0].structural_eval_score > first_only[0].structural_eval_score

    def test_fuzzy_score_propagated(self):
        base, target, _ = _simple_base_target()
        mh = MatchHypothesis(
            base_relation_id="r1", target_relation_id="r1t",
            entity_mapping={"a": "x", "b": "y"},
            match_score=0.7, match_type="fuzzy", order=1,
        )
        result = build_kernels([mh], base, target)
        assert result[0].structural_eval_score == pytest.approx(0.7, abs=0.01)

    def test_confidence_weighting(self):
        base = Case(
            name="base",
            entities={"a": _make_entity("a"), "b": _make_entity("b")},
            relations={"r1": _make_relation("r1", "causes", ("a", "b"),
                                            confidence=0.5)},
        )
        target = Case(
            name="target",
            entities={"x": _make_entity("x"), "y": _make_entity("y")},
            relations={"r1t": _make_relation("r1t", "causes", ("x", "y"),
                                             confidence=0.5)},
        )
        mh = MatchHypothesis(
            base_relation_id="r1", target_relation_id="r1t",
            entity_mapping={"a": "x", "b": "y"},
            match_score=1.0, match_type="exact", order=1,
        )
        result = build_kernels([mh], base, target)
        # score = 1.0 * 1.0 * sqrt(0.5*0.5) = 0.5
        assert result[0].structural_eval_score == pytest.approx(0.5, abs=0.01)


# ---------------------------------------------------------------------------
# Test Case 6: Constraint Verification — greedy trap avoidance
# ---------------------------------------------------------------------------

class TestCase6ConstraintVerification:
    """Verify the greedy trap is avoided: a1 must map to b1, not b4."""

    @staticmethod
    def _build_mhs() -> tuple[list[MatchHypothesis], Case, Case]:
        base = tc6.constraint_base
        target = tc6.constraint_target
        # MHs that Phase 1 would produce for this case:
        # r1(a1,a2) can match r1t(b1,b2) — exact
        mh_r1_r1t = MatchHypothesis(
            base_relation_id="r1", target_relation_id="r1t",
            entity_mapping={"a1": "b1", "a2": "b2"},
            match_score=1.0, match_type="exact", order=1,
        )
        # r1(a1,a2) can match r4t(b4,b2) — exact (distractor!)
        mh_r1_r4t = MatchHypothesis(
            base_relation_id="r1", target_relation_id="r4t",
            entity_mapping={"a1": "b4", "a2": "b2"},
            match_score=1.0, match_type="exact", order=1,
        )
        # r2(a2,a3) can match r2t(b2,b3) — exact
        mh_r2_r2t = MatchHypothesis(
            base_relation_id="r2", target_relation_id="r2t",
            entity_mapping={"a2": "b2", "a3": "b3"},
            match_score=1.0, match_type="exact", order=1,
        )
        # r3(r1,r2) can match r3t(r1t,r2t) — exact (second-order)
        mh_r3_r3t = MatchHypothesis(
            base_relation_id="r3", target_relation_id="r3t",
            entity_mapping={},
            match_score=1.0, match_type="exact", order=2,
        )
        return [mh_r1_r1t, mh_r1_r4t, mh_r2_r2t, mh_r3_r3t], base, target

    def test_a1_maps_to_b1_not_b4(self):
        mhs, base, target = self._build_mhs()
        result = build_kernels(mhs, base, target)
        best = result[0]
        assert best.entity_mapping["a1"] == "b1", (
            "Greedy trap: a1 should map to b1 (preserving second-order r3->r3t), "
            f"but got a1->{best.entity_mapping.get('a1')}"
        )

    def test_all_three_relations_mapped(self):
        mhs, base, target = self._build_mhs()
        result = build_kernels(mhs, base, target)
        best = result[0]
        mapped_base = {mh.base_relation_id for mh in best.match_hypotheses}
        assert mapped_base == {"r1", "r2", "r3"}

    def test_second_order_match_present(self):
        mhs, base, target = self._build_mhs()
        result = build_kernels(mhs, base, target)
        best = result[0]
        assert best.max_order_matched == 2

    def test_score_meets_minimum(self):
        mhs, base, target = self._build_mhs()
        result = build_kernels(mhs, base, target)
        best = result[0]
        assert best.structural_eval_score >= tc6.expected.expected_min_score

    def test_full_coverage(self):
        mhs, base, target = self._build_mhs()
        result = build_kernels(mhs, base, target)
        best = result[0]
        assert best.coverage == pytest.approx(1.0)

    def test_expected_entity_mapping(self):
        mhs, base, target = self._build_mhs()
        result = build_kernels(mhs, base, target)
        best = result[0]
        for base_eid, target_eid in tc6.expected.entity_mapping.items():
            assert best.entity_mapping.get(base_eid) == target_eid, (
                f"Expected {base_eid}->{target_eid}, got "
                f"{base_eid}->{best.entity_mapping.get(base_eid)}"
            )

    def test_expected_relation_mapping(self):
        mhs, base, target = self._build_mhs()
        result = build_kernels(mhs, base, target)
        best = result[0]
        rel_map = {mh.base_relation_id: mh.target_relation_id
                   for mh in best.match_hypotheses}
        for base_rid, target_rid in tc6.expected.relation_mapping.items():
            assert rel_map.get(base_rid) == target_rid


# ---------------------------------------------------------------------------
# Test Case 9: False Positive Rejection
# ---------------------------------------------------------------------------

class TestCase9FalsePositive:
    """Verify no valid kernel is produced for structurally incompatible domains."""

    @staticmethod
    def _build_mhs() -> tuple[list[MatchHypothesis], Case, Case]:
        base = tc9.false_pos_base
        target = tc9.false_pos_target
        # MHs that Phase 1 would produce:
        # r1(sensor,controller) matches r1t(initiator,amplifier) — exact
        mh_r1 = MatchHypothesis(
            base_relation_id="r1", target_relation_id="r1t",
            entity_mapping={"sensor": "initiator", "controller": "amplifier"},
            match_score=1.0, match_type="exact", order=1,
        )
        # r2(controller,error) matches r2t(amplifier,output) — exact
        mh_r2 = MatchHypothesis(
            base_relation_id="r2", target_relation_id="r2t",
            entity_mapping={"controller": "amplifier", "error": "output"},
            match_score=1.0, match_type="exact", order=1,
        )
        # r3(inhibits) CANNOT match r3t(enables) — compatibility 0.0
        # So no MH for r3->r3t
        # r4(modulates(r3,r1)) cannot match r4t(modulates(r3t,r1t)) because
        # r3->r3t doesn't exist
        # So mh pool is only [mh_r1, mh_r2]
        return [mh_r1, mh_r2], base, target

    def test_max_coverage_below_threshold(self):
        """Best achievable coverage is 2/4 = 0.5 < 0.6 threshold."""
        mhs, base, target = self._build_mhs()
        result = build_kernels(mhs, base, target)
        # build_kernels itself doesn't enforce coverage threshold —
        # that's done in sme.py. But we can verify the coverage value.
        if result:
            best = result[0]
            assert best.coverage < 0.6, (
                f"Coverage should be < 0.6 for false positive case, got {best.coverage}"
            )

    def test_only_two_relations_mappable(self):
        """At most r1->r1t and r2->r2t can be in any kernel."""
        mhs, base, target = self._build_mhs()
        result = build_kernels(mhs, base, target)
        if result:
            best = result[0]
            assert len(best.match_hypotheses) <= 2

    def test_no_second_order_match(self):
        """r4->r4t should not appear (depends on non-existent r3->r3t)."""
        mhs, base, target = self._build_mhs()
        result = build_kernels(mhs, base, target)
        for mapping in result:
            for mh in mapping.match_hypotheses:
                assert mh.order == 1, "No second-order match should exist"

    def test_unmapped_relations_include_r3_and_r4(self):
        """r3 and r4 should be in unmapped_base_relations."""
        mhs, base, target = self._build_mhs()
        result = build_kernels(mhs, base, target)
        if result:
            best = result[0]
            assert "r3" in best.unmapped_base_relations
            assert "r4" in best.unmapped_base_relations


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_no_compatible_mhs(self):
        """Two MHs that conflict with each other produce separate kernels."""
        base = Case(
            name="base",
            entities={"a": _make_entity("a"), "b": _make_entity("b")},
            relations={
                "r1": _make_relation("r1", "causes", ("a", "b")),
            },
        )
        target = Case(
            name="target",
            entities={"x": _make_entity("x"), "y": _make_entity("y"),
                       "z": _make_entity("z")},
            relations={
                "r1t": _make_relation("r1t", "causes", ("x", "y")),
                "r2t": _make_relation("r2t", "causes", ("x", "z")),
            },
        )
        mh1 = MatchHypothesis(
            base_relation_id="r1", target_relation_id="r1t",
            entity_mapping={"a": "x", "b": "y"},
            match_score=1.0, match_type="exact", order=1,
        )
        mh2 = MatchHypothesis(
            base_relation_id="r1", target_relation_id="r2t",
            entity_mapping={"a": "x", "b": "z"},
            match_score=1.0, match_type="exact", order=1,
        )
        result = build_kernels([mh1, mh2], base, target)
        # Both map r1, so they can't coexist. Should get 2 kernels
        # (but after dedup they might collapse if identical relation_mapping)
        # Actually they have different relation_mappings, so both survive
        assert len(result) == 2

    def test_top_k_limit(self):
        """Verify top_k parameter limits output."""
        base, target, mh = _simple_base_target()
        result = build_kernels([mh], base, target, top_k=0)
        assert result == []

    def test_unmapped_base_relations_tracked(self):
        base = Case(
            name="base",
            entities={"a": _make_entity("a"), "b": _make_entity("b"),
                       "c": _make_entity("c")},
            relations={
                "r1": _make_relation("r1", "causes", ("a", "b")),
                "r2": _make_relation("r2", "inhibits", ("b", "c")),
            },
        )
        target = Case(
            name="target",
            entities={"x": _make_entity("x"), "y": _make_entity("y")},
            relations={
                "r1t": _make_relation("r1t", "causes", ("x", "y")),
            },
        )
        mh = MatchHypothesis(
            base_relation_id="r1", target_relation_id="r1t",
            entity_mapping={"a": "x", "b": "y"},
            match_score=1.0, match_type="exact", order=1,
        )
        result = build_kernels([mh], base, target)
        assert "r2" in result[0].unmapped_base_relations
