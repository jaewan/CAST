"""Tests for Phase 4: candidate inference generation.

Verifies:
- Fully-mapped unmapped relations produce CandidateInferences
- Partially-mapped unmapped relations do NOT produce inferences
- Test Case 5: r6 in unmapped_base_relations, env_change blocks inference
- Test Case 8: r3 and r5 in unmapped_base_relations, p4 blocks inferences
- Higher-order unmapped relations with mapped relation arguments
- Explanation string is human-readable
"""

from __future__ import annotations

import pytest

from cast_sme.inference import generate_inferences
from cast_sme.representations import (
    Case,
    CandidateInference,
    Entity,
    MatchHypothesis,
    Relation,
    StructuralMapping,
)
from cast_sme.tests.test_cases import (
    case_natural_selection_gradient_descent as tc5,
    case_partial_match as tc8,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ent(eid: str, label: str = "") -> Entity:
    return Entity(id=eid, label=label or eid, entity_type="node",
                  attributes={}, level=0, confidence=1.0)


def _rel(rid: str, rtype: str, args: tuple[str, ...],
         order: int = 1) -> Relation:
    return Relation(id=rid, relation_type=rtype, arguments=args,
                    order=order, level=order, confidence=1.0)


def _sm(mhs: list[MatchHypothesis], entity_map: dict[str, str],
        unmapped: list[str]) -> StructuralMapping:
    return StructuralMapping(
        match_hypotheses=mhs,
        entity_mapping=entity_map,
        structural_eval_score=0.0,
        coverage=0.0,
        max_order_matched=max((m.order for m in mhs), default=0),
        unmapped_base_relations=unmapped,
    )


# ---------------------------------------------------------------------------
# Basic inference generation
# ---------------------------------------------------------------------------

class TestGenerateInferences:
    def test_no_unmapped_produces_no_inferences(self):
        base = Case(name="b", entities={"a": _ent("a"), "b": _ent("b")},
                    relations={"r1": _rel("r1", "causes", ("a", "b"))})
        target = Case(name="t", entities={"x": _ent("x"), "y": _ent("y")},
                      relations={"r1t": _rel("r1t", "causes", ("x", "y"))})
        mh = MatchHypothesis(base_relation_id="r1", target_relation_id="r1t",
                             entity_mapping={"a": "x", "b": "y"},
                             match_score=1.0, match_type="exact", order=1)
        sm = _sm([mh], {"a": "x", "b": "y"}, unmapped=[])
        infs = generate_inferences(base, target, sm)
        assert infs == []

    def test_fully_mapped_args_produce_inference(self):
        base = Case(
            name="b",
            entities={"a": _ent("a"), "b": _ent("b"), "c": _ent("c")},
            relations={
                "r1": _rel("r1", "causes", ("a", "b")),
                "r2": _rel("r2", "inhibits", ("b", "c")),
            },
        )
        target = Case(
            name="t",
            entities={"x": _ent("x"), "y": _ent("y"), "z": _ent("z")},
            relations={"r1t": _rel("r1t", "causes", ("x", "y"))},
        )
        mh = MatchHypothesis(base_relation_id="r1", target_relation_id="r1t",
                             entity_mapping={"a": "x", "b": "y"},
                             match_score=1.0, match_type="exact", order=1)
        sm = _sm([mh], {"a": "x", "b": "y", "c": "z"}, unmapped=["r2"])
        infs = generate_inferences(base, target, sm)
        assert len(infs) == 1
        inf = infs[0]
        assert inf.source_relation_id == "r2"
        assert inf.source_relation_type == "inhibits"
        assert inf.predicted_target_arguments == ("y", "z")
        assert inf.predicted_relation_type == "inhibits"

    def test_partially_mapped_args_no_inference(self):
        base = Case(
            name="b",
            entities={"a": _ent("a"), "b": _ent("b"), "c": _ent("c")},
            relations={
                "r1": _rel("r1", "causes", ("a", "b")),
                "r2": _rel("r2", "inhibits", ("b", "c")),
            },
        )
        target = Case(
            name="t",
            entities={"x": _ent("x"), "y": _ent("y")},
            relations={"r1t": _rel("r1t", "causes", ("x", "y"))},
        )
        mh = MatchHypothesis(base_relation_id="r1", target_relation_id="r1t",
                             entity_mapping={"a": "x", "b": "y"},
                             match_score=1.0, match_type="exact", order=1)
        # c is NOT in entity_map
        sm = _sm([mh], {"a": "x", "b": "y"}, unmapped=["r2"])
        infs = generate_inferences(base, target, sm)
        assert infs == []

    def test_higher_order_with_mapped_relation_args(self):
        """Second-order unmapped relation whose relation args are all mapped."""
        base = Case(
            name="b",
            entities={"a": _ent("a"), "b": _ent("b"),
                      "c": _ent("c"), "d": _ent("d")},
            relations={
                "r1": _rel("r1", "causes", ("a", "b")),
                "r2": _rel("r2", "causes", ("c", "d")),
                "r3": _rel("r3", "modulates", ("r1", "r2"), order=2),
            },
        )
        target = Case(
            name="t",
            entities={"x": _ent("x"), "y": _ent("y"),
                      "w": _ent("w"), "z": _ent("z")},
            relations={
                "r1t": _rel("r1t", "causes", ("x", "y")),
                "r2t": _rel("r2t", "causes", ("w", "z")),
            },
        )
        mh1 = MatchHypothesis(base_relation_id="r1", target_relation_id="r1t",
                              entity_mapping={"a": "x", "b": "y"},
                              match_score=1.0, match_type="exact", order=1)
        mh2 = MatchHypothesis(base_relation_id="r2", target_relation_id="r2t",
                              entity_mapping={"c": "w", "d": "z"},
                              match_score=1.0, match_type="exact", order=1)
        sm = _sm([mh1, mh2],
                 {"a": "x", "b": "y", "c": "w", "d": "z"},
                 unmapped=["r3"])
        infs = generate_inferences(base, target, sm)
        assert len(infs) == 1
        assert infs[0].predicted_target_arguments == ("r1t", "r2t")
        assert infs[0].source_relation_type == "modulates"

    def test_explanation_contains_key_info(self):
        base = Case(
            name="b",
            entities={"a": _ent("a", "Alpha"), "b": _ent("b", "Beta"),
                      "c": _ent("c", "Gamma")},
            relations={
                "r1": _rel("r1", "causes", ("a", "b")),
                "r2": _rel("r2", "inhibits", ("b", "c")),
            },
        )
        target = Case(
            name="t",
            entities={"x": _ent("x", "X-ray"), "y": _ent("y", "Yankee"),
                      "z": _ent("z", "Zulu")},
            relations={"r1t": _rel("r1t", "causes", ("x", "y"))},
        )
        mh = MatchHypothesis(base_relation_id="r1", target_relation_id="r1t",
                             entity_mapping={"a": "x", "b": "y"},
                             match_score=1.0, match_type="exact", order=1)
        sm = _sm([mh], {"a": "x", "b": "y", "c": "z"}, unmapped=["r2"])
        infs = generate_inferences(base, target, sm)
        explanation = infs[0].explanation
        assert "inhibits" in explanation
        assert "r2" in explanation

    def test_supporting_mapping_is_entity_map(self):
        base = Case(
            name="b",
            entities={"a": _ent("a"), "b": _ent("b"), "c": _ent("c")},
            relations={
                "r1": _rel("r1", "causes", ("a", "b")),
                "r2": _rel("r2", "causes", ("b", "c")),
            },
        )
        target = Case(
            name="t",
            entities={"x": _ent("x"), "y": _ent("y"), "z": _ent("z")},
            relations={"r1t": _rel("r1t", "causes", ("x", "y"))},
        )
        mh = MatchHypothesis(base_relation_id="r1", target_relation_id="r1t",
                             entity_mapping={"a": "x", "b": "y"},
                             match_score=1.0, match_type="exact", order=1)
        entity_map = {"a": "x", "b": "y", "c": "z"}
        sm = _sm([mh], entity_map, unmapped=["r2"])
        infs = generate_inferences(base, target, sm)
        assert infs[0].supporting_mapping == entity_map


# ---------------------------------------------------------------------------
# Test Case 5: Natural Selection / Gradient Descent
# ---------------------------------------------------------------------------

class TestCase5Inference:
    """r6 = modulates(env_change, r2). env_change has no target counterpart.
    r6 must be in unmapped_base_relations. No fully specified inference for r6.
    """

    @staticmethod
    def _build_mapping() -> tuple[StructuralMapping, Case, Case]:
        base = tc5.natural_selection_base
        target = tc5.gradient_descent_target
        mhs = [
            MatchHypothesis(
                base_relation_id="r1", target_relation_id="r1t",
                entity_mapping={"variation": "noise", "population": "parameters"},
                match_score=1.0, match_type="exact", order=1),
            MatchHypothesis(
                base_relation_id="r2", target_relation_id="r2t",
                entity_mapping={"fitness": "loss", "selection": "update"},
                match_score=1.0, match_type="exact", order=1),
            MatchHypothesis(
                base_relation_id="r3", target_relation_id="r3t",
                entity_mapping={"selection": "update", "next_gen": "new_params"},
                match_score=1.0, match_type="exact", order=1),
            MatchHypothesis(
                base_relation_id="r4", target_relation_id="r4t",
                entity_mapping={"selection": "update", "fitness": "loss"},
                match_score=1.0, match_type="exact", order=1),
            MatchHypothesis(
                base_relation_id="r5", target_relation_id="r5t",
                entity_mapping={},
                match_score=1.0, match_type="exact", order=2),
        ]
        entity_map = tc5.expected.entity_mapping  # env_change NOT in map
        sm = StructuralMapping(
            match_hypotheses=mhs,
            entity_mapping=entity_map,
            structural_eval_score=0.0,
            coverage=5 / 6,
            max_order_matched=2,
            unmapped_base_relations=["r6"],
        )
        return sm, base, target

    def test_r6_in_unmapped(self):
        sm, _, _ = self._build_mapping()
        assert "r6" in sm.unmapped_base_relations

    def test_no_inference_for_r6(self):
        """env_change has no target counterpart, so r6 cannot produce an inference."""
        sm, base, target = self._build_mapping()
        infs = generate_inferences(base, target, sm)
        r6_infs = [i for i in infs if i.source_relation_id == "r6"]
        assert r6_infs == [], (
            "r6 should NOT produce a candidate inference because env_change "
            "has no target counterpart"
        )

    def test_no_inferences_at_all(self):
        """With env_change unmapped, no unmapped relation can be fully specified."""
        sm, base, target = self._build_mapping()
        infs = generate_inferences(base, target, sm)
        assert infs == []

    def test_coverage_is_five_sixths(self):
        sm, _, _ = self._build_mapping()
        assert sm.coverage == pytest.approx(5 / 6)


# ---------------------------------------------------------------------------
# Test Case 8: Partial Match Tolerance
# ---------------------------------------------------------------------------

class TestCase8Inference:
    """r3 = inhibits(p3, p4), r5 = regulates(p4, r1).
    p4 has no target counterpart. Both r3 and r5 in unmapped_base_relations.
    Neither can produce a fully specified inference.
    """

    @staticmethod
    def _build_mapping() -> tuple[StructuralMapping, Case, Case]:
        base = tc8.partial_base
        target = tc8.partial_target
        mhs = [
            MatchHypothesis(
                base_relation_id="r1", target_relation_id="r1t",
                entity_mapping={"p1": "q1", "p2": "q2"},
                match_score=1.0, match_type="exact", order=1),
            MatchHypothesis(
                base_relation_id="r2", target_relation_id="r2t",
                entity_mapping={"p2": "q2", "p3": "q3"},
                match_score=1.0, match_type="exact", order=1),
            MatchHypothesis(
                base_relation_id="r4", target_relation_id="r4t",
                entity_mapping={},
                match_score=1.0, match_type="exact", order=2),
        ]
        entity_map = tc8.expected.entity_mapping  # p4 NOT in map
        sm = StructuralMapping(
            match_hypotheses=mhs,
            entity_mapping=entity_map,
            structural_eval_score=0.0,
            coverage=3 / 5,
            max_order_matched=2,
            unmapped_base_relations=["r3", "r5"],
        )
        return sm, base, target

    def test_r3_and_r5_in_unmapped(self):
        sm, _, _ = self._build_mapping()
        assert "r3" in sm.unmapped_base_relations
        assert "r5" in sm.unmapped_base_relations

    def test_no_inference_for_r3(self):
        """r3 = inhibits(p3, p4). p4 unmapped -> no inference."""
        sm, base, target = self._build_mapping()
        infs = generate_inferences(base, target, sm)
        r3_infs = [i for i in infs if i.source_relation_id == "r3"]
        assert r3_infs == []

    def test_no_inference_for_r5(self):
        """r5 = regulates(p4, r1). p4 unmapped -> no inference."""
        sm, base, target = self._build_mapping()
        infs = generate_inferences(base, target, sm)
        r5_infs = [i for i in infs if i.source_relation_id == "r5"]
        assert r5_infs == []

    def test_coverage_meets_threshold(self):
        sm, _, _ = self._build_mapping()
        assert sm.coverage >= 0.6

    def test_partial_coverage_value(self):
        sm, _, _ = self._build_mapping()
        assert sm.coverage == pytest.approx(3 / 5)
