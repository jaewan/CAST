"""Tests for cast_sme/ontology.py.

Covers:
- RELATION_ONTOLOGY structure and completeness
- COMPATIBILITY_MATRIX symmetry and value bounds
- get_match_score: exact, fuzzy, symmetric, and incompatible pairs
- validate_relation_type: known and unknown types
"""

import pytest

from cast_sme.ontology import (
    COMPATIBILITY_MATRIX,
    RELATION_ONTOLOGY,
    get_match_score,
    validate_relation_type,
)


# ---------------------------------------------------------------------------
# RELATION_ONTOLOGY
# ---------------------------------------------------------------------------

class TestRelationOntology:
    def test_all_expected_types_present(self) -> None:
        expected = {
            # causal
            "causes", "enables", "inhibits", "triggers", "regulates",
            # temporal
            "precedes",
            # structural
            "contains", "transforms", "competes_with", "depends_on",
            # functional
            "optimizes", "allocates",
            # higher-order
            "modulates", "overrides",
        }
        assert expected == set(RELATION_ONTOLOGY.keys())

    def test_each_entry_has_required_keys(self) -> None:
        for rtype, meta in RELATION_ONTOLOGY.items():
            assert "arity" in meta, f"'{rtype}' missing 'arity'"
            assert "category" in meta, f"'{rtype}' missing 'category'"
            assert "description" in meta, f"'{rtype}' missing 'description'"

    def test_all_arities_are_2(self) -> None:
        # Current ontology is binary (arity=2) for all types
        for rtype, meta in RELATION_ONTOLOGY.items():
            assert meta["arity"] == 2, f"'{rtype}' has arity {meta['arity']}, expected 2"

    def test_categories_are_valid_strings(self) -> None:
        valid_categories = {"causal", "temporal", "structural", "functional", "higher_order"}
        for rtype, meta in RELATION_ONTOLOGY.items():
            assert meta["category"] in valid_categories, (
                f"'{rtype}' has unknown category '{meta['category']}'"
            )

    def test_descriptions_are_non_empty_strings(self) -> None:
        for rtype, meta in RELATION_ONTOLOGY.items():
            assert isinstance(meta["description"], str) and meta["description"], (
                f"'{rtype}' has empty or non-string description"
            )


# ---------------------------------------------------------------------------
# COMPATIBILITY_MATRIX
# ---------------------------------------------------------------------------

class TestCompatibilityMatrix:
    def test_scores_are_in_open_unit_interval(self) -> None:
        """Fuzzy scores must be strictly between 0 and 1 (exclusive)."""
        for pair, score in COMPATIBILITY_MATRIX.items():
            assert 0.0 < score < 1.0, (
                f"Pair {pair} has score {score} outside (0, 1)"
            )

    def test_matrix_is_symmetric(self) -> None:
        """For every (a, b) entry, (b, a) must either be absent (symmetry
        handled by get_match_score) or have the same score."""
        for (a, b), score in COMPATIBILITY_MATRIX.items():
            reverse_score = COMPATIBILITY_MATRIX.get((b, a))
            if reverse_score is not None:
                assert reverse_score == score, (
                    f"Asymmetric entries: ({a},{b})={score} but ({b},{a})={reverse_score}"
                )

    def test_all_types_in_matrix_are_defined_in_ontology(self) -> None:
        for (a, b) in COMPATIBILITY_MATRIX:
            assert a in RELATION_ONTOLOGY, f"Unknown type '{a}' in COMPATIBILITY_MATRIX"
            assert b in RELATION_ONTOLOGY, f"Unknown type '{b}' in COMPATIBILITY_MATRIX"

    def test_no_self_pairs_in_matrix(self) -> None:
        """Self-pairs (a, a) should not appear; get_match_score handles them."""
        for (a, b) in COMPATIBILITY_MATRIX:
            assert a != b, f"Self-pair ({a}, {a}) in COMPATIBILITY_MATRIX"

    def test_all_expected_pairs_present(self) -> None:
        """Spot-check the spec-defined pairs exist with correct scores."""
        expected = {
            ("causes",    "enables"):    0.7,
            ("causes",    "triggers"):   0.8,
            ("enables",   "triggers"):   0.7,
            ("inhibits",  "regulates"):  0.6,
            ("regulates", "modulates"):  0.7,
            ("contains",  "depends_on"): 0.4,
            ("precedes",  "causes"):     0.4,
            ("triggers",  "precedes"):   0.5,
            ("optimizes", "regulates"):  0.5,
            ("allocates", "transforms"): 0.4,
        }
        for pair, score in expected.items():
            actual = COMPATIBILITY_MATRIX.get(pair) or COMPATIBILITY_MATRIX.get(
                (pair[1], pair[0])
            )
            assert actual == score, (
                f"Pair {pair}: expected score {score}, got {actual}"
            )


# ---------------------------------------------------------------------------
# get_match_score
# ---------------------------------------------------------------------------

class TestGetMatchScore:

    # --- Exact matches ---

    def test_exact_match_returns_1(self) -> None:
        assert get_match_score("causes", "causes") == 1.0

    def test_exact_match_all_types(self) -> None:
        for rtype in RELATION_ONTOLOGY:
            assert get_match_score(rtype, rtype) == 1.0, (
                f"Exact match for '{rtype}' should be 1.0"
            )

    # --- Fuzzy matches (spec-defined pairs) ---

    def test_causes_enables_fuzzy(self) -> None:
        assert get_match_score("causes", "enables") == 0.7

    def test_causes_triggers_fuzzy(self) -> None:
        assert get_match_score("causes", "triggers") == 0.8

    def test_enables_triggers_fuzzy(self) -> None:
        assert get_match_score("enables", "triggers") == 0.7

    def test_inhibits_regulates_fuzzy(self) -> None:
        assert get_match_score("inhibits", "regulates") == 0.6

    def test_regulates_modulates_fuzzy(self) -> None:
        assert get_match_score("regulates", "modulates") == 0.7

    def test_contains_depends_on_fuzzy(self) -> None:
        assert get_match_score("contains", "depends_on") == 0.4

    def test_precedes_causes_fuzzy(self) -> None:
        assert get_match_score("precedes", "causes") == 0.4

    def test_triggers_precedes_fuzzy(self) -> None:
        assert get_match_score("triggers", "precedes") == 0.5

    def test_optimizes_regulates_fuzzy(self) -> None:
        assert get_match_score("optimizes", "regulates") == 0.5

    def test_allocates_transforms_fuzzy(self) -> None:
        assert get_match_score("allocates", "transforms") == 0.4

    # --- Symmetry ---

    def test_symmetric_causes_enables(self) -> None:
        assert get_match_score("causes", "enables") == get_match_score("enables", "causes")

    def test_symmetric_causes_triggers(self) -> None:
        assert get_match_score("causes", "triggers") == get_match_score("triggers", "causes")

    def test_symmetric_enables_triggers(self) -> None:
        assert get_match_score("enables", "triggers") == get_match_score("triggers", "enables")

    def test_symmetric_inhibits_regulates(self) -> None:
        assert get_match_score("inhibits", "regulates") == get_match_score("regulates", "inhibits")

    def test_symmetric_regulates_modulates(self) -> None:
        assert get_match_score("regulates", "modulates") == get_match_score("modulates", "regulates")

    def test_symmetric_all_matrix_pairs(self) -> None:
        for (a, b) in COMPATIBILITY_MATRIX:
            assert get_match_score(a, b) == get_match_score(b, a), (
                f"Asymmetric result for ({a}, {b})"
            )

    # --- Incompatible pairs ---

    def test_incompatible_inhibits_enables(self) -> None:
        """inhibits and enables are opposite in polarity — must be 0."""
        assert get_match_score("inhibits", "enables") == 0.0

    def test_incompatible_causes_inhibits(self) -> None:
        assert get_match_score("causes", "inhibits") == 0.0

    def test_incompatible_transforms_causes(self) -> None:
        assert get_match_score("transforms", "causes") == 0.0

    def test_incompatible_overrides_causes(self) -> None:
        assert get_match_score("overrides", "causes") == 0.0

    def test_incompatible_competes_with_causes(self) -> None:
        assert get_match_score("competes_with", "causes") == 0.0

    def test_incompatible_allocates_causes(self) -> None:
        assert get_match_score("allocates", "causes") == 0.0

    def test_incompatible_modulates_causes(self) -> None:
        assert get_match_score("modulates", "causes") == 0.0

    def test_incompatible_precedes_inhibits(self) -> None:
        assert get_match_score("precedes", "inhibits") == 0.0

    # --- Unknown type handling ---

    def test_unknown_type_vs_known_returns_0(self) -> None:
        assert get_match_score("unknown_type", "causes") == 0.0

    def test_unknown_vs_unknown_different_strings_returns_0(self) -> None:
        assert get_match_score("foo", "bar") == 0.0

    def test_unknown_vs_itself_returns_1(self) -> None:
        """Even unknown types match themselves exactly (same string)."""
        assert get_match_score("unknown_type", "unknown_type") == 1.0

    # --- Score range ---

    def test_all_scores_non_negative(self) -> None:
        types = list(RELATION_ONTOLOGY.keys())
        for a in types:
            for b in types:
                score = get_match_score(a, b)
                assert score >= 0.0, f"Negative score for ({a}, {b}): {score}"

    def test_all_scores_at_most_1(self) -> None:
        types = list(RELATION_ONTOLOGY.keys())
        for a in types:
            for b in types:
                score = get_match_score(a, b)
                assert score <= 1.0, f"Score > 1 for ({a}, {b}): {score}"


# ---------------------------------------------------------------------------
# validate_relation_type
# ---------------------------------------------------------------------------

class TestValidateRelationType:
    def test_known_types_are_valid(self) -> None:
        for rtype in RELATION_ONTOLOGY:
            assert validate_relation_type(rtype), f"Known type '{rtype}' rejected"

    def test_unknown_type_is_invalid(self) -> None:
        assert not validate_relation_type("explodes")

    def test_empty_string_is_invalid(self) -> None:
        assert not validate_relation_type("")

    def test_case_sensitive(self) -> None:
        assert not validate_relation_type("Causes")
        assert not validate_relation_type("CAUSES")

    def test_partial_name_is_invalid(self) -> None:
        assert not validate_relation_type("cause")
        assert not validate_relation_type("modulate")

    @pytest.mark.parametrize("rtype", list(RELATION_ONTOLOGY.keys()))
    def test_parametrized_all_known_types(self, rtype: str) -> None:
        assert validate_relation_type(rtype)
