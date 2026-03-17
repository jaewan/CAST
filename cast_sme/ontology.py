"""Relation ontology and compatibility matrix for the Structure-Mapping Engine.

Defines the controlled vocabulary of relation types, their semantic categories,
and the fuzzy compatibility scores between related-but-non-identical types.

The compatibility matrix operationalises the insight that causal relations form
a family (causes, enables, triggers all express causal influence at different
strengths), so LLM-extracted representations that use slightly different relation
types for the same underlying structure can still be aligned.

Reference: Falkenhainer, Forbus & Gentner (1989), Section 3.
"""

from __future__ import annotations


# ---------------------------------------------------------------------------
# Relation ontology
# ---------------------------------------------------------------------------

RELATION_ONTOLOGY: dict[str, dict] = {
    # Causal relations
    "causes":        {"arity": 2, "category": "causal",
                      "description": "A causally produces or leads to B"},
    "enables":       {"arity": 2, "category": "causal",
                      "description": "A makes B possible without directly causing it"},
    "inhibits":      {"arity": 2, "category": "causal",
                      "description": "A prevents, reduces, or suppresses B"},
    "triggers":      {"arity": 2, "category": "causal",
                      "description": "A initiates or activates B"},
    "regulates":     {"arity": 2, "category": "causal",
                      "description": "A controls the rate, extent, or timing of B"},

    # Temporal relations
    "precedes":      {"arity": 2, "category": "temporal",
                      "description": "A occurs before B in time"},

    # Structural relations
    "contains":      {"arity": 2, "category": "structural",
                      "description": "A contains B as a component or part"},
    "transforms":    {"arity": 2, "category": "structural",
                      "description": "A is converted into or becomes B"},
    "competes_with": {"arity": 2, "category": "structural",
                      "description": "A and B compete for the same limited resource"},
    "depends_on":    {"arity": 2, "category": "structural",
                      "description": "A requires B to function or exist"},

    # Functional relations
    "optimizes":     {"arity": 2, "category": "functional",
                      "description": "A optimizes, maximizes, or minimizes B"},
    "allocates":     {"arity": 2, "category": "functional",
                      "description": "A distributes or assigns B among recipients"},

    # Higher-order meta-relations (typically order >= 2)
    "modulates":     {"arity": 2, "category": "higher_order",
                      "description": "Relation A affects the strength/nature of relation B"},
    "overrides":     {"arity": 2, "category": "higher_order",
                      "description": "Relation A supersedes or cancels relation B"},
}


# ---------------------------------------------------------------------------
# Compatibility matrix
# ---------------------------------------------------------------------------
# This is the COMPLETE matrix. All pairs not listed have compatibility 0.0.
# The matrix is symmetric: (a, b) implies (b, a).
# Only relations with genuine semantic overlap are listed; incompatible pairs
# (e.g., inhibits/enables) are intentionally absent so SME rejects false
# analogies where the structural polarity differs (Test Case 9).

COMPATIBILITY_MATRIX: dict[tuple[str, str], float] = {
    # Causal family — different strengths of causal influence
    ("causes",   "enables"):    0.7,
    ("causes",   "triggers"):   0.8,
    ("enables",  "triggers"):   0.7,

    # Inhibitory/regulatory family — different forms of control
    ("inhibits",  "regulates"): 0.6,
    ("regulates", "modulates"): 0.7,

    # Structural overlap
    ("contains",  "depends_on"): 0.4,

    # Temporal-causal crossover
    ("precedes",  "causes"):    0.4,
    ("triggers",  "precedes"):  0.5,

    # Functional family
    ("optimizes", "regulates"): 0.5,
    ("allocates", "transforms"): 0.4,
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_match_score(type_a: str, type_b: str) -> float:
    """Return the match score between two relation types.

    Returns:
        1.0  — exact match (same type)
        0.0  — incompatible (no structural correspondence)
        0<s<1 — fuzzy compatible pair; score reflects semantic proximity

    The score drives Phase 1 (local match identification): pairs with score
    0.0 are discarded immediately, exact matches score 1.0, and fuzzy matches
    receive reduced scores that propagate into the structural evaluation.
    """
    if type_a == type_b:
        return 1.0
    score = COMPATIBILITY_MATRIX.get((type_a, type_b), 0.0)
    if score == 0.0:
        score = COMPATIBILITY_MATRIX.get((type_b, type_a), 0.0)
    return score


def validate_relation_type(relation_type: str) -> bool:
    """Return True if *relation_type* is defined in RELATION_ONTOLOGY.

    Use this when constructing Cases from LLM-extracted text to catch
    hallucinated or misspelled relation types before running SME alignment.
    Unknown types will match nothing in Phase 1 and silently degrade
    alignment quality, so early validation is preferable.
    """
    return relation_type in RELATION_ONTOLOGY
