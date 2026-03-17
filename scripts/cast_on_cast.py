#!/usr/bin/env python3
"""CAST applied to its own design problem.

Aligns the LLM cross-domain elicitation problem against three structural
analogs (immune cross-reactivity, library faceted classification, pollination
networks) to generate candidate inferences about missing mechanisms.

Usage:
    python scripts/cast_on_cast.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from cast_sme import SME
from cast_sme.representations import Case, Entity, Relation, ExpectedAlignment

# ─────────────────────────────────────────────────────────────────────────────
# THE PROBLEM CASE
# ─────────────────────────────────────────────────────────────────────────────

llm_knowledge_problem = Case(
    name="llm_cross_domain_elicitation",
    entities={
        "knowledge_base": Entity(
            id="knowledge_base",
            label="LLM encoded knowledge",
            entity_type="resource",
            attributes={"scope": "vast", "organization": "distributional"},
            level=0, confidence=1.0,
        ),
        "retrieval_mechanism": Entity(
            id="retrieval_mechanism",
            label="Semantic similarity retrieval",
            entity_type="process",
            attributes={"basis": "token_cooccurrence"},
            level=0, confidence=1.0,
        ),
        "domain_boundary": Entity(
            id="domain_boundary",
            label="Distributional domain silo",
            entity_type="barrier",
            attributes={"cause": "training_data_structure"},
            level=0, confidence=1.0,
        ),
        "structural_correspondence": Entity(
            id="structural_correspondence",
            label="Cross-domain structural isomorphism",
            entity_type="target",
            attributes={"hidden": True},
            level=0, confidence=1.0,
        ),
        "surface_vocabulary": Entity(
            id="surface_vocabulary",
            label="Domain-specific terminology",
            entity_type="barrier",
            attributes={},
            level=0, confidence=1.0,
        ),
    },
    relations={
        "r1": Relation(
            id="r1", relation_type="causes",
            arguments=("retrieval_mechanism", "knowledge_base"),
            order=1, level=1, confidence=1.0,
        ),
        "r2": Relation(
            id="r2", relation_type="inhibits",
            arguments=("domain_boundary", "structural_correspondence"),
            order=1, level=1, confidence=1.0,
        ),
        "r3": Relation(
            id="r3", relation_type="inhibits",
            arguments=("surface_vocabulary", "structural_correspondence"),
            order=1, level=1, confidence=1.0,
        ),
        "r4": Relation(
            id="r4", relation_type="regulates",
            arguments=("domain_boundary", "r1"),
            order=2, level=2, confidence=1.0,
        ),
        "r5": Relation(
            id="r5", relation_type="modulates",
            arguments=("r3", "r2"),
            order=2, level=2, confidence=1.0,
        ),
    },
)

# ─────────────────────────────────────────────────────────────────────────────
# ANALOG 1: ADAPTIVE IMMUNE CROSS-REACTIVITY
# ─────────────────────────────────────────────────────────────────────────────

immune_cross_reactivity = Case(
    name="immune_cross_reactivity",
    entities={
        "pathogen_space": Entity(
            id="pathogen_space",
            label="Universe of possible pathogens",
            entity_type="resource",
            attributes={"scope": "vast", "organization": "phylogenetic"},
            level=0, confidence=1.0,
        ),
        "receptor_binding": Entity(
            id="receptor_binding",
            label="Antibody-antigen lock-and-key recognition",
            entity_type="process",
            attributes={"basis": "molecular_shape"},
            level=0, confidence=1.0,
        ),
        "pathogen_family": Entity(
            id="pathogen_family",
            label="Viral/bacterial family boundary",
            entity_type="barrier",
            attributes={"cause": "evolutionary_divergence"},
            level=0, confidence=1.0,
        ),
        "conserved_epitope": Entity(
            id="conserved_epitope",
            label="Shared molecular structure across families",
            entity_type="target",
            attributes={"hidden": True},
            level=0, confidence=1.0,
        ),
        "variable_antigens": Entity(
            id="variable_antigens",
            label="Family-specific surface proteins",
            entity_type="barrier",
            attributes={},
            level=0, confidence=1.0,
        ),
        "affinity_maturation": Entity(
            id="affinity_maturation",
            label="Iterative receptor refinement via mutation+selection",
            entity_type="process",
            attributes={"mechanism": "somatic_hypermutation"},
            level=0, confidence=1.0,
        ),
    },
    relations={
        "r1": Relation(
            id="r1", relation_type="causes",
            arguments=("receptor_binding", "pathogen_space"),
            order=1, level=1, confidence=1.0,
        ),
        "r2": Relation(
            id="r2", relation_type="inhibits",
            arguments=("pathogen_family", "conserved_epitope"),
            order=1, level=1, confidence=1.0,
        ),
        "r3": Relation(
            id="r3", relation_type="inhibits",
            arguments=("variable_antigens", "conserved_epitope"),
            order=1, level=1, confidence=1.0,
        ),
        "r4": Relation(
            id="r4", relation_type="regulates",
            arguments=("pathogen_family", "r1"),
            order=2, level=2, confidence=1.0,
        ),
        "r5": Relation(
            id="r5", relation_type="modulates",
            arguments=("r3", "r2"),
            order=2, level=2, confidence=1.0,
        ),
        "r6": Relation(
            id="r6", relation_type="inhibits",
            arguments=("affinity_maturation", "r3"),
            order=2, level=2, confidence=1.0,
            # Affinity maturation overcomes surface masking by iteratively
            # refining receptors to bind conserved structure, not variable surface.
        ),
    },
)

# ─────────────────────────────────────────────────────────────────────────────
# ANALOG 2: LIBRARY FACETED CLASSIFICATION
# ─────────────────────────────────────────────────────────────────────────────

library_faceted_classification = Case(
    name="faceted_classification",
    entities={
        "library_collection": Entity(
            id="library_collection",
            label="Entire library holdings",
            entity_type="resource",
            attributes={"scope": "vast", "organization": "hierarchical"},
            level=0, confidence=1.0,
        ),
        "catalog_search": Entity(
            id="catalog_search",
            label="Subject heading / keyword search",
            entity_type="process",
            attributes={"basis": "classification_code"},
            level=0, confidence=1.0,
        ),
        "disciplinary_classification": Entity(
            id="disciplinary_classification",
            label="Dewey/LC class boundary",
            entity_type="barrier",
            attributes={"cause": "hierarchical_taxonomy"},
            level=0, confidence=1.0,
        ),
        "cross_disciplinary_connection": Entity(
            id="cross_disciplinary_connection",
            label="Shared method/concept across disciplines",
            entity_type="target",
            attributes={"hidden": True},
            level=0, confidence=1.0,
        ),
        "discipline_specific_jargon": Entity(
            id="discipline_specific_jargon",
            label="Field-specific terminology for same concept",
            entity_type="barrier",
            attributes={},
            level=0, confidence=1.0,
        ),
        "facet_decomposition": Entity(
            id="facet_decomposition",
            label="Decompose item into independent facets",
            entity_type="process",
            attributes={"mechanism": "multi_axis_tagging"},
            level=0, confidence=1.0,
        ),
    },
    relations={
        "r1": Relation(
            id="r1", relation_type="causes",
            arguments=("catalog_search", "library_collection"),
            order=1, level=1, confidence=1.0,
        ),
        "r2": Relation(
            id="r2", relation_type="inhibits",
            arguments=("disciplinary_classification", "cross_disciplinary_connection"),
            order=1, level=1, confidence=1.0,
        ),
        "r3": Relation(
            id="r3", relation_type="inhibits",
            arguments=("discipline_specific_jargon", "cross_disciplinary_connection"),
            order=1, level=1, confidence=1.0,
        ),
        "r4": Relation(
            id="r4", relation_type="regulates",
            arguments=("disciplinary_classification", "r1"),
            order=2, level=2, confidence=1.0,
        ),
        "r5": Relation(
            id="r5", relation_type="modulates",
            arguments=("r3", "r2"),
            order=2, level=2, confidence=1.0,
        ),
        "r6": Relation(
            id="r6", relation_type="inhibits",
            arguments=("facet_decomposition", "r2"),
            order=2, level=2, confidence=1.0,
            # Faceted classification directly overcomes the disciplinary
            # classification's inhibition of cross-disciplinary connection
            # by providing multiple independent retrieval paths.
        ),
    },
)

# ─────────────────────────────────────────────────────────────────────────────
# ANALOG 3: ECOLOGICAL POLLINATION NETWORKS
# ─────────────────────────────────────────────────────────────────────────────

pollination_networks = Case(
    name="pollination_network_bridging",
    entities={
        "plant_diversity": Entity(
            id="plant_diversity",
            label="Total plant species across communities",
            entity_type="resource",
            attributes={"scope": "vast", "organization": "community_structured"},
            level=0, confidence=1.0,
        ),
        "pollinator_visitation": Entity(
            id="pollinator_visitation",
            label="Pollinator foraging and pollen transfer",
            entity_type="process",
            attributes={"basis": "floral_trait_matching"},
            level=0, confidence=1.0,
        ),
        "community_boundary": Entity(
            id="community_boundary",
            label="Ecological community separation",
            entity_type="barrier",
            attributes={"cause": "habitat_specialization"},
            level=0, confidence=1.0,
        ),
        "shared_functional_trait": Entity(
            id="shared_functional_trait",
            label="Convergent floral structure across communities",
            entity_type="target",
            attributes={"hidden": True},
            level=0, confidence=1.0,
        ),
        "species_markers": Entity(
            id="species_markers",
            label="Species-specific visual/chemical signals",
            entity_type="barrier",
            attributes={},
            level=0, confidence=1.0,
        ),
        "generalist_pollinator": Entity(
            id="generalist_pollinator",
            label="Cross-community forager responding to reward structure",
            entity_type="agent",
            attributes={"mechanism": "reward_driven_exploration"},
            level=0, confidence=1.0,
        ),
    },
    relations={
        "r1": Relation(
            id="r1", relation_type="causes",
            arguments=("pollinator_visitation", "plant_diversity"),
            order=1, level=1, confidence=1.0,
        ),
        "r2": Relation(
            id="r2", relation_type="inhibits",
            arguments=("community_boundary", "shared_functional_trait"),
            order=1, level=1, confidence=1.0,
        ),
        "r3": Relation(
            id="r3", relation_type="inhibits",
            arguments=("species_markers", "shared_functional_trait"),
            order=1, level=1, confidence=1.0,
        ),
        "r4": Relation(
            id="r4", relation_type="regulates",
            arguments=("community_boundary", "r1"),
            order=2, level=2, confidence=1.0,
        ),
        "r5": Relation(
            id="r5", relation_type="modulates",
            arguments=("r3", "r2"),
            order=2, level=2, confidence=1.0,
        ),
        "r6": Relation(
            id="r6", relation_type="inhibits",
            arguments=("generalist_pollinator", "r2"),
            order=2, level=2, confidence=1.0,
            # Generalist pollinators directly overcome the community boundary's
            # inhibition of shared functional trait recognition by foraging
            # based on REWARD STRUCTURE (nectar quality), not species identity.
        ),
    },
)

# ─────────────────────────────────────────────────────────────────────────────
# EXPECTED ALIGNMENTS
# (problem is base; analogs are target — matching the 5 shared relations)
# ─────────────────────────────────────────────────────────────────────────────

_immune_rel_map = {
    "r1": "r1", "r2": "r2", "r3": "r3", "r4": "r4", "r5": "r5",
}
_lib_rel_map = {
    "r1": "r1", "r2": "r2", "r3": "r3", "r4": "r4", "r5": "r5",
}
_poll_rel_map = {
    "r1": "r1", "r2": "r2", "r3": "r3", "r4": "r4", "r5": "r5",
}

expected_immune = ExpectedAlignment(
    entity_mapping={
        "knowledge_base":            "pathogen_space",
        "retrieval_mechanism":       "receptor_binding",
        "domain_boundary":           "pathogen_family",
        "structural_correspondence": "conserved_epitope",
        "surface_vocabulary":        "variable_antigens",
    },
    relation_mapping=_immune_rel_map,
    expected_min_score=9.0,    # 3 order-1 (×1) + 2 order-2 (×3) = 9
    expected_max_order=2,
    expected_coverage=5/5,
    candidate_inferences=["affinity_maturation → iterative extraction refinement"],
    notes="r6 in immune has no counterpart → candidate inference for CAST",
)

expected_library = ExpectedAlignment(
    entity_mapping={
        "knowledge_base":            "library_collection",
        "retrieval_mechanism":       "catalog_search",
        "domain_boundary":           "disciplinary_classification",
        "structural_correspondence": "cross_disciplinary_connection",
        "surface_vocabulary":        "discipline_specific_jargon",
    },
    relation_mapping=_lib_rel_map,
    expected_min_score=9.0,
    expected_max_order=2,
    expected_coverage=5/5,
    candidate_inferences=["facet_decomposition → structural pattern index"],
    notes="r6 in library has no counterpart → candidate inference for CAST",
)

expected_pollination = ExpectedAlignment(
    entity_mapping={
        "knowledge_base":            "plant_diversity",
        "retrieval_mechanism":       "pollinator_visitation",
        "domain_boundary":           "community_boundary",
        "structural_correspondence": "shared_functional_trait",
        "surface_vocabulary":        "species_markers",
    },
    relation_mapping=_poll_rel_map,
    expected_min_score=9.0,
    expected_max_order=2,
    expected_coverage=5/5,
    candidate_inferences=["generalist_pollinator → reward-driven domain explorer"],
    notes="r6 in pollination has no counterpart → candidate inference for CAST",
)

# ─────────────────────────────────────────────────────────────────────────────
# CANDIDATE INFERENCES (unmapped target entities / relations)
# ─────────────────────────────────────────────────────────────────────────────

CANDIDATE_INFERENCES = {
    "immune_cross_reactivity": {
        "unmapped_entity":   "affinity_maturation",
        "unmapped_relation": "r6: inhibits(affinity_maturation, r3)",
        "mechanism":         "Iterative receptor refinement via somatic hypermutation",
        "cast_improvement":  (
            "Iterative extraction refinement: run SME on a first-pass extraction, "
            "use the partial alignment to re-focus the extraction prompt (ignoring "
            "surface vocabulary, emphasising matched structure), then re-run SME. "
            "Each round tightens structural specificity, like affinity maturation "
            "progressively sharpening receptor-epitope specificity."
        ),
    },
    "faceted_classification": {
        "unmapped_entity":   "facet_decomposition",
        "unmapped_relation": "r6: inhibits(facet_decomposition, r4)",
        "mechanism":         "Multi-axis tagging decoupled from primary classification",
        "cast_improvement":  (
            "Structural pattern index: index domain descriptions by their L2-L3 "
            "relational patterns, not by domain vocabulary. Retrieval queries match "
            "on pattern, not label — turning CAST from a pairwise alignment tool "
            "into a discovery engine that surfaces analogous domains without the "
            "user specifying both sides."
        ),
    },
    "pollination_network_bridging": {
        "unmapped_entity":   "generalist_pollinator",
        "unmapped_relation": "r6: inhibits(generalist_pollinator, r4)",
        "mechanism":         "Reward-driven cross-community foraging",
        "cast_improvement":  (
            "Reward-driven cross-domain explorer: an agent that reads across domains "
            "guided by structural alignment score (from SME) as reward, not semantic "
            "similarity. Instead of the user specifying two domains, the agent "
            "proactively discovers pairings — analogous to a generalist pollinator "
            "that bridges communities by following nectar quality."
        ),
    },
}

# ─────────────────────────────────────────────────────────────────────────────
# RUN SME AND PRINT RESULTS
# ─────────────────────────────────────────────────────────────────────────────

def fmt_mapping(mapping: dict) -> str:
    return "  " + "\n  ".join(f"{k}  →  {v}" for k, v in sorted(mapping.items()))


def run() -> None:
    sme = SME(min_coverage=0.4)  # problem has 5 rels, analogs have 6

    analogs = [
        ("Adaptive immune cross-reactivity", immune_cross_reactivity, expected_immune),
        ("Library faceted classification",   library_faceted_classification, expected_library),
        ("Ecological pollination networks",  pollination_networks, expected_pollination),
    ]

    print("=" * 72)
    print("CAST ON CAST — Self-Referential Structural Analogy Discovery")
    print("=" * 72)
    print()
    print("Problem: LLM cross-domain knowledge elicitation")
    print(f"  Entities:  {len(llm_knowledge_problem.entities)}")
    print(f"  Relations: {len(llm_knowledge_problem.relations)}"
          f" ({sum(1 for r in llm_knowledge_problem.relations.values() if r.order==1)} order-1,"
          f" {sum(1 for r in llm_knowledge_problem.relations.values() if r.order==2)} order-2)")
    print()

    all_pass = True

    for title, analog, expected in analogs:
        ci = CANDIDATE_INFERENCES[analog.name]
        print("─" * 72)
        print(f"Analog: {title}")
        print(f"  Analog has {len(analog.entities)} entities, {len(analog.relations)} relations")
        print(f"  Extra entity (no problem counterpart): {ci['unmapped_entity']}")
        print()

        result = sme.align(llm_knowledge_problem, analog)

        if not result.mappings:
            print("  FAIL — SME returned no mappings")
            all_pass = False
            continue

        top = result.mappings[0]
        correct = top.entity_mapping == expected.entity_mapping
        score_ok = top.structural_eval_score >= expected.expected_min_score
        order_ok = top.max_order_matched >= 2

        status = "PASS" if (correct and score_ok and order_ok) else "FAIL"
        if not correct:
            all_pass = False

        print(f"  SME result: {status}")
        print(f"    Score:       {top.structural_eval_score:.1f}"
              f"  (min expected {expected.expected_min_score:.1f})")
        print(f"    Max order:   {top.max_order_matched}")
        print(f"    # mappings:  {len(result.mappings)}")
        print()
        print(f"  Entity mapping (top alignment):")
        print(fmt_mapping(top.entity_mapping))
        print()

        # Unmapped entities in target = candidate inference sources
        mapped_targets = set(top.entity_mapping.values())
        unmapped = [
            f"{eid} ({e.label})"
            for eid, e in analog.entities.items()
            if eid not in mapped_targets
        ]
        print(f"  Unmapped target entities (candidate inference sources):")
        for u in unmapped:
            print(f"    + {u}")
        print()

        print(f"  Candidate inference:")
        print(f"    Missing mechanism : {ci['mechanism']}")
        print(f"    CAST improvement  : {ci['cast_improvement']}")
        print()

    print("=" * 72)
    print("SUMMARY TABLE")
    print("=" * 72)
    print()
    header = f"{'Analog':<32}  {'Score':>6}  {'Order':>5}  {'Status':>6}"
    print(header)
    print("-" * len(header))

    sme2 = SME(min_coverage=0.4)
    rows = []
    for title, analog, expected in analogs:
        result = sme2.align(llm_knowledge_problem, analog)
        if not result.mappings:
            rows.append((title, 0.0, 0, False))
            continue
        top = result.mappings[0]
        ok = (top.entity_mapping == expected.entity_mapping
              and top.structural_eval_score >= expected.expected_min_score
              and top.max_order_matched >= 2)
        rows.append((title, top.structural_eval_score, top.max_order_matched, ok))

    for title, score, order, ok in rows:
        status = "PASS" if ok else "FAIL"
        print(f"{title:<32}  {score:>6.1f}  {order:>5}  {status:>6}")

    print()
    print("Candidate inferences (missing mechanisms in problem domain):")
    print()

    ci_table = [
        ("Immune → CAST",     "Iterative extraction refinement",  "Affinity maturation analogue"),
        ("Library → CAST",    "Structural pattern index",          "Facet decomposition analogue"),
        ("Pollination → CAST","Reward-driven domain explorer",     "Generalist pollinator analogue"),
    ]
    for src, improvement, mechanism in ci_table:
        print(f"  [{src}]")
        print(f"    Mechanism   : {mechanism}")
        print(f"    Improvement : {improvement}")
        print()

    print("=" * 72)
    if all_pass:
        print("ALL ALIGNMENTS PASS — candidate inferences are structurally grounded.")
    else:
        print("ONE OR MORE ALIGNMENTS FAILED.")
    print("=" * 72)


if __name__ == "__main__":
    run()
