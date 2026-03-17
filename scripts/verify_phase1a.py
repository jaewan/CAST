#!/usr/bin/env python3
"""Phase 1a verification: SME implementation correctness.

Runs all 9 canonical test cases and prints a pass/fail summary.
Exit code 0 = all passed; exit code 1 = one or more failures.

Usage:
    python scripts/verify_phase1a.py
    # or from the project root:
    PYTHONPATH=. python scripts/verify_phase1a.py
"""

import sys

from cast_sme import SME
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

print("=" * 60)
print("CAST SME Phase 1a Verification")
print("=" * 60)

sme = SME()

test_cases = [
    ("1: Atom/Solar System",
     tc1.solar_system_base, tc1.atom_target, tc1.expected),
    ("2: Heat/Water Flow",
     tc2.water_flow_base, tc2.heat_flow_target, tc2.expected),
    ("3: Immune/Cache",
     tc3.immune_base, tc3.cache_target, tc3.expected),
    ("4: Predator-Prey/Supply-Demand",
     tc4.predator_prey_base, tc4.supply_demand_target, tc4.expected),
    ("5: Natural Selection/Gradient Descent",
     tc5.natural_selection_base, tc5.gradient_descent_target, tc5.expected),
    ("6: Constraint Verification",
     tc6.constraint_base, tc6.constraint_target, tc6.expected),
    ("7: Fuzzy Matching",
     tc7.fuzzy_base, tc7.fuzzy_target, tc7.expected),
    ("8: Partial Match",
     tc8.partial_base, tc8.partial_target, tc8.expected),
]

all_passed = True


def _relation_mapping(top_mapping):
    return {
        mh.base_relation_id: mh.target_relation_id
        for mh in top_mapping.match_hypotheses
    }


for name, base, target, exp in test_cases:
    result = sme.align(base, target)
    top = result.mappings[0] if result.mappings else None

    if top is None:
        print(f"  ✗ {name}: NO MAPPING FOUND")
        all_passed = False
        continue

    checks = []

    # Entity mapping
    if top.entity_mapping == exp.entity_mapping:
        checks.append("entities ✓")
    else:
        checks.append(f"entities ✗ (got {top.entity_mapping})")
        all_passed = False

    # Relation mapping
    rel_map = _relation_mapping(top)
    if rel_map == exp.relation_mapping:
        checks.append("relations ✓")
    else:
        checks.append(f"relations ✗ (got {rel_map})")
        all_passed = False

    # Score
    if top.structural_eval_score >= exp.expected_min_score:
        checks.append(f"score ✓ ({top.structural_eval_score:.2f})")
    else:
        checks.append(
            f"score ✗ ({top.structural_eval_score:.2f} < {exp.expected_min_score})"
        )
        all_passed = False

    # Max order
    if top.max_order_matched >= exp.expected_max_order:
        checks.append(f"order ✓ ({top.max_order_matched})")
    else:
        checks.append(
            f"order ✗ ({top.max_order_matched} < {exp.expected_max_order})"
        )
        all_passed = False

    # Coverage
    if abs(top.coverage - exp.expected_coverage) < 0.05:
        checks.append(f"coverage ✓ ({top.coverage:.2f})")
    else:
        checks.append(
            f"coverage ✗ ({top.coverage:.2f} != {exp.expected_coverage:.2f})"
        )
        all_passed = False

    passed = all("✓" in c for c in checks)
    marker = "✓" if passed else "✗"
    print(f"  {marker} {name}: {', '.join(checks)}")


# --- Negative test case (9): must return empty mappings ---
print()
result_fp = sme.align(tc9.false_pos_base, tc9.false_pos_target)
if len(result_fp.mappings) == 0:
    print("  ✓ 9: False Positive Rejection: correctly returned empty mappings")
else:
    top_fp = result_fp.mappings[0]
    print(
        f"  ✗ 9: False Positive Rejection: incorrectly returned "
        f"{len(result_fp.mappings)} mapping(s) with top score "
        f"{top_fp.structural_eval_score:.2f}"
    )
    all_passed = False


# --- Systematicity preference ---
print()
result_deep = sme.align(tc1.solar_system_base, tc1.atom_target)
result_shallow = sme.align(tc1.solar_system_base, tc1.atom_target_shallow)
deep_score = result_deep.mappings[0].structural_eval_score
shallow_score = result_shallow.mappings[0].structural_eval_score
if deep_score >= 2.0 * shallow_score:
    print(
        f"  ✓ Systematicity: deep ({deep_score:.2f}) >= "
        f"2× shallow ({shallow_score:.2f})"
    )
else:
    print(
        f"  ✗ Systematicity: deep ({deep_score:.2f}) NOT >= "
        f"2× shallow ({shallow_score:.2f})"
    )
    all_passed = False


# --- Candidate inference tracking (TC5: r6) ---
print()
result_tc5 = sme.align(tc5.natural_selection_base, tc5.gradient_descent_target)
r6_inferred = any(
    ci.source_relation_id == "r6" for ci in result_tc5.candidate_inferences
)
if r6_inferred:
    print("  ✓ TC5 Candidate Inference: r6 generated as candidate inference")
    for ci in result_tc5.candidate_inferences:
        if ci.source_relation_id == "r6":
            print(f"    → {ci.explanation}")
else:
    top5 = result_tc5.mappings[0]
    if "r6" in top5.unmapped_base_relations:
        print(
            "  ✓ TC5 Candidate Inference: r6 correctly in unmapped_base_relations "
            "(env_change has no target counterpart — fully specified inference "
            "cannot be generated)"
        )
    else:
        print(
            "  ✗ TC5 Candidate Inference: r6 neither inferred nor tracked as unmapped"
        )
        all_passed = False


# --- Candidate inference tracking (TC8: r3, r5) ---
result_tc8 = sme.align(tc8.partial_base, tc8.partial_target)
top8 = result_tc8.mappings[0] if result_tc8.mappings else None
if top8 is not None:
    r3_ok = "r3" in top8.unmapped_base_relations
    r5_ok = "r5" in top8.unmapped_base_relations
    if r3_ok and r5_ok:
        print(
            "  ✓ TC8 Unmapped Relations: r3 and r5 correctly in unmapped_base_relations"
        )
    else:
        missing = [r for r, ok in [("r3", r3_ok), ("r5", r5_ok)] if not ok]
        print(
            f"  ✗ TC8 Unmapped Relations: {missing} not found in unmapped_base_relations"
        )
        all_passed = False
else:
    print("  ✗ TC8 Unmapped Relations: no mapping returned")
    all_passed = False


# --- Final verdict ---
print()
print("=" * 60)
if all_passed:
    print("ALL VERIFICATION CHECKS PASSED ✓")
    sys.exit(0)
else:
    print("SOME CHECKS FAILED ✗ — review output above")
    sys.exit(1)
