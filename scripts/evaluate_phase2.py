#!/usr/bin/env python3
"""Phase 2 Gate Evaluation: LLM Extraction + SME End-to-End.

Usage:
    python scripts/evaluate_phase2.py                    # primary model
    python scripts/evaluate_phase2.py gpt-4o             # backup model
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from cast_sme import SME
from cast_extractor.extractor import CastExtractor
from cast_extractor.ground_truth_map import DOMAIN_TO_GROUND_TRUTH, ANALOGY_PAIRS
from cast_extractor.evaluation_metrics import evaluate_single_extraction

# ── Model configuration ──────────────────────────────────────────────────────
# Replace with the exact string that worked in Session 9.
MODEL_PRIMARY = "claude-sonnet-4-6"
MODEL_BACKUP  = "gpt-4o"
# ─────────────────────────────────────────────────────────────────────────────

RESULTS_DIR = Path(__file__).parent.parent / "results"
DOMAINS_DIR = Path(__file__).parent.parent / "cast_extractor" / "test_domains"


def load_domain(domain_name: str) -> str:
    return (DOMAINS_DIR / f"{domain_name}.md").read_text()


def run_evaluation(model: str) -> dict:
    extractor = CastExtractor(model=model)
    # Extracted graphs have more relations than GT (L1-L3 levels add derived relations),
    # so the default min_coverage=0.6 is too strict — the true structural analogy covers
    # only a fraction of the extracted relations.  Use 0.3 to allow SME to find the
    # correct core mapping without requiring it to cover noise relations.
    sme = SME(min_coverage=0.3)
    sme_oracle = SME()  # default min_coverage for GT-level graphs

    results = {
        "model": model,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "extractions": {},
        "analogy_pairs": {},
    }

    # ── Part 1: Extract all 10 domains ───────────────────────────────────────
    print("=" * 72)
    print(f"Phase 2 Evaluation  |  Model: {model}")
    print("=" * 72)
    print("\nPART 1: Extraction Quality")
    print("-" * 72)

    extracted_cases = {}

    for domain_name, ground_truth in DOMAIN_TO_GROUND_TRUTH.items():
        print(f"  Extracting {domain_name:<22}", end=" ... ", flush=True)
        try:
            case = extractor.extract(
                domain_description=load_domain(domain_name),
                case_name=domain_name,
                levels=[0, 1, 2, 3],
            )
            metrics = evaluate_single_extraction(case, ground_truth)
            metrics["format_compliance"] = True
            extracted_cases[domain_name] = case
            results["extractions"][domain_name] = metrics
            print(
                f"OK  "
                f"Ent {metrics['entity_precision']:.2f}P/{metrics['entity_recall']:.2f}R  "
                f"Rel {metrics['relation_precision']:.2f}P/{metrics['relation_recall']:.2f}R  "
                f"Fid {metrics['structural_fidelity']}"
            )
        except Exception as exc:
            print(f"FAILED: {exc}")
            results["extractions"][domain_name] = {
                "format_compliance": False,
                "error": str(exc),
                "entity_precision": 0.0, "entity_recall": 0.0,
                "relation_precision": 0.0, "relation_recall": 0.0,
                "structural_fidelity": 0,
                "entity_id_mapping": {}, "relation_id_mapping": {},
            }

    # Summary table
    print()
    hdr = f"{'Domain':<24}  {'EP':>4}  {'ER':>4}  {'RP':>4}  {'RR':>4}  {'Fid':>3}  {'Fmt':>3}"
    print(hdr)
    print("-" * len(hdr))
    for dn in DOMAIN_TO_GROUND_TRUTH:
        m   = results["extractions"][dn]
        fmt = "✓" if m.get("format_compliance") else "✗"
        print(
            f"{dn:<24}  "
            f"{m['entity_precision']:>4.2f}  {m['entity_recall']:>4.2f}  "
            f"{m['relation_precision']:>4.2f}  {m['relation_recall']:>4.2f}  "
            f"{m['structural_fidelity']:>3}  {fmt:>3}"
        )

    # ── Part 2: SME alignment on 5 analogy pairs ─────────────────────────────
    print("\nPART 2: End-to-End SME Alignment")
    print("-" * 72)

    for base_name, target_name, expected in ANALOGY_PAIRS:
        label = f"{base_name} / {target_name}"
        print(f"  Aligning  {label}", end=" ... ", flush=True)

        if base_name not in extracted_cases or target_name not in extracted_cases:
            print("SKIPPED (extraction failed)")
            results["analogy_pairs"][label] = {"skipped": True}
            continue

        # SME on extracted graphs — validate first to catch malformed relations
        try:
            base_errors = extracted_cases[base_name].validate()
            tgt_errors  = extracted_cases[target_name].validate()
            if base_errors or tgt_errors:
                all_errors = base_errors + tgt_errors
                print(f"VALIDATION ERROR: {all_errors[0][:80]}")
                results["analogy_pairs"][label] = {
                    "correct_mapping": False, "mapping_accuracy": 0.0,
                    "max_order": 0, "score": 0.0,
                    "oracle_score": 0.0, "degradation_pct": 100.0,
                    "num_mappings": 0, "validation_errors": all_errors,
                }
                continue
            sme_result = sme.align(extracted_cases[base_name], extracted_cases[target_name])
        except Exception as exc:
            print(f"SME ERROR: {exc}")
            results["analogy_pairs"][label] = {
                "correct_mapping": False, "mapping_accuracy": 0.0,
                "max_order": 0, "score": 0.0,
                "oracle_score": 0.0, "degradation_pct": 100.0,
                "num_mappings": 0, "sme_error": str(exc),
            }
            continue

        # Oracle: SME on hand-crafted ground-truth graphs (default min_coverage)
        oracle_result = sme_oracle.align(
            DOMAIN_TO_GROUND_TRUTH[base_name],
            DOMAIN_TO_GROUND_TRUTH[target_name],
        )
        oracle_score = (
            oracle_result.mappings[0].structural_eval_score
            if oracle_result.mappings else 0.0
        )

        if not sme_result.mappings:
            print("NO MAPPING FOUND")
            results["analogy_pairs"][label] = {
                "correct_mapping": False, "mapping_accuracy": 0.0,
                "max_order": 0, "score": 0.0,
                "oracle_score": oracle_score, "degradation_pct": 100.0,
                "num_mappings": 0,
            }
            continue

        top = sme_result.mappings[0]

        # Translate extracted entity IDs → GT entity IDs to compare with expected
        base_id_map   = results["extractions"][base_name].get("entity_id_mapping",   {})
        target_id_map = results["extractions"][target_name].get("entity_id_mapping", {})

        translated = {}
        for ext_b, ext_t in top.entity_mapping.items():
            gt_b = base_id_map.get(ext_b)
            gt_t = target_id_map.get(ext_t)
            if gt_b and gt_t:
                translated[gt_b] = gt_t

        correct_pairs = sum(
            1 for k, v in expected.entity_mapping.items()
            if translated.get(k) == v
        )
        total_expected   = len(expected.entity_mapping)
        mapping_accuracy = correct_pairs / total_expected if total_expected else 0.0
        correct_mapping  = mapping_accuracy >= 0.8
        degradation      = (
            (1 - top.structural_eval_score / oracle_score) * 100
            if oracle_score > 0 else 100.0
        )

        pair_result = {
            "correct_mapping":      correct_mapping,
            "mapping_accuracy":     mapping_accuracy,
            "correct_pairs":        correct_pairs,
            "total_expected_pairs": total_expected,
            "max_order":            top.max_order_matched,
            "score":                top.structural_eval_score,
            "oracle_score":         oracle_score,
            "degradation_pct":      degradation,
            "coverage":             top.coverage,
            "num_mappings":         len(sme_result.mappings),
            "num_inferences":       len(sme_result.candidate_inferences),
            "translated_mapping":   translated,
            "expected_mapping":     expected.entity_mapping,
        }
        results["analogy_pairs"][label] = pair_result

        print(
            f"{'✓' if correct_mapping else '✗'}  "
            f"acc {mapping_accuracy:.0%}  "
            f"order {top.max_order_matched}  "
            f"score {top.structural_eval_score:.1f}  "
            f"oracle {oracle_score:.1f}  "
            f"degrad {degradation:.0f}%"
        )

    # Alignment summary table
    print()
    hdr2 = f"{'Pair':<37}  {'OK':>2}  {'Acc':>4}  {'Ord':>3}  {'Score':>5}  {'Oracle':>6}  {'Degrad':>6}"
    print(hdr2)
    print("-" * len(hdr2))
    for lbl, pr in results["analogy_pairs"].items():
        if pr.get("skipped"):
            print(f"{lbl:<37}  SKIP")
            continue
        chk = "✓" if pr["correct_mapping"] else "✗"
        print(
            f"{lbl:<37}  {chk:>2}  "
            f"{pr['mapping_accuracy']:>4.0%}  "
            f"{pr['max_order']:>3}  "
            f"{pr['score']:>5.1f}  "
            f"{pr['oracle_score']:>6.1f}  "
            f"{pr['degradation_pct']:>5.0f}%"
        )

    # ── Part 3: Gate Evaluation ───────────────────────────────────────────────
    print("\nPART 3: Phase 2 Gate Evaluation")
    print("-" * 72)

    ext   = results["extractions"]
    pairs = results["analogy_pairs"]

    valid_ext = [d for d in ext if ext[d].get("format_compliance")]

    avg_ent_p  = sum(ext[d]["entity_precision"]   for d in valid_ext) / len(valid_ext) if valid_ext else 0.0
    avg_ent_r  = sum(ext[d]["entity_recall"]       for d in valid_ext) / len(valid_ext) if valid_ext else 0.0
    avg_rel_p  = sum(ext[d]["relation_precision"]  for d in valid_ext) / len(valid_ext) if valid_ext else 0.0
    format_rate = len(valid_ext) / len(ext) if ext else 0.0

    active_pairs     = [p for p in pairs.values() if not p.get("skipped")]
    n_pairs          = len(active_pairs)                          # 5
    correct_align    = sum(1 for p in active_pairs if p.get("correct_mapping"))
    depth2_achieved  = sum(1 for p in active_pairs if p.get("max_order", 0) >= 2)

    # Hard requirements — all must pass
    hard = {
        f"Entity precision  > 0.85  (got {avg_ent_p:.2f})": avg_ent_p  > 0.85,
        f"Entity recall     > 0.80  (got {avg_ent_r:.2f})": avg_ent_r  > 0.80,
        f"Format compliance > 0.90  (got {format_rate:.2f})": format_rate > 0.90,
    }

    # Soft requirements — 2 of 3 must pass
    soft = {
        f"Relation precision > 0.55  (got {avg_rel_p:.2f})":
            avg_rel_p > 0.55,
        f"Correct alignments >= 4/5  (got {correct_align}/{n_pairs})":
            correct_align >= 4,
        f"Depth-2 achieved   >= 4/5  (got {depth2_achieved}/{n_pairs})":
            depth2_achieved >= 4,
    }

    all_hard_pass = all(hard.values())
    soft_pass_count = sum(soft.values())

    print("\n  HARD REQUIREMENTS (all must pass):")
    for desc, passed in hard.items():
        print(f"    {'PASS ✓' if passed else 'FAIL ✗'}  {desc}")

    print(f"\n  SOFT REQUIREMENTS ({soft_pass_count}/3 pass, need ≥ 2):")
    for desc, passed in soft.items():
        print(f"    {'PASS ✓' if passed else 'FAIL ✗'}  {desc}")

    gate_passed = all_hard_pass and soft_pass_count >= 2

    print()
    print("=" * 72)
    if gate_passed:
        print("  PHASE 2 GATE: PASSED ✓ — Proceed to Phase 3")
    else:
        print("  PHASE 2 GATE: FAILED ✗")
        if not all_hard_pass:
            print("  → Hard requirements not met.")
            print("    Check: L0/L1 prompt templates, JSON format instructions, retry logic.")
        if soft_pass_count < 2:
            print("  → Soft requirements not met.")
            print("    Check: L2 relational extraction prompts (up to 2 revision cycles).")
            print("    Then try backup model: python scripts/evaluate_phase2.py gpt-4o")
    print("=" * 72)

    results["gate"] = {
        "hard": hard, "soft": soft,
        "all_hard_pass": all_hard_pass,
        "soft_pass_count": soft_pass_count,
        "gate_passed": gate_passed,
    }
    return results


def save_results(results: dict, model: str) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)

    # Main results JSON
    out_file = RESULTS_DIR / "phase2_evaluation.json"

    def serializable(obj):
        if isinstance(obj, dict):
            return {str(k): serializable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [serializable(x) for x in obj]
        return obj

    with open(out_file, "w") as f:
        json.dump(serializable(results), f, indent=2)
    print(f"\n  Detailed results → {out_file}")

    # Save raw extracted Cases for manual inspection
    ext_dir = RESULTS_DIR / "extractions"
    ext_dir.mkdir(exist_ok=True)

    # Note: raw Case objects are not in results; inspect logs or re-run with
    # --save-cases flag if needed. The JSON metrics are sufficient for gate eval.
    print(f"  Raw extraction metrics → {RESULTS_DIR}/phase2_evaluation.json")
    print()
    print("  MANUAL INSPECTION REQUIRED:")
    print("  Before declaring gate pass or fail, open phase2_evaluation.json")
    print("  and read the entity_matches and relation_matches for 2-3 domains.")
    print("  Automated metrics can miss systematic errors invisible in averages.")
    print("  Look for: all relations labelled 'causes' (vocabulary collapse),")
    print("  entities at wrong granularity, missing higher-order relations.")


if __name__ == "__main__":
    model = sys.argv[1] if len(sys.argv) > 1 else MODEL_PRIMARY
    results = run_evaluation(model)
    save_results(results, model)
