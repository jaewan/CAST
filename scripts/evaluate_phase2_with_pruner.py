#!/usr/bin/env python3
"""Phase 2 Evaluation with Post-Processing Pruner.

Runs the same evaluation as evaluate_phase2.py, but feeds PRUNED Cases
to SME. Reports raw vs pruned metrics side by side.

Usage:
    python scripts/evaluate_phase2_with_pruner.py
    python scripts/evaluate_phase2_with_pruner.py --model gpt-4o
    python scripts/evaluate_phase2_with_pruner.py --max-entities 6
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from cast_sme import SME
from cast_extractor.extractor import CastExtractor
from cast_extractor.ground_truth_map import DOMAIN_TO_GROUND_TRUTH, ANALOGY_PAIRS
from cast_extractor.evaluation_metrics import evaluate_single_extraction
from cast_extractor.postprocess_pruner import ExtractionPruner

MODEL_PRIMARY = "claude-sonnet-4-6"
RESULTS_DIR = Path(__file__).parent.parent / "results"
DOMAINS_DIR = Path(__file__).parent.parent / "cast_extractor" / "test_domains"


def load_domain(domain_name: str) -> str:
    return (DOMAINS_DIR / f"{domain_name}.md").read_text()


def _pruning_summary(domain: str, report) -> str:
    orig = report.original_entity_count
    pruned = report.pruned_entity_count
    return (
        f"{domain}: {orig} entities → {pruned} entities  "
        f"(orphans: {len(report.orphans_removed)}, "
        f"merged: {len(report.attributes_merged)}, "
        f"dupes: {len(report.duplicates_collapsed)}, "
        f"low-conn: {len(report.low_connectivity_removed)}, "
        f"capped: {len(report.cap_removed)})"
    )


def _align_pair(sme, cases, base_name, target_name, base_id_map, target_id_map, expected):
    """Run SME alignment and return a result dict. Returns None on skip."""
    if base_name not in cases or target_name not in cases:
        return None

    base_errors = cases[base_name].validate()
    tgt_errors = cases[target_name].validate()
    if base_errors or tgt_errors:
        all_errors = base_errors + tgt_errors
        return {
            "correct_mapping": False, "mapping_accuracy": 0.0,
            "max_order": 0, "score": 0.0,
            "oracle_score": 0.0, "degradation_pct": 100.0,
            "num_mappings": 0, "validation_errors": all_errors,
            "error_msg": all_errors[0][:80],
        }

    try:
        sme_result = sme.align(cases[base_name], cases[target_name])
    except Exception as exc:
        return {
            "correct_mapping": False, "mapping_accuracy": 0.0,
            "max_order": 0, "score": 0.0,
            "oracle_score": 0.0, "degradation_pct": 100.0,
            "num_mappings": 0, "sme_error": str(exc),
            "error_msg": str(exc),
        }

    sme_oracle = SME()
    oracle_result = sme_oracle.align(
        DOMAIN_TO_GROUND_TRUTH[base_name],
        DOMAIN_TO_GROUND_TRUTH[target_name],
    )
    oracle_score = (
        oracle_result.mappings[0].structural_eval_score
        if oracle_result.mappings else 0.0
    )

    if not sme_result.mappings:
        return {
            "correct_mapping": False, "mapping_accuracy": 0.0,
            "max_order": 0, "score": 0.0,
            "oracle_score": oracle_score, "degradation_pct": 100.0,
            "num_mappings": 0, "error_msg": "NO MAPPING FOUND",
        }

    top = sme_result.mappings[0]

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
    total_expected = len(expected.entity_mapping)
    mapping_accuracy = correct_pairs / total_expected if total_expected else 0.0
    correct_mapping = mapping_accuracy >= 0.8
    degradation = (
        (1 - top.structural_eval_score / oracle_score) * 100
        if oracle_score > 0 else 100.0
    )

    return {
        "correct_mapping": correct_mapping,
        "mapping_accuracy": mapping_accuracy,
        "correct_pairs": correct_pairs,
        "total_expected_pairs": total_expected,
        "max_order": top.max_order_matched,
        "score": top.structural_eval_score,
        "oracle_score": oracle_score,
        "degradation_pct": degradation,
        "coverage": top.coverage,
        "num_mappings": len(sme_result.mappings),
        "num_inferences": len(sme_result.candidate_inferences),
    }


def _gate_metrics(extractions: dict, pairs: dict) -> dict:
    """Compute gate metrics from extraction and alignment results."""
    valid_ext = [d for d in extractions if extractions[d].get("format_compliance")]
    avg_ent_p = sum(extractions[d]["entity_precision"] for d in valid_ext) / len(valid_ext) if valid_ext else 0.0
    avg_ent_r = sum(extractions[d]["entity_recall"]    for d in valid_ext) / len(valid_ext) if valid_ext else 0.0
    avg_rel_p = sum(extractions[d]["relation_precision"] for d in valid_ext) / len(valid_ext) if valid_ext else 0.0
    format_rate = len(valid_ext) / len(extractions) if extractions else 0.0

    active = [p for p in pairs.values() if p and not p.get("skipped")]
    n = len(active)
    correct_align   = sum(1 for p in active if p.get("correct_mapping"))
    depth2_achieved = sum(1 for p in active if p.get("max_order", 0) >= 2)

    return {
        "avg_ent_p": avg_ent_p, "avg_ent_r": avg_ent_r,
        "avg_rel_p": avg_rel_p, "format_rate": format_rate,
        "n_pairs": n, "correct_align": correct_align,
        "depth2_achieved": depth2_achieved,
    }


def _print_gate(label: str, g: dict) -> bool:
    hard = {
        f"Entity precision  > 0.85  (got {g['avg_ent_p']:.2f})": g["avg_ent_p"] > 0.85,
        f"Entity recall     > 0.80  (got {g['avg_ent_r']:.2f})": g["avg_ent_r"] > 0.80,
        f"Format compliance > 0.90  (got {g['format_rate']:.2f})": g["format_rate"] > 0.90,
    }
    soft = {
        f"Relation precision > 0.55  (got {g['avg_rel_p']:.2f})": g["avg_rel_p"] > 0.55,
        f"Correct alignments >= 4/5  (got {g['correct_align']}/{g['n_pairs']})": g["correct_align"] >= 4,
        f"Depth-2 achieved   >= 4/5  (got {g['depth2_achieved']}/{g['n_pairs']})": g["depth2_achieved"] >= 4,
    }
    all_hard = all(hard.values())
    soft_count = sum(soft.values())
    passed = all_hard and soft_count >= 2

    print(f"\n  [{label}] HARD REQUIREMENTS:")
    for desc, ok in hard.items():
        print(f"    {'PASS ✓' if ok else 'FAIL ✗'}  {desc}")
    print(f"\n  [{label}] SOFT REQUIREMENTS ({soft_count}/3 pass, need ≥ 2):")
    for desc, ok in soft.items():
        print(f"    {'PASS ✓' if ok else 'FAIL ✗'}  {desc}")

    status = "PASSED ✓" if passed else "FAILED ✗"
    print(f"\n  [{label}] GATE: {status}")
    return passed


def run_evaluation(model: str, max_entities: int, min_connectivity: int) -> dict:
    extractor = CastExtractor(model=model)
    sme_raw   = SME(min_coverage=0.3)
    sme_pruned = SME(min_coverage=0.3)
    pruner = ExtractionPruner(max_entities=max_entities, min_connectivity=min_connectivity)

    results = {
        "model": model,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pruner_config": {"max_entities": max_entities, "min_connectivity": min_connectivity},
    }

    # ── Part 1: Extract + Prune ───────────────────────────────────────────────
    print("=" * 78)
    print(f"Phase 2 Pruner Evaluation  |  Model: {model}  |  max_entities={max_entities}")
    print("=" * 78)
    print("\nPART 1: Extraction + Pruning")
    print("-" * 78)

    raw_cases    = {}
    pruned_cases = {}
    raw_metrics  = {}
    pruned_metrics = {}
    pruning_reports = {}

    for domain_name, ground_truth in DOMAIN_TO_GROUND_TRUTH.items():
        print(f"  Extracting {domain_name:<22}", end=" ... ", flush=True)
        try:
            case = extractor.extract(
                domain_description=load_domain(domain_name),
                case_name=domain_name,
                levels=[0, 1, 2, 3],
            )
            m_raw = evaluate_single_extraction(case, ground_truth)
            m_raw["format_compliance"] = True
            raw_cases[domain_name] = case
            raw_metrics[domain_name] = m_raw
            print(
                f"OK  "
                f"Ent {m_raw['entity_precision']:.2f}P/{m_raw['entity_recall']:.2f}R  "
                f"Rel {m_raw['relation_precision']:.2f}P/{m_raw['relation_recall']:.2f}R"
            )
        except Exception as exc:
            print(f"FAILED: {exc}")
            raw_metrics[domain_name] = {
                "format_compliance": False, "error": str(exc),
                "entity_precision": 0.0, "entity_recall": 0.0,
                "relation_precision": 0.0, "relation_recall": 0.0,
                "structural_fidelity": 0, "entity_id_mapping": {}, "relation_id_mapping": {},
            }
            continue

        # Prune and re-evaluate
        pruned_case, report = pruner.prune(case)
        pruning_reports[domain_name] = report
        print(f"    {_pruning_summary(domain_name, report)}")

        m_pruned = evaluate_single_extraction(pruned_case, ground_truth)
        m_pruned["format_compliance"] = True
        pruned_cases[domain_name] = pruned_case
        pruned_metrics[domain_name] = m_pruned

    # ── Comparison table ──────────────────────────────────────────────────────
    print()
    hdr = f"{'Domain':<24}  {'--- RAW ---':^24}  {'-- PRUNED --':^24}"
    sub = f"{'':24}  {'EP':>4}  {'ER':>4}  {'RP':>4}  {'RR':>4}    {'EP':>4}  {'ER':>4}  {'RP':>4}  {'RR':>4}"
    print(hdr)
    print(sub)
    print("-" * len(sub))
    for dn in DOMAIN_TO_GROUND_TRUTH:
        mr = raw_metrics.get(dn, {})
        mp = pruned_metrics.get(dn, {})
        print(
            f"{dn:<24}  "
            f"{mr.get('entity_precision',0):>4.2f}  {mr.get('entity_recall',0):>4.2f}  "
            f"{mr.get('relation_precision',0):>4.2f}  {mr.get('relation_recall',0):>4.2f}    "
            f"{mp.get('entity_precision',0):>4.2f}  {mp.get('entity_recall',0):>4.2f}  "
            f"{mp.get('relation_precision',0):>4.2f}  {mp.get('relation_recall',0):>4.2f}"
        )

    # ── Part 2: SME alignment — raw vs pruned ─────────────────────────────────
    print("\nPART 2: SME Alignment — Raw vs Pruned")
    print("-" * 78)

    raw_pairs    = {}
    pruned_pairs = {}

    for base_name, target_name, expected in ANALOGY_PAIRS:
        label = f"{base_name} / {target_name}"
        print(f"  {label}")

        base_id_map   = raw_metrics.get(base_name, {}).get("entity_id_mapping", {})
        target_id_map = raw_metrics.get(target_name, {}).get("entity_id_mapping", {})

        # Raw
        print(f"    raw   ", end="", flush=True)
        rp = _align_pair(sme_raw, raw_cases, base_name, target_name,
                         base_id_map, target_id_map, expected)
        if rp is None:
            print("SKIPPED")
            raw_pairs[label] = {"skipped": True}
        elif "error_msg" in rp:
            print(rp["error_msg"])
            raw_pairs[label] = rp
        else:
            print(
                f"{'✓' if rp['correct_mapping'] else '✗'}  "
                f"acc {rp['mapping_accuracy']:.0%}  "
                f"order {rp['max_order']}  "
                f"score {rp['score']:.1f}  "
                f"oracle {rp['oracle_score']:.1f}  "
                f"degrad {rp['degradation_pct']:.0f}%"
            )
            raw_pairs[label] = rp

        # Pruned — re-use same id maps (pruner preserves entity IDs)
        print(f"    pruned", end="", flush=True)
        pp = _align_pair(sme_pruned, pruned_cases, base_name, target_name,
                         base_id_map, target_id_map, expected)
        if pp is None:
            print("SKIPPED")
            pruned_pairs[label] = {"skipped": True}
        elif "error_msg" in pp:
            print(pp["error_msg"])
            pruned_pairs[label] = pp
        else:
            print(
                f"{'✓' if pp['correct_mapping'] else '✗'}  "
                f"acc {pp['mapping_accuracy']:.0%}  "
                f"order {pp['max_order']}  "
                f"score {pp['score']:.1f}  "
                f"oracle {pp['oracle_score']:.1f}  "
                f"degrad {pp['degradation_pct']:.0f}%"
            )
            pruned_pairs[label] = pp

    # Alignment comparison table
    print()
    hdr2 = f"{'Pair':<37}  {'RAW':^22}  {'PRUNED':^22}"
    sub2 = f"{'':37}  {'OK':>2}  {'Acc':>4}  {'Ord':>3}  {'Score':>6}    {'OK':>2}  {'Acc':>4}  {'Ord':>3}  {'Score':>6}"
    print(hdr2)
    print(sub2)
    print("-" * len(sub2))
    for lbl in [f"{b} / {t}" for b, t, _ in ANALOGY_PAIRS]:
        rp = raw_pairs.get(lbl, {})
        pp = pruned_pairs.get(lbl, {})
        if rp.get("skipped") and pp.get("skipped"):
            print(f"{lbl:<37}  SKIP")
            continue
        r_chk = "✓" if rp.get("correct_mapping") else "✗"
        p_chk = "✓" if pp.get("correct_mapping") else "✗"
        print(
            f"{lbl:<37}  "
            f"{r_chk:>2}  {rp.get('mapping_accuracy',0):>4.0%}  "
            f"{rp.get('max_order',0):>3}  {rp.get('score',0):>6.1f}    "
            f"{p_chk:>2}  {pp.get('mapping_accuracy',0):>4.0%}  "
            f"{pp.get('max_order',0):>3}  {pp.get('score',0):>6.1f}"
        )

    # ── Part 3: Gate evaluation — both pipelines ──────────────────────────────
    print("\nPART 3: Gate Evaluation")
    print("-" * 78)

    g_raw    = _gate_metrics(raw_metrics, raw_pairs)
    g_pruned = _gate_metrics(pruned_metrics, pruned_pairs)

    raw_passed    = _print_gate("RAW",    g_raw)
    pruned_passed = _print_gate("PRUNED", g_pruned)

    print()
    print("=" * 78)
    print(f"  RAW    pipeline gate: {'PASSED ✓' if raw_passed    else 'FAILED ✗'}")
    print(f"  PRUNED pipeline gate: {'PASSED ✓' if pruned_passed else 'FAILED ✗'}")
    print("=" * 78)

    results.update({
        "raw_extractions":    raw_metrics,
        "pruned_extractions": pruned_metrics,
        "raw_pairs":          raw_pairs,
        "pruned_pairs":       pruned_pairs,
        "raw_gate_passed":    raw_passed,
        "pruned_gate_passed": pruned_passed,
    })
    return results


def save_results(results: dict) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    out_file = RESULTS_DIR / "phase2_pruner_evaluation.json"

    def serializable(obj):
        if isinstance(obj, dict):
            return {str(k): serializable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [serializable(x) for x in obj]
        return obj

    with open(out_file, "w") as f:
        json.dump(serializable(results), f, indent=2)
    print(f"\n  Results → {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 2 evaluation with pruner")
    parser.add_argument("--model",           default=MODEL_PRIMARY)
    parser.add_argument("--max-entities",    type=int, default=8)
    parser.add_argument("--min-connectivity", type=int, default=2)
    args = parser.parse_args()

    results = run_evaluation(
        model=args.model,
        max_entities=args.max_entities,
        min_connectivity=args.min_connectivity,
    )
    save_results(results)
