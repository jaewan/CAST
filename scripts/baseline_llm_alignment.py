#!/usr/bin/env python3
"""Baseline: Can LLMs identify structural correspondences without SME?

This is the most important experiment in the project. If the LLM
succeeds, SME adds no value on these test cases. If it fails,
the thesis is supported.

Usage:
    python scripts/baseline_llm_alignment.py
    python scripts/baseline_llm_alignment.py --model gpt-4o
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from cast_sme.tests.test_cases import (
    case_atom_solar_system as tc1,
    case_heat_water_flow as tc2,
    case_immune_cache as tc3,
    case_predator_prey_supply_demand as tc4,
    case_natural_selection_gradient_descent as tc5,
)

# ── Configuration ────────────────────────────────────────────────────────
MODEL_PRIMARY = "claude-sonnet-4-20250514"   # match Session 9
MODEL_BACKUP  = "gpt-4o"
DOMAINS_DIR   = Path(__file__).parent.parent / "cast_extractor" / "test_domains"
RESULTS_DIR   = Path(__file__).parent.parent / "results"

# ── Analogy pairs with ground truth ──────────────────────────────────────
PAIRS = [
    {
        "name": "Solar System / Rutherford Atom",
        "base_file": "solar_system.md",
        "target_file": "rutherford_atom.md",
        "base_case": tc1.solar_system_base,
        "target_case": tc1.atom_target,
        "expected": tc1.expected,
    },
    {
        "name": "Water Flow / Heat Flow",
        "base_file": "water_flow.md",
        "target_file": "heat_flow.md",
        "base_case": tc2.water_flow_base,
        "target_case": tc2.heat_flow_target,
        "expected": tc2.expected,
    },
    {
        "name": "Immune System / Cache Eviction",
        "base_file": "adaptive_immune.md",
        "target_file": "cache_eviction.md",
        "base_case": tc3.immune_base,
        "target_case": tc3.cache_target,
        "expected": tc3.expected,
    },
    {
        "name": "Predator-Prey / Supply-Demand",
        "base_file": "predator_prey.md",
        "target_file": "supply_demand.md",
        "base_case": tc4.predator_prey_base,
        "target_case": tc4.supply_demand_target,
        "expected": tc4.expected,
    },
    {
        "name": "Natural Selection / Gradient Descent",
        "base_file": "natural_selection.md",
        "target_file": "gradient_descent.md",
        "base_case": tc5.natural_selection_base,
        "target_case": tc5.gradient_descent_target,
        "expected": tc5.expected,
    },
]

STRATEGIES = ["direct", "entity_provided", "chain_of_thought"]


def load_domain(filename: str) -> str:
    return (DOMAINS_DIR / filename).read_text().strip()


def labels_match(a: str, b: str) -> bool:
    """Fuzzy label matching. Case-insensitive.
    True if one contains the other, or they share a word >= 4 chars."""
    a_low, b_low = a.lower().strip(), b.lower().strip()
    if a_low in b_low or b_low in a_low:
        return True
    stop = {"with", "from", "that", "this", "into", "than", "the", "and", "for"}
    words_a = {w for w in re.split(r'[\s_\-/]+', a_low) if len(w) >= 4 and w not in stop}
    words_b = {w for w in re.split(r'[\s_\-/]+', b_low) if len(w) >= 4 and w not in stop}
    return bool(words_a & words_b)


def build_prompt(pair: dict, strategy: str) -> str:
    """Construct the prompt for a given pair and strategy."""
    desc_a = load_domain(pair["base_file"])
    desc_b = load_domain(pair["target_file"])

    if strategy == "direct":
        return (
            f"System A:\n{desc_a}\n\n"
            f"System B:\n{desc_b}\n\n"
            "These two systems from different domains share a deep structural "
            "analogy. Their underlying mechanisms follow the same abstract "
            "pattern despite having completely different surface features.\n\n"
            "Identify the structural correspondence. For each key component "
            "in System A, name its functional counterpart in System B.\n\n"
            "Respond with ONLY a JSON object mapping System A components to "
            "System B components. Use short, clear labels. Example format:\n"
            '{"component_A1": "component_B1", "component_A2": "component_B2"}'
        )

    elif strategy == "entity_provided":
        base_labels = [e.label for e in pair["base_case"].entities.values()]
        target_labels = [e.label for e in pair["target_case"].entities.values()]
        return (
            f"System A:\n{desc_a}\n\n"
            f"Key components in System A: {json.dumps(base_labels)}\n\n"
            f"System B:\n{desc_b}\n\n"
            f"Key components in System B: {json.dumps(target_labels)}\n\n"
            "These two systems share a deep structural analogy. Map each "
            "component in System A to its structural counterpart in System B "
            "based on the role it plays in the system's dynamics, NOT based "
            "on surface similarity.\n\n"
            "Respond with ONLY a JSON object. Use the exact component names "
            "provided above. Map every System A component to exactly one "
            "System B component."
        )

    elif strategy == "chain_of_thought":
        return (
            f"System A:\n{desc_a}\n\n"
            f"System B:\n{desc_b}\n\n"
            "These two systems from different domains share a deep structural "
            "analogy.\n\n"
            "Step 1: For each system, identify the key components and describe "
            "the role each plays (e.g., what drives the system, what gets "
            "produced, what constrains the process, what provides feedback).\n\n"
            "Step 2: For each component in System A, identify which component "
            "in System B plays the same structural role, even if the surface "
            "features are completely different. Explain your reasoning.\n\n"
            "Step 3: Output your FINAL mapping as a JSON object on the last "
            "line of your response, in this exact format:\n"
            '{"component_A1": "component_B1", "component_A2": "component_B2"}\n\n'
            "Begin your analysis:"
        )

    raise ValueError(f"Unknown strategy: {strategy}")


def call_llm(prompt: str, model: str) -> str:
    """Call LLM API. Return raw response text.

    Supports Anthropic (claude-*) and OpenAI (gpt-*) models.
    Uses environment variables ANTHROPIC_API_KEY / OPENAI_API_KEY.
    """
    if model.startswith("claude"):
        import anthropic
        client = anthropic.Anthropic()
        resp = client.messages.create(
            model=model,
            max_tokens=2048,
            temperature=0.0,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.content[0].text

    elif model.startswith("gpt") or model.startswith("o"):
        import openai
        client = openai.OpenAI()
        resp = client.chat.completions.create(
            model=model,
            max_tokens=2048,
            temperature=0.0,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content

    raise ValueError(f"Unsupported model: {model}")


def extract_json(text: str) -> dict | None:
    """Extract JSON object from LLM response. Handles markdown blocks,
    preceding text, trailing text. Returns None if no valid JSON found."""
    # Try to find a JSON code block first
    block_match = re.search(r'```(?:json)?\s*\n?(\{.*?\})\s*\n?```', text, re.DOTALL)
    if block_match:
        try:
            return json.loads(block_match.group(1))
        except json.JSONDecodeError:
            pass

    # Try to find the last JSON object in the text (for CoT where
    # the JSON comes after reasoning)
    json_matches = list(re.finditer(r'\{[^{}]*\}', text))
    for match in reversed(json_matches):
        try:
            parsed = json.loads(match.group())
            if isinstance(parsed, dict) and len(parsed) >= 2:
                return parsed
        except json.JSONDecodeError:
            continue

    # Try the full text
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        return None


def score_mapping(llm_mapping: dict, pair: dict, strategy: str) -> dict:
    """Score LLM mapping against ground truth.

    Returns dict with per-pair scores and details.
    """
    expected = pair["expected"].entity_mapping
    base_case = pair["base_case"]
    target_case = pair["target_case"]

    results = {
        "expected_pairs": len(expected),
        "llm_pairs": len(llm_mapping) if llm_mapping else 0,
        "correct": 0,
        "matches": [],
        "misses": [],
    }

    if llm_mapping is None:
        results["misses"] = list(expected.items())
        results["accuracy"] = 0.0
        results["parse_failed"] = True
        return results

    results["parse_failed"] = False

    for gt_base_id, gt_target_id in expected.items():
        gt_base_label = base_case.entities[gt_base_id].label
        gt_target_label = target_case.entities[gt_target_id].label
        found = False

        if strategy == "entity_provided":
            # LLM should use exact labels — check directly
            for llm_b, llm_t in llm_mapping.items():
                if (labels_match(llm_b, gt_base_label) and
                    labels_match(llm_t, gt_target_label)):
                    results["correct"] += 1
                    results["matches"].append({
                        "expected": f"{gt_base_label} → {gt_target_label}",
                        "got": f"{llm_b} → {llm_t}",
                    })
                    found = True
                    break
        else:
            # LLM uses its own labels — fuzzy match
            for llm_b, llm_t in llm_mapping.items():
                if (labels_match(llm_b, gt_base_label) and
                    labels_match(llm_t, gt_target_label)):
                    results["correct"] += 1
                    results["matches"].append({
                        "expected": f"{gt_base_label} → {gt_target_label}",
                        "got": f"{llm_b} → {llm_t}",
                    })
                    found = True
                    break

        if not found:
            results["misses"].append({
                "expected": f"{gt_base_label} → {gt_target_label}",
                "closest_llm": _find_closest(
                    gt_base_label, gt_target_label, llm_mapping
                ),
            })

    results["accuracy"] = (
        results["correct"] / results["expected_pairs"]
        if results["expected_pairs"] > 0 else 0.0
    )
    return results


def _find_closest(gt_base: str, gt_target: str, llm_mapping: dict) -> str:
    """Find the LLM mapping entry closest to the expected pair.
    Helps diagnose near-misses."""
    if not llm_mapping:
        return "(empty mapping)"
    # Check if base matches but target doesn't
    for llm_b, llm_t in llm_mapping.items():
        if labels_match(llm_b, gt_base):
            return f"{llm_b} → {llm_t} (base matched, target wrong)"
    # Check if target matches but base doesn't
    for llm_b, llm_t in llm_mapping.items():
        if labels_match(llm_t, gt_target):
            return f"{llm_b} → {llm_t} (target matched, base wrong)"
    return "(no partial match)"


def run_experiment(model: str) -> dict:
    """Run all strategies on all pairs. Return full results."""
    all_results = {
        "model": model,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pairs": {},
        "summary": {},
    }

    print("=" * 72)
    print(f"BASELINE EXPERIMENT: LLM Direct Structural Alignment")
    print(f"Model: {model}")
    print("=" * 72)

    for strategy in STRATEGIES:
        print(f"\n{'─' * 72}")
        print(f"Strategy: {strategy}")
        print(f"{'─' * 72}")

        strategy_results = []

        for pair in PAIRS:
            name = pair["name"]
            print(f"  {name:<42}", end="", flush=True)

            prompt = build_prompt(pair, strategy)

            try:
                raw_response = call_llm(prompt, model)
                llm_mapping = extract_json(raw_response)
                score = score_mapping(llm_mapping, pair, strategy)

                status = "✓" if score["accuracy"] >= 0.8 else "✗"
                print(
                    f" {status} "
                    f"{score['correct']}/{score['expected_pairs']} "
                    f"({score['accuracy']:.0%})"
                )

                if score["misses"]:
                    for miss in score["misses"]:
                        print(f"    MISS: {miss['expected']}")
                        if "closest_llm" in miss:
                            print(f"          {miss['closest_llm']}")

                result_entry = {
                    "pair": name,
                    "strategy": strategy,
                    "accuracy": score["accuracy"],
                    "correct": score["correct"],
                    "expected_pairs": score["expected_pairs"],
                    "parse_failed": score.get("parse_failed", False),
                    "matches": score["matches"],
                    "misses": score["misses"],
                    "raw_response": raw_response[:2000],
                    "llm_mapping": llm_mapping,
                }
                strategy_results.append(result_entry)

            except Exception as exc:
                print(f" ERROR: {exc}")
                strategy_results.append({
                    "pair": name,
                    "strategy": strategy,
                    "accuracy": 0.0,
                    "error": str(exc),
                })

            time.sleep(0.5)  # rate limiting

        key = strategy
        all_results["pairs"][key] = strategy_results

    # ── Summary ──────────────────────────────────────────────────────────
    print(f"\n{'=' * 72}")
    print("SUMMARY")
    print(f"{'=' * 72}")

    header = f"{'Pair':<42} {'Direct':>7} {'Entities':>9} {'CoT':>7}"
    print(f"\n{header}")
    print("─" * len(header))

    for i, pair in enumerate(PAIRS):
        name = pair["name"]
        scores = []
        for strategy in STRATEGIES:
            entries = all_results["pairs"].get(strategy, [])
            if i < len(entries):
                scores.append(entries[i].get("accuracy", 0.0))
            else:
                scores.append(0.0)
        print(
            f"{name:<42} "
            f"{scores[0]:>6.0%} "
            f"{scores[1]:>8.0%} "
            f"{scores[2]:>6.0%}"
        )

    # Aggregate per strategy
    print()
    for strategy in STRATEGIES:
        entries = all_results["pairs"].get(strategy, [])
        accs = [e.get("accuracy", 0.0) for e in entries]
        n_correct = sum(1 for a in accs if a >= 0.8)
        mean_acc = sum(accs) / len(accs) if accs else 0.0
        print(
            f"  {strategy:<20} "
            f"mean={mean_acc:.0%}  "
            f"pairs≥80%: {n_correct}/{len(accs)}"
        )
        all_results["summary"][strategy] = {
            "mean_accuracy": mean_acc,
            "pairs_above_80pct": n_correct,
            "total_pairs": len(accs),
        }

    # ── Verdict ──────────────────────────────────────────────────────────
    best_strategy = max(
        STRATEGIES,
        key=lambda s: all_results["summary"].get(s, {}).get("mean_accuracy", 0)
    )
    best_acc = all_results["summary"][best_strategy]["mean_accuracy"]
    best_correct = all_results["summary"][best_strategy]["pairs_above_80pct"]

    print(f"\n{'=' * 72}")
    print(f"VERDICT")
    print(f"{'=' * 72}")
    print(f"  Best strategy: {best_strategy}")
    print(f"  Mean accuracy: {best_acc:.0%}")
    print(f"  Pairs ≥80% correct: {best_correct}/5")

    if best_correct >= 4:
        print()
        print("  ⚠  LLM achieves ≥80% accuracy on 4+ pairs WITHOUT SME.")
        print("  ⚠  These test cases may be too easy (likely in training data).")
        print("  ⚠  SME's value cannot be demonstrated on known analogies.")
        print("  →  MUST build RRB benchmark with novel structural tasks to")
        print("     test whether SME adds value on out-of-distribution cases.")
        all_results["verdict"] = "LLM_SUCCEEDS_SME_VALUE_UNCLEAR"

    elif best_correct >= 2:
        print()
        print("  ◐  LLM succeeds on some pairs, fails on others.")
        print("  →  Analyze which pairs fail. If failures correlate with")
        print("     structural depth or domain distance, SME may add value")
        print("     specifically where LLMs struggle.")
        print("  →  The CAST-SME ablation (replace SME with LLM alignment)")
        print("     is the critical next experiment.")
        all_results["verdict"] = "MIXED_RESULTS_INVESTIGATE"

    else:
        print()
        print("  ✓  LLM fails on most pairs. Structural alignment is hard")
        print("     for LLMs even on known analogies with explicit descriptions.")
        print("  →  Strong support for the thesis. SME adds clear value.")
        print("  →  Continue with CAST pipeline development.")
        all_results["verdict"] = "LLM_FAILS_THESIS_SUPPORTED"

    print(f"{'=' * 72}")

    return all_results


def save_results(results: dict) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "baseline_llm_alignment.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Test LLM direct structural alignment as baseline."
    )
    parser.add_argument(
        "--model", default=MODEL_PRIMARY,
        help=f"Model to test (default: {MODEL_PRIMARY})"
    )
    args = parser.parse_args()

    results = run_experiment(args.model)
    save_results(results)
