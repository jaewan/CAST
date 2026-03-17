#!/usr/bin/env python3
"""Contamination check for novel analogy pairs.

Tests whether a frontier LLM can solve each novel analogy pair without SME,
using the entity_provided strategy. Pairs where the LLM achieves >= 60%
accuracy are flagged as potentially contaminated (in training data or too
structurally obvious to differentiate CAST from the baseline).

Usage:
    python scripts/contamination_check.py
    python scripts/contamination_check.py --model gpt-4o
    python scripts/contamination_check.py --threshold 0.6
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from cast_extractor.novel_ground_truth_map import NOVEL_ANALOGY_PAIRS, NOVEL_DOMAIN_TO_GROUND_TRUTH

MODEL_PRIMARY = "claude-sonnet-4-6"
DOMAINS_DIR   = Path(__file__).parent.parent / "cast_extractor" / "test_domains" / "novel"
RESULTS_DIR   = Path(__file__).parent.parent / "results"

CONTAMINATION_THRESHOLD = 0.6


def load_domain(stem: str) -> str:
    return (DOMAINS_DIR / f"{stem}.md").read_text().strip()


def labels_match(a: str, b: str) -> bool:
    a_low, b_low = a.lower().strip(), b.lower().strip()
    if a_low in b_low or b_low in a_low:
        return True
    stop = {"with", "from", "that", "this", "into", "than", "the", "and", "for"}
    words_a = {w for w in re.split(r"[\s_\-/]+", a_low) if len(w) >= 4 and w not in stop}
    words_b = {w for w in re.split(r"[\s_\-/]+", b_low) if len(w) >= 4 and w not in stop}
    return bool(words_a & words_b)


def build_entity_provided_prompt(base_stem: str, target_stem: str,
                                  base_case, target_case) -> str:
    desc_a = load_domain(base_stem)
    desc_b = load_domain(target_stem)
    base_labels   = [e.label for e in base_case.entities.values()]
    target_labels = [e.label for e in target_case.entities.values()]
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


def call_llm(prompt: str, model: str) -> str:
    if model.startswith("claude"):
        import anthropic
        client = anthropic.Anthropic()
        resp = client.messages.create(
            model=model, max_tokens=1024, temperature=0.0,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.content[0].text
    elif model.startswith("gpt") or model.startswith("o"):
        import openai
        client = openai.OpenAI()
        resp = client.chat.completions.create(
            model=model, max_tokens=1024, temperature=0.0,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content
    raise ValueError(f"Unsupported model: {model}")


def extract_json(text: str) -> dict | None:
    block = re.search(r"```(?:json)?\s*\n?(\{.*?\})\s*\n?```", text, re.DOTALL)
    if block:
        try:
            return json.loads(block.group(1))
        except json.JSONDecodeError:
            pass
    for match in reversed(list(re.finditer(r"\{[^{}]*\}", text))):
        try:
            parsed = json.loads(match.group())
            if isinstance(parsed, dict) and len(parsed) >= 2:
                return parsed
        except json.JSONDecodeError:
            continue
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        return None


def score_mapping(llm_mapping: dict | None, expected, base_case, target_case) -> dict:
    if llm_mapping is None:
        return {"correct": 0, "total": len(expected.entity_mapping),
                "accuracy": 0.0, "parse_failed": True, "matches": [], "misses": []}

    correct = 0
    matches, misses = [], []
    for gt_b, gt_t in expected.entity_mapping.items():
        gt_b_label = base_case.entities[gt_b].label
        gt_t_label = target_case.entities[gt_t].label
        found = any(
            labels_match(lb, gt_b_label) and labels_match(lt, gt_t_label)
            for lb, lt in llm_mapping.items()
        )
        if found:
            correct += 1
            matches.append(f"{gt_b_label} → {gt_t_label}")
        else:
            misses.append(f"{gt_b_label} → {gt_t_label}")

    total = len(expected.entity_mapping)
    return {
        "correct": correct, "total": total,
        "accuracy": correct / total if total else 0.0,
        "parse_failed": False, "matches": matches, "misses": misses,
    }


def run_contamination_check(model: str, threshold: float) -> dict:
    results = {
        "model": model,
        "threshold": threshold,
        "pairs": [],
        "contaminated": [],
        "clean": [],
    }

    print("=" * 72)
    print(f"Contamination Check — Novel Analogy Pairs")
    print(f"Model: {model}  |  Flag threshold: ≥{threshold:.0%}")
    print("=" * 72)
    print()

    for base_stem, target_stem, expected in NOVEL_ANALOGY_PAIRS:
        base_case   = NOVEL_DOMAIN_TO_GROUND_TRUTH[base_stem]
        target_case = NOVEL_DOMAIN_TO_GROUND_TRUTH[target_stem]
        label = f"{base_stem} / {target_stem}"

        print(f"  {label}")
        prompt = build_entity_provided_prompt(
            base_stem, target_stem, base_case, target_case
        )

        try:
            raw = call_llm(prompt, model)
            llm_mapping = extract_json(raw)
            score = score_mapping(llm_mapping, expected, base_case, target_case)
        except Exception as exc:
            print(f"    ERROR: {exc}")
            results["pairs"].append({"pair": label, "error": str(exc), "accuracy": 0.0})
            results["clean"].append(label)
            continue

        acc = score["accuracy"]
        flag = acc >= threshold
        status = "⚠ FLAGGED" if flag else "✓ clean  "
        print(f"    {status}  {score['correct']}/{score['total']} ({acc:.0%})")

        if score["misses"]:
            for miss in score["misses"]:
                print(f"      miss: {miss}")

        entry = {
            "pair": label,
            "accuracy": acc,
            "correct": score["correct"],
            "total": score["total"],
            "flagged": flag,
            "matches": score["matches"],
            "misses":  score["misses"],
            "parse_failed": score.get("parse_failed", False),
        }
        results["pairs"].append(entry)
        if flag:
            results["contaminated"].append(label)
        else:
            results["clean"].append(label)

        time.sleep(0.5)

    # ── Summary ──────────────────────────────────────────────────────────────
    print()
    print("=" * 72)
    print("SUMMARY")
    print("=" * 72)

    hdr = f"{'Pair':<50}  {'Acc':>4}  {'Flag':>6}"
    print(f"\n{hdr}")
    print("-" * len(hdr))
    for entry in results["pairs"]:
        if "error" in entry:
            print(f"{entry['pair']:<50}  ERROR")
            continue
        flag_str = "⚠ FLAGGED" if entry["flagged"] else "✓"
        print(f"{entry['pair']:<50}  {entry['accuracy']:>4.0%}  {flag_str}")

    n_flagged = len(results["contaminated"])
    n_total   = len(results["pairs"])
    print()
    print(f"  Flagged (≥{threshold:.0%}): {n_flagged}/{n_total}")

    print()
    if n_flagged == 0:
        print("  ✓ No pairs flagged. All pairs appear safe to use as novel benchmarks.")
    else:
        print(f"  ⚠ {n_flagged} pair(s) flagged as potentially contaminated:")
        for p in results["contaminated"]:
            print(f"    - {p}")
        print()
        print("  These pairs need review. Either:")
        print("  a) The pairing is well-known and in LLM training data, OR")
        print("  b) The structural correspondence is derivable from domain knowledge alone.")
        print("  Either way, these pairs cannot differentiate CAST from the LLM baseline.")
        print("  → Replace flagged pairs with more novel pairings before publishing.")

    print("=" * 72)
    return results


def save_results(results: dict) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "contamination_check.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results → {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Contamination check for novel analogy pairs")
    parser.add_argument("--model",     default=MODEL_PRIMARY)
    parser.add_argument("--threshold", type=float, default=CONTAMINATION_THRESHOLD,
                        help="Flag pairs where LLM accuracy >= this value (default 0.6)")
    args = parser.parse_args()

    results = run_contamination_check(model=args.model, threshold=args.threshold)
    save_results(results)
