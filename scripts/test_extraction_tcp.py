#!/usr/bin/env python3
"""Manual inspection test: extract TCP congestion control into a Case.

Run:
    ANTHROPIC_API_KEY=sk-... python3 scripts/test_extraction_tcp.py

Checks (printed to stdout):
  1. Each level produces valid JSON
  2. Final Case passes Case.validate()
  3. Reports entity/relation counts and max order
  4. Prints any warnings from validate_and_fix
  5. Pretty-prints the final Case for manual inspection
"""

from __future__ import annotations

import json
import os
import sys

# Make repo root importable when run from the CAST directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cast_extractor.extractor import CastExtractor
from cast_extractor.few_shot_examples import FEW_SHOT_BY_LEVEL
from cast_extractor.postprocess import validate_and_fix
from cast_extractor.schemas import validate_extraction_json

TCP_DESCRIPTION = """\
TCP (Transmission Control Protocol) manages reliable data delivery over
unreliable networks through congestion control. A sender maintains a
congestion window (cwnd) that limits how many unacknowledged packets can
be in flight. During slow start, cwnd grows exponentially with each
acknowledged packet until it reaches a slow-start threshold (ssthresh).
Once cwnd exceeds ssthresh, TCP enters congestion avoidance and grows cwnd
linearly (additive increase). When a packet loss is detected via timeout
or three duplicate ACKs, TCP interprets this as congestion and sharply
reduces cwnd (multiplicative decrease): on timeout, cwnd resets to 1 MSS
and ssthresh is halved; on three duplicate ACKs (fast retransmit), cwnd
is halved and ssthresh is set to half of cwnd. The receiver sends
acknowledgements (ACKs) for each segment received, and the sender
uses these to infer network conditions and advance its send window.
"""


def run_level_test(extractor: CastExtractor, level: int, accumulated: dict) -> dict:
    """Run a single level and validate the output."""
    print(f"\n{'='*60}")
    print(f"LEVEL {level}")
    print("=" * 60)

    prior = accumulated if accumulated.get("entities") else None
    result = extractor.extract_single_level(
        domain_description=TCP_DESCRIPTION,
        prior_context=prior,
        level=level,
    )

    # Validate raw output
    errors = validate_extraction_json(result)
    n_entities = len(result.get("entities", []))
    n_relations = len(result.get("relations", []))

    print(f"  Entities in output : {n_entities}")
    print(f"  Relations in output: {n_relations}")

    if errors:
        print(f"  VALIDATION ERRORS ({len(errors)}):")
        for e in errors:
            print(f"    - {e}")
    else:
        print("  Validation: PASSED")

    return result


def main() -> None:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    #api_key = "sk-ant-..."
    if not api_key:
        print("ERROR: ANTHROPIC_API_KEY not set.", file=sys.stderr)
        sys.exit(1)

    extractor = CastExtractor(
        model="claude-sonnet-4-6",
        api_key=api_key,
        provider="anthropic",
        few_shot_examples_by_level=FEW_SHOT_BY_LEVEL,
        max_tokens=4096,
    )

    print("CAST extraction test: TCP Congestion Control")
    print("-" * 60)
    print(f"Domain description ({len(TCP_DESCRIPTION)} chars):")
    print(TCP_DESCRIPTION[:200] + "...")

    # Run each level, accumulate
    accumulated: dict = {"entities": [], "relations": []}
    level_outputs: dict[int, dict] = {}

    for level in [0, 1, 2, 3]:
        level_out = run_level_test(extractor, level, accumulated)
        level_outputs[level] = level_out

        # Merge into accumulated
        existing_ids = {e["id"] for e in accumulated["entities"]} | \
                       {r["id"] for r in accumulated["relations"]}
        for ent in level_out.get("entities", []):
            if isinstance(ent, dict) and ent.get("id") not in existing_ids:
                accumulated["entities"].append(ent)
                existing_ids.add(ent.get("id"))
        for rel in level_out.get("relations", []):
            if isinstance(rel, dict) and rel.get("id") not in existing_ids:
                accumulated["relations"].append(rel)
                existing_ids.add(rel.get("id"))

    # Final validation
    print(f"\n{'='*60}")
    print("FINAL ACCUMULATED EXTRACTION")
    print("=" * 60)

    final, warns = validate_and_fix(accumulated)

    if warns:
        print(f"  Auto-fix warnings ({len(warns)}):")
        for w in warns:
            prefix = "  ERROR" if w.startswith("ERROR:") else "  WARN "
            print(f"  {prefix}: {w}")

    from cast_extractor.schemas import schema_to_case
    case = schema_to_case(final, case_name="tcp_congestion_control")
    case_errors = case.validate()

    print(f"\n  Entities : {len(case.entities)}")
    print(f"  Relations: {len(case.relations)}")
    print(f"  Max order: {case.get_max_order()}")

    if case_errors:
        print(f"\n  Case.validate() FAILED ({len(case_errors)} errors):")
        for e in case_errors:
            print(f"    - {e}")
        sys.exit(1)
    else:
        print("\n  Case.validate(): PASSED")

    # Print entity list
    print(f"\n  Entities:")
    for eid, ent in sorted(case.entities.items()):
        print(f"    {eid:30s}  [{ent.entity_type:10s}]  conf={ent.confidence:.2f}  {ent.label}")

    # Print relation list
    print(f"\n  Relations:")
    for rid, rel in sorted(case.relations.items()):
        args = ", ".join(rel.arguments)
        print(f"    {rid:35s}  {rel.relation_type:15s} ({args})  order={rel.order}  conf={rel.confidence:.2f}")

    # Print L3 pattern annotations if any
    pattern_rels = [
        (rid, rel) for rid, rel in case.relations.items()
        if rid.startswith("pattern_")
    ]
    if pattern_rels:
        print(f"\n  Structural patterns detected ({len(pattern_rels)}):")
        for rid, rel in pattern_rels:
            # Attributes not directly on Relation dataclass — check original JSON
            for r in final.get("relations", []):
                if r.get("id") == rid:
                    pat = r.get("attributes", {}).get("pattern", rid)
                    just = r.get("attributes", {}).get("justification", "")
                    print(f"\n    Pattern: {pat}")
                    print(f"    Confidence: {rel.confidence:.2f}")
                    if just:
                        print(f"    Justification: {just[:200]}")
                    break

    print("\n\nFull extraction JSON saved to: /tmp/tcp_extraction.json")
    with open("/tmp/tcp_extraction.json", "w") as f:
        json.dump(final, f, indent=2)

    print("\nDONE. All checks passed.")


if __name__ == "__main__":
    main()
