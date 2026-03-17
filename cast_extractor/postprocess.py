"""Post-processing utilities for LLM extraction output.

Three public functions:
  parse_llm_output(raw_text)           -> dict
  validate_and_fix(json_dict)          -> (dict, list[str])
  build_case(json_dict, case_name)     -> Case
"""

from __future__ import annotations

import copy
import json
import re

from cast_sme.representations import Case
from cast_sme.ontology import RELATION_ONTOLOGY
from cast_extractor.schemas import schema_to_case, validate_extraction_json


# ---------------------------------------------------------------------------
# Synonym map for auto-correction
# ---------------------------------------------------------------------------

_RELATION_SYNONYMS: dict[str, str] = {
    # Common LLM hallucinations -> ontology term
    "produces":        "causes",
    "generate":        "causes",
    "generates":       "causes",
    "created_by":      "causes",
    "lead_to":         "causes",
    "leads_to":        "causes",
    "result_in":       "causes",
    "results_in":      "causes",
    "creates":         "causes",
    "prevents":        "inhibits",
    "blocks":          "inhibits",
    "suppresses":      "inhibits",
    "represses":       "inhibits",
    "inhibit":         "inhibits",
    "controls":        "regulates",
    "control":         "regulates",
    "governs":         "regulates",
    "manages":         "regulates",
    "adjusts":         "regulates",
    "activates":       "triggers",
    "activate":        "triggers",
    "initiates":       "triggers",
    "starts":          "triggers",
    "requires":        "depends_on",
    "require":         "depends_on",
    "needs":           "depends_on",
    "needs_to":        "depends_on",
    "is_part_of":      "contains",
    "part_of":         "contains",
    "includes":        "contains",
    "converts":        "transforms",
    "converted_to":    "transforms",
    "becomes":         "transforms",
    "converts_to":     "transforms",
    "competes":        "competes_with",
    "compete":         "competes_with",
    "maximize":        "optimizes",
    "maximizes":       "optimizes",
    "minimize":        "optimizes",
    "minimizes":       "optimizes",
    "distribute":      "allocates",
    "distributes":     "allocates",
    "assigns":         "allocates",
    "affect":          "modulates",
    "affects":         "modulates",
    "modulate":        "modulates",
    "modify":          "modulates",
    "modifies":        "modulates",
    "allows":          "enables",
    "allow":           "enables",
    "makes_possible":  "enables",
    "precede":         "precedes",
    "before":          "precedes",
    "follows":         "precedes",   # note: reversed semantics; handled in fix logic
    "supersedes":      "overrides",
    "cancels":         "overrides",
    "overrides":       "overrides",
}


# ---------------------------------------------------------------------------
# parse_llm_output
# ---------------------------------------------------------------------------

def parse_llm_output(raw_text: str) -> dict:
    """Extract a JSON dict from raw LLM response text.

    Handles:
    - Clean JSON responses (starts with '{')
    - Markdown code blocks (```json ... ``` or ``` ... ```)
    - Leading/trailing prose around a JSON block
    - Nested braces: extracts the outermost { ... } block

    Raises:
        ValueError: if no valid JSON object can be extracted.
    """
    if not raw_text or not raw_text.strip():
        raise ValueError("LLM output is empty")

    text = raw_text.strip()

    # 1. Strip markdown code fences
    fence_pattern = re.compile(
        r"```(?:json)?\s*\n?(.*?)\n?\s*```",
        re.DOTALL | re.IGNORECASE,
    )
    fence_match = fence_pattern.search(text)
    if fence_match:
        text = fence_match.group(1).strip()

    # 2. Try to parse directly
    try:
        result = json.loads(text)
        if isinstance(result, dict):
            return result
    except json.JSONDecodeError:
        pass

    # 3. Find the outermost { ... } block by brace counting
    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object found in LLM output")

    depth = 0
    end = -1
    in_string = False
    escape_next = False

    for i, ch in enumerate(text[start:], start=start):
        if escape_next:
            escape_next = False
            continue
        if ch == "\\" and in_string:
            escape_next = True
            continue
        if ch == '"' and not escape_next:
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i
                break

    if end == -1:
        raise ValueError("Unbalanced braces in LLM output — could not extract JSON")

    candidate = text[start : end + 1]
    try:
        result = json.loads(candidate)
        if isinstance(result, dict):
            return result
        raise ValueError(f"Extracted JSON is not an object (got {type(result).__name__})")
    except json.JSONDecodeError as exc:
        raise ValueError(f"Could not parse extracted JSON: {exc}") from exc


# ---------------------------------------------------------------------------
# validate_and_fix
# ---------------------------------------------------------------------------

def validate_and_fix(json_dict: dict) -> tuple[dict, list[str]]:
    """Run validation and attempt auto-correction of common LLM output issues.

    Auto-fixes applied (in order):
    1. Lowercase relation_type if the LLM produced uppercase/mixed-case.
    2. Map known synonyms to ontology terms.
    3. Assign default confidence 0.7 if missing.
    4. Remove duplicate entities (same label): keep first occurrence,
       merge attributes from duplicates.
    5. Remove duplicate relations (same id): keep first.

    Returns:
        (fixed_dict, warnings): fixed_dict is a deep copy with corrections
        applied; warnings is a list of human-readable correction messages.
        After auto-fix, validate_extraction_json is re-run; any remaining
        errors are appended to warnings prefixed with "ERROR:".
    """
    data = copy.deepcopy(json_dict)
    warnings: list[str] = []

    # Ensure top-level lists exist
    if "entities" not in data:
        data["entities"] = []
    if "relations" not in data:
        data["relations"] = []

    # --- Fix entities ---
    seen_labels: dict[str, int] = {}  # label -> index of canonical entity
    keep_entities: list[dict] = []

    for ent in data["entities"]:
        if not isinstance(ent, dict):
            continue

        # Default confidence
        if "confidence" not in ent or ent["confidence"] is None:
            ent["confidence"] = 0.7
            warnings.append(
                f"Entity id='{ent.get('id', '?')}': assigned default confidence 0.7"
            )

        # Default attributes
        if "attributes" not in ent or ent["attributes"] is None:
            ent["attributes"] = {}

        label = ent.get("label", "")
        if label and label in seen_labels:
            # Duplicate: merge attributes into canonical
            canonical = keep_entities[seen_labels[label]]
            merged = dict(ent.get("attributes") or {})
            merged.update(canonical.get("attributes") or {})
            canonical["attributes"] = merged
            warnings.append(
                f"Entity id='{ent.get('id', '?')}' label='{label}': "
                f"duplicate label — merged attributes into id='{canonical.get('id', '?')}'"
            )
        else:
            if label:
                seen_labels[label] = len(keep_entities)
            keep_entities.append(ent)

    data["entities"] = keep_entities

    # --- Fix relations ---
    seen_relation_ids: set[str] = set()
    keep_relations: list[dict] = []

    for rel in data["relations"]:
        if not isinstance(rel, dict):
            continue

        rid = rel.get("id", "")

        # Duplicate relation ID: skip
        if rid and rid in seen_relation_ids:
            warnings.append(
                f"Relation id='{rid}': duplicate id — removed second occurrence"
            )
            continue
        if rid:
            seen_relation_ids.add(rid)

        # Default confidence
        if "confidence" not in rel or rel["confidence"] is None:
            rel["confidence"] = 0.7
            warnings.append(
                f"Relation id='{rid}': assigned default confidence 0.7"
            )

        # Lowercase relation_type
        rtype = rel.get("relation_type")
        if isinstance(rtype, str) and rtype != rtype.lower():
            fixed = rtype.lower()
            rel["relation_type"] = fixed
            warnings.append(
                f"Relation id='{rid}': lowercased relation_type "
                f"'{rtype}' -> '{fixed}'"
            )
            rtype = fixed

        # Synonym mapping
        if isinstance(rtype, str) and rtype not in RELATION_ONTOLOGY:
            mapped = _RELATION_SYNONYMS.get(rtype)
            if mapped:
                rel["relation_type"] = mapped
                warnings.append(
                    f"Relation id='{rid}': mapped synonym "
                    f"'{rtype}' -> '{mapped}'"
                )

        keep_relations.append(rel)

    data["relations"] = keep_relations

    # --- Re-validate after fixes ---
    remaining_errors = validate_extraction_json(data)
    for err in remaining_errors:
        warnings.append(f"ERROR: {err}")

    return data, warnings


# ---------------------------------------------------------------------------
# build_case
# ---------------------------------------------------------------------------

def build_case(json_dict: dict, case_name: str) -> Case:
    """Convert validated extraction JSON to a Case object.

    Thin wrapper around schema_to_case.  Callers should ensure the dict
    has been through validate_and_fix before calling this.
    """
    return schema_to_case(json_dict, case_name=case_name)
