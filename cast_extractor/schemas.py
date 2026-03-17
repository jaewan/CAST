"""JSON schema definitions for LLM extraction output.

The LLM must produce JSON conforming to EXTRACTION_SCHEMA at each level.
This module also provides:
- validate_extraction_json: structural + semantic validation
- schema_to_case: convert validated JSON to a Case object
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cast_sme.representations import Case, Entity, Relation
from cast_sme.ontology import RELATION_ONTOLOGY


# ---------------------------------------------------------------------------
# JSON schema (used in prompts and for documentation)
# ---------------------------------------------------------------------------

ENTITY_SCHEMA = {
    "type": "object",
    "required": ["id", "label", "entity_type", "attributes", "confidence"],
    "properties": {
        "id":          {"type": "string", "description": "Unique identifier, snake_case"},
        "label":       {"type": "string", "description": "Human-readable name"},
        "entity_type": {"type": "string", "description": "e.g. agent, process, quantity, parameter, resource"},
        "attributes":  {"type": "object", "description": "Key-value properties"},
        "confidence":  {"type": "number", "minimum": 0.0, "maximum": 1.0},
    },
}

RELATION_SCHEMA = {
    "type": "object",
    "required": ["id", "relation_type", "arguments", "order", "confidence"],
    "properties": {
        "id":            {"type": "string", "description": "Unique identifier, snake_case"},
        "relation_type": {
            "type": "string",
            "enum": list(RELATION_ONTOLOGY.keys()),
            "description": "Must be one of the 14 ontology types",
        },
        "arguments": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 2,
            "maxItems": 2,
            "description": "Ordered [subject_id, object_id]",
        },
        "order": {
            "type": "integer",
            "minimum": 1,
            "description": "1 = entity-entity, 2 = relation-relation",
        },
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
    },
}

EXTRACTION_SCHEMA = {
    "type": "object",
    "required": ["entities", "relations"],
    "properties": {
        "entities":  {"type": "array", "items": ENTITY_SCHEMA},
        "relations": {"type": "array", "items": RELATION_SCHEMA},
    },
}


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_extraction_json(json_dict: dict) -> list[str]:
    """Return a list of validation error strings (empty list = valid).

    Checks:
    - Top-level keys present
    - Required fields in each entity and relation
    - No duplicate IDs
    - Confidence values in [0.0, 1.0]
    - All relation_types are in RELATION_ONTOLOGY
    - All relation arguments reference existing entity or relation IDs
    - Order consistency: order-1 args must be entity IDs;
      order-2 args must be relation IDs (or entity IDs, which are always valid)
    """
    errors: list[str] = []

    if not isinstance(json_dict, dict):
        return ["Top-level value must be a JSON object"]

    if "entities" not in json_dict:
        errors.append("Missing required key: 'entities'")
    if "relations" not in json_dict:
        errors.append("Missing required key: 'relations'")
    if errors:
        return errors

    entities = json_dict["entities"]
    relations = json_dict["relations"]

    if not isinstance(entities, list):
        errors.append("'entities' must be a list")
        return errors
    if not isinstance(relations, list):
        errors.append("'relations' must be a list")
        return errors

    # Collect IDs for cross-reference checks
    entity_ids: set[str] = set()
    relation_ids: set[str] = set()
    seen_ids: set[str] = set()

    # --- Validate entities ---
    for i, ent in enumerate(entities):
        prefix = f"Entity[{i}]"
        if not isinstance(ent, dict):
            errors.append(f"{prefix}: must be an object")
            continue
        for field in ("id", "label", "entity_type", "attributes", "confidence"):
            if field not in ent:
                errors.append(f"{prefix}: missing required field '{field}'")

        eid = ent.get("id")
        if eid is not None:
            if not isinstance(eid, str) or not eid:
                errors.append(f"{prefix}: 'id' must be a non-empty string")
            elif eid in seen_ids:
                errors.append(f"{prefix}: duplicate id '{eid}'")
            else:
                seen_ids.add(eid)
                entity_ids.add(eid)

        conf = ent.get("confidence")
        if conf is not None and not isinstance(conf, bool):
            if not isinstance(conf, (int, float)):
                errors.append(f"{prefix} id='{eid}': 'confidence' must be a number")
            elif not (0.0 <= float(conf) <= 1.0):
                errors.append(
                    f"{prefix} id='{eid}': confidence {conf} outside [0.0, 1.0]"
                )

        attrs = ent.get("attributes")
        if attrs is not None and not isinstance(attrs, dict):
            errors.append(f"{prefix} id='{eid}': 'attributes' must be an object")

    # --- Validate relations ---
    for i, rel in enumerate(relations):
        prefix = f"Relation[{i}]"
        if not isinstance(rel, dict):
            errors.append(f"{prefix}: must be an object")
            continue
        for field in ("id", "relation_type", "arguments", "order", "confidence"):
            if field not in rel:
                errors.append(f"{prefix}: missing required field '{field}'")

        rid = rel.get("id")
        if rid is not None:
            if not isinstance(rid, str) or not rid:
                errors.append(f"{prefix}: 'id' must be a non-empty string")
            elif rid in seen_ids:
                errors.append(f"{prefix}: duplicate id '{rid}'")
            else:
                seen_ids.add(rid)
                relation_ids.add(rid)

        rtype = rel.get("relation_type")
        if rtype is not None:
            if rtype not in RELATION_ONTOLOGY:
                errors.append(
                    f"{prefix} id='{rid}': relation_type '{rtype}' not in "
                    f"RELATION_ONTOLOGY (valid: {sorted(RELATION_ONTOLOGY.keys())})"
                )

        conf = rel.get("confidence")
        if conf is not None and not isinstance(conf, bool):
            if not isinstance(conf, (int, float)):
                errors.append(f"{prefix} id='{rid}': 'confidence' must be a number")
            elif not (0.0 <= float(conf) <= 1.0):
                errors.append(
                    f"{prefix} id='{rid}': confidence {conf} outside [0.0, 1.0]"
                )

        args = rel.get("arguments")
        if args is not None:
            if not isinstance(args, list):
                errors.append(f"{prefix} id='{rid}': 'arguments' must be a list")
            elif len(args) != 2:
                errors.append(
                    f"{prefix} id='{rid}': 'arguments' must have exactly 2 elements, "
                    f"got {len(args)}"
                )

        order = rel.get("order")
        if order is not None and not isinstance(order, bool):
            if not isinstance(order, int):
                errors.append(f"{prefix} id='{rid}': 'order' must be an integer")

    # --- Cross-reference checks (require IDs to have been collected) ---
    all_ids = entity_ids | relation_ids

    for i, rel in enumerate(relations):
        if not isinstance(rel, dict):
            continue
        rid = rel.get("id")
        args = rel.get("arguments")
        order = rel.get("order")
        if not isinstance(args, list):
            continue

        for arg_id in args:
            if not isinstance(arg_id, str):
                errors.append(
                    f"Relation[{i}] id='{rid}': argument must be a string, "
                    f"got {type(arg_id).__name__}"
                )
                continue
            if arg_id not in all_ids:
                errors.append(
                    f"Relation[{i}] id='{rid}': argument '{arg_id}' does not "
                    f"reference any known entity or relation id"
                )
                continue

            # Order consistency
            if isinstance(order, int) and not isinstance(order, bool):
                if order == 1:
                    if arg_id in relation_ids:
                        errors.append(
                            f"Relation[{i}] id='{rid}' (order=1): argument "
                            f"'{arg_id}' is a relation id; order-1 relations "
                            f"must connect entities only"
                        )
                elif order == 2:
                    if arg_id not in entity_ids and arg_id not in relation_ids:
                        errors.append(
                            f"Relation[{i}] id='{rid}' (order=2): argument "
                            f"'{arg_id}' not found"
                        )
                    # order-2 relation with relation arg: that relation must exist
                    # (already covered by referential check above)

    return errors


# ---------------------------------------------------------------------------
# Conversion: JSON dict -> Case
# ---------------------------------------------------------------------------

def schema_to_case(json_dict: dict, case_name: str = "extracted") -> Case:
    """Convert validated extraction JSON to a Case object.

    The ``level`` field on each Entity/Relation is inferred from the
    extraction context:
    - Entities default to level 0 (concrete objects)
    - Relations default to their ``order`` value (so order-1 -> level 1,
      order-2 -> level 2), which is the extraction level that would produce
      higher-order structure.

    Assumes json_dict has already been validated (no unknown relation types,
    no dangling argument references).
    """
    entities: dict[str, Entity] = {}
    for ent in json_dict.get("entities", []):
        eid = ent["id"]
        entities[eid] = Entity(
            id=eid,
            label=ent["label"],
            entity_type=ent.get("entity_type", "unknown"),
            attributes=dict(ent.get("attributes") or {}),
            level=ent.get("level", 0),
            confidence=float(ent.get("confidence", 0.7)),
        )

    relations: dict[str, Relation] = {}
    for rel in json_dict.get("relations", []):
        rid = rel["id"]
        order = int(rel.get("order", 1))
        relations[rid] = Relation(
            id=rid,
            relation_type=rel["relation_type"],
            arguments=tuple(rel["arguments"]),
            order=order,
            level=rel.get("level", order),
            confidence=float(rel.get("confidence", 0.7)),
        )

    return Case(name=case_name, entities=entities, relations=relations)
