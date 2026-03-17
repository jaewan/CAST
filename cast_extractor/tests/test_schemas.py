"""Tests for cast_extractor.schemas.

Covers:
- validate_extraction_json catches all error types
- schema_to_case produces valid Case objects
"""

import pytest
from cast_extractor.schemas import validate_extraction_json, schema_to_case


# ---------------------------------------------------------------------------
# Helpers: minimal valid payloads
# ---------------------------------------------------------------------------

def _valid_entity(eid="e1", label="Enzyme", etype="agent", conf=0.9):
    return {
        "id": eid,
        "label": label,
        "entity_type": etype,
        "attributes": {"role": "catalyst"},
        "confidence": conf,
    }


def _valid_relation(rid="r1", rtype="causes", args=None, order=1, conf=0.8):
    return {
        "id": rid,
        "relation_type": rtype,
        "arguments": args or ["e1", "e2"],
        "order": order,
        "confidence": conf,
    }


def _valid_payload():
    return {
        "entities": [
            _valid_entity("e1", "Enzyme"),
            _valid_entity("e2", "Substrate"),
        ],
        "relations": [
            _valid_relation("r1", "causes", ["e1", "e2"]),
        ],
    }


# ---------------------------------------------------------------------------
# Happy-path: valid input produces no errors
# ---------------------------------------------------------------------------

class TestValidPayload:
    def test_valid_payload_no_errors(self):
        errors = validate_extraction_json(_valid_payload())
        assert errors == []

    def test_empty_relations_ok(self):
        payload = {"entities": [_valid_entity()], "relations": []}
        assert validate_extraction_json(payload) == []

    def test_empty_entities_ok(self):
        payload = {"entities": [], "relations": []}
        assert validate_extraction_json(payload) == []

    def test_order2_relation_ok(self):
        payload = {
            "entities": [_valid_entity("e1"), _valid_entity("e2")],
            "relations": [
                _valid_relation("r1", "causes", ["e1", "e2"], order=1),
                _valid_relation("r2", "modulates", ["r1", "r1"], order=2),
            ],
        }
        assert validate_extraction_json(payload) == []

    def test_confidence_boundary_values(self):
        payload = {
            "entities": [
                _valid_entity("e1", conf=0.0),
                _valid_entity("e2", conf=1.0),
            ],
            "relations": [
                _valid_relation("r1", conf=0.0),
            ],
        }
        assert validate_extraction_json(payload) == []

    def test_all_14_relation_types_valid(self):
        from cast_sme.ontology import RELATION_ONTOLOGY
        entities = [_valid_entity("e1"), _valid_entity("e2")]
        for rtype in RELATION_ONTOLOGY:
            payload = {
                "entities": entities,
                "relations": [_valid_relation("r1", rtype, ["e1", "e2"])],
            }
            errors = validate_extraction_json(payload)
            assert errors == [], f"Unexpected errors for type '{rtype}': {errors}"


# ---------------------------------------------------------------------------
# Missing top-level keys
# ---------------------------------------------------------------------------

class TestMissingTopLevelKeys:
    def test_missing_entities_key(self):
        errors = validate_extraction_json({"relations": []})
        assert any("entities" in e for e in errors)

    def test_missing_relations_key(self):
        errors = validate_extraction_json({"entities": []})
        assert any("relations" in e for e in errors)

    def test_not_a_dict(self):
        errors = validate_extraction_json([{"entities": [], "relations": []}])
        assert len(errors) == 1
        assert "object" in errors[0]

    def test_empty_dict(self):
        errors = validate_extraction_json({})
        assert len(errors) == 2  # both keys missing


# ---------------------------------------------------------------------------
# Unknown relation types
# ---------------------------------------------------------------------------

class TestUnknownRelationType:
    def test_unknown_type_flagged(self):
        payload = _valid_payload()
        payload["relations"][0]["relation_type"] = "produces"
        errors = validate_extraction_json(payload)
        assert any("produces" in e for e in errors)

    def test_uppercase_type_flagged(self):
        payload = _valid_payload()
        payload["relations"][0]["relation_type"] = "CAUSES"
        errors = validate_extraction_json(payload)
        assert any("CAUSES" in e for e in errors)

    def test_multiple_unknown_types(self):
        payload = {
            "entities": [_valid_entity("e1"), _valid_entity("e2")],
            "relations": [
                _valid_relation("r1", "generates", ["e1", "e2"]),
                _valid_relation("r2", "prevents", ["e1", "e2"]),
            ],
        }
        errors = validate_extraction_json(payload)
        unknown_errors = [e for e in errors if "not in RELATION_ONTOLOGY" in e]
        assert len(unknown_errors) == 2


# ---------------------------------------------------------------------------
# Dangling argument references
# ---------------------------------------------------------------------------

class TestDanglingArguments:
    def test_missing_entity_arg(self):
        payload = {
            "entities": [_valid_entity("e1")],
            "relations": [_valid_relation("r1", "causes", ["e1", "e999"])],
        }
        errors = validate_extraction_json(payload)
        assert any("e999" in e for e in errors)

    def test_both_args_missing(self):
        payload = {
            "entities": [],
            "relations": [_valid_relation("r1", "causes", ["ghost1", "ghost2"])],
        }
        errors = validate_extraction_json(payload)
        assert any("ghost1" in e for e in errors)
        assert any("ghost2" in e for e in errors)

    def test_arg_references_unknown_relation(self):
        payload = {
            "entities": [_valid_entity("e1"), _valid_entity("e2")],
            "relations": [
                _valid_relation("r1", "modulates", ["r999", "e1"], order=2),
            ],
        }
        errors = validate_extraction_json(payload)
        assert any("r999" in e for e in errors)


# ---------------------------------------------------------------------------
# Order consistency
# ---------------------------------------------------------------------------

class TestOrderConsistency:
    def test_order1_with_relation_arg_flagged(self):
        payload = {
            "entities": [_valid_entity("e1"), _valid_entity("e2")],
            "relations": [
                _valid_relation("r1", "causes", ["e1", "e2"], order=1),
                _valid_relation("r2", "regulates", ["r1", "e2"], order=1),
            ],
        }
        errors = validate_extraction_json(payload)
        assert any("order=1" in e and "r1" in e for e in errors)

    def test_order2_with_entity_args_ok(self):
        """order=2 with entity args is valid (entities can appear at any order)."""
        payload = {
            "entities": [_valid_entity("e1"), _valid_entity("e2")],
            "relations": [
                _valid_relation("r1", "modulates", ["e1", "e2"], order=2),
            ],
        }
        errors = validate_extraction_json(payload)
        assert errors == []


# ---------------------------------------------------------------------------
# Confidence out of range
# ---------------------------------------------------------------------------

class TestConfidenceValidation:
    def test_entity_confidence_too_high(self):
        payload = {
            "entities": [_valid_entity("e1", conf=1.5)],
            "relations": [],
        }
        errors = validate_extraction_json(payload)
        assert any("1.5" in e or "confidence" in e for e in errors)

    def test_entity_confidence_negative(self):
        payload = {
            "entities": [_valid_entity("e1", conf=-0.1)],
            "relations": [],
        }
        errors = validate_extraction_json(payload)
        assert any("confidence" in e for e in errors)

    def test_relation_confidence_out_of_range(self):
        payload = _valid_payload()
        payload["relations"][0]["confidence"] = 2.0
        errors = validate_extraction_json(payload)
        assert any("confidence" in e for e in errors)


# ---------------------------------------------------------------------------
# Duplicate IDs
# ---------------------------------------------------------------------------

class TestDuplicateIDs:
    def test_duplicate_entity_ids(self):
        payload = {
            "entities": [
                _valid_entity("e1"),
                _valid_entity("e1", label="Other"),  # same id
            ],
            "relations": [],
        }
        errors = validate_extraction_json(payload)
        assert any("duplicate" in e.lower() and "e1" in e for e in errors)

    def test_duplicate_relation_ids(self):
        payload = {
            "entities": [_valid_entity("e1"), _valid_entity("e2")],
            "relations": [
                _valid_relation("r1"),
                _valid_relation("r1"),  # same id
            ],
        }
        errors = validate_extraction_json(payload)
        assert any("duplicate" in e.lower() and "r1" in e for e in errors)

    def test_entity_and_relation_same_id(self):
        """An entity and a relation sharing an ID is a duplicate."""
        payload = {
            "entities": [_valid_entity("dup_id"), _valid_entity("e2")],
            "relations": [
                _valid_relation("dup_id", "causes", ["dup_id", "e2"]),
            ],
        }
        errors = validate_extraction_json(payload)
        assert any("duplicate" in e.lower() for e in errors)


# ---------------------------------------------------------------------------
# Missing required fields
# ---------------------------------------------------------------------------

class TestMissingRequiredFields:
    def test_entity_missing_id(self):
        payload = {
            "entities": [{"label": "X", "entity_type": "agent",
                          "attributes": {}, "confidence": 0.5}],
            "relations": [],
        }
        errors = validate_extraction_json(payload)
        assert any("id" in e for e in errors)

    def test_relation_missing_type(self):
        payload = {
            "entities": [_valid_entity("e1"), _valid_entity("e2")],
            "relations": [{"id": "r1", "arguments": ["e1", "e2"],
                           "order": 1, "confidence": 0.8}],
        }
        errors = validate_extraction_json(payload)
        assert any("relation_type" in e for e in errors)

    def test_relation_wrong_arg_count(self):
        payload = {
            "entities": [_valid_entity("e1")],
            "relations": [
                {
                    "id": "r1",
                    "relation_type": "causes",
                    "arguments": ["e1"],   # only 1 arg
                    "order": 1,
                    "confidence": 0.8,
                }
            ],
        }
        errors = validate_extraction_json(payload)
        assert any("2 elements" in e or "exactly 2" in e for e in errors)


# ---------------------------------------------------------------------------
# schema_to_case
# ---------------------------------------------------------------------------

class TestSchemaToCaseConversion:
    def test_basic_conversion(self):
        payload = _valid_payload()
        case = schema_to_case(payload, case_name="test")
        assert case.name == "test"
        assert "e1" in case.entities
        assert "e2" in case.entities
        assert "r1" in case.relations
        assert case.validate() == []

    def test_entity_fields_preserved(self):
        payload = _valid_payload()
        case = schema_to_case(payload)
        e1 = case.entities["e1"]
        assert e1.label == "Enzyme"
        assert e1.entity_type == "agent"
        assert e1.attributes == {"role": "catalyst"}
        assert e1.confidence == 0.9
        assert e1.level == 0

    def test_relation_fields_preserved(self):
        payload = _valid_payload()
        case = schema_to_case(payload)
        r1 = case.relations["r1"]
        assert r1.relation_type == "causes"
        assert r1.arguments == ("e1", "e2")
        assert r1.order == 1
        assert r1.confidence == 0.8

    def test_order2_relation_in_case(self):
        payload = {
            "entities": [_valid_entity("e1"), _valid_entity("e2")],
            "relations": [
                _valid_relation("r1", "causes", ["e1", "e2"], order=1),
                _valid_relation("r2", "modulates", ["r1", "r1"], order=2),
            ],
        }
        case = schema_to_case(payload)
        assert case.validate() == []
        assert case.relations["r2"].order == 2

    def test_default_confidence_applied(self):
        payload = {
            "entities": [{"id": "e1", "label": "X", "entity_type": "agent",
                          "attributes": {}}],
            "relations": [],
        }
        case = schema_to_case(payload)
        assert case.entities["e1"].confidence == 0.7

    def test_empty_payload(self):
        case = schema_to_case({"entities": [], "relations": []}, "empty")
        assert case.validate() == []
        assert len(case.entities) == 0
        assert len(case.relations) == 0
