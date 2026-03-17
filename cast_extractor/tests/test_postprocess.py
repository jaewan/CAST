"""Tests for cast_extractor.postprocess.

Covers:
- parse_llm_output: handles clean JSON, markdown fences, leading/trailing prose
- validate_and_fix: auto-corrects common LLM issues
- build_case: produces valid Case objects
"""

import pytest
import json

from cast_extractor.postprocess import parse_llm_output, validate_and_fix, build_case


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _minimal_payload(entity_ids=("e1", "e2"), relation_type="causes"):
    entities = [
        {"id": eid, "label": eid.upper(), "entity_type": "agent",
         "attributes": {}, "confidence": 0.9}
        for eid in entity_ids
    ]
    relations = [
        {
            "id": "r1",
            "relation_type": relation_type,
            "arguments": list(entity_ids[:2]),
            "order": 1,
            "confidence": 0.8,
        }
    ] if len(entity_ids) >= 2 else []
    return {"entities": entities, "relations": relations}


# ===========================================================================
# parse_llm_output
# ===========================================================================

class TestParseLlmOutput:
    def test_clean_json(self):
        payload = _minimal_payload()
        raw = json.dumps(payload)
        result = parse_llm_output(raw)
        assert result["entities"][0]["id"] == "e1"

    def test_json_with_leading_prose(self):
        payload = _minimal_payload()
        raw = "Here is the extracted graph:\n" + json.dumps(payload)
        result = parse_llm_output(raw)
        assert "entities" in result

    def test_json_with_trailing_prose(self):
        payload = _minimal_payload()
        raw = json.dumps(payload) + "\n\nNote: This completes the extraction."
        result = parse_llm_output(raw)
        assert "entities" in result

    def test_markdown_json_fence(self):
        payload = _minimal_payload()
        raw = "```json\n" + json.dumps(payload, indent=2) + "\n```"
        result = parse_llm_output(raw)
        assert "entities" in result

    def test_markdown_plain_fence(self):
        payload = _minimal_payload()
        raw = "```\n" + json.dumps(payload) + "\n```"
        result = parse_llm_output(raw)
        assert "entities" in result

    def test_markdown_fence_with_prose_around_it(self):
        payload = _minimal_payload()
        raw = (
            "Sure! Here's the extraction:\n\n"
            "```json\n"
            + json.dumps(payload, indent=2)
            + "\n```\n\n"
            "Let me know if you need adjustments."
        )
        result = parse_llm_output(raw)
        assert "entities" in result

    def test_leading_whitespace(self):
        payload = _minimal_payload()
        raw = "\n\n   " + json.dumps(payload)
        result = parse_llm_output(raw)
        assert "entities" in result

    def test_pretty_printed_json(self):
        payload = _minimal_payload()
        raw = json.dumps(payload, indent=2)
        result = parse_llm_output(raw)
        assert len(result["entities"]) == 2

    def test_empty_string_raises(self):
        with pytest.raises(ValueError, match="empty"):
            parse_llm_output("")

    def test_whitespace_only_raises(self):
        with pytest.raises(ValueError):
            parse_llm_output("   \n\n  ")

    def test_no_json_object_raises(self):
        with pytest.raises(ValueError):
            parse_llm_output("This is just plain text with no JSON.")

    def test_unbalanced_braces_raises(self):
        with pytest.raises(ValueError):
            parse_llm_output('{"entities": [{"id": "e1"')

    def test_nested_objects_in_attributes(self):
        payload = {
            "entities": [
                {"id": "e1", "label": "Thing", "entity_type": "agent",
                 "attributes": {"nested": {"a": 1, "b": [2, 3]}},
                 "confidence": 0.9}
            ],
            "relations": [],
        }
        raw = json.dumps(payload)
        result = parse_llm_output(raw)
        assert result["entities"][0]["attributes"]["nested"]["a"] == 1

    def test_extracts_first_json_object(self):
        """When there are multiple braced objects, extract the outermost."""
        payload = _minimal_payload()
        raw = 'Some text {"key": "value"} and then ' + json.dumps(payload)
        # Should parse one of the two objects without error
        result = parse_llm_output(raw)
        assert isinstance(result, dict)

    def test_fence_case_insensitive(self):
        payload = _minimal_payload()
        raw = "```JSON\n" + json.dumps(payload) + "\n```"
        result = parse_llm_output(raw)
        assert "entities" in result


# ===========================================================================
# validate_and_fix
# ===========================================================================

class TestValidateAndFix:

    # --- relation_type lowercasing ---

    def test_uppercase_relation_type_lowercased(self):
        payload = {
            "entities": [
                {"id": "e1", "label": "A", "entity_type": "agent",
                 "attributes": {}, "confidence": 0.9},
                {"id": "e2", "label": "B", "entity_type": "agent",
                 "attributes": {}, "confidence": 0.9},
            ],
            "relations": [
                {"id": "r1", "relation_type": "CAUSES",
                 "arguments": ["e1", "e2"], "order": 1, "confidence": 0.8},
            ],
        }
        fixed, warns = validate_and_fix(payload)
        assert fixed["relations"][0]["relation_type"] == "causes"
        assert any("CAUSES" in w and "causes" in w for w in warns)

    def test_mixed_case_lowercased(self):
        payload = {
            "entities": [
                {"id": "e1", "label": "A", "entity_type": "agent",
                 "attributes": {}, "confidence": 0.8},
                {"id": "e2", "label": "B", "entity_type": "agent",
                 "attributes": {}, "confidence": 0.8},
            ],
            "relations": [
                {"id": "r1", "relation_type": "Inhibits",
                 "arguments": ["e1", "e2"], "order": 1, "confidence": 0.7},
            ],
        }
        fixed, warns = validate_and_fix(payload)
        assert fixed["relations"][0]["relation_type"] == "inhibits"

    # --- synonym mapping ---

    def test_produces_mapped_to_causes(self):
        payload = _minimal_payload(relation_type="produces")
        fixed, warns = validate_and_fix(payload)
        assert fixed["relations"][0]["relation_type"] == "causes"
        assert any("produces" in w and "causes" in w for w in warns)

    def test_prevents_mapped_to_inhibits(self):
        payload = _minimal_payload(relation_type="prevents")
        fixed, warns = validate_and_fix(payload)
        assert fixed["relations"][0]["relation_type"] == "inhibits"

    def test_controls_mapped_to_regulates(self):
        payload = _minimal_payload(relation_type="controls")
        fixed, warns = validate_and_fix(payload)
        assert fixed["relations"][0]["relation_type"] == "regulates"

    def test_requires_mapped_to_depends_on(self):
        payload = _minimal_payload(relation_type="requires")
        fixed, warns = validate_and_fix(payload)
        assert fixed["relations"][0]["relation_type"] == "depends_on"

    def test_activates_mapped_to_triggers(self):
        payload = _minimal_payload(relation_type="activates")
        fixed, warns = validate_and_fix(payload)
        assert fixed["relations"][0]["relation_type"] == "triggers"

    def test_competes_mapped_to_competes_with(self):
        payload = _minimal_payload(relation_type="competes")
        fixed, warns = validate_and_fix(payload)
        assert fixed["relations"][0]["relation_type"] == "competes_with"

    def test_maximizes_mapped_to_optimizes(self):
        payload = _minimal_payload(relation_type="maximizes")
        fixed, warns = validate_and_fix(payload)
        assert fixed["relations"][0]["relation_type"] == "optimizes"

    def test_uppercase_synonym_first_lowercased_then_mapped(self):
        """PRODUCES -> produces -> causes (two-step fix)."""
        payload = {
            "entities": [
                {"id": "e1", "label": "A", "entity_type": "agent",
                 "attributes": {}, "confidence": 0.9},
                {"id": "e2", "label": "B", "entity_type": "agent",
                 "attributes": {}, "confidence": 0.9},
            ],
            "relations": [
                {"id": "r1", "relation_type": "PRODUCES",
                 "arguments": ["e1", "e2"], "order": 1, "confidence": 0.8},
            ],
        }
        fixed, warns = validate_and_fix(payload)
        assert fixed["relations"][0]["relation_type"] == "causes"

    # --- default confidence ---

    def test_missing_entity_confidence_defaults_to_07(self):
        payload = {
            "entities": [
                {"id": "e1", "label": "A", "entity_type": "agent", "attributes": {}},
            ],
            "relations": [],
        }
        fixed, warns = validate_and_fix(payload)
        assert fixed["entities"][0]["confidence"] == 0.7
        assert any("default confidence 0.7" in w for w in warns)

    def test_missing_relation_confidence_defaults_to_07(self):
        payload = {
            "entities": [
                {"id": "e1", "label": "A", "entity_type": "agent",
                 "attributes": {}, "confidence": 0.9},
                {"id": "e2", "label": "B", "entity_type": "agent",
                 "attributes": {}, "confidence": 0.9},
            ],
            "relations": [
                {"id": "r1", "relation_type": "causes",
                 "arguments": ["e1", "e2"], "order": 1},
            ],
        }
        fixed, warns = validate_and_fix(payload)
        assert fixed["relations"][0]["confidence"] == 0.7

    def test_none_confidence_replaced(self):
        payload = {
            "entities": [
                {"id": "e1", "label": "A", "entity_type": "agent",
                 "attributes": {}, "confidence": None},
            ],
            "relations": [],
        }
        fixed, warns = validate_and_fix(payload)
        assert fixed["entities"][0]["confidence"] == 0.7

    # --- duplicate entity merging ---

    def test_duplicate_entity_labels_merged(self):
        payload = {
            "entities": [
                {"id": "e1", "label": "Enzyme", "entity_type": "agent",
                 "attributes": {"role": "catalyst"}, "confidence": 0.9},
                {"id": "e1b", "label": "Enzyme", "entity_type": "agent",
                 "attributes": {"molecular_weight": "50kDa"}, "confidence": 0.8},
            ],
            "relations": [],
        }
        fixed, warns = validate_and_fix(payload)
        # Only one entity with label "Enzyme"
        enzyme_entities = [e for e in fixed["entities"] if e["label"] == "Enzyme"]
        assert len(enzyme_entities) == 1
        # Attributes should be merged
        attrs = enzyme_entities[0]["attributes"]
        assert "role" in attrs
        assert "molecular_weight" in attrs
        assert any("duplicate label" in w for w in warns)

    def test_duplicate_relation_ids_removed(self):
        payload = {
            "entities": [
                {"id": "e1", "label": "A", "entity_type": "agent",
                 "attributes": {}, "confidence": 0.9},
                {"id": "e2", "label": "B", "entity_type": "agent",
                 "attributes": {}, "confidence": 0.9},
            ],
            "relations": [
                {"id": "r1", "relation_type": "causes",
                 "arguments": ["e1", "e2"], "order": 1, "confidence": 0.8},
                {"id": "r1", "relation_type": "enables",
                 "arguments": ["e1", "e2"], "order": 1, "confidence": 0.6},
            ],
        }
        fixed, warns = validate_and_fix(payload)
        assert len(fixed["relations"]) == 1
        assert fixed["relations"][0]["relation_type"] == "causes"
        assert any("duplicate id" in w.lower() for w in warns)

    # --- errors propagated as "ERROR:" warnings ---

    def test_unfixable_errors_propagated(self):
        """An unknown relation type that has no synonym should appear as ERROR."""
        payload = {
            "entities": [
                {"id": "e1", "label": "A", "entity_type": "agent",
                 "attributes": {}, "confidence": 0.9},
                {"id": "e2", "label": "B", "entity_type": "agent",
                 "attributes": {}, "confidence": 0.9},
            ],
            "relations": [
                {"id": "r1", "relation_type": "xyzzy_undefined",
                 "arguments": ["e1", "e2"], "order": 1, "confidence": 0.8},
            ],
        }
        fixed, warns = validate_and_fix(payload)
        error_warns = [w for w in warns if w.startswith("ERROR:")]
        assert len(error_warns) > 0
        assert any("xyzzy_undefined" in w for w in error_warns)

    def test_dangling_arg_error_propagated(self):
        payload = {
            "entities": [{"id": "e1", "label": "A", "entity_type": "agent",
                          "attributes": {}, "confidence": 0.9}],
            "relations": [
                {"id": "r1", "relation_type": "causes",
                 "arguments": ["e1", "ghost99"], "order": 1, "confidence": 0.8},
            ],
        }
        fixed, warns = validate_and_fix(payload)
        error_warns = [w for w in warns if "ERROR" in w]
        assert any("ghost99" in w for w in error_warns)

    # --- valid payload is unchanged ---

    def test_valid_payload_unchanged(self):
        payload = _minimal_payload()
        fixed, warns = validate_and_fix(payload)
        # No ERROR warns
        assert not any(w.startswith("ERROR:") for w in warns)
        # Core data unchanged
        assert fixed["entities"][0]["id"] == "e1"
        assert fixed["relations"][0]["relation_type"] == "causes"

    # --- attributes default ---

    def test_missing_attributes_defaulted_to_empty_dict(self):
        payload = {
            "entities": [
                {"id": "e1", "label": "A", "entity_type": "agent",
                 "confidence": 0.9},
            ],
            "relations": [],
        }
        fixed, _ = validate_and_fix(payload)
        assert fixed["entities"][0]["attributes"] == {}


# ===========================================================================
# build_case
# ===========================================================================

class TestBuildCase:
    def test_basic_case_valid(self):
        payload = _minimal_payload()
        case = build_case(payload, "test_case")
        assert case.name == "test_case"
        errors = case.validate()
        assert errors == [], f"Case.validate() errors: {errors}"

    def test_entity_count(self):
        payload = _minimal_payload(entity_ids=("a", "b", "c"))
        case = build_case(payload, "x")
        assert len(case.entities) == 3

    def test_relation_attributes(self):
        payload = _minimal_payload()
        case = build_case(payload, "x")
        r = case.relations["r1"]
        assert r.relation_type == "causes"
        assert r.arguments == ("e1", "e2")
        assert r.order == 1

    def test_complex_case_validates(self):
        """A realistic multi-relation case with order-2 relation."""
        payload = {
            "entities": [
                {"id": "prey", "label": "Prey", "entity_type": "agent",
                 "attributes": {"population": "variable"}, "confidence": 0.95},
                {"id": "predator", "label": "Predator", "entity_type": "agent",
                 "attributes": {}, "confidence": 0.95},
                {"id": "pop_size", "label": "Population Size",
                 "entity_type": "quantity", "attributes": {}, "confidence": 0.9},
            ],
            "relations": [
                {"id": "r_hunt", "relation_type": "causes",
                 "arguments": ["predator", "prey"], "order": 1, "confidence": 0.9},
                {"id": "r_grow", "relation_type": "enables",
                 "arguments": ["prey", "pop_size"], "order": 1, "confidence": 0.85},
                {"id": "r_regulate", "relation_type": "modulates",
                 "arguments": ["r_hunt", "r_grow"], "order": 2, "confidence": 0.75},
            ],
        }
        case = build_case(payload, "predator_prey")
        errors = case.validate()
        assert errors == []
        assert case.get_max_order() == 2

    def test_empty_case(self):
        case = build_case({"entities": [], "relations": []}, "empty")
        assert case.validate() == []
        assert len(case.entities) == 0

    def test_case_name_assigned(self):
        case = build_case(_minimal_payload(), case_name="my_domain")
        assert case.name == "my_domain"


# ===========================================================================
# End-to-end: simulated LLM output through full pipeline
# ===========================================================================

class TestEndToEndPipeline:
    """Simulate typical LLM outputs (including common errors) through the pipeline."""

    def test_llm_output_with_markdown_and_uppercase_type(self):
        raw = """\
Here is the extraction you requested:

```json
{
  "entities": [
    {"id": "insulin", "label": "Insulin", "entity_type": "agent",
     "attributes": {"type": "hormone"}, "confidence": 0.95},
    {"id": "glucose", "label": "Glucose", "entity_type": "resource",
     "attributes": {}, "confidence": 0.9}
  ],
  "relations": [
    {"id": "r_reg", "relation_type": "REGULATES",
     "arguments": ["insulin", "glucose"], "order": 1, "confidence": 0.88}
  ]
}
```

This captures the key regulatory relationship.
"""
        parsed = parse_llm_output(raw)
        fixed, warns = validate_and_fix(parsed)
        case = build_case(fixed, "insulin_glucose")

        assert case.relations["r_reg"].relation_type == "regulates"
        assert case.validate() == []
        assert any("REGULATES" in w for w in warns)

    def test_llm_output_with_synonym_and_missing_confidence(self):
        payload = {
            "entities": [
                {"id": "virus", "label": "Virus", "entity_type": "agent",
                 "attributes": {}},  # missing confidence
                {"id": "cell", "label": "Cell", "entity_type": "agent",
                 "attributes": {}, "confidence": 0.95},
            ],
            "relations": [
                {"id": "r1", "relation_type": "prevents",  # synonym for inhibits
                 "arguments": ["cell", "virus"], "order": 1},  # missing confidence
            ],
        }
        fixed, warns = validate_and_fix(payload)
        case = build_case(fixed, "immune_response")

        assert case.entities["virus"].confidence == 0.7
        assert case.relations["r1"].confidence == 0.7
        assert case.relations["r1"].relation_type == "inhibits"
        assert case.validate() == []

    def test_duplicate_entities_in_llm_output(self):
        """LLM sometimes repeats the same entity with slight attribute differences."""
        payload = {
            "entities": [
                {"id": "e_atp", "label": "ATP", "entity_type": "resource",
                 "attributes": {"role": "energy_currency"}, "confidence": 0.9},
                {"id": "e_atp2", "label": "ATP", "entity_type": "resource",
                 "attributes": {"molecular_weight": "507"}, "confidence": 0.85},
                {"id": "e_adp", "label": "ADP", "entity_type": "resource",
                 "attributes": {}, "confidence": 0.85},
            ],
            "relations": [
                {"id": "r1", "relation_type": "transforms",
                 "arguments": ["e_atp", "e_adp"], "order": 1, "confidence": 0.9},
            ],
        }
        fixed, warns = validate_and_fix(payload)
        atp_entities = [e for e in fixed["entities"] if e["label"] == "ATP"]
        assert len(atp_entities) == 1
        attrs = atp_entities[0]["attributes"]
        assert "role" in attrs
        assert "molecular_weight" in attrs

    def test_realistic_predator_prey_extraction(self):
        """Full end-to-end with a realistic domain extraction JSON."""
        raw_json = {
            "entities": [
                {"id": "predator_pop", "label": "Predator Population",
                 "entity_type": "quantity", "attributes": {"symbol": "P"},
                 "confidence": 0.95},
                {"id": "prey_pop", "label": "Prey Population",
                 "entity_type": "quantity", "attributes": {"symbol": "N"},
                 "confidence": 0.95},
                {"id": "carrying_cap", "label": "Carrying Capacity",
                 "entity_type": "parameter", "attributes": {"symbol": "K"},
                 "confidence": 0.9},
                {"id": "growth_rate", "label": "Prey Growth Rate",
                 "entity_type": "parameter", "attributes": {}, "confidence": 0.85},
            ],
            "relations": [
                {"id": "r_hunt", "relation_type": "inhibits",
                 "arguments": ["predator_pop", "prey_pop"],
                 "order": 1, "confidence": 0.92},
                {"id": "r_growth", "relation_type": "enables",
                 "arguments": ["prey_pop", "carrying_cap"],
                 "order": 1, "confidence": 0.80},
                {"id": "r_cap", "relation_type": "regulates",
                 "arguments": ["carrying_cap", "prey_pop"],
                 "order": 1, "confidence": 0.88},
                {"id": "r_modulate", "relation_type": "modulates",
                 "arguments": ["r_hunt", "r_growth"],
                 "order": 2, "confidence": 0.75},
            ],
        }
        fixed, warns = validate_and_fix(raw_json)
        error_warns = [w for w in warns if w.startswith("ERROR:")]
        assert error_warns == [], f"Unexpected errors: {error_warns}"

        case = build_case(fixed, "predator_prey")
        errors = case.validate()
        assert errors == []
        assert case.get_max_order() == 2
        assert len(case.entities) == 4
        assert len(case.relations) == 4
