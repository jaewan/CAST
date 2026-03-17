"""Prompt templates for the four extraction levels (L0–L3).

Each template function takes:
  - domain_description: the text to extract from
  - few_shot_examples: list of dicts with keys 'input' and 'output'
  - prior_context: accumulated JSON from previous levels (L1-L3 only)

Returns a complete prompt string ready to send to an LLM API.

All prompts instruct the LLM to output ONLY valid JSON matching
EXTRACTION_SCHEMA and include the schema definition inline.
"""

from __future__ import annotations

import json

from cast_sme.ontology import RELATION_ONTOLOGY


# ---------------------------------------------------------------------------
# Shared schema text (embedded in every prompt)
# ---------------------------------------------------------------------------

_ONTOLOGY_LIST = "\n".join(
    f"  - \"{rtype}\": {meta['description']}"
    for rtype, meta in RELATION_ONTOLOGY.items()
)

_ENTITY_SCHEMA_TEXT = """\
{
  "id": "<unique snake_case string>",
  "label": "<human-readable name>",
  "entity_type": "<one of: agent, process, quantity, parameter, resource, state, event, unknown>",
  "attributes": {"<key>": "<value>"},
  "confidence": <float 0.0-1.0>
}"""

_RELATION_SCHEMA_TEXT = """\
{
  "id": "<unique snake_case string>",
  "relation_type": "<one of the 14 types listed below>",
  "arguments": ["<subject_id>", "<object_id>"],
  "order": <1 for entity-entity relations, 2 for relation-relation relations>,
  "confidence": <float 0.0-1.0>
}"""

_OUTPUT_SCHEMA_TEXT = f"""\
{{
  "entities": [ <list of entity objects> ],
  "relations": [ <list of relation objects> ]
}}

Entity object schema:
{_ENTITY_SCHEMA_TEXT}

Relation object schema:
{_RELATION_SCHEMA_TEXT}

Allowed relation_type values (use ONLY these 14):
{_ONTOLOGY_LIST}"""

_FORMAT_INSTRUCTION = (
    "Output ONLY valid JSON. No markdown, no explanation outside the JSON. "
    "No ```json fences. Begin your response with '{' and end with '}'."
)


# ---------------------------------------------------------------------------
# Few-shot formatter
# ---------------------------------------------------------------------------

def _format_few_shot(examples: list[dict]) -> str:
    if not examples:
        return ""
    parts = ["## Examples\n"]
    for i, ex in enumerate(examples, 1):
        parts.append(f"### Example {i}")
        parts.append(f"Input:\n{ex.get('input', '')}\n")
        output = ex.get("output", {})
        if isinstance(output, dict):
            output = json.dumps(output, indent=2)
        parts.append(f"Output:\n{output}\n")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# L0 — Entity extraction
# ---------------------------------------------------------------------------

def prompt_l0_entities(
    domain_description: str,
    few_shot_examples: list[dict] | None = None,
) -> str:
    """Build the L0 prompt: identify all entities in the domain description."""
    few_shot_examples = few_shot_examples or []
    few_shot = _format_few_shot(few_shot_examples)

    return f"""\
# CAST Extraction Level 0 — Entity Identification

## Task
Identify the ESSENTIAL entities in the domain description below.
Extract only the 4–7 core entities that are conceptually distinct and directly
participate in the system's causal or functional dynamics.

CRITICAL: Be selective. Do NOT extract:
- Sub-attributes of an entity (e.g., if "Sun" is an entity, do NOT separately
  extract "solar mass" — that is a property of Sun, not a distinct entity)
- Intermediate states or process stages (e.g., "gravitational field generation"
  is a step within the generation of "gravitational force", not a separate entity)
- Derived or composite quantities that are implicit in other entities
- Meta-concepts like "causal chain", "system", or "balance"

DO extract:
- The primary actors / physical objects (typically 1–3 entities)
- The key force, substance, or resource being transferred or transformed
- The resulting process or outcome that is the explanandum

IMPORTANT — what is an entity vs an attribute:
- An entity is a distinct object or process that PARTICIPATES in causal relations.
- An attribute is a measurable property OF an entity. Attributes belong in the
  "attributes" dict of the entity they describe, NOT as separate entities.

BAD (over-extracted): sun, solar_mass, planet, planetary_velocity, gravity, orbital_period
GOOD (correct):       sun {{mass: large}}, planet {{velocity: tangential}}, gravity, orbit

Examples of attributes that should NOT become separate entities:
  mass, charge, velocity, distance, temperature, concentration, frequency,
  period, amplitude, rate, threshold, capacity (when it is just a limit of another entity)

Entity types to use:
- agent: an active entity that performs actions (e.g., enzyme, predator, optimizer)
- process: an ongoing activity or mechanism (e.g., digestion, gradient descent)
- quantity: a measurable amount or magnitude — USE SPARINGLY; only extract a
  quantity as an entity if it is ITSELF the subject or object of a causal relation
  (e.g., "pressure difference drives flow" → pressure_diff is an entity)
- parameter: a controlling value or rate — only if it is directly causally active
- resource: a consumable or shareable substance (e.g., nutrients, memory budget)
- state: a condition or mode of a system (e.g., equilibrium, activated)
- event: a discrete occurrence (e.g., mutation, collision)
- unknown: use only if none of the above fit

## Output schema
{_OUTPUT_SCHEMA_TEXT}

At this level, output only entities. The "relations" list should be empty [].

{few_shot}
## Domain description
{domain_description}

## Instructions
{_FORMAT_INSTRUCTION}
"""


# ---------------------------------------------------------------------------
# L1 — Function/process extraction
# ---------------------------------------------------------------------------

def prompt_l1_functions(
    domain_description: str,
    few_shot_examples: list[dict] | None = None,
    prior_context: dict | None = None,
) -> str:
    """Build the L1 prompt: extract operations and first-order relations."""
    few_shot_examples = few_shot_examples or []
    few_shot = _format_few_shot(few_shot_examples)

    prior_json = json.dumps(prior_context, indent=2) if prior_context else "{}"

    return f"""\
# CAST Extraction Level 1 — Function and Process Extraction

## Task
Building on the entities already identified (see Context below), answer:
- For each entity: what operations does it perform or undergo?
- What are its inputs and outputs?

Add first-order relations (order=1) connecting the existing entities to capture
causal, enabling, inhibiting, and dependency relationships.

IMPORTANT — do NOT add new entities at this level.
All entities should already be present from L0. If you feel a new entity is needed,
check whether it is really just an attribute (mass, charge, velocity, rate) of an
existing entity — if so, add it to that entity's attributes dict via a note in
your relations, not as a new entity. Only in rare cases where a completely new
CAUSAL AGENT or PROCESS is needed that was genuinely missed at L0 should you add it,
and even then add at most one.

Use ONLY these relation_type values:
{_ONTOLOGY_LIST}

## Output schema
{_OUTPUT_SCHEMA_TEXT}

IMPORTANT:
- Output ONLY NEW entities and NEW relations — do NOT copy entities or relations
  from the prior context. The extractor will merge your additions with the prior graph.
- Entities in your output must have IDs that do NOT already appear in the prior context.
- All relations at this level should have order=1 (connecting entity IDs only).
- Relation arguments may reference entity IDs from both the prior context AND
  your new entities in this response.
- Do NOT invent entities not grounded in the domain description.

## Prior context (L0 output — do NOT copy this, use only as reference)
{prior_json}

{few_shot}
## Domain description
{domain_description}

## Instructions
{_FORMAT_INSTRUCTION}
"""


# ---------------------------------------------------------------------------
# L2 — Relational structure extraction
# ---------------------------------------------------------------------------

def prompt_l2_relations(
    domain_description: str,
    few_shot_examples: list[dict] | None = None,
    prior_context: dict | None = None,
) -> str:
    """Build the L2 prompt: extract causal, temporal, logical, regulatory relations."""
    few_shot_examples = few_shot_examples or []
    few_shot = _format_few_shot(few_shot_examples)

    prior_json = json.dumps(prior_context, indent=2) if prior_context else "{}"

    return f"""\
# CAST Extraction Level 2 — Relational Structure Extraction

## Task
Given the entities and first-order relations already identified (see Context),
extract the deeper causal, temporal, logical, and regulatory relationships.

Specifically:
1. What causal relationships exist between functions and entities?
   (use: causes, enables, inhibits, triggers, regulates)
2. What temporal ordering exists between events/processes?
   (use: precedes)
3. What structural relationships exist?
   (use: contains, transforms, competes_with, depends_on)
4. What functional relationships exist?
   (use: optimizes, allocates)
5. Are there higher-order relations — relationships between relationships?
   For example: "the inhibition of X modulates the effect of Y on Z"
   (use: modulates, overrides — these connect relation IDs, set order=2)

Use ONLY these relation types:
{_ONTOLOGY_LIST}

## Output schema
{_OUTPUT_SCHEMA_TEXT}

IMPORTANT:
- Output ONLY NEW relations — do NOT add new entities and do NOT copy anything
  from the prior context. The extractor will merge your additions with the prior graph.
- You MUST NOT create new entities at this level. All entities are already defined.
  Express all relationships using the existing entity IDs from the prior context.
- For order=1 relations: both arguments must be entity IDs already in the prior context.
- For order=2 relations: arguments must be order=1 relation IDs from the prior context
  (or new order=1 relations you define in this same response).
- Assign confidence reflecting how explicitly stated vs. inferred the relation is.

## Prior context (L0+L1 output — do NOT copy this, use only as reference)
{prior_json}

{few_shot}
## Domain description
{domain_description}

## Instructions
{_FORMAT_INSTRUCTION}
"""


# ---------------------------------------------------------------------------
# L3 — Structural pattern classification
# ---------------------------------------------------------------------------

_STRUCTURAL_PATTERNS = [
    ("negative_feedback_regulation",
     "Negative feedback regulation: an output signal inhibits the process that produces it, maintaining homeostasis."),
    ("positive_feedback_self_reinforcing",
     "Positive feedback / self-reinforcing dynamics: an output amplifies the process that produces it, leading to runaway growth or collapse."),
    ("competitive_exclusion",
     "Competitive exclusion under resource constraints: two or more agents compete for the same limited resource; one eventually dominates."),
    ("cascade_chain_reaction",
     "Cascade / chain reaction with threshold: a sequence of triggered events where each step enables the next; the system tips past a threshold."),
    ("knapsack_optimization",
     "Optimization under knapsack-type constraints: an agent must allocate limited resources across competing options to maximize a value function."),
    ("oscillatory_dynamics",
     "Oscillatory dynamics (coupled positive-negative feedback): the system cycles between states due to coupled amplifying and dampening processes."),
    ("phase_transition",
     "Phase transition / critical threshold behavior: the system undergoes a qualitative shift in state when a parameter crosses a critical value."),
    ("hierarchical_delegation",
     "Hierarchical delegation with information loss: control is delegated through a hierarchy; information or fidelity degrades at each level."),
    ("distributed_consensus",
     "Distributed consensus under partial information: multiple agents with incomplete local information must converge on a shared decision."),
    ("adaptive_resource_allocation",
     "Adaptive resource allocation with uncertain future demand: a system must decide how to allocate resources now given uncertain future needs."),
]

_PATTERN_LIST = "\n".join(
    f"  {i+1}. \"{name}\": {desc}"
    for i, (name, desc) in enumerate(_STRUCTURAL_PATTERNS)
)

_PATTERN_NAMES = [name for name, _ in _STRUCTURAL_PATTERNS]


def prompt_l3_structure(
    domain_description: str,
    few_shot_examples: list[dict] | None = None,
    prior_context: dict | None = None,
) -> str:
    """Build the L3 prompt: classify structural patterns in the extracted graph."""
    few_shot_examples = few_shot_examples or []
    few_shot = _format_few_shot(few_shot_examples)

    prior_json = json.dumps(prior_context, indent=2) if prior_context else "{}"

    pattern_enum = json.dumps(_PATTERN_NAMES)

    return f"""\
# CAST Extraction Level 3 — Structural Pattern Classification

## Task
You are given the complete relational graph extracted from the domain description
(entities + relations at all levels). Your task is NOT to generate new relations,
but to CLASSIFY which high-level structural patterns this system exhibits.

For each pattern that applies:
1. Identify it by its canonical name.
2. Cite the specific relation IDs from the prior context that justify the classification.
3. Assign a confidence score reflecting how strongly the pattern is present.

## Structural vocabulary (select ALL that apply)
{_PATTERN_LIST}

## Output schema
Output ONLY the NEW pattern annotation objects — do NOT copy the prior entities
or relations.  The extractor will merge your output with the prior graph.

Output format:
{{
  "entities": [],
  "relations": [
    {{
      "id": "pattern_<name>",
      "relation_type": "modulates",
      "arguments": ["<key_relation_id_1>", "<key_relation_id_2>"],
      "order": 2,
      "confidence": <0.0-1.0>,
      "attributes": {{
        "pattern": "<pattern_name from list above>",
        "justification": "<cite specific relation/entity IDs and explain why>",
        "supporting_relation_ids": ["<id1>", "<id2>", ...]
      }}
    }},
    ...one object per pattern detected...
  ]
}}

Rules:
- "entities" MUST be an empty list [].
- Each "id" must be "pattern_" followed by the exact pattern name.
- "relation_type" MUST be "modulates" for every pattern annotation.
- "order" MUST be 2.
- Both "arguments" MUST be order=1 relation IDs from the prior context.
  NEVER use an order=2 relation as an argument — this creates invalid structure.
- "attributes.pattern" must be exactly one of the allowed names below.

Allowed pattern names (use exactly these strings):
{pattern_enum}

## Prior context (L0+L1+L2 output)
{prior_json}

{few_shot}
## Domain description
{domain_description}

## Instructions
{_FORMAT_INSTRUCTION}
"""
