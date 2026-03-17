"""Hand-written few-shot calibration examples for the L0-L3 extraction prompts.

Three domains are used (deliberately NOT from the SME test cases):
  1. Thermostat control system
  2. Restaurant kitchen workflow
  3. Ant colony foraging optimization

For each domain, the output at each level is CUMULATIVE — it includes all
entities and relations from prior levels plus whatever was added at this level.
This matches the actual LLM task: always output the complete graph so far.
"""

from __future__ import annotations


# ===========================================================================
# L0 — Entity identification (no relations)
# ===========================================================================

L0_EXAMPLES: list[dict] = [
    {
        "input": (
            "A thermostat system maintains room temperature. It reads the current "
            "temperature from a sensor and compares it to a desired setpoint. When "
            "the measured temperature falls below the setpoint, the thermostat "
            "activates a heater. The heater warms the room until the sensor detects "
            "the setpoint temperature, at which point the thermostat deactivates it."
        ),
        "output": {
            "entities": [
                {
                    "id": "thermostat",
                    "label": "Thermostat",
                    "entity_type": "agent",
                    "attributes": {"role": "controller"},
                    "confidence": 0.98,
                },
                {
                    "id": "temp_sensor",
                    "label": "Temperature Sensor",
                    "entity_type": "agent",
                    "attributes": {"measures": "room temperature"},
                    "confidence": 0.97,
                },
                {
                    "id": "room_temp",
                    "label": "Room Temperature",
                    "entity_type": "quantity",
                    "attributes": {"unit": "degrees"},
                    "confidence": 0.97,
                },
                {
                    "id": "setpoint",
                    "label": "Setpoint",
                    "entity_type": "parameter",
                    "attributes": {"description": "desired temperature"},
                    "confidence": 0.97,
                },
                {
                    "id": "heater",
                    "label": "Heater",
                    "entity_type": "agent",
                    "attributes": {"function": "raises room temperature"},
                    "confidence": 0.97,
                },
            ],
            "relations": [],
        },
    },
    {
        "input": (
            "A restaurant kitchen processes food orders. A head chef receives order "
            "tickets from the front of house and assigns tasks to prep cooks and "
            "line cooks. Prep cooks convert raw ingredients into prepared components. "
            "Line cooks assemble and cook components into plated dishes. The head "
            "chef monitors timing and reprioritizes when the kitchen falls behind."
        ),
        "output": {
            "entities": [
                {
                    "id": "head_chef",
                    "label": "Head Chef",
                    "entity_type": "agent",
                    "attributes": {"role": "supervisor and task allocator"},
                    "confidence": 0.97,
                },
                {
                    "id": "prep_cook",
                    "label": "Prep Cook",
                    "entity_type": "agent",
                    "attributes": {"role": "ingredient preparation"},
                    "confidence": 0.97,
                },
                {
                    "id": "line_cook",
                    "label": "Line Cook",
                    "entity_type": "agent",
                    "attributes": {"role": "final cooking and plating"},
                    "confidence": 0.97,
                },
                {
                    "id": "order_ticket",
                    "label": "Order Ticket",
                    "entity_type": "event",
                    "attributes": {"source": "front of house"},
                    "confidence": 0.97,
                },
                {
                    "id": "raw_ingredient",
                    "label": "Raw Ingredient",
                    "entity_type": "resource",
                    "attributes": {},
                    "confidence": 0.95,
                },
                {
                    "id": "prepared_component",
                    "label": "Prepared Component",
                    "entity_type": "resource",
                    "attributes": {"state": "prepped, not yet cooked"},
                    "confidence": 0.93,
                },
                {
                    "id": "plated_dish",
                    "label": "Plated Dish",
                    "entity_type": "resource",
                    "attributes": {"state": "finished"},
                    "confidence": 0.97,
                },
                {
                    "id": "timing_constraint",
                    "label": "Timing Constraint",
                    "entity_type": "parameter",
                    "attributes": {"description": "acceptable wait time for tables"},
                    "confidence": 0.9,
                },
            ],
            "relations": [],
        },
    },
    {
        "input": (
            "An ant colony optimizes food collection through stigmergic communication. "
            "Forager ants explore the environment searching for food. When a forager "
            "finds food it returns to the nest depositing a pheromone trail. Other "
            "foragers preferentially follow stronger trails, reinforcing successful "
            "paths. Pheromone evaporates over time, causing unused trails to fade. "
            "The colony continuously allocates new foragers between exploiting known "
            "food sources and exploring new areas."
        ),
        "output": {
            "entities": [
                {
                    "id": "colony",
                    "label": "Ant Colony",
                    "entity_type": "agent",
                    "attributes": {"size": "variable"},
                    "confidence": 0.97,
                },
                {
                    "id": "forager_ant",
                    "label": "Forager Ant",
                    "entity_type": "agent",
                    "attributes": {"behavior": "search and retrieve"},
                    "confidence": 0.97,
                },
                {
                    "id": "food_source",
                    "label": "Food Source",
                    "entity_type": "resource",
                    "attributes": {"property": "finite, located externally"},
                    "confidence": 0.97,
                },
                {
                    "id": "pheromone_trail",
                    "label": "Pheromone Trail",
                    "entity_type": "resource",
                    "attributes": {"property": "evaporates over time"},
                    "confidence": 0.97,
                },
                {
                    "id": "nest",
                    "label": "Nest",
                    "entity_type": "agent",
                    "attributes": {"role": "colony home base"},
                    "confidence": 0.95,
                },
                {
                    "id": "exploration_rate",
                    "label": "Exploration Rate",
                    "entity_type": "parameter",
                    "attributes": {"description": "fraction of foragers exploring vs. exploiting"},
                    "confidence": 0.88,
                },
            ],
            "relations": [],
        },
    },
]


# ===========================================================================
# L1 — Functions and first-order relations
# ===========================================================================

L1_EXAMPLES: list[dict] = [
    # L1 outputs ONLY new entities (processes/functions not yet in L0) and
    # new first-order relations. Do NOT copy prior entities/relations.
    {
        "input": (
            "A thermostat system maintains room temperature. It reads the current "
            "temperature from a sensor and compares it to a desired setpoint. When "
            "the measured temperature falls below the setpoint, the thermostat "
            "activates a heater. The heater warms the room until the sensor detects "
            "the setpoint temperature, at which point the thermostat deactivates it."
        ),
        "output": {
            # No new entities at L1 for this domain — all processes were already
            # captured as entities at L0. Entities list is empty.
            "entities": [],
            "relations": [
                {
                    "id": "r_sensor_reads",
                    "relation_type": "depends_on",
                    "arguments": ["thermostat", "temp_sensor"],
                    "order": 1,
                    "confidence": 0.97,
                },
                {
                    "id": "r_setpoint_ref",
                    "relation_type": "depends_on",
                    "arguments": ["thermostat", "setpoint"],
                    "order": 1,
                    "confidence": 0.97,
                },
                {
                    "id": "r_heat_causes_temp",
                    "relation_type": "causes",
                    "arguments": ["heater", "room_temp"],
                    "order": 1,
                    "confidence": 0.95,
                },
                {
                    "id": "r_thermostat_triggers_heater",
                    "relation_type": "triggers",
                    "arguments": ["thermostat", "heater"],
                    "order": 1,
                    "confidence": 0.95,
                },
            ],
        },
    },
    {
        "input": (
            "A restaurant kitchen processes food orders. A head chef receives order "
            "tickets from the front of house and assigns tasks to prep cooks and "
            "line cooks. Prep cooks convert raw ingredients into prepared components. "
            "Line cooks assemble and cook components into plated dishes. The head "
            "chef monitors timing and reprioritizes when the kitchen falls behind."
        ),
        "output": {
            "entities": [],  # all entities were captured at L0
            "relations": [
                {
                    "id": "r_ticket_triggers_chef",
                    "relation_type": "triggers",
                    "arguments": ["order_ticket", "head_chef"],
                    "order": 1,
                    "confidence": 0.95,
                },
                {
                    "id": "r_chef_alloc_prep",
                    "relation_type": "allocates",
                    "arguments": ["head_chef", "prep_cook"],
                    "order": 1,
                    "confidence": 0.93,
                },
                {
                    "id": "r_chef_alloc_line",
                    "relation_type": "allocates",
                    "arguments": ["head_chef", "line_cook"],
                    "order": 1,
                    "confidence": 0.93,
                },
                {
                    "id": "r_prep_transforms",
                    "relation_type": "transforms",
                    "arguments": ["raw_ingredient", "prepared_component"],
                    "order": 1,
                    "confidence": 0.95,
                },
                {
                    "id": "r_line_transforms",
                    "relation_type": "transforms",
                    "arguments": ["prepared_component", "plated_dish"],
                    "order": 1,
                    "confidence": 0.95,
                },
                {
                    "id": "r_timing_regulates_chef",
                    "relation_type": "regulates",
                    "arguments": ["timing_constraint", "head_chef"],
                    "order": 1,
                    "confidence": 0.88,
                },
            ],
        },
    },
    {
        "input": (
            "An ant colony optimizes food collection through stigmergic communication. "
            "Forager ants explore the environment searching for food. When a forager "
            "finds food it returns to the nest depositing a pheromone trail. Other "
            "foragers preferentially follow stronger trails, reinforcing successful "
            "paths. Pheromone evaporates over time, causing unused trails to fade. "
            "The colony continuously allocates new foragers between exploiting known "
            "food sources and exploring new areas."
        ),
        "output": {
            "entities": [],  # all entities captured at L0
            "relations": [
                {
                    "id": "r_forager_deposits",
                    "relation_type": "causes",
                    "arguments": ["forager_ant", "pheromone_trail"],
                    "order": 1,
                    "confidence": 0.95,
                },
                {
                    "id": "r_trail_triggers_follow",
                    "relation_type": "triggers",
                    "arguments": ["pheromone_trail", "forager_ant"],
                    "order": 1,
                    "confidence": 0.92,
                },
                {
                    "id": "r_forager_depends_food",
                    "relation_type": "depends_on",
                    "arguments": ["forager_ant", "food_source"],
                    "order": 1,
                    "confidence": 0.9,
                },
                {
                    "id": "r_colony_allocates",
                    "relation_type": "allocates",
                    "arguments": ["colony", "forager_ant"],
                    "order": 1,
                    "confidence": 0.93,
                },
                {
                    "id": "r_evaporation",
                    "relation_type": "inhibits",
                    "arguments": ["pheromone_trail", "pheromone_trail"],
                    "order": 1,
                    "confidence": 0.85,
                },
            ],
        },
    },
]


# ===========================================================================
# L2 — Causal, regulatory, higher-order relations
# ===========================================================================

L2_EXAMPLES: list[dict] = [
    # L2 outputs ONLY new entities and new relations — do NOT copy prior context.
    {
        "input": (
            "A thermostat system maintains room temperature. It reads the current "
            "temperature from a sensor and compares it to a desired setpoint. When "
            "the measured temperature falls below the setpoint, the thermostat "
            "activates a heater. The heater warms the room until the sensor detects "
            "the setpoint temperature, at which point the thermostat deactivates it."
        ),
        "output": {
            "entities": [],  # no new entities at L2 for this domain
            "relations": [
                {
                    "id": "r_temp_regulates_thermostat",
                    "relation_type": "regulates",
                    "arguments": ["room_temp", "thermostat"],
                    "order": 1,
                    "confidence": 0.93,
                },
                {
                    "id": "r_setpoint_inhibits_heater",
                    "relation_type": "inhibits",
                    "arguments": ["setpoint", "heater"],
                    "order": 1,
                    "confidence": 0.88,
                },
                {
                    "id": "r_feedback_loop",
                    "relation_type": "modulates",
                    "arguments": ["r_heat_causes_temp", "r_thermostat_triggers_heater"],
                    "order": 2,
                    "confidence": 0.90,
                },
            ],
        },
    },
    {
        "input": (
            "A restaurant kitchen processes food orders. A head chef receives order "
            "tickets from the front of house and assigns tasks to prep cooks and "
            "line cooks. Prep cooks convert raw ingredients into prepared components. "
            "Line cooks assemble and cook components into plated dishes. The head "
            "chef monitors timing and reprioritizes when the kitchen falls behind."
        ),
        "output": {
            "entities": [],  # no new entities at L2 for this domain
            "relations": [
                {
                    "id": "r_ticket_precedes_dish",
                    "relation_type": "precedes",
                    "arguments": ["order_ticket", "plated_dish"],
                    "order": 1,
                    "confidence": 0.97,
                },
                {
                    "id": "r_prep_precedes_line",
                    "relation_type": "precedes",
                    "arguments": ["prepared_component", "plated_dish"],
                    "order": 1,
                    "confidence": 0.97,
                },
                {
                    "id": "r_prep_cook_depends_ingredient",
                    "relation_type": "depends_on",
                    "arguments": ["prep_cook", "raw_ingredient"],
                    "order": 1,
                    "confidence": 0.93,
                },
                {
                    "id": "r_timing_modulates_alloc",
                    "relation_type": "modulates",
                    "arguments": ["r_chef_alloc_prep", "r_chef_alloc_line"],
                    "order": 2,
                    "confidence": 0.82,
                },
            ],
        },
    },
    {
        "input": (
            "An ant colony optimizes food collection through stigmergic communication. "
            "Forager ants explore the environment searching for food. When a forager "
            "finds food it returns to the nest depositing a pheromone trail. Other "
            "foragers preferentially follow stronger trails, reinforcing successful "
            "paths. Pheromone evaporates over time, causing unused trails to fade. "
            "The colony continuously allocates new foragers between exploiting known "
            "food sources and exploring new areas."
        ),
        "output": {
            "entities": [],  # no new entities at L2
            "relations": [
                {
                    "id": "r_trail_regulates_rate",
                    "relation_type": "regulates",
                    "arguments": ["pheromone_trail", "exploration_rate"],
                    "order": 1,
                    "confidence": 0.88,
                },
                {
                    "id": "r_colony_optimizes_food",
                    "relation_type": "optimizes",
                    "arguments": ["colony", "food_source"],
                    "order": 1,
                    "confidence": 0.90,
                },
                {
                    "id": "r_food_competes_exploration",
                    "relation_type": "competes_with",
                    "arguments": ["food_source", "exploration_rate"],
                    "order": 1,
                    "confidence": 0.82,
                },
                {
                    "id": "r_positive_feedback",
                    "relation_type": "modulates",
                    "arguments": ["r_forager_deposits", "r_trail_triggers_follow"],
                    "order": 2,
                    "confidence": 0.88,
                },
            ],
        },
    },
]


# ===========================================================================
# L3 — Structural pattern classification
# ===========================================================================

L3_EXAMPLES: list[dict] = [
    # L3 outputs ONLY the new pattern annotation relations — entities: [] is mandatory.
    # The extractor merges these with the accumulated L0+L1+L2 graph.
    {
        "input": (
            "A thermostat system maintains room temperature. It reads the current "
            "temperature from a sensor and compares it to a desired setpoint. When "
            "the measured temperature falls below the setpoint, the thermostat "
            "activates a heater. The heater warms the room until the sensor detects "
            "the setpoint temperature, at which point the thermostat deactivates it."
        ),
        "output": {
            "entities": [],
            "relations": [
                {
                    "id": "pattern_negative_feedback_regulation",
                    "relation_type": "modulates",
                    "arguments": ["r_temp_regulates_thermostat", "r_thermostat_triggers_heater"],
                    "order": 2,
                    "confidence": 0.97,
                    "attributes": {
                        "pattern": "negative_feedback_regulation",
                        "justification": (
                            "Room temperature (the output of the heater) is sensed and "
                            "fed back to the thermostat (r_temp_regulates_thermostat), "
                            "which inhibits heater activation when the setpoint is reached "
                            "(r_setpoint_inhibits_heater). Classic negative feedback loop "
                            "maintaining homeostasis at setpoint."
                        ),
                        "supporting_relation_ids": [
                            "r_heat_causes_temp",
                            "r_temp_regulates_thermostat",
                            "r_thermostat_triggers_heater",
                            "r_setpoint_inhibits_heater",
                        ],
                    },
                },
            ],
        },
    },
    {
        "input": (
            "A restaurant kitchen processes food orders. A head chef receives order "
            "tickets from the front of house and assigns tasks to prep cooks and "
            "line cooks. Prep cooks convert raw ingredients into prepared components. "
            "Line cooks assemble and cook components into plated dishes. The head "
            "chef monitors timing and reprioritizes when the kitchen falls behind."
        ),
        "output": {
            "entities": [],
            "relations": [
                {
                    "id": "pattern_cascade_chain_reaction",
                    "relation_type": "modulates",
                    "arguments": ["r_ticket_triggers_chef", "r_prep_precedes_line"],
                    "order": 2,
                    "confidence": 0.92,
                    "attributes": {
                        "pattern": "cascade_chain_reaction",
                        "justification": (
                            "Order ticket triggers chef (r_ticket_triggers_chef) who "
                            "allocates prep cook, who transforms ingredients "
                            "(r_prep_transforms), enabling line cook to produce dish "
                            "(r_line_transforms). Each step gates the next."
                        ),
                        "supporting_relation_ids": [
                            "r_ticket_triggers_chef",
                            "r_chef_alloc_prep",
                            "r_prep_transforms",
                            "r_line_transforms",
                            "r_prep_precedes_line",
                        ],
                    },
                },
                {
                    "id": "pattern_hierarchical_delegation",
                    "relation_type": "modulates",
                    "arguments": ["r_chef_alloc_prep", "r_chef_alloc_line"],
                    "order": 2,
                    "confidence": 0.90,
                    "attributes": {
                        "pattern": "hierarchical_delegation",
                        "justification": (
                            "Head chef holds complete order context, delegates to prep "
                            "cook (partial context: ingredients only) and line cook "
                            "(partial context: components only). Information fidelity "
                            "degrades at each delegation step."
                        ),
                        "supporting_relation_ids": [
                            "r_ticket_triggers_chef",
                            "r_chef_alloc_prep",
                            "r_chef_alloc_line",
                            "r_timing_modulates_alloc",
                        ],
                    },
                },
            ],
        },
    },
    {
        "input": (
            "An ant colony optimizes food collection through stigmergic communication. "
            "Forager ants explore the environment searching for food. When a forager "
            "finds food it returns to the nest depositing a pheromone trail. Other "
            "foragers preferentially follow stronger trails, reinforcing successful "
            "paths. Pheromone evaporates over time, causing unused trails to fade. "
            "The colony continuously allocates new foragers between exploiting known "
            "food sources and exploring new areas."
        ),
        "output": {
            "entities": [],
            "relations": [
                {
                    "id": "pattern_positive_feedback_self_reinforcing",
                    "relation_type": "modulates",
                    "arguments": ["r_forager_deposits", "r_trail_triggers_follow"],
                    "order": 2,
                    "confidence": 0.95,
                    "attributes": {
                        "pattern": "positive_feedback_self_reinforcing",
                        "justification": (
                            "Foragers deposit pheromone (r_forager_deposits), attracting "
                            "more foragers (r_trail_triggers_follow) who deposit more "
                            "pheromone. Self-reinforcing loop causes successful paths to "
                            "dominate while evaporation (r_evaporation) provides a brake."
                        ),
                        "supporting_relation_ids": [
                            "r_forager_deposits",
                            "r_trail_triggers_follow",
                            "r_positive_feedback",
                            "r_evaporation",
                        ],
                    },
                },
                {
                    "id": "pattern_adaptive_resource_allocation",
                    "relation_type": "modulates",
                    "arguments": ["r_colony_allocates", "r_colony_optimizes_food"],
                    "order": 2,
                    "confidence": 0.90,
                    "attributes": {
                        "pattern": "adaptive_resource_allocation",
                        "justification": (
                            "Colony allocates foragers (r_colony_allocates) between "
                            "exploitation of known sources and exploration of new areas "
                            "(r_food_competes_exploration), optimizing total collection "
                            "(r_colony_optimizes_food) under demand uncertainty."
                        ),
                        "supporting_relation_ids": [
                            "r_colony_allocates",
                            "r_food_competes_exploration",
                            "r_colony_optimizes_food",
                            "r_trail_regulates_rate",
                        ],
                    },
                },
            ],
        },
    },
]


# ===========================================================================
# Public export
# ===========================================================================

FEW_SHOT_BY_LEVEL: dict[int, list[dict]] = {
    0: L0_EXAMPLES,
    1: L1_EXAMPLES,
    2: L2_EXAMPLES,
    3: L3_EXAMPLES,
}
