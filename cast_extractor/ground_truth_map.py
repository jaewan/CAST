"""Maps domain description files to Phase 1 ground truth Cases and expected alignments."""

from cast_sme.tests.test_cases import (
    case_atom_solar_system as tc1,
    case_heat_water_flow as tc2,
    case_immune_cache as tc3,
    case_predator_prey_supply_demand as tc4,
    case_natural_selection_gradient_descent as tc5,
)

# Each entry: domain_filename_stem -> ground_truth Case object
DOMAIN_TO_GROUND_TRUTH = {
    "solar_system":      tc1.solar_system_base,
    "rutherford_atom":   tc1.atom_target,
    "water_flow":        tc2.water_flow_base,
    "heat_flow":         tc2.heat_flow_target,
    "adaptive_immune":   tc3.immune_base,
    "cache_eviction":    tc3.cache_target,
    "predator_prey":     tc4.predator_prey_base,
    "supply_demand":     tc4.supply_demand_target,
    "natural_selection": tc5.natural_selection_base,
    "gradient_descent":  tc5.gradient_descent_target,
}

# 5 analogy pairs: (base_domain, target_domain, expected_alignment)
ANALOGY_PAIRS = [
    ("solar_system",      "rutherford_atom", tc1.expected),
    ("water_flow",        "heat_flow",       tc2.expected),
    ("adaptive_immune",   "cache_eviction",  tc3.expected),
    ("predator_prey",     "supply_demand",   tc4.expected),
    ("natural_selection", "gradient_descent",tc5.expected),
]
