"""Maps novel domain description files to ground truth Cases and expected alignments."""

from cast_sme.tests.test_cases.novel import (
    case_coral_bleaching_thermal_throttling as p1,
    case_seed_bank_circuit_breaker as p2,
    case_tidal_flat_generational_gc as p3,
    case_mangrove_raid as p4,
    case_subduction_compiler as p5,
    case_termite_kubernetes as p6,
    case_river_meander_momentum_gd as p7,
    case_lichen_gan as p8,
    case_phage_bacteria_adversarial_ml as p9,
    case_glacial_moraine_memory_leak as p10,
)

# domain filename stem → ground truth Case
NOVEL_DOMAIN_TO_GROUND_TRUTH = {
    "coral_bleaching":           p1.coral_bleaching_base,
    "thermal_throttling":        p1.thermal_throttling_target,
    "seed_bank":                 p2.seed_bank_base,
    "circuit_breaker":           p2.circuit_breaker_target,
    "tidal_flat":                p3.tidal_flat_base,
    "generational_gc":           p3.generational_gc_target,
    "mangrove_hydraulic":        p4.mangrove_base,
    "raid_reconstruction":       p4.raid_target,
    "subduction_zone":           p5.subduction_base,
    "compiler_pipeline":         p5.compiler_target,
    "termite_mound":             p6.termite_base,
    "kubernetes_autoscaling":    p6.kubernetes_target,
    "river_meander":             p7.river_meander_base,
    "momentum_gradient_descent": p7.momentum_gd_target,
    "lichen_symbiosis":          p8.lichen_base,
    "gan_training":              p8.gan_target,
    "phage_bacteria_coevolution": p9.phage_bacteria_base,
    "adversarial_ml":            p9.adversarial_ml_target,
    "glacial_moraine":           p10.glacial_moraine_base,
    "memory_leak":               p10.memory_leak_target,
}

# 10 novel analogy pairs: (base_domain, target_domain, expected_alignment)
NOVEL_ANALOGY_PAIRS = [
    ("coral_bleaching",           "thermal_throttling",        p1.expected),
    ("seed_bank",                 "circuit_breaker",           p2.expected),
    ("tidal_flat",                "generational_gc",           p3.expected),
    ("mangrove_hydraulic",        "raid_reconstruction",       p4.expected),
    ("subduction_zone",           "compiler_pipeline",         p5.expected),
    ("termite_mound",             "kubernetes_autoscaling",    p6.expected),
    ("river_meander",             "momentum_gradient_descent", p7.expected),
    ("lichen_symbiosis",          "gan_training",              p8.expected),
    ("phage_bacteria_coevolution", "adversarial_ml",           p9.expected),
    ("glacial_moraine",           "memory_leak",               p10.expected),
]
