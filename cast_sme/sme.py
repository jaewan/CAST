"""Main SME class: integrates all four phases of structure-mapping.

The SME class is the public API for CAST's Structure-Mapping Engine.
It orchestrates:
  Phase 1 — Local match identification    (matching.py)
  Phase 2 — Kernel construction           (kernel_builder.py)
  Phase 3 — Structural evaluation         (evaluation.py / kernel_builder)
  Phase 4 — Candidate inference generation (inference.py)

Reference: Falkenhainer, Forbus & Gentner (1989), "The Structure-Mapping
Engine: Algorithm and Examples", Artificial Intelligence 41(1):1-63.
"""

from __future__ import annotations

from cast_sme.inference import generate_inferences
from cast_sme.kernel_builder import build_kernels
from cast_sme.matching import find_match_hypotheses
from cast_sme.representations import Case, SMEResult


class SME:
    """Structure-Mapping Engine.

    The main entry point for computing structural alignments between two
    relational representations (Cases).

    Integrates all four phases of SME:
    1. Local match identification — enumerate compatible relation pairs.
    2. Kernel construction — build maximally consistent mapping sets.
    3. Structural evaluation — rank by Gentner's systematicity principle.
    4. Candidate inference generation — predict unmapped target relations.

    Usage::

        sme = SME()
        result = sme.align(base_case, target_case)
        if result.mappings:
            print(result.mappings[0].entity_mapping)
            for inf in result.candidate_inferences:
                print(inf.explanation)
    """

    def __init__(
        self,
        top_k: int = 5,
        min_coverage: float = 0.6,
        order_weights: dict[int, float] | None = None,
    ) -> None:
        """
        Args:
            top_k: Maximum number of top mappings to return.
            min_coverage: Minimum fraction of base relations that must be
                covered for a mapping to be accepted. Mappings below this
                threshold are discarded (not returned in results). The
                default 0.6 requires at least 60 % of base relations to
                be covered.
            order_weights: Custom weights per relational order. Defaults
                to {1: 1.0, 2: 3.0, 3: 9.0} (Gentner's systematicity
                principle: higher-order matches are exponentially preferred).
        """
        self.top_k = top_k
        self.min_coverage = min_coverage
        self.order_weights = order_weights

    def align(self, base: Case, target: Case) -> SMEResult:
        """Compute structural alignment between base and target cases.

        Returns ranked mappings, candidate inferences generated from the
        top mapping, and the full MatchHypothesis pool for debugging.

        Steps:
        1. Validate both cases (raises ValueError on any structural error).
        2. Find all local match hypotheses (Phase 1).
        3. Build maximally consistent kernels (Phase 2).
        4. Score and rank kernels by structural evaluation (Phase 3,
           embedded in kernel_builder).
        5. Filter kernels by minimum coverage threshold.
        6. Generate candidate inferences from the top mapping (Phase 4).
        7. Return SMEResult.

        Edge cases:
        - No match hypotheses found → SMEResult with empty mappings list.
        - No kernels survive coverage filter → SMEResult with empty mappings.
        - Only one kernel found → inferences are still generated from it.

        Args:
            base: The base Case to align from.
            target: The target Case to align to.

        Returns:
            SMEResult with:
            - mappings: kernels ranked by structural_eval_score (may be empty)
            - candidate_inferences: predictions from the top mapping
            - all_match_hypotheses: the full Phase 1 pool for debugging

        Raises:
            ValueError: If either case fails structural validation.
        """
        # Step 1: Validate both cases
        base_errors = base.validate()
        if base_errors:
            raise ValueError(
                f"Base case '{base.name}' failed validation: {base_errors}"
            )
        target_errors = target.validate()
        if target_errors:
            raise ValueError(
                f"Target case '{target.name}' failed validation: {target_errors}"
            )

        # Step 2: Phase 1 — local match identification
        all_mhs = find_match_hypotheses(base, target)

        if not all_mhs:
            return SMEResult(
                base_case_name=base.name,
                target_case_name=target.name,
                mappings=[],
                candidate_inferences=[],
                all_match_hypotheses=[],
            )

        # Steps 3–4: Phase 2 + 3 — build kernels and score/rank
        kernels = build_kernels(all_mhs, base, target, top_k=self.top_k)

        if not kernels:
            return SMEResult(
                base_case_name=base.name,
                target_case_name=target.name,
                mappings=[],
                candidate_inferences=[],
                all_match_hypotheses=all_mhs,
            )

        # Step 5: filter by minimum coverage
        filtered = [k for k in kernels if k.coverage >= self.min_coverage]

        if not filtered:
            return SMEResult(
                base_case_name=base.name,
                target_case_name=target.name,
                mappings=[],
                candidate_inferences=[],
                all_match_hypotheses=all_mhs,
            )

        # Step 6: Phase 4 — candidate inference generation from top mapping
        top_mapping = filtered[0]
        inferences = generate_inferences(base, target, top_mapping)

        # Step 7: return complete result
        return SMEResult(
            base_case_name=base.name,
            target_case_name=target.name,
            mappings=filtered,
            candidate_inferences=inferences,
            all_match_hypotheses=all_mhs,
        )
