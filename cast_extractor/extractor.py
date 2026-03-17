"""Main extraction class for CAST Phase 2.

CastExtractor orchestrates the four-level extraction pipeline:
  L0 — entities
  L1 — functions and first-order relations
  L2 — causal/structural/higher-order relations
  L3 — structural pattern classification

Each level receives the accumulated output of all prior levels as context.
The final output is a consolidated Case object ready for SME alignment.

Providers:
  "anthropic" (default) — Anthropic Python SDK, any claude-* model
  "openai"              — OpenAI Python SDK, any gpt-* model

Retry behaviour:
  * API-level retries (rate limits, transient 5xx): up to max_retries attempts
    with exponential back-off.
  * JSON-level retry: if the LLM response cannot be parsed or fails schema
    validation, one retry is performed with the error message appended to
    the prompt so the model can self-correct.
"""

from __future__ import annotations

import copy
import os
import sys
import time
from typing import Any

from cast_sme.representations import Case
from cast_extractor.prompts import (
    prompt_l0_entities,
    prompt_l1_functions,
    prompt_l2_relations,
    prompt_l3_structure,
)
from cast_extractor.postprocess import parse_llm_output, validate_and_fix, build_case


# ---------------------------------------------------------------------------
# Retry parameters
# ---------------------------------------------------------------------------

_DEFAULT_MAX_RETRIES = 3          # API-level retries per call
_DEFAULT_RETRY_BASE_DELAY = 1.0   # seconds; doubles each attempt
_RETRYABLE_HTTP_CODES = {429, 500, 502, 503, 529}


# ---------------------------------------------------------------------------
# CastExtractor
# ---------------------------------------------------------------------------

class CastExtractor:
    """Extract a relational Case from a natural language domain description.

    Parameters
    ----------
    model:
        Model identifier for the primary provider.
        Defaults to "claude-sonnet-4-6" (Anthropic).
    api_key:
        API key for the primary provider.  Falls back to the
        ANTHROPIC_API_KEY or OPENAI_API_KEY environment variable.
    provider:
        "anthropic" (default) or "openai".
    openai_model:
        Model name when provider="openai". Defaults to "gpt-4o".
    openai_api_key:
        OpenAI API key.  Falls back to OPENAI_API_KEY env var.
    few_shot_examples:
        Fallback calibration examples (used for all levels unless
        few_shot_examples_by_level provides a level-specific override).
    few_shot_examples_by_level:
        Level-specific calibration examples.  Overrides few_shot_examples
        for the levels present in this dict.
    max_tokens:
        Maximum tokens to request from the model.
    max_retries:
        Maximum API-level retries per call (for rate limits / 5xx errors).
    """

    def __init__(
        self,
        model: str = "claude-sonnet-4-6",
        api_key: str | None = None,
        provider: str = "anthropic",
        openai_model: str = "gpt-4o",
        openai_api_key: str | None = None,
        few_shot_examples: list[dict] | None = None,
        few_shot_examples_by_level: dict[int, list[dict]] | None = None,
        max_tokens: int = 8192,
        max_retries: int = _DEFAULT_MAX_RETRIES,
    ) -> None:
        self.model = model
        self.provider = provider
        self.openai_model = openai_model
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.few_shot_examples: list[dict] = few_shot_examples or []
        self.few_shot_examples_by_level: dict[int, list[dict]] = (
            few_shot_examples_by_level or {}
        )

        # Resolve API keys
        if provider == "anthropic":
            self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
            #self.api_key = api_key or "sk-ant-..."
        else:
            self.api_key = api_key or os.environ.get("OPENAI_API_KEY")

        self.openai_api_key = openai_api_key or os.environ.get("OPENAI_API_KEY")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(
        self,
        domain_description: str,
        case_name: str,
        levels: list[int] | None = None,
    ) -> Case:
        """Extract a relational graph from *domain_description*.

        Runs extraction at the specified levels sequentially.  Each level's
        output is fed as context to the next level.  Returns a consolidated
        Case object built from the final accumulated JSON.

        Parameters
        ----------
        domain_description:
            Raw natural language text describing the domain.
        case_name:
            Name to assign to the returned Case object.
        levels:
            Which extraction levels to run, in order.  Defaults to [0,1,2,3].

        Returns
        -------
        Case
            Validated Case object ready for SME alignment.
        """
        if levels is None:
            levels = [0, 1, 2, 3]

        accumulated: dict[str, Any] = {"entities": [], "relations": []}
        warnings_all: list[str] = []

        for level in sorted(set(levels)):
            raw_json = self.extract_single_level(
                domain_description=domain_description,
                prior_context=copy.deepcopy(accumulated) if accumulated["entities"] else None,
                level=level,
            )
            accumulated = self._merge(accumulated, raw_json)
            accumulated, warns = validate_and_fix(accumulated)
            warnings_all.extend(warns)

        if warnings_all:
            _log_warnings(warnings_all)

        return build_case(accumulated, case_name=case_name)

    def extract_single_level(
        self,
        domain_description: str,
        prior_context: dict | None,
        level: int,
    ) -> dict:
        """Run extraction at a single level.  Returns parsed and fixed JSON dict.

        Builds the appropriate prompt, calls the LLM, parses the response,
        and runs validate_and_fix.  If parsing or validation fails on the
        first attempt, one retry is made with the error appended to the prompt
        so the model can self-correct.

        Parameters
        ----------
        domain_description:
            The text to extract from.
        prior_context:
            Accumulated JSON from previous levels (None for L0).
        level:
            0, 1, 2, or 3.

        Returns
        -------
        dict
            Parsed and lightly-fixed extraction JSON for this level.
        """
        prompt = self._build_prompt(domain_description, prior_context, level)

        for attempt in range(2):  # first attempt + one JSON-level retry
            raw_text = self._call_llm(prompt)

            # --- Parse ---
            try:
                json_dict = parse_llm_output(raw_text)
            except ValueError as parse_err:
                if attempt == 0:
                    prompt = _append_retry_instruction(
                        prompt,
                        f"Your previous response could not be parsed as JSON.\n"
                        f"Parse error: {parse_err}\n"
                        f"Output ONLY valid JSON starting with '{{' and ending with '}}'.",
                    )
                    _log_warnings([
                        f"[L{level}] JSON parse failed (attempt 1): {parse_err}. Retrying."
                    ])
                    continue
                raise ValueError(
                    f"L{level} extraction: JSON parse failed after retry: {parse_err}"
                ) from parse_err

            # --- Validate and auto-fix ---
            json_dict, warns = validate_and_fix(json_dict)
            error_warns = [w[7:] for w in warns if w.startswith("ERROR:")]

            # Levels 1-3 output only delta additions whose arguments may reference
            # IDs in the accumulated prior graph (not in the delta itself).
            # Dangling-ref errors here are expected and resolve after merging;
            # skip the retry to avoid wasting an API call.
            if level >= 1:
                error_warns = []

            if error_warns and attempt == 0:
                error_text = "\n".join(f"  - {e}" for e in error_warns)
                prompt = _append_retry_instruction(
                    prompt,
                    f"Your previous response had {len(error_warns)} validation error(s):\n"
                    f"{error_text}\n"
                    f"Fix these errors and output corrected JSON.",
                )
                _log_warnings([
                    f"[L{level}] Validation errors (attempt 1), retrying:\n{error_text}"
                ])
                continue

            # Success (possibly with auto-fixed warnings but no hard errors)
            return json_dict

        # Should not reach here, but return best-effort
        return json_dict  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Prompt construction
    # ------------------------------------------------------------------

    def _build_prompt(
        self,
        domain_description: str,
        prior_context: dict | None,
        level: int,
    ) -> str:
        """Dispatch to the correct prompt template for *level*."""
        examples = self.few_shot_examples_by_level.get(level, self.few_shot_examples)
        # Levels 1-3 carry prior context in the prompt; cap to 1 few-shot example
        # so that response size stays well within max_tokens.
        if level >= 1 and len(examples) > 1:
            examples = examples[:1]
        kwargs: dict[str, Any] = {
            "domain_description": domain_description,
            "few_shot_examples": examples,
        }
        if level == 0:
            return prompt_l0_entities(**kwargs)
        elif level == 1:
            return prompt_l1_functions(prior_context=prior_context, **kwargs)
        elif level == 2:
            return prompt_l2_relations(prior_context=prior_context, **kwargs)
        elif level == 3:
            return prompt_l3_structure(prior_context=prior_context, **kwargs)
        else:
            raise ValueError(f"Unknown extraction level: {level} (must be 0-3)")

    # ------------------------------------------------------------------
    # LLM dispatch
    # ------------------------------------------------------------------

    def _call_llm(self, prompt: str) -> str:
        """Send *prompt* to the configured LLM provider and return text.

        Handles rate limits and transient server errors with exponential
        back-off (up to self.max_retries attempts).

        Raises
        ------
        RuntimeError
            If all retry attempts are exhausted.
        """
        if self.provider == "anthropic":
            return self._call_anthropic(prompt)
        elif self.provider == "openai":
            return self._call_openai(prompt)
        else:
            raise ValueError(f"Unknown provider: {self.provider!r}. Use 'anthropic' or 'openai'.")

    def _call_anthropic(self, prompt: str) -> str:
        """Call the Anthropic Messages API with retry/backoff."""
        try:
            import anthropic
        except ImportError as exc:
            raise ImportError(
                "anthropic package not installed. Run: pip install anthropic"
            ) from exc

        if not self.api_key:
            raise ValueError(
                "Anthropic API key not set. Pass api_key= or set ANTHROPIC_API_KEY."
            )

        client = anthropic.Anthropic(api_key=self.api_key)
        last_exc: Exception | None = None

        for attempt in range(self.max_retries):
            try:
                response = client.messages.create(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    messages=[{"role": "user", "content": prompt}],
                )
                return response.content[0].text

            except anthropic.RateLimitError as exc:
                last_exc = exc
                delay = _DEFAULT_RETRY_BASE_DELAY * (2 ** attempt)
                _log_warnings([
                    f"Anthropic rate limit (attempt {attempt+1}/{self.max_retries}). "
                    f"Waiting {delay:.1f}s."
                ])
                time.sleep(delay)

            except anthropic.APIStatusError as exc:
                if exc.status_code in _RETRYABLE_HTTP_CODES:
                    last_exc = exc
                    delay = _DEFAULT_RETRY_BASE_DELAY * (2 ** attempt)
                    _log_warnings([
                        f"Anthropic API error {exc.status_code} (attempt {attempt+1}/"
                        f"{self.max_retries}). Waiting {delay:.1f}s."
                    ])
                    time.sleep(delay)
                else:
                    raise  # non-retryable (e.g. 400 bad request, 401 auth)

            except anthropic.APIConnectionError as exc:
                last_exc = exc
                delay = _DEFAULT_RETRY_BASE_DELAY * (2 ** attempt)
                _log_warnings([
                    f"Anthropic connection error (attempt {attempt+1}/{self.max_retries}). "
                    f"Waiting {delay:.1f}s."
                ])
                time.sleep(delay)

        raise RuntimeError(
            f"Anthropic API call failed after {self.max_retries} attempts. "
            f"Last error: {last_exc}"
        ) from last_exc

    def _call_openai(self, prompt: str) -> str:
        """Call the OpenAI Chat Completions API with retry/backoff."""
        try:
            import openai
        except ImportError as exc:
            raise ImportError(
                "openai package not installed. Run: pip install openai"
            ) from exc

        key = self.openai_api_key if self.provider != "openai" else self.api_key
        if not key:
            raise ValueError(
                "OpenAI API key not set. Pass openai_api_key= or set OPENAI_API_KEY."
            )

        client = openai.OpenAI(api_key=key)
        last_exc: Exception | None = None

        for attempt in range(self.max_retries):
            try:
                response = client.chat.completions.create(
                    model=self.openai_model,
                    max_tokens=self.max_tokens,
                    messages=[{"role": "user", "content": prompt}],
                )
                content = response.choices[0].message.content
                if content is None:
                    raise ValueError("OpenAI returned empty message content")
                return content

            except openai.RateLimitError as exc:
                last_exc = exc
                delay = _DEFAULT_RETRY_BASE_DELAY * (2 ** attempt)
                _log_warnings([
                    f"OpenAI rate limit (attempt {attempt+1}/{self.max_retries}). "
                    f"Waiting {delay:.1f}s."
                ])
                time.sleep(delay)

            except openai.APIStatusError as exc:
                if exc.status_code in _RETRYABLE_HTTP_CODES:
                    last_exc = exc
                    delay = _DEFAULT_RETRY_BASE_DELAY * (2 ** attempt)
                    _log_warnings([
                        f"OpenAI API error {exc.status_code} (attempt {attempt+1}/"
                        f"{self.max_retries}). Waiting {delay:.1f}s."
                    ])
                    time.sleep(delay)
                else:
                    raise

            except openai.APIConnectionError as exc:
                last_exc = exc
                delay = _DEFAULT_RETRY_BASE_DELAY * (2 ** attempt)
                _log_warnings([
                    f"OpenAI connection error (attempt {attempt+1}/{self.max_retries}). "
                    f"Waiting {delay:.1f}s."
                ])
                time.sleep(delay)

        raise RuntimeError(
            f"OpenAI API call failed after {self.max_retries} attempts. "
            f"Last error: {last_exc}"
        ) from last_exc

    # ------------------------------------------------------------------
    # JSON merging
    # ------------------------------------------------------------------

    @staticmethod
    def _merge(base: dict, new: dict) -> dict:
        """Merge *new* extraction JSON into *base*, deduplicating by ID.

        Entities and relations in *new* that share an ID with an existing
        entry in *base* are skipped (base takes precedence).  New IDs are
        appended.
        """
        result: dict[str, Any] = {
            "entities": list(base.get("entities", [])),
            "relations": list(base.get("relations", [])),
        }

        existing_ids: set[str] = set()
        for ent in result["entities"]:
            if isinstance(ent, dict) and "id" in ent:
                existing_ids.add(ent["id"])
        for rel in result["relations"]:
            if isinstance(rel, dict) and "id" in rel:
                existing_ids.add(rel["id"])

        for ent in new.get("entities", []):
            if isinstance(ent, dict):
                eid = ent.get("id")
                if eid and eid not in existing_ids:
                    result["entities"].append(ent)
                    existing_ids.add(eid)

        for rel in new.get("relations", []):
            if isinstance(rel, dict):
                rid = rel.get("id")
                if rid and rid not in existing_ids:
                    result["relations"].append(rel)
                    existing_ids.add(rid)

        return result


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _append_retry_instruction(original_prompt: str, error_message: str) -> str:
    """Append a retry instruction block to an existing prompt."""
    return (
        original_prompt
        + "\n\n---\n"
        + "## Correction required\n\n"
        + error_message
        + "\n\nRemember: output ONLY valid JSON starting with '{' and ending with '}'.\n"
    )


def _log_warnings(warnings: list[str]) -> None:
    """Print warnings to stderr."""
    for w in warnings:
        print(f"[cast_extractor] {w}", file=sys.stderr)
