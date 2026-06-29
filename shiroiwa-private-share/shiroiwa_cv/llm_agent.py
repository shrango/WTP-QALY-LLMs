"""
For each prompt we try to coerce the model into returning JSON via chat completions.
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from openai import OpenAI

from . import prompts
from .constants import (
    CONTINUOUS_WTP_INPUT_CAP_USD,
    DEFAULT_MODEL,
    FIRST_BIDS_USD,
    SCENARIO_LABELS,
    SCENARIO_ORDER,
    SECOND_BIDS_HIGH_USD,
    SECOND_BIDS_LOW_USD,
)
from .intervals import derive_interval_bounds
from .respondents import ScenarioRecord, SyntheticUSRespondent


def _coerce_integer_response(value: Any, field_name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be an integer, got boolean.")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not value.is_integer():
            raise ValueError(f"{field_name} must be an integer amount, got {value!r}.")
        return int(value)

    text = str(value).strip()
    if not text:
        raise ValueError(f"{field_name} is empty.")

    cleaned = re.sub(r"(?i)\bus dollars?\b|\busd\b|\$", "", text).replace(",", "").strip()
    if re.fullmatch(r"-?\d+(?:\.0+)?", cleaned):
        return int(float(cleaned))

    matches = re.findall(r"-?\d[\d,]*", text)
    if len(matches) != 1:
        raise ValueError(f"{field_name} must contain exactly one integer amount, got {value!r}.")
    return int(matches[0].replace(",", ""))


class SurveyAgent:
    """Chat Completions JSON helper with fallback parsing."""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
        temperature: float | None = None,
        max_tokens: Optional[int] = None,
        json_attempts: Optional[int] = None,
        debug: Optional[bool] = None,
        base_url: Optional[str] = None,
        log_path: Optional[str | Path] = None,
        survey_year: Optional[int] = 2008,
        force_json_format: bool = True,
    ) -> None:
        if not api_key or api_key == "YOUR_API_KEY_HERE":
            raise RuntimeError("Set your API key (OPENAI_API_KEY / DEEPSEEK_API_KEY) before running the survey.")

        os.environ["OPENAI_API_KEY"] = api_key
        client_kwargs: Dict[str, Any] = {"api_key": api_key}
        if base_url:
            client_kwargs["base_url"] = base_url
        # Sync OpenAI client uses httpx under the hood; sharing one client across
        # ThreadPoolExecutor workers is unsafe and can hang or drop responses.
        self._openai_client_kwargs: Dict[str, Any] = dict(client_kwargs)
        self._thread_local = threading.local()
        self.model = model

        if max_tokens is None:
            tok_env = os.getenv("OPENAI_MAX_COMPLETION_TOKENS")
            if tok_env:
                try:
                    max_tokens = int(tok_env)
                except ValueError:
                    max_tokens = None
        self.max_tokens = max_tokens or 2048

        if json_attempts is None:
            att_env = os.getenv("OPENAI_JSON_ATTEMPTS")
            if att_env:
                try:
                    json_attempts = int(att_env)
                except ValueError:
                    json_attempts = None
        self.json_attempts = max(1, json_attempts or 3)

        if temperature is None:
            temp_env = os.getenv("OPENAI_TEMPERATURE")
            if temp_env:
                try:
                    temperature = float(temp_env)
                except ValueError:
                    temperature = None
        self.temperature = temperature
        top_p: Optional[float] = None
        top_p_env = os.getenv("OPENAI_TOP_P")
        if top_p_env:
            try:
                top_p = float(top_p_env)
            except ValueError:
                top_p = None
        self.top_p = top_p
        if debug is None:
            dbg_env = os.getenv("OPENAI_DEBUG_PROMPTS", "").strip().lower()
            debug = dbg_env in {"1", "true", "yes", "on"}
        self.debug = bool(debug)
        self._print_lock = threading.Lock()
        self._progress_lock = threading.Lock()
        self._progress_total = 0
        self._progress_done = 0

        # --- Survey context ---
        self.survey_year = survey_year  # None → no context block; int → use that year
        self.force_json_format = force_json_format

        # --- LLM I/O logging ---
        self._log_path: Optional[Path] = Path(log_path) if log_path else None
        self._log_lock = threading.Lock()
        self._call_count = 0  # tracks total LLM calls for first-call printing

    def _log(self, message: str) -> None:
        if self.debug:
            print(f"[SurveyAgent] {message}")

    def _sync_openai_client(self) -> OpenAI:
        client = getattr(self._thread_local, "openai", None)
        if client is None:
            client = OpenAI(**self._openai_client_kwargs)
            self._thread_local.openai = client
        return client

    def _safe_print(self, message: str) -> None:
        with self._print_lock:
            if self._progress_total > 0:
                sys.stdout.write("\n")
                sys.stdout.flush()
            print(message)

    # ------------------------------------------------------------------
    # LLM I/O logging helpers
    # ------------------------------------------------------------------
    def _record_llm_io(
        self,
        messages: List[Dict[str, str]],
        response_text: str,
        parsed: Dict[str, Any],
    ) -> None:
        """Append one LLM call record to the JSONL log and print the first call to terminal."""
        with self._log_lock:
            self._call_count += 1
            call_index = self._call_count
            is_first = call_index == 1

        record = {
            "call_index": call_index,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "model": self.model,
            "input": messages,
            "raw_output": response_text,
            "parsed_output": parsed,
        }

        if is_first:
            sep = "=" * 72
            self._safe_print(sep)
            self._safe_print("[First LLM Call] INPUT messages:")
            for msg in messages:
                self._safe_print(f"  [{msg['role']}]")
                self._safe_print(f"  {msg['content']}")
            self._safe_print("")
            self._safe_print("[First LLM Call] RAW OUTPUT:")
            self._safe_print(f"  {response_text}")
            self._safe_print(sep)
        else:
            self._safe_print(f"The raw output is: {response_text}")
        if self._log_path is not None:
            with self._log_lock:
                with self._log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _record_llm_io_failed(
        self,
        messages: List[Dict[str, str]],
        response_text: str,
        reason: str,
    ) -> None:
        """Log a response that could not be parsed (same JSONL, for debugging messy models)."""
        with self._log_lock:
            self._call_count += 1
            call_index = self._call_count
        record = {
            "call_index": call_index,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "model": self.model,
            "input": messages,
            "raw_output": response_text,
            "parsed_output": None,
            "parse_failed": True,
            "parse_failure_reason": reason,
        }
        if self._log_path is not None:
            with self._log_lock:
                with self._log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
        if self.debug:
            self._log(f"parse_failed ({reason}): {response_text[:800]!r}")

    # ------------------------------------------------------------------
    # JSON forcing helper
    # ------------------------------------------------------------------
    def _call_llm(self, messages: List[Dict[str, str]], schema_hint: Optional[str] = None) -> Dict[str, Any]:
        """
        Try to coerce the model into returning JSON.
        Strategy:
            1. Chat completion with response_format=json_object
            2. Chat completion without response_format but flexible parsing
            3. Reinforce instruction and retry (limited attempts)
        """

        last_text = ""
        last_error: Optional[str] = None
        msgs = list(messages)

        for _ in range(self.json_attempts):
            if self.force_json_format:
                try:
                    client = self._sync_openai_client()
                    kwargs = {
                        "model": self.model,
                        "messages": msgs,
                        "max_completion_tokens": self.max_tokens,
                        "response_format": {"type": "json_object"},
                    }
                    if self.temperature is not None:
                        kwargs["temperature"] = self.temperature
                    if self.top_p is not None:
                        kwargs["top_p"] = self.top_p
                    if self.debug:
                        self._log("Sending chat.completions request with JSON forcing.")
                        for msg in msgs:
                            self._log(f"  {msg['role']}: {msg['content']}")
                    resp = client.chat.completions.create(**kwargs)
                    content = resp.choices[0].message.content if resp.choices else ""
                    last_text = content or ""
                    if self.debug:
                        self._log(f"LLM raw response: {last_text}")
                    data = json.loads(last_text)
                    if isinstance(data, dict):
                        self._record_llm_io(msgs, last_text, data)
                        return data
                except Exception as exc:
                    last_error = f"chat json_format error: {exc}"

            try:
                kwargs = {
                    "model": self.model,
                    "messages": msgs,
                    "max_completion_tokens": self.max_tokens,
                }
                if self.temperature is not None:
                    kwargs["temperature"] = self.temperature
                if self.top_p is not None:
                    kwargs["top_p"] = self.top_p
                if self.debug:
                    self._log("Retry without JSON forcing.")
                    for msg in msgs:
                        self._log(f"  {msg['role']}: {msg['content']}")
                resp = self._sync_openai_client().chat.completions.create(**kwargs)
                content = resp.choices[0].message.content if resp.choices else ""
                last_text = content or ""
                if self.debug:
                    self._log(f"LLM raw response: {last_text}")
                data = _parse_json_flexible(last_text)
                if isinstance(data, dict) and data:
                    self._record_llm_io(msgs, last_text, data)
                    return data
                if self._log_path is not None and last_text.strip():
                    self._record_llm_io_failed(msgs, last_text, "fallback_parse_non_dict_or_empty")
            except Exception as exc:
                last_error = f"chat fallback error: {exc}"

            # strengthen prompt
            if msgs and msgs[-1]["role"] == "user":
                hint = "\n\nReturn ONLY a valid JSON object with double quoted keys."
                if schema_hint:
                    hint += f" Schema: {schema_hint}"
                msgs = msgs[:-1] + [{"role": "user", "content": msgs[-1]["content"] + hint}]

        raise RuntimeError(f"LLM did not return valid JSON. last_error={last_error}, last_text={last_text[:200]!r}")

    @staticmethod
    def _build_system_prompt() -> Dict[str, str]:
        return {
            "role": "system",
            "content": (
                "Answer each survey item from the perspective of the respondent profile "
                "provided by the user.\n"
                "Use only the respondent profile, the survey question text, and the allowed response options.\n"
                "There are no right or wrong answers.\n"
                "Do not provide explanations.\n"
                "Output exactly one valid JSON object with double-quoted keys and no extra text."
            ),
        }

    # ------------------------------------------------------------------
    # Public survey prompts
    # ------------------------------------------------------------------
    def ask_q1(
        self,
        respondent: SyntheticUSRespondent,
        scenario_key: str,
        first_bid_usd: int,
    ) -> str:
        system_msg = self._build_system_prompt()
        user_prompt = prompts.build_q1_user_prompt(
            respondent=respondent,
            scenario_key=scenario_key,
            first_bid_usd=first_bid_usd,
            survey_year=self.survey_year,
        )

        data = self._call_llm([system_msg, {"role": "user", "content": user_prompt}], schema_hint='{"q1_answer":"yes|no"}')
        ans = str(data.get("q1_answer", "")).strip().lower()
        if ans not in {"yes", "no"}:
            raise ValueError(f"Invalid q1_answer: {data}")
        return ans

    def ask_q2(
        self,
        respondent: SyntheticUSRespondent,
        scenario_key: str,
        first_bid_usd: int,
        q1_answer: str,
        second_bid_usd: int,
    ) -> str:
        system_msg = self._build_system_prompt()
        user_prompt = prompts.build_q2_user_prompt(
            respondent=respondent,
            scenario_key=scenario_key,
            first_bid_usd=first_bid_usd,
            q1_answer=q1_answer,
            second_bid_usd=second_bid_usd,
            survey_year=self.survey_year,
        )

        data = self._call_llm(
            [system_msg, {"role": "user", "content": user_prompt}],
            schema_hint='{"q2_answer":"yes|no"}',
        )
        q2 = str(data.get("q2_answer", "")).strip().lower()
        if q2 not in {"yes", "no"}:
            raise ValueError(f"Invalid q2_answer: {data}")
        return q2

    def ask_q3(
        self,
        respondent: SyntheticUSRespondent,
        scenario_key: str,
        first_bid_usd: int,
        q1_answer: str,
        second_bid_usd: int,
        q2_answer: str,
    ) -> int:
        system_msg = self._build_system_prompt()
        user_prompt = prompts.build_q3_user_prompt(
            respondent=respondent,
            scenario_key=scenario_key,
            first_bid_usd=first_bid_usd,
            q1_answer=q1_answer,
            second_bid_usd=second_bid_usd,
            q2_answer=q2_answer,
            survey_year=self.survey_year,
        )
        data = self._call_llm(
            [system_msg, {"role": "user", "content": user_prompt}],
            schema_hint='{"max_wtp_usd":12345}',
        )
        max_wtp_usd = _coerce_integer_response(data.get("max_wtp_usd"), "max_wtp_usd")
        lower, upper = derive_interval_bounds(
            first_bid_usd,
            q1_answer,
            second_bid_usd,
            q2_answer,
        )
        if max_wtp_usd < 0 or max_wtp_usd > CONTINUOUS_WTP_INPUT_CAP_USD:
            raise ValueError(
                f"max_wtp_usd={max_wtp_usd} is outside the allowed range "
                f"0-{CONTINUOUS_WTP_INPUT_CAP_USD}."
            )
        if upper >= CONTINUOUS_WTP_INPUT_CAP_USD:
            if max_wtp_usd < lower:
                raise ValueError(
                    f"max_wtp_usd={max_wtp_usd} is inconsistent with interval "
                    f"[{lower}, {CONTINUOUS_WTP_INPUT_CAP_USD}]."
                )
        elif max_wtp_usd < lower or max_wtp_usd >= upper:
            raise ValueError(
                f"max_wtp_usd={max_wtp_usd} is inconsistent with interval "
                f"[{lower}, {upper})."
            )
        return max_wtp_usd

    # ------------------------------------------------------------------
    # Respondent loop
    # ------------------------------------------------------------------
    @staticmethod
    def assign_second_bid(first_bid_usd: int, q1_answer: str) -> int:
        idx = FIRST_BIDS_USD.index(first_bid_usd)
        return (
            SECOND_BIDS_HIGH_USD[idx]
            if q1_answer.lower().startswith("y")
            else SECOND_BIDS_LOW_USD[idx]
        )

    def interview(
        self,
        respondents: Iterable[SyntheticUSRespondent],
        max_agents: Optional[int] = None,
        parallelism: Optional[int] = None,
    ) -> List[SyntheticUSRespondent]:
        respondent_list = list(respondents)
        if max_agents is not None:
            respondent_list = respondent_list[:max_agents]
        if not respondent_list:
            return []

        self._init_progress(len(respondent_list))
        workers = max(1, parallelism or 1)
        if workers == 1:
            return self._interview_sequential(respondent_list)
        return self._interview_parallel(respondent_list, workers)

    def _interview_sequential(
        self, respondent_list: List[SyntheticUSRespondent]
    ) -> List[SyntheticUSRespondent]:
        processed: List[SyntheticUSRespondent] = []
        for index, respondent in enumerate(respondent_list, start=1):
            _, result = self._interview_single(respondent, index)
            if result is not None:
                processed.append(result)
            self._advance_progress()
        return processed

    def _interview_parallel(
        self,
        respondent_list: List[SyntheticUSRespondent],
        workers: int,
    ) -> List[SyntheticUSRespondent]:
        processed: List[Tuple[int, SyntheticUSRespondent]] = []
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(self._interview_single, respondent, index)
                for index, respondent in enumerate(respondent_list, start=1)
            ]
            for future in as_completed(futures):
                index, result = future.result()
                if result is not None:
                    processed.append((index, result))
                self._advance_progress()
        processed.sort(key=lambda pair: pair[0])
        return [resp for _, resp in processed]

    def _interview_single(
        self, respondent: SyntheticUSRespondent, index: int
    ) -> Tuple[int, Optional[SyntheticUSRespondent]]:
        any_success = False
        for scenario_key in SCENARIO_ORDER:
            label = SCENARIO_LABELS.get(scenario_key, scenario_key)
            record = respondent.scenario_records.get(scenario_key)
            if record is None:
                first_bid = respondent.scenario_first_bids.get(scenario_key) or random.choice(
                    FIRST_BIDS_USD
                )
                record = ScenarioRecord(first_bid_usd=first_bid)
                respondent.scenario_records[scenario_key] = record
            else:
                first_bid = record.first_bid_usd

            q1 = self._attempt_call(
                lambda: self.ask_q1(respondent, scenario_key, first_bid),
                f"Q1 for agent {index} [{label}]",
            )
            if q1 is None:
                continue

            record.q1_answer = q1
            record.second_bid_usd = self.assign_second_bid(first_bid, q1)

            q2 = self._attempt_call(
                lambda: self.ask_q2(
                    respondent,
                    scenario_key,
                    first_bid,
                    q1,
                    record.second_bid_usd,
                ),
                f"Q2 for agent {index} [{label}]",
            )
            if q2 is None:
                continue

            record.q2_answer = q2
            try:
                lower, upper = derive_interval_bounds(
                    first_bid,
                    q1,
                    record.second_bid_usd,
                    q2,
                )
            except Exception as exc:
                self._safe_print(
                    f"  Failed to derive interval for agent {index} [{label}]: {exc}"
                )
                continue

            record.interval_lower_usd = lower
            record.interval_upper_usd = upper
            record.continuous_wtp_usd = None

            q3 = self._attempt_call(
                lambda: self.ask_q3(
                    respondent,
                    scenario_key,
                    first_bid,
                    q1,
                    record.second_bid_usd,
                    q2,
                ),
                f"Q3 for agent {index} [{label}]",
            )
            if q3 is not None:
                record.continuous_wtp_usd = q3
            any_success = True

        return (index, respondent) if any_success else (index, None)

    def _attempt_call(self, func, desc: str):
        last_exc = None
        for attempt in range(2):
            try:
                return func()
            except Exception as exc:
                last_exc = exc
                if attempt == 0:
                    self._safe_print(f"  {desc} failed, retrying once: {exc}")
                else:
                    self._safe_print(f"  Failed to obtain {desc}: {exc}")
        return None

    def _init_progress(self, total: int) -> None:
        with self._progress_lock:
            self._progress_total = max(total, 0)
            self._progress_done = 0
            self._render_progress_locked()

    def _advance_progress(self) -> None:
        with self._progress_lock:
            if self._progress_total <= 0:
                return
            self._progress_done += 1
            self._render_progress_locked()
            if self._progress_done == self._progress_total:
                sys.stdout.write("\n")
                sys.stdout.flush()

    def _render_progress_locked(self) -> None:
        if self._progress_total <= 0:
            return
        total = self._progress_total
        done = min(self._progress_done, total)
        frac = done / total if total else 0.0
        bar_len = 30
        filled = int(bar_len * frac)
        bar = "#" * filled + "-" * (bar_len - filled)
        sys.stdout.write(f"\rProgress: [{bar}] {done}/{total}")
        sys.stdout.flush()


# ----------------------------------------------------------------------
# Flexible JSON parsing
# ----------------------------------------------------------------------
def _first_json_value(text: str) -> Any:
    """Decode the first complete JSON value starting at some '{'. Handles trailing junk."""
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _end = decoder.raw_decode(text, i)
            return obj
        except json.JSONDecodeError:
            continue
    return None


def _parse_json_flexible(text: str) -> Any:
    if not text:
        return {}
    t = text.strip()
    # ```json ... ``` fences (allow \r\n; body may be only one line)
    for m in re.finditer(
        r"```(?:json)?\s*\r?\n(.*?)\r?\n```",
        t,
        flags=re.IGNORECASE | re.DOTALL,
    ):
        body = m.group(1).strip()
        if not body:
            continue
        try:
            return json.loads(body)
        except Exception:
            val = _first_json_value(body)
            if isinstance(val, dict):
                return val
    # Whole string is one JSON object / array
    if (t.startswith("{") and t.endswith("}")) or (t.startswith("[") and t.endswith("]")):
        try:
            return json.loads(t)
        except Exception:
            pass
    # First complete {...} in noisy output (better than first-{ to last-} slice)
    val = _first_json_value(t)
    if val is not None:
        return val
    # Legacy: substring between first { and last }
    start = t.find("{")
    end = t.rfind("}")
    if 0 <= start < end:
        candidate = t[start : end + 1]
        try:
            return json.loads(candidate)
        except Exception:
            pass
    return {}
