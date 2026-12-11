"""Freehand harness for agentu — inspired by Microsoft FreeHand (arXiv:2612.02442).

"Give the model a shell, its own memory, and a meter — and let it decide everything else."

Four core design principles:
1. ~180-word purely descriptive system prompt (no workflow prescriptions or behavioral rules).
2. Single ``bash`` tool with model-controlled per-command timeout (no forced polling loops).
3. Context self-management: conversation history is mirrored to ``transcript.json`` so the model
   can prune, shorten, or reorganize stale tool outputs at will (with automatic rollback to
   ``.state/transcript.last_good.json`` if an edit corrupts the schema).
4. Live resource meter appended after each turn (turn, context tokens/%, cumulative tokens,
   cost, elapsed wall time, and self-edit savings).

Zero external dependencies — integrates directly with any ``agentu`` ``BaseDriver``
(OpenAI, Claude, Gemini, Ollama) or a custom async/sync driver callable.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from ..drivers import BaseDriver, DriverResponse, detect_env_default_model, get_driver_for_model


# Purely descriptive runtime prompt (~175 words) — zero workflow prescriptions.
FREEHAND_SYSTEM_PROMPT = """\
You are a coding agent running inside a minimal loop: each turn sends this conversation to you, executes the tool calls you issue, and appends their results. Nothing else is decided for you. How you approach the task, structure scripts, and manage your context are yours to decide.

Tool: bash(command, timeout).
Use bash to inspect files, write and run scripts, or perform any task step. Set `timeout` (seconds) per command to fit the work—short for quick checks, longer for builds or jobs—so you do not need to poll.

Your editable context lives at `{transcript_path}` (a JSON list of message objects with `role` and `content`). The runtime writes it after every turn. You may edit it at any time to drop, shorten, or summarize stale outputs; if the file changes, your edited version is what gets sent on the next turn (invalid edits are reverted with an error note).

After each tool turn, the runtime appends a one-line `[meter]` summary with turn number, current context size, cumulative tokens, cost, and elapsed time. When the task is complete, reply without calling any tool."""


BASH_TOOL_SCHEMA: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": (
            "Execute a shell command in the workspace. "
            "Set `timeout` in seconds to match the expected duration of the command."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Shell command to execute via bash -lc.",
                },
                "timeout": {
                    "type": "number",
                    "description": "Per-command timeout in seconds (chosen by you).",
                },
            },
            "required": ["command"],
        },
    },
}


# Default pricing table (USD per 1M input / output tokens) for meter display.
DEFAULT_MODEL_PRICING: Dict[str, Tuple[float, float]] = {
    "claude-sonnet": (3.0, 15.0),
    "claude-opus": (5.0, 25.0),
    "claude-haiku": (0.8, 4.0),
    "gpt-4o": (2.5, 10.0),
    "gpt-4o-mini": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.0),
    "gemini-2.5-flash": (0.30, 2.50),
    "deepseek": (0.27, 1.10),
}


def estimate_tokens(obj: Any) -> int:
    """Fast deterministic token estimator (~4 chars/token) when provider omits counts."""
    if obj is None:
        return 0
    if isinstance(obj, str):
        return max(1, (len(obj) + 3) // 4) if obj else 0
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    return max(1, (len(raw) + 3) // 4)


def resolve_pricing(model: Optional[str], override: Optional[Tuple[float, float]]) -> Tuple[float, float]:
    """Return (input_per_1M, output_per_1M) USD rates."""
    if override is not None:
        return override
    m = (model or "").lower()
    for prefix, rates in DEFAULT_MODEL_PRICING.items():
        if prefix in m:
            return rates
    return (0.0, 0.0)


@dataclass
class FreehandConfig:
    """Configuration for ``FreehandAgent``."""

    model: Optional[str] = None
    cwd: Optional[str] = None
    session_dir: Optional[str] = None
    max_turns: int = 40
    default_timeout: float = 120.0
    max_timeout: float = 1800.0
    context_limit_tokens: int = 128_000
    max_inline_output_chars: int = 24_000
    pricing_per_million: Optional[Tuple[float, float]] = None
    temperature: float = 0.2
    api_base: Optional[str] = None
    api_key: Optional[str] = None
    shell: str = "/bin/bash"
    env: Optional[Dict[str, str]] = None


@dataclass
class FreehandMeter:
    """Tracks live resource usage and formats the one-line FreeHand status footer."""

    context_limit_tokens: int = 128_000
    input_rate_per_m: float = 0.0
    output_rate_per_m: float = 0.0
    start_time: float = field(default_factory=time.monotonic)
    turn: int = 0
    tool_calls: int = 0
    context_tokens: int = 0
    peak_context_tokens: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    context_edits: int = 0
    tokens_pruned: int = 0

    @property
    def elapsed_s(self) -> float:
        return max(0.0, time.monotonic() - self.start_time)

    @property
    def context_pct(self) -> float:
        if self.context_limit_tokens <= 0:
            return 0.0
        return (self.context_tokens / self.context_limit_tokens) * 100.0

    @property
    def cost_usd(self) -> float:
        return (
            (self.total_input_tokens * self.input_rate_per_m)
            + (self.total_output_tokens * self.output_rate_per_m)
        ) / 1_000_000.0

    def record_turn(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        current_context_tokens: int,
    ) -> None:
        self.turn += 1
        self.total_input_tokens += max(0, prompt_tokens)
        self.total_output_tokens += max(0, completion_tokens)
        self.context_tokens = max(0, current_context_tokens)
        if self.context_tokens > self.peak_context_tokens:
            self.peak_context_tokens = self.context_tokens

    def record_context_edit(self, delta_tokens: int) -> None:
        self.context_edits += 1
        if delta_tokens > 0:
            self.tokens_pruned += delta_tokens

    def format_line(self) -> str:
        parts = [
            f"turn={self.turn}",
            f"context={self.context_tokens:,}/{self.context_limit_tokens:,} ({self.context_pct:.1f}%)",
            f"tokens={self.total_input_tokens:,}in/{self.total_output_tokens:,}out",
        ]
        if self.input_rate_per_m > 0 or self.output_rate_per_m > 0:
            parts.append(f"cost=${self.cost_usd:.4f}")
        parts.append(f"elapsed={self.elapsed_s:.1f}s")
        if self.context_edits > 0:
            parts.append(f"edits={self.context_edits} (-{self.tokens_pruned:,} tok)")
        return "[meter] " + " ".join(parts)


class FreehandTranscript:
    """Editable on-disk conversation transcript with safe rollback on invalid edits."""

    VALID_ROLES = {"system", "user", "assistant", "tool"}

    def __init__(self, session_dir: Path) -> None:
        self.session_dir = session_dir
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.state_dir = self.session_dir / ".state"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir = self.session_dir / "outputs"
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

        self.transcript_path = self.session_dir / "transcript.json"
        self.last_good_path = self.state_dir / "transcript.last_good.json"
        self._last_written_hash: str = ""

    @staticmethod
    def _hash_bytes(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    @classmethod
    def validate(cls, payload: Any) -> Tuple[bool, str]:
        if not isinstance(payload, list) or not payload:
            return False, "transcript.json must be a non-empty JSON list of message objects"
        for idx, item in enumerate(payload):
            if not isinstance(item, dict):
                return False, f"item {idx} must be a JSON object"
            role = item.get("role")
            if role not in cls.VALID_ROLES:
                return False, f"item {idx} has invalid role {role!r}"
            if "content" not in item and "tool_calls" not in item:
                return False, f"item {idx} missing 'content' or 'tool_calls'"
        return True, ""

    def save(self, messages: List[Dict[str, Any]]) -> None:
        raw = json.dumps(messages, ensure_ascii=False, indent=2).encode("utf-8")
        self.transcript_path.write_bytes(raw)
        self.last_good_path.write_bytes(raw)
        self._last_written_hash = self._hash_bytes(raw)

    def sync_if_edited(
        self, current_messages: List[Dict[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], bool, int, Optional[str]]:
        """Check whether the model modified ``transcript.json`` via bash.

        Returns:
            ``(messages, was_edited, tokens_saved, error_note)``
        """
        if not self.transcript_path.exists():
            # Model deleted transcript.json; restore last good state
            self.save(current_messages)
            return current_messages, False, 0, "transcript.json was deleted; restored previous state."

        raw = self.transcript_path.read_bytes()
        current_hash = self._hash_bytes(raw)
        if current_hash == self._last_written_hash:
            return current_messages, False, 0, None

        try:
            parsed = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            self.save(current_messages)
            return current_messages, False, 0, f"Invalid JSON in transcript.json ({exc}); reverted to last good transcript."

        ok, err = self.validate(parsed)
        if not ok:
            self.save(current_messages)
            return current_messages, False, 0, f"Invalid schema in transcript.json ({err}); reverted to last good transcript."

        old_tokens = estimate_tokens(current_messages)
        new_tokens = estimate_tokens(parsed)
        self.last_good_path.write_bytes(raw)
        self._last_written_hash = current_hash
        return parsed, True, old_tokens - new_tokens, None

    def spill_output(self, turn: int, call_idx: int, text: str) -> Path:
        out_file = self.outputs_dir / f"turn_{turn:03d}_call_{call_idx:02d}.log"
        out_file.write_text(text, encoding="utf-8", errors="replace")
        return out_file


@dataclass
class FreehandResult:
    """Outcome and telemetry of a ``FreehandAgent`` run."""

    output: str
    turns: int
    tool_calls: int
    total_input_tokens: int
    total_output_tokens: int
    final_context_tokens: int
    peak_context_tokens: int
    context_edits: int
    tokens_pruned: int
    cost_usd: float
    elapsed_s: float
    transcript_path: str
    completed: bool
    messages: List[Dict[str, Any]] = field(default_factory=list)


class FreehandAgent:
    """Minimal FreeHand-pattern agent harness for ``agentu``.

    Gives the model:
    - a ~175-word descriptive runtime prompt,
    - a single ``bash(command, timeout)`` tool with model-controlled timeout,
    - an editable ``transcript.json`` for self-managed context pruning,
    - a one-line ``[meter]`` footer after every tool turn.
    """

    def __init__(
        self,
        config: Optional[FreehandConfig] = None,
        driver: Optional[Union[BaseDriver, Callable[..., Any]]] = None,
    ) -> None:
        self.config = config or FreehandConfig()
        self._custom_driver = driver
        self._owned_driver: Optional[BaseDriver] = None

    def _resolve_driver(self) -> Union[BaseDriver, Callable[..., Any]]:
        if self._custom_driver is not None:
            return self._custom_driver
        if self._owned_driver is None:
            model = self.config.model or detect_env_default_model() or "gpt-4o"
            self._owned_driver = get_driver_for_model(
                model=model,
                api_base=self.config.api_base,
                api_key=self.config.api_key,
                temperature=self.config.temperature,
                timeout=max(120.0, self.config.default_timeout),
            )
        return self._owned_driver

    def _run_bash(
        self,
        command: str,
        timeout: Optional[float],
        cwd: str,
        transcript: FreehandTranscript,
        turn: int,
        call_idx: int,
    ) -> str:
        eff_timeout = self.config.default_timeout if timeout is None else float(timeout)
        eff_timeout = max(0.05, min(eff_timeout, self.config.max_timeout))

        proc_env = os.environ.copy()
        proc_env["FREEHAND_TRANSCRIPT"] = str(transcript.transcript_path)
        proc_env["FREEHAND_SESSION"] = str(transcript.session_dir)
        if self.config.env:
            proc_env.update(self.config.env)

        t0 = time.monotonic()
        try:
            completed = subprocess.run(
                [self.config.shell, "-lc", command],
                cwd=cwd,
                env=proc_env,
                capture_output=True,
                text=True,
                timeout=eff_timeout,
            )
            dur = time.monotonic() - t0
            stdout = completed.stdout or ""
            stderr = completed.stderr or ""
            header = f"[exit={completed.returncode} duration={dur:.2f}s timeout={eff_timeout:.2f}s]"
            body = stdout
            if stderr:
                body = f"{body}\n[stderr]\n{stderr}" if body else f"[stderr]\n{stderr}"
            if not body:
                body = "(no output)"
        except subprocess.TimeoutExpired as exc:
            dur = time.monotonic() - t0
            out_raw = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err_raw = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            header = f"[timeout after {eff_timeout:.2f}s (elapsed={dur:.2f}s)]"
            body = out_raw
            if err_raw:
                body = f"{body}\n[stderr]\n{err_raw}" if body else f"[stderr]\n{err_raw}"
            if not body:
                body = "(command timed out with no output; pass a larger `timeout` if the job needs longer)"

        if len(body) > self.config.max_inline_output_chars:
            spill_path = transcript.spill_output(turn, call_idx, body)
            half = max(1000, self.config.max_inline_output_chars // 3)
            body = (
                f"{body[:half]}\n\n"
                f"... [truncated {len(body) - 2 * half:,} chars; full output saved to {spill_path}] ...\n\n"
                f"{body[-half:]}"
            )

        return f"{header}\n{body}"

    @staticmethod
    def _extract_tool_args(tc: Dict[str, Any]) -> Tuple[str, str, Dict[str, Any]]:
        tc_id = tc.get("id") or f"call_{int(time.time() * 1000)}"
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = fn.get("name", "bash")
        raw_args = fn.get("arguments", {})
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                args = {"command": raw_args}
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            args = {}
        return tc_id, name, args

    async def _call_driver(
        self,
        driver: Union[BaseDriver, Callable[..., Any]],
        messages: List[Dict[str, Any]],
    ) -> DriverResponse:
        tools = [BASH_TOOL_SCHEMA]
        if isinstance(driver, BaseDriver):
            return await driver.call(messages, tools=tools)
        res = driver(messages, tools=tools)
        if asyncio.iscoroutine(res):
            res = await res
        if isinstance(res, DriverResponse):
            return res
        return DriverResponse(text=str(res))

    async def arun(self, task: str) -> FreehandResult:
        """Run a task asynchronously using the FreeHand loop."""
        cwd = str(Path(self.config.cwd or os.getcwd()).resolve())
        if self.config.session_dir:
            session_dir = Path(self.config.session_dir).resolve()
        else:
            session_dir = Path(tempfile.mkdtemp(prefix="agentu_freehand_"))

        transcript = FreehandTranscript(session_dir)
        in_rate, out_rate = resolve_pricing(self.config.model, self.config.pricing_per_million)
        meter = FreehandMeter(
            context_limit_tokens=self.config.context_limit_tokens,
            input_rate_per_m=in_rate,
            output_rate_per_m=out_rate,
        )

        system_prompt = FREEHAND_SYSTEM_PROMPT.format(transcript_path=str(transcript.transcript_path))
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": task},
        ]
        transcript.save(messages)

        driver = self._resolve_driver()
        final_output = ""
        completed = False

        try:
            for _ in range(self.config.max_turns):
                # Sync any model self-edits to transcript.json before sending to LLM
                messages, was_edited, tokens_saved, edit_err = transcript.sync_if_edited(messages)
                if was_edited:
                    meter.record_context_edit(tokens_saved)
                elif edit_err:
                    messages.append({"role": "user", "content": f"[transcript error] {edit_err}"})
                    transcript.save(messages)

                est_prompt = estimate_tokens(messages)
                resp = await self._call_driver(driver, messages)
                prompt_tok = resp.prompt_tokens or est_prompt
                comp_tok = resp.completion_tokens or estimate_tokens(resp.text or resp.tool_calls)

                assistant_msg: Dict[str, Any] = {"role": "assistant", "content": resp.text or ""}
                if resp.tool_calls:
                    assistant_msg["tool_calls"] = resp.tool_calls
                messages.append(assistant_msg)
                meter.record_turn(prompt_tok, comp_tok, estimate_tokens(messages))

                if not resp.tool_calls:
                    final_output = resp.text or ""
                    completed = True
                    transcript.save(messages)
                    break

                # Execute each tool call (single `bash` interface)
                for call_idx, tc in enumerate(resp.tool_calls, start=1):
                    tc_id, name, args = self._extract_tool_args(tc)
                    meter.tool_calls += 1
                    if name != "bash":
                        obs = f"[error] Unknown tool {name!r}; only 'bash' is available."
                    else:
                        cmd = str(args.get("command", ""))
                        timeout_val = args.get("timeout")
                        obs = await asyncio.to_thread(
                            self._run_bash, cmd, timeout_val, cwd, transcript, meter.turn, call_idx
                        )

                    # Re-check whether the bash command itself edited transcript.json
                    messages, edited_now, saved_now, err_now = transcript.sync_if_edited(messages)
                    if edited_now:
                        meter.record_context_edit(saved_now)
                        obs += f"\n[context] adopted edited transcript.json (delta={-saved_now:+,} tokens)"
                    elif err_now:
                        obs += f"\n[context] {err_now}"

                    meter.context_tokens = estimate_tokens(messages) + estimate_tokens(obs)
                    if meter.context_tokens > meter.peak_context_tokens:
                        meter.peak_context_tokens = meter.context_tokens
                    obs_with_meter = f"{obs}\n{meter.format_line()}"

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "name": "bash",
                        "content": obs_with_meter,
                    })
                    transcript.save(messages)
        finally:
            if self._owned_driver is not None:
                await self._owned_driver.close()
                self._owned_driver = None

        return FreehandResult(
            output=final_output,
            turns=meter.turn,
            tool_calls=meter.tool_calls,
            total_input_tokens=meter.total_input_tokens,
            total_output_tokens=meter.total_output_tokens,
            final_context_tokens=estimate_tokens(messages),
            peak_context_tokens=meter.peak_context_tokens,
            context_edits=meter.context_edits,
            tokens_pruned=meter.tokens_pruned,
            cost_usd=meter.cost_usd,
            elapsed_s=meter.elapsed_s,
            transcript_path=str(transcript.transcript_path),
            completed=completed,
            messages=messages,
        )

    def run(self, task: str) -> FreehandResult:
        """Synchronous convenience wrapper around ``arun``."""
        return asyncio.run(self.arun(task))


def freehand(
    task: str,
    *,
    model: Optional[str] = None,
    cwd: Optional[str] = None,
    session_dir: Optional[str] = None,
    max_turns: int = 40,
    driver: Optional[Union[BaseDriver, Callable[..., Any]]] = None,
    **kwargs: Any,
) -> FreehandResult:
    """Run a task with the FreeHand minimal harness in one line."""
    cfg = FreehandConfig(
        model=model,
        cwd=cwd,
        session_dir=session_dir,
        max_turns=max_turns,
        **kwargs,
    )
    return FreehandAgent(cfg, driver=driver).run(task)
