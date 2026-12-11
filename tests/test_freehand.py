"""Tests for agentu's FreeHand minimal harness (src/agentu/runtime/freehand.py)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from agentu import (
    FREEHAND_SYSTEM_PROMPT,
    FreehandAgent,
    FreehandConfig,
    FreehandMeter,
    FreehandTranscript,
    freehand,
)
from agentu.drivers import DriverResponse


def _bash_call(call_id: str, command: str, timeout: float | None = None) -> Dict[str, Any]:
    args: Dict[str, Any] = {"command": command}
    if timeout is not None:
        args["timeout"] = timeout
    return {"id": call_id, "type": "function", "function": {"name": "bash", "arguments": json.dumps(args)}}


def test_freehand_prompt_is_minimal_and_descriptive():
    rendered = FREEHAND_SYSTEM_PROMPT.format(transcript_path="/tmp/transcript.json")
    word_count = len(rendered.split())
    assert 120 <= word_count <= 240, f"expected ~180 words, got {word_count}"
    assert "/tmp/transcript.json" in rendered
    assert "bash" in rendered
    assert "[meter]" in rendered


def test_freehand_single_bash_tool_and_model_timeout(tmp_path: Path):
    seen_tools: List[Any] = []
    step = {"i": 0}

    def fake_driver(messages, tools=None):
        seen_tools.append(tools)
        step["i"] += 1
        if step["i"] == 1:
            # First call uses a tight 0.15s timeout -> should time out cleanly
            return DriverResponse(
                text="",
                tool_calls=[_bash_call("c1", "sleep 0.6 && echo done", timeout=0.15)],
            )
        if step["i"] == 2:
            # Verify previous tool observation reported timeout and [meter]
            last_tool = messages[-1]["content"]
            assert "[timeout after 0.15s" in last_tool
            assert "[meter] turn=1" in last_tool
            # Second call sets its own larger timeout -> succeeds in one shot
            return DriverResponse(
                text="",
                tool_calls=[_bash_call("c2", "sleep 0.3 && echo succeeded_with_custom_timeout", timeout=5.0)],
            )
        assert "succeeded_with_custom_timeout" in messages[-1]["content"]
        return DriverResponse(text="Task finished cleanly.")

    res = freehand(
        "Run a slow command",
        cwd=str(tmp_path),
        session_dir=str(tmp_path / "session"),
        driver=fake_driver,
    )
    assert res.completed is True
    assert res.output == "Task finished cleanly."
    assert res.turns == 3
    assert res.tool_calls == 2
    # Only a single bash tool is ever exposed
    assert len(seen_tools[0]) == 1
    assert seen_tools[0][0]["function"]["name"] == "bash"


def test_freehand_context_self_management_prunes_transcript(tmp_path: Path):
    step = {"i": 0}

    def fake_driver(messages, tools=None):
        step["i"] += 1
        if step["i"] == 1:
            # Generate a bulky 12KB tool output
            return DriverResponse(
                text="",
                tool_calls=[_bash_call("c1", "python3 -c \"print('NOISE_' * 2000 + 'SECRET=42')\"", timeout=10)],
            )
        if step["i"] == 2:
            # Model prunes its own transcript.json via bash!
            prune_cmd = (
                "python3 - <<'PY'\n"
                "import json, os\n"
                "p = os.environ['FREEHAND_TRANSCRIPT']\n"
                "msgs = json.load(open(p))\n"
                "for m in msgs:\n"
                "    if m.get('role') == 'tool' and 'NOISE_' in m.get('content', ''):\n"
                "        m['content'] = '[pruned verbose log; kept SECRET=42]'\n"
                "json.dump(msgs, open(p, 'w'), indent=2)\n"
                "print('pruned ok')\n"
                "PY"
            )
            return DriverResponse(text="", tool_calls=[_bash_call("c2", prune_cmd, timeout=10)])
        # Verify the pruned content is actually what reaches the model on turn 3
        all_text = " ".join(str(m.get("content", "")) for m in messages)
        assert "NOISE_NOISE_" not in all_text
        assert "SECRET=42" in all_text
        return DriverResponse(text="SECRET=42")

    res = freehand(
        "Extract SECRET and prune noisy output",
        cwd=str(tmp_path),
        session_dir=str(tmp_path / "session"),
        driver=fake_driver,
        pricing_per_million=(3.0, 15.0),
    )
    assert res.completed is True
    assert res.output == "SECRET=42"
    assert res.context_edits == 1
    assert res.tokens_pruned > 2000
    assert res.final_context_tokens < res.peak_context_tokens
    assert res.cost_usd > 0


def test_freehand_corrupt_transcript_edit_reverts_safely(tmp_path: Path):
    step = {"i": 0}

    def fake_driver(messages, tools=None):
        step["i"] += 1
        if step["i"] == 1:
            return DriverResponse(
                text="",
                tool_calls=[_bash_call("c1", "echo '{broken json' > \"$FREEHAND_TRANSCRIPT\"", timeout=5)],
            )
        assert "reverted to last good transcript" in messages[-1]["content"]
        return DriverResponse(text="Recovered after invalid edit.")

    res = FreehandAgent(
        FreehandConfig(cwd=str(tmp_path), session_dir=str(tmp_path / "session")),
        driver=fake_driver,
    ).run("Test transcript recovery")

    assert res.completed is True
    assert res.context_edits == 0
    # Transcript on disk must be valid JSON after recovery
    saved = json.loads(Path(res.transcript_path).read_text(encoding="utf-8"))
    assert isinstance(saved, list) and len(saved) >= 3


def test_freehand_large_output_spills_to_disk(tmp_path: Path):
    step = {"i": 0}

    def fake_driver(messages, tools=None):
        step["i"] += 1
        if step["i"] == 1:
            return DriverResponse(
                text="",
                tool_calls=[_bash_call("c1", "python3 -c \"print('X' * 10000)\"", timeout=5)],
            )
        obs = messages[-1]["content"]
        assert "full output saved to" in obs
        return DriverResponse(text="Spilled cleanly.")

    res = freehand(
        "Generate large output",
        cwd=str(tmp_path),
        session_dir=str(tmp_path / "session"),
        max_inline_output_chars=1500,
        driver=fake_driver,
    )
    assert res.completed is True
    logs = list((tmp_path / "session" / "outputs").glob("*.log"))
    assert len(logs) == 1
    assert len(logs[0].read_text(encoding="utf-8")) >= 10000


def test_freehand_meter_formatting():
    m = FreehandMeter(context_limit_tokens=100_000, input_rate_per_m=3.0, output_rate_per_m=15.0)
    m.record_turn(prompt_tokens=10_000, completion_tokens=500, current_context_tokens=10_500)
    m.record_context_edit(4_000)
    line = m.format_line()
    assert line.startswith("[meter] turn=1")
    assert "context=10,500/100,000 (10.5%)" in line
    assert "cost=$" in line
    assert "edits=1 (-4,000 tok)" in line
