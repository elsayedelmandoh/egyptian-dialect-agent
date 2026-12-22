"""Tests for the agent loop, its tools, the Jais 3 prompt rendering, and the tool check."""
from __future__ import annotations

import pytest

from agent.brains import Reply
from agent.loop import parse_tool_call, run_turn
from agent.prompt import IM_START, render, split_thinking
from agent.tools import call_tool, calc, lookup_place
from eval.tool_score import load_tool_cases, score_tool_turn, summarize_tool


def test_calc_reads_arabic_digits():
    assert calc("٣٥-١٢") == "23"
    assert calc("35 - 12") == "23"


def test_calc_rejects_code():
    with pytest.raises(ValueError):
        calc("__import__('os').system('echo hi')")


def test_calc_power_still_works_for_normal_exponents():
    assert calc("2**10") == "1024"
    assert calc("9**0.5") == "3"
    assert calc("2**-2") == "0.25"


def test_calc_rejects_huge_powers_quickly():
    for expression in ("10**10000", "9**9**9", "2**100000"):
        with pytest.raises(ValueError):
            calc(expression)
    assert "error" in call_tool("calc", {"expression": "10**10000"})


def test_lookup_place_found_and_missing():
    assert "مترو" in lookup_place("المعادي")
    assert "مفيش عندي" in lookup_place("مطعم الحسيني في المنصورة")


def test_call_tool_unknown_name():
    assert "error" in call_tool("delete_everything", {})


def test_parse_tool_call_with_tags():
    call = parse_tool_call('<tool>{"name": "calc", "arguments": {"expression": "2+2"}}</tool>')
    assert call == {"name": "calc", "arguments": {"expression": "2+2"}}


def test_parse_tool_call_bare_json():
    assert parse_tool_call('{"name": "now", "arguments": {}}')["name"] == "now"


def test_parse_tool_call_plain_answer_is_none():
    assert parse_tool_call("فاضل معاك ٢٣ جنيه.") is None


def test_render_uses_jais_markers():
    prompt = render([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}], effort="low")
    assert prompt.startswith(IM_START + "system")
    assert prompt.endswith(IM_START + "assistant\n<ifm|think_faster>\n")


def test_split_thinking():
    think, answer = split_thinking("بحسب\n</ifm|think_faster>\nفاضل 23", effort="low")
    assert think == "بحسب"
    assert answer == "فاضل 23"


class FakeBrain:
    """Stands in for a model: hands back prepared turns and records the prompts."""

    name = "fake"
    label = "fake brain"

    def __init__(self, turns):
        self.turns = list(turns)
        self.messages = []

    def reply(self, messages, max_tokens=320):
        self.messages.append([dict(message) for message in messages])
        return Reply(text=self.turns.pop(0), tokens=7, seconds=0.1)


def test_run_turn_calls_a_tool_then_answers():
    brain = FakeBrain(
        [
            '<tool>{"name": "calc", "arguments": {"expression": "35-12"}}</tool>',
            "فاضل معاك 23 جنيه.",
        ]
    )
    turn = run_turn(brain, "معايا ٣٥ جنيه وصرفت ١٢ جنيه. فاضل معايا كام؟")
    assert turn["tool_steps"][0]["result"] == "23"
    assert "23" in turn["answer"]
    assert turn["tokens"] == 14
    assert brain.messages[1][-1]["role"] == "user"
    assert "نتيجة الأداة calc" in brain.messages[1][-1]["content"]


def test_run_turn_stops_calling_tools_at_the_limit():
    brain = FakeBrain(['<tool>{"name": "now", "arguments": {}}</tool>'] * 3 + ["معلش مش عارف."])
    turn = run_turn(brain, "الساعة كام؟", max_steps=2)
    assert len(turn["tool_steps"]) == 2
    assert turn["answer"] == "معلش مش عارف."


def test_tool_cases_are_loadable_and_scoreable():
    cases = load_tool_cases()
    assert len(cases) == 4
    turn = {"tool_steps": [{"name": "calc", "arguments": {"expression": "35-12"}, "result": "23"}], "answer": "فاضل 23 جنيه"}
    row = score_tool_turn(cases[0], turn)
    assert row["passed"] == 3

    silent = {"tool_steps": [], "answer": "مش عارف"}
    assert score_tool_turn(cases[0], silent)["passed"] < 3


def test_tool_summary_counts_per_check():
    rows = [
        {"checks": {"tool_called": True, "argument_ok": True, "answer_ok": False}, "passed": 2, "total": 3},
        {"checks": {"tool_called": False, "argument_ok": True, "answer_ok": True}, "passed": 2, "total": 3},
    ]
    summary = summarize_tool(rows)
    assert summary["percent"] == 66.7
    assert summary["per_check"]["tool_called"] == 1


def test_render_without_thinking_closes_the_block_up_front():
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
    prompt = render(messages, effort="low", think=False)
    assert prompt.endswith(IM_START + "assistant\n<ifm|think_faster></ifm|think_faster>\n")
    assert "<ifm|think_faster>\n" not in prompt

    thinking, answer = split_thinking("</ifm|think_faster>\nفاضل 23 جنيه", effort="low", think=False)
    assert thinking == ""
    assert answer == "فاضل 23 جنيه"
