from types import SimpleNamespace

import pytest

from energy_insights import llm
from energy_insights.analysis import build_insight_payload, building_summary, detect_anomalies


@pytest.fixture
def payload(sample_df):
    return build_insight_payload(building_summary(sample_df), detect_anomalies(sample_df))


class FakeClient:
    """Stands in for the Anthropic client so tests never call a real API."""

    def __init__(self, reply: str):
        self.reply = reply
        self.calls = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=self.reply)])


def test_fallback_used_without_api_key(payload, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    text = llm.generate_summary(payload)
    assert "Offline summary" in text
    worst = max(payload["buildings"], key=lambda b: b["kwh_per_m2_annualised"])
    assert worst["building_id"] in text


def test_fallback_does_not_blame_24_7_sites_for_out_of_hours_use(payload, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    text = llm.generate_summary(payload)
    ooh_line = next(line for line in text.splitlines() if "Out-of-hours" in line)
    assert "hospital" not in ooh_line


def test_summary_sends_system_prompt_and_payload(payload):
    client = FakeClient("Briefing text")
    out = llm.generate_summary(payload, client=client)
    assert out == "Briefing text"
    call = client.calls[0]
    assert call["system"] == llm.SYSTEM_PROMPT
    assert payload["buildings"][0]["building_id"] in call["messages"][0]["content"]


def test_question_is_truncated_and_grounded(payload):
    client = FakeClient("Answer")
    llm.answer_question("x" * 2_000, payload, client=client)
    prompt = client.calls[0]["messages"][0]["content"]
    assert "x" * 500 in prompt and "x" * 501 not in prompt
    assert "DATA:" in prompt


def test_empty_question_does_not_call_model(payload):
    client = FakeClient("should not be used")
    assert llm.answer_question("  ", payload, client=client) == "Please type a question."
    assert client.calls == []


def test_grounding_check_flags_invented_numbers(payload):
    real = payload["buildings"][0]["kwh_per_m2_annualised"]
    response = f"Building intensity is {real} kWh/m2, and savings could reach 98765 kWh."
    suspicious = llm.check_numbers_grounded(response, payload)
    assert 98765 in suspicious
    assert round(real, 1) not in suspicious


def test_grounding_check_ignores_small_counts(payload):
    assert llm.check_numbers_grounded("Here are 3 findings and 2 next steps.", payload) == []
