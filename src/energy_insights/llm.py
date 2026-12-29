"""Generative AI layer: turn aggregated analysis results into plain-English insight.

Design choices (responsible AI):
- The model only ever receives aggregated statistics (see ``build_insight_payload``),
  never raw meter readings.
- The system prompt instructs the model to use only the numbers provided and to say
  when a question cannot be answered from them, which limits invented figures.
- ``check_numbers_grounded`` flags any number in the response that does not appear in
  the payload, so a human can review possible hallucinations.
- If no API key is configured, a deterministic rule-based summary is returned instead,
  so the app still works and can be tested offline.
"""

from __future__ import annotations

import json
import os
import re

DEFAULT_MODEL = os.getenv("ENERGY_INSIGHTS_MODEL", "claude-sonnet-5-5")

# Building types that operate around the clock, where high out-of-hours use is normal.
ALWAYS_OPEN_TYPES = {"hospital"}

SYSTEM_PROMPT = """You are an energy analyst helping building managers and engineers \
understand a portfolio's energy data.

Rules:
- Use ONLY the figures in the JSON data provided. Never invent numbers, buildings or causes.
- If the data cannot answer a question, say so plainly and suggest what data would help.
- Write for a non-technical audience: short paragraphs, plain English, no jargon.
- When suggesting causes (e.g. heating left on overnight), present them as possibilities to \
investigate, not facts.
- Remember 24/7 sites such as hospitals are expected to use most of their energy out of hours.
- Keep answers under 250 words unless asked for more."""

SUMMARY_REQUEST = """Using the data below, write a short briefing for a facilities manager with:
1. Three key findings, each backed by a specific figure.
2. The building that most needs attention and why.
3. Two practical next steps.

DATA:
{payload}"""

QUESTION_REQUEST = """Answer the question using only the data below.

QUESTION: {question}

DATA:
{payload}"""


def has_api_key() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY"))


def _call_model(user_prompt: str, client=None, model: str = DEFAULT_MODEL, max_tokens: int = 600) -> str:
    if client is None:
        import anthropic  # imported lazily so the offline path needs no SDK

        client = anthropic.Anthropic()
    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
    )
    return "".join(block.text for block in response.content if getattr(block, "type", "") == "text").strip()


def generate_summary(payload: dict, client=None, model: str = DEFAULT_MODEL) -> str:
    """Return an AI-written briefing, or a rule-based one when no API key/client is available."""
    if client is None and not has_api_key():
        return fallback_summary(payload)
    prompt = SUMMARY_REQUEST.format(payload=json.dumps(payload, indent=2))
    return _call_model(prompt, client=client, model=model)


def answer_question(question: str, payload: dict, client=None, model: str = DEFAULT_MODEL) -> str:
    """Answer a stakeholder question grounded only on the aggregated payload."""
    question = (question or "").strip()
    if not question:
        return "Please type a question."
    if client is None and not has_api_key():
        return (
            "AI answers need an API key (set ANTHROPIC_API_KEY). "
            "The offline summary above covers the main findings."
        )
    prompt = QUESTION_REQUEST.format(question=question[:500], payload=json.dumps(payload, indent=2))
    return _call_model(prompt, client=client, model=model, max_tokens=400)


def fallback_summary(payload: dict) -> str:
    """Deterministic, template-based summary used when no language model is available."""
    buildings = payload["buildings"]
    if not buildings:
        return "No buildings to summarise."

    worst_eui = max(buildings, key=lambda b: b["kwh_per_m2_annualised"])
    worst_anom = max(buildings, key=lambda b: b["anomaly_excess_kwh"])
    # 24/7 sites (e.g. hospitals) are expected to use energy out of hours, so exclude them.
    day_sites = [b for b in buildings if b["building_type"] not in ALWAYS_OPEN_TYPES]
    port = payload["portfolio"]

    lines = [
        f"**Offline summary** ({payload['period']['start']} to {payload['period']['end']}, "
        f"{port['buildings']} buildings)",
        "",
        f"- **Highest intensity:** {worst_eui['building_id']} ({worst_eui['building_type']}) uses "
        f"{worst_eui['kwh_per_m2_annualised']} kWh/m² a year (annualised).",
    ]
    if day_sites:
        worst_ooh = max(day_sites, key=lambda b: b["out_of_hours_share_pct"])
        lines.append(
            f"- **Out-of-hours use:** {worst_ooh['building_id']} ({worst_ooh['building_type']}) uses "
            f"{worst_ooh['out_of_hours_share_pct']}% of its energy outside working hours. "
            "Worth checking heating and ventilation schedules."
        )
    lines += [
        f"- **Unusual spikes:** {port['total_anomaly_hours']} anomalous hours across the portfolio, "
        f"adding about {port['total_anomaly_excess_kwh']:,.0f} kWh. {worst_anom['building_id']} "
        f"contributed the most ({worst_anom['anomaly_excess_kwh']:,.0f} kWh).",
    ]
    if "forecast_evaluation" in payload:
        fe = payload["forecast_evaluation"]
        lines.append(
            f"- **Forecast accuracy:** over the last {fe['test_days']} days the model was within "
            f"{fe['mae_pct_of_mean']}% of actual hourly use on average."
        )
    lines += ["", "_Set ANTHROPIC_API_KEY to get an AI-written briefing and ask follow-up questions._"]
    return "\n".join(lines)


_NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")


def _numbers_in(text: str) -> set[float]:
    found = set()
    for match in _NUMBER.findall(text):
        try:
            found.add(round(float(match.replace(",", "")), 1))
        except ValueError:
            continue
    return found


def check_numbers_grounded(response: str, payload: dict, ignore_below: float = 10) -> list[float]:
    """Return numbers in the response that do not appear in the payload.

    Small numbers (counts like "three findings", list numbering) are ignored. This is a
    simple guardrail, not proof of accuracy: it highlights figures a human should check.
    """
    allowed = _numbers_in(json.dumps(payload))
    allowed |= {round(a * 100, 1) for a in allowed}  # allow fractions shown as percentages
    suspicious = []
    for n in sorted(_numbers_in(response)):
        if abs(n) < ignore_below:
            continue
        if not any(abs(n - a) <= max(0.6, abs(a) * 0.01) for a in allowed):
            suspicious.append(n)
    return suspicious
