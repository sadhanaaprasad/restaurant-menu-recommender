"""
All Groq API calls live here. Prompts are loaded from the prompts/ folder.
The API key is read from Streamlit secrets or a .env file - never written in code.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

PROMPTS_DIR = Path(__file__).parent / "prompts"
DEFAULT_MODEL = "openai/gpt-oss-120b"


class AIError(RuntimeError):
    """Any problem with the AI call or its answer. The message is shown in the UI."""


def get_setting(name: str, default: str | None = None) -> str | None:
    """Streamlit secrets first (for the deployed app), then environment / .env (for local runs)."""
    try:
        import streamlit as st
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass  # no secrets file locally - that's fine
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    return os.getenv(name, default)


def load_prompt(name: str) -> str:
    path = PROMPTS_DIR / f"{name}.txt"
    if not path.exists():
        raise AIError(f"Prompt file missing: prompts/{name}.txt")
    return path.read_text(encoding="utf-8")


def fill(template: str, **values) -> str:
    for k, v in values.items():
        template = template.replace("{{" + k + "}}", str(v))
    return template


class GroqLLM:
    def __init__(self, api_key: str | None = None, model: str | None = None):
        self.api_key = api_key or get_setting("GROQ_API_KEY")
        self.model = model or get_setting("GROQ_MODEL", DEFAULT_MODEL)
        if not self.api_key:
            raise AIError("GROQ_API_KEY is missing. Add it to .streamlit/secrets.toml (or .env) - see README.")
        try:
            from groq import Groq
        except ImportError:
            raise AIError("The 'groq' package is not installed. Run: pip install -r requirements.txt")
        self.client = Groq(api_key=self.api_key, timeout=40, max_retries=2)

    def json_chat(self, system: str, user: str) -> dict:
        """Ask for a JSON object. Retries once on rate limits; always returns a dict or raises AIError."""
        import groq
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        last_error = None
        for attempt in range(3):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model, messages=messages, temperature=0.2,
                    max_tokens=2000, response_format={"type": "json_object"},
                    extra_body={"reasoning_effort": "low"} if "gpt-oss" in self.model else None,
                )
                return parse_json(resp.choices[0].message.content or "")
            except groq.AuthenticationError:
                raise AIError("Groq rejected the API key. Check GROQ_API_KEY in your secrets.")
            except groq.RateLimitError:
                last_error = AIError("Groq rate limit reached. Wait a minute and try again.")
                time.sleep(20)
            except groq.APIConnectionError:
                last_error = AIError("Could not connect to Groq. Check your internet connection.")
            except groq.BadRequestError as e:
                msg = str(e)
                if "model" in msg.lower() and ("not found" in msg.lower() or "decommissioned" in msg.lower()):
                    raise AIError(f"Model '{self.model}' is not available on Groq any more. Set GROQ_MODEL to a current model.")
                if "json" in msg.lower():  # model failed to produce valid JSON in JSON mode
                    last_error = AIError("The AI did not return valid JSON. Please try again.")
                    continue
                raise AIError(f"Groq rejected the request: {msg[:200]}")
            except groq.APIError as e:
                last_error = AIError(f"Groq API error: {str(e)[:200]}")
        raise last_error or AIError("Unknown AI error.")


def parse_json(text: str) -> dict:
    """Parses the AI reply. Tolerates ```json fences or text around the object."""
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    start, end = t.find("{"), t.rfind("}")
    if start == -1 or end == -1:
        raise AIError("The AI's answer was not valid JSON.")
    try:
        data = json.loads(t[start:end + 1])
    except json.JSONDecodeError:
        raise AIError("The AI's answer was not valid JSON.")
    if not isinstance(data, dict):
        raise AIError("The AI's answer was not a JSON object.")
    return data


# ---------------------------------------------------------------------------------------
# The two AI steps
# ---------------------------------------------------------------------------------------
def extract_preferences(llm, text: str, cuisines: list[str], version: str = "v2") -> dict:
    """AI step 1: free text -> preferences JSON."""
    system = load_prompt(f"extract_preferences_{version}")
    user = fill("Menu cuisines: {{CUISINES}}\nCustomer request: \"\"\"{{TEXT}}\"\"\"",
                CUISINES=", ".join(cuisines), TEXT=text.strip()[:600])
    return llm.json_chat(system, user)


def recommend(llm, text: str, prefs: dict, candidates_csv: str) -> dict:
    """AI step 2: pick 3 dishes + a combo from the ALREADY FILTERED candidate rows only."""
    system = load_prompt("recommend")
    user = fill(load_prompt("recommend_user"),
                REQUEST=text.strip()[:600], PREFS=json.dumps(prefs, ensure_ascii=False), CANDIDATES=candidates_csv,
                BUDGET=("no limit" if prefs.get("max_budget") is None else f"₹{prefs['max_budget']:.0f}"))
    return llm.json_chat(system, user)
