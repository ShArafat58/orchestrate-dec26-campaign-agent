"""List the model names your keys can call, so LLM_CHAIN uses names that exist.

Usage (from the repository root):
    python code/list_models.py
Reads code/.env. Prints only model names, never keys.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from agent.llm import load_dotenv  # noqa: E402

UA = {"user-agent": "orchestrate-campaign-agent/1.0 (+python)", "accept": "application/json"}


def get(url: str, headers: dict[str, str]) -> dict:
    req = urllib.request.Request(url, headers={**UA, **headers})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> None:
    load_dotenv(HERE.parent / ".env")
    load_dotenv(HERE / ".env")
    key = os.environ.get("GEMINI_API_KEY")
    if key:
        names, token = [], ""
        while True:
            data = get("https://generativelanguage.googleapis.com/v1beta/models?pageSize=200"
                       + (f"&pageToken={token}" if token else ""), {"x-goog-api-key": key})
            for m in data.get("models", []):
                if "generateContent" in m.get("supportedGenerationMethods", []):
                    names.append(m["name"].removeprefix("models/"))
            token = data.get("nextPageToken", "")
            if not token:
                break
        print("Gemini / Gemma models that support generateContent:")
        for n in sorted(names):
            print("  gemini:" + n)
    key = os.environ.get("GROQ_API_KEY")
    if key:
        data = get("https://api.groq.com/openai/v1/models", {"authorization": f"Bearer {key}"})
        print("Groq models:")
        for m in sorted(x["id"] for x in data.get("data", [])):
            print("  groq:" + m)


if __name__ == "__main__":
    main()
