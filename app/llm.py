# app/llm.py
import requests
from typing import Optional

OLLAMA_URL = "http://localhost:11434/api/generate"
# change model name if you prefer a different one from `ollama list`
DEFAULT_MODEL = "llama3"

def generate_answer_with_ollama(prompt: str, model: str = DEFAULT_MODEL, temperature: float = 0.0, stream: bool = False) -> str:
    """
    Call Ollama local API /api/generate and return the generated text (non-streaming).
    """
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature
        }
    }

    resp = requests.post(OLLAMA_URL, json=payload, timeout=120)
    resp.raise_for_status()
    data = resp.json()

    # The response shape from Ollama varies by version, but 'response' is typical
    # If you get a different shape, print `data` to inspect and adapt.
    # Example returned object includes keys: model, created_at, response, done
    return data.get("response", "") or str(data)
