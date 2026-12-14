"""Send structured requests to Ollama on this Mac."""

import json
from urllib.request import Request, urlopen

from groundwork.schemas import NoteOutput


def chat_request(model: str, prompt: str) -> dict:
    if "qwen3" in model.lower():
        prompt += "\n/no_think"
    return {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": False,
        "format": NoteOutput.model_json_schema(),
        "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 512},
    }


def chat(payload: dict) -> str:
    request = Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=180) as response:
        return json.load(response)["message"]["content"]
