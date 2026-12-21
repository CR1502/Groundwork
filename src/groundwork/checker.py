"""Local-only inference using the same Qwen3 settings as the benchmark."""

import json
import os
from functools import lru_cache
from pathlib import Path
from time import perf_counter

from pydantic import ValidationError

from groundwork.baselines.judge import check_reply
from groundwork.schemas import NoteInput
from groundwork.training.prepare import INSTRUCTIONS

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models/Qwen3-1.7B"
ADAPTER = ROOT / "outputs/adapters/qwen3_200"


class CheckError(Exception):
    def __init__(self, message, code=422):
        self.code = code
        super().__init__(message)


@lru_cache(maxsize=1)
def load_local():
    if not (MODEL / "config.json").is_file() or not (ADAPTER / "adapters.safetensors").is_file():
        raise CheckError("Local Qwen3 weights or supervised adapter unavailable.", 503)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from mlx_lm import load

    model, tokenizer = load(str(MODEL), adapter_path=str(ADAPTER))
    model.eval()
    model.freeze()
    return model, tokenizer


def infer(note):
    model, tokenizer = load_local()
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_sampler
    from groundwork.training.finetune import qwen_tokens

    messages = [
        {"role": "system", "content": INSTRUCTIONS},
        {"role": "user", "content": f"Source: {note.source}\nGenerated note: {note.generated_note}"},
    ]
    prompt = qwen_tokens(tokenizer, messages, add_generation_prompt=True)
    if len(prompt) > 512:
        raise CheckError("The prompt exceeds 512 tokens. Shorten the source or note.")
    start = perf_counter()
    reply = generate(model, tokenizer, prompt=prompt, sampler=make_sampler(temp=0), max_tokens=512)
    return reply, perf_counter() - start


def check(payload):
    try:
        note = NoteInput.model_validate_json(payload)
    except ValidationError:
        raise CheckError("Enter both a synthetic source and a generated note.") from None
    reply, seconds = infer(note)
    try:
        output = check_reply(note, reply)
    except (json.JSONDecodeError, ValidationError):
        raise CheckError("The model returned an invalid response. No verdict is available.") from None
    except ValueError:
        raise CheckError("The model missed, repeated or rewrote a claim. Review the note manually.") from None
    return {"output": output.model_dump(), "seconds": round(seconds, 3)}
