"""Local-only inference using the same Qwen3 settings as the benchmark."""

import hashlib
import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from time import perf_counter

from pydantic import ValidationError

from groundwork.baselines.judge import check_reply
from groundwork.contract import (COPY_V1, ReplyError, SplitError, build_messages, parse_ids,
                                 reconstruct, split_sentences)
from groundwork.schemas import NoteInput

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models/Qwen3-1.7B"
ADAPTER = ROOT / "outputs/adapters/qwen3_200"
MAX_PROMPT = 512


# Release digests live with the application, outside the downloaded directories.
MODEL_FILES = {
    "config.json": "1ddb5b89ebc90dcb417a45c213d818577e65976454d29385c8f6140771d95197",
    "generation_config.json": "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2",
    "model.safetensors.index.json": "0d660e94b165eb912669a5249dff44b83188c4777a07ddb9611fb78d91b0578d",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "model-00001-of-00002.safetensors": "169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5",
    "model-00002-of-00002.safetensors": "912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5"
}
ADAPTER_FILES = {
    "adapters.safetensors": "87653b24a505b658de975c513dcdb39360f4b78c64a47db4836afd9968964e35",
    "adapter_config.json": "9b3895eb6d547e9f589a32b78b442482be13ed82e824f24ff6977a971251058b"
}


@dataclass(frozen=True)
class Release:
    adapter: Path        # adapter directory on the Mac
    remote: Path         # adapter directory in the Modal worker image
    files: dict          # pinned SHA-256 digests of every adapter file
    lora_layers: int     # LoRA projections the worker must attach


def verifiers():
    """Pinned verifier releases by contract. Read at call time so tests can patch paths.

    A contract without an entry fails closed. To enable ids-v2 after review, add:
    IDS_V2: Release(ROOT / "outputs/adapters/<dir>", Path("/opt/adapter-ids"), {<digests>}, 112)
    and download the same files to that remote path in modal_app.py.
    """
    return {COPY_V1: Release(ADAPTER, Path("/opt/adapter"), ADAPTER_FILES, 112)}


class CheckError(Exception):
    def __init__(self, message, code=422, stage=None):
        self.code = code
        self.stage = stage
        super().__init__(message)


def error_body(error):
    """JSON body for a CheckError. Only sentence-splitting failures name a stage."""
    return {"error": str(error), **({"stage": error.stage} if error.stage else {})}


def release(contract):
    entry = verifiers().get(contract)
    if entry is None or not {"adapters.safetensors", "adapter_config.json"} <= set(entry.files):
        raise CheckError("The selected verifier is not available. No verdict is available.", 503)
    return entry


def selected():
    """The contract named by GROUNDWORK_VERIFIER, or copy-v1. Unpinned choices fail closed."""
    contract = os.environ.get("GROUNDWORK_VERIFIER", COPY_V1)
    release(contract)
    return contract


def verify_files(directory, expected):
    """Only load the reviewed release, including tokenizer and configuration."""
    try:
        # HF downloads may include metadata. MLX discovers extra shards by glob.
        allowed = set(expected) | {".cache", ".gitattributes", "README.md", "LICENSE"}
        if any(p.name not in allowed for p in directory.iterdir()):
            raise ValueError
        for name, digest in expected.items():
            path = directory / name
            if path.is_symlink() or not path.is_file():
                raise ValueError
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError
    except (OSError, ValueError):
        raise CheckError("Model integrity check failed. Restore the pinned Qwen3 and adapter "
                         "files in clean directories before retrying.", 503) from None


@lru_cache(maxsize=1)
def load_local(contract=COPY_V1):
    adapter = release(contract)
    if not (MODEL / "config.json").is_file() or not (adapter.adapter / "adapters.safetensors").is_file():
        raise CheckError("Local Qwen3 weights or supervised adapter unavailable.", 503)
    verify_files(MODEL, MODEL_FILES)
    verify_files(adapter.adapter, adapter.files)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from mlx_lm import load

    model, tokenizer = load(str(MODEL), adapter_path=str(adapter.adapter), trust_remote_code=False,
                            tokenizer_config={"trust_remote_code": False})
    model.eval()
    model.freeze()
    return model, tokenizer


def prompt_tokens(tokenizer, contract, note):
    """Shared prompt with Qwen's /no_think switch, limited to the training length."""
    from groundwork.training.finetune import qwen_tokens

    messages = build_messages(contract, note.source, note.generated_note)
    prompt = qwen_tokens(tokenizer, messages, add_generation_prompt=True)
    if len(prompt) > MAX_PROMPT:
        raise CheckError("The prompt exceeds 512 tokens. Shorten the source or note.")
    return prompt


def infer(note, contract=COPY_V1):
    model, tokenizer = load_local(contract)
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_sampler

    prompt = prompt_tokens(tokenizer, contract, note)
    start = perf_counter()
    reply = generate(model, tokenizer, prompt=prompt, sampler=make_sampler(temp=0), max_tokens=512)
    return reply, perf_counter() - start


def validate(payload, contract):
    """Parse the request and, for ids-v2, split the draft before any model is involved."""
    try:
        note = NoteInput.model_validate_json(payload)
    except ValidationError:
        raise CheckError("Enter both a synthetic source and a generated note.") from None
    if contract == COPY_V1:
        return note, None
    try:
        return note, split_sentences(note.generated_note)
    except SplitError as error:
        raise CheckError(f"Groundwork could not split this draft into sentences: {error}",
                         stage="split") from None


def check(payload, *, predictor=None, contract=None):
    """Return a verdict, or raise CheckError. A predictor must match the contract it was loaded for."""
    contract = contract or selected()
    release(contract)
    note, sentences = validate(payload, contract)
    if predictor is None:
        predictor = infer if contract == COPY_V1 else lambda item: infer(item, contract)
    reply, seconds = predictor(note)
    if sentences is not None:
        try:
            labels = parse_ids(reply, len(sentences))
        except ReplyError:
            raise CheckError("The model returned an invalid response. No verdict is available.") from None
        return {"output": reconstruct(sentences, labels), "seconds": round(seconds, 3)}
    try:
        output = check_reply(note, reply)
    except (json.JSONDecodeError, ValidationError):
        raise CheckError("The model returned an invalid response. No verdict is available.") from None
    except ValueError:
        raise CheckError("The model missed, repeated or rewrote a claim. Review the note manually.") from None
    return {"output": output.model_dump(), "seconds": round(seconds, 3)}
