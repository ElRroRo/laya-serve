"""
laya-serve: Laya typed decisions over HTTP, port 11436 by default

One process, one GPU allocation, shared by every tool on the machine that needs
a typed decision: classify / score / yes-no in a single forward pass, with a
probability for every option and no generated text.

Why a service and not a library per tool: tools written in other languages
(Node, for example) can call it, and loading ModernBERT-large into each caller
would mean several copies of a 421M model on one small GPU, none of which could
batch against the others' work.

WHAT THIS IS NOT
----------------
Laya carries no financial world knowledge. The shipped checkpoints score near
chance (0.36) zero-shot on the typed-decisions benchmark; `laya-typed-decisions`
is the vendor's fine-tune and reaches 0.766 there, on general typed decisions,
not on SEC disclosure or federal dockets. Every score this service returns is
therefore a MODEL OPINION FROM AN UNVALIDATED-ON-OUR-DOMAIN CHECKPOINT until
a held-out set from your own data says otherwise.

Known constraints, from the model card:
  - context is 512 tokens (`laya`) / 1024 (`laya-typed-decisions`). Filing
    bodies do not fit and are not sent; see `truncate_state`.
  - `score` (ordinal) is the weakest mode. Prefer `noul` for anything that
    gates a decision.
  - >20 options degrades badly. Keep `choice` sets small.
  - Shipped calibration is overconfident (ECE 0.466 -> 0.081 only after
    temperature refitting on held-out data). `calibrated: false` is reported
    on every response until we fit our own temperatures.
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [laya-serve] %(levelname)s %(message)s",
)
log = logging.getLogger("laya-serve")

PORT = int(os.environ.get("LAYA_PORT", "11436"))
# Router keys, not HuggingFace repo names: "english", "multilingual",
# "typed-decisions". All three resolve to the convaiinnovations/laya repo at
# different revisions.
CHECKPOINT = os.environ.get("LAYA_CHECKPOINT", "typed-decisions")

# A fine-tuned checkpoint on disk (the shipped layout: encoder/, tokenizer/, model.safetensors,
# rl_agent_config.json), served in place of a Router key. Unset, nothing below changes. Kaiju runs its 8-K
# reader (kaiju-distill-1, on Hugging Face) this way, as a second instance on port 11437.
CHECKPOINT_DIR = os.environ.get("LAYA_CHECKPOINT_DIR")
if CHECKPOINT_DIR:
    CHECKPOINT = os.environ.get("LAYA_CHECKPOINT_NAME") or os.path.basename(os.path.normpath(CHECKPOINT_DIR))

# Token budget. Laya counts subword tokens; ~4 chars/token is the usual English
# ratio, and we leave headroom for the question text itself, which shares the
# same window as the state.
MAX_STATE_CHARS = int(os.environ.get("LAYA_MAX_STATE_CHARS", "2600"))

# Largest batch sent to the model in one forward pass.
MAX_BATCH = int(os.environ.get("LAYA_MAX_BATCH", "32"))

_state: dict[str, Any] = {
    "router": None,
    "device": "unknown",
    "checkpoint": CHECKPOINT,
    "loaded_at": None,
    "load_error": None,
    "calls": 0,
    "questions_answered": 0,
    "total_ms": 0.0,
}


def truncate_state(state: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """
    Fit a state dict into the model's context.

    Truncation is reported, never silent: a decision made on the first 2,600
    characters of a filing is a different claim from one made on the whole
    filing, and the caller needs to know which it got.
    """
    out: dict[str, Any] = {}
    budget = MAX_STATE_CHARS
    truncated = False

    # Short scalar fields first -- they are the identifying context (ticker,
    # items, headline) and must never be crowded out by a long body.
    items = sorted(state.items(), key=lambda kv: len(str(kv[1])))
    for key, value in items:
        text = value if isinstance(value, str) else str(value)
        if len(text) <= budget:
            out[key] = text
            budget -= len(text)
        else:
            out[key] = text[:budget] + " [...truncated]" if budget > 40 else ""
            truncated = True
            budget = 0

    return out, truncated


class _LocalAgent:
    """One checkpoint from disk behind Router.predict's interface: the same system_one payload, with a routing block
    naming the checkpoint, so _predict_one and /health read it as they read the Router."""

    def __init__(self, path: str, device: str):
        from laya.agent import Agent

        self.agent = Agent(path, device=device)
        if os.environ.get("LAYA_HALF") == "1" and device == "cuda":
            self.agent.model.half()                 # weights in fp16: ~0.8 GB less on a 6 GB card shared with 11436

    def predict(self, state, questions, model=None):
        result = self.agent.system_one(state, questions)
        result["routing"] = {"model": CHECKPOINT, "path": CHECKPOINT_DIR}
        return result


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        import torch
        from laya import Router

        device = "cuda" if torch.cuda.is_available() else "cpu"
        log.info("Loading checkpoint %s on %s ...", CHECKPOINT, device)
        t0 = time.time()

        # preload=True loads ALL THREE checkpoints -- measured at 4,687MB on
        # this 6GB card, 76% of the GPU, for two checkpoints we never ask for.
        # max_loaded=1 keeps exactly one resident.
        _state["router"] = _LocalAgent(CHECKPOINT_DIR, device) if CHECKPOINT_DIR else Router(preload=False, max_loaded=1)

        # Warm the one we actually use, so the first real request does not pay
        # the load. Measured: first call 1.6s, warm calls ~90ms.
        _state["router"].predict(
            {"text": "warmup"},
            {"ok": {"type": "noul", "instructions": "Is `text` a warmup string?"}},
            model=CHECKPOINT,
        )

        _state["device"] = device
        _state["loaded_at"] = time.time()
        log.info("Ready in %.1fs on %s (%s)", time.time() - t0, device, CHECKPOINT)
        if device == "cpu":
            log.warning("Running on CPU -- expect several times the stated GPU latency.")
    except Exception as exc:  # noqa: BLE001 - surfaced through /health
        _state["load_error"] = f"{type(exc).__name__}: {exc}"
        log.error("Model load FAILED: %s", _state["load_error"])
    yield
    _state["router"] = None


app = FastAPI(title="Laya Decision Service", lifespan=lifespan)


class DecideRequest(BaseModel):
    state: dict[str, Any]
    questions: dict[str, Any]
    ref: str | None = Field(default=None, description="Caller's id, echoed back")


class BatchRequest(BaseModel):
    items: list[DecideRequest]


@app.get("/health")
def health() -> dict[str, Any]:
    ready = _state["router"] is not None
    calls = _state["calls"] or 1
    return {
        "status": "ok" if ready else "unavailable",
        "ready": ready,
        "checkpoint": _state["checkpoint"],
        "device": _state["device"],
        "load_error": _state["load_error"],
        "max_state_chars": MAX_STATE_CHARS,
        "max_batch": MAX_BATCH,
        # Stated plainly so no caller mistakes these numbers for validated ones.
        "calibrated": False,
        "calibration_note": (
            ("Fine-tuned checkpoint %s, " % CHECKPOINT if CHECKPOINT_DIR else "Shipped checkpoint, ")
            + "no temperature refit on our domain. "
            "Probabilities are ordered but not trustworthy in absolute terms."
        ),
        "calls": _state["calls"],
        "questions_answered": _state["questions_answered"],
        "avg_ms_per_call": round(_state["total_ms"] / calls, 1),
    }


def _predict_one(req: DecideRequest) -> dict[str, Any]:
    router = _state["router"]
    if router is None:
        raise HTTPException(503, f"Model not loaded: {_state['load_error']}")

    state, truncated = truncate_state(req.state)
    t0 = time.perf_counter()
    # The checkpoint MUST be named explicitly. Router.predict auto-routes by
    # script, and for English text it picks the `english` checkpoint and
    # silently ignores the Router's `default=` -- so asking for
    # `typed-decisions` without this argument quietly gets you the base model.
    raw = router.predict(state, req.questions, model=CHECKPOINT)
    elapsed = (time.perf_counter() - t0) * 1000

    _state["calls"] += 1
    _state["questions_answered"] += len(req.questions)
    _state["total_ms"] += elapsed

    return {
        "ref": req.ref,
        "answers": raw.get("answers", raw),
        "meta": {
            "ms": round(elapsed, 1),
            "device": _state["device"],
            # What actually answered, read back from the model's own routing
            # block rather than assumed from config.
            "checkpoint": (raw.get("routing") or {}).get("model", _state["checkpoint"]),
            "input_tokens": (raw.get("usage") or {}).get("input_tokens"),
            "state_truncated": truncated,
            "calibrated": False,
        },
    }


@app.post("/decide")
def decide(req: DecideRequest) -> dict[str, Any]:
    return _predict_one(req)


@app.post("/decide_batch")
def decide_batch(req: BatchRequest) -> dict[str, Any]:
    """
    Sequential over the batch for now.

    The vendor reports 7.2ms/question batched against 32.8ms single, so there
    is a real 4x here, but it needs the underlying `laya.load()` tensor path
    rather than Router.predict(). Doing that properly means owning the
    tokenization, and that is a second slice -- this endpoint exists so the
    callers' code does not have to change when it lands.
    """
    if len(req.items) > MAX_BATCH:
        raise HTTPException(413, f"Batch of {len(req.items)} exceeds max {MAX_BATCH}")

    results = []
    for item in req.items:
        try:
            results.append(_predict_one(item))
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001 - one bad item must not sink the batch
            results.append({"ref": item.ref, "error": f"{type(exc).__name__}: {exc}"})
    return {"results": results, "count": len(results)}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
