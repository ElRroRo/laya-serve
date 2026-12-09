# laya-serve

A small HTTP service and command-line tool for [Laya](https://huggingface.co/convaiinnovations/laya), a decision
model that answers typed questions about text and returns a probability for every answer. Laya does not generate
text. It takes a state (one text, or a few named fields) and one or more questions, and answers all of them in a
single forward pass.

```
POST /decide        { state, questions, ref }  -> { answers, meta }
POST /decide_batch  { items: [...] }           -> { results, count }
GET  /health
```

One process holds the model on the GPU and every tool on the machine shares it, whatever language it is written in.

## Install and run

Python 3.12. With [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt     # Windows: .venv\Scripts\python.exe
.venv/bin/python serve.py                                         # listens on 127.0.0.1:11436
```

The first start downloads Laya from Hugging Face. Loading takes about a minute; `GET /health` says `ready` when it is
done.

## The command-line tool

`laya` (and `laya.cmd` on Windows) wraps the HTTP API. It starts the service on first use and waits for it, so no
virtual environment has to be activated and no JSON has to be written by hand.

```bash
laya yesno  'Does `text` report a bug?' --text "the export button does nothing" --quiet
laya choice 'What does `text` want?'    --text "charged twice"  -o refund=... -o bug=...
laya score  'How urgent is `text`?'     --text "..."            -l low -l mid -l high
laya ask    --state @state.json --questions @questions.json
laya batch  --input items.jsonl        # {state, questions, ref} per line
laya status | laya up
```

`--state` takes a JSON object for states with several fields; backticked names in a question refer to its keys. All
questions in one call are answered in a single forward pass, so asking five costs little more than asking one.

Cold start is about 60 seconds. Run `laya up` before a batch.

## Settings

| Variable | Default | What it does |
|---|---|---|
| `LAYA_PORT` | `11436` | Port to listen on (always on 127.0.0.1) |
| `LAYA_CHECKPOINT` | `typed-decisions` | Which of Laya's published checkpoints to load |
| `LAYA_CHECKPOINT_DIR` | unset | Serve a fine-tuned checkpoint from a folder instead (`encoder/`, `tokenizer/`, `model.safetensors`, `rl_agent_config.json`) |
| `LAYA_CHECKPOINT_NAME` | the folder's name | The name `/health` and every answer report for that checkpoint |
| `LAYA_HALF` | unset | `1` keeps the weights in fp16 on a GPU (about 0.8 GB less) |
| `LAYA_MAX_STATE_CHARS` | `2600` | Text longer than this is cut before it reaches the model |
| `LAYA_MAX_BATCH` | `32` | Largest batch `/decide_batch` accepts |
| `LAYA_URL` | `http://127.0.0.1:11436` | Where the command-line tool looks for the service |

A retrained checkpoint should get a new folder name (or a new `LAYA_CHECKPOINT_NAME`): callers that keep scores
under the checkpoint's name would otherwise treat old scores as current.

## What it is

| | |
|---|---|
| Model | `convaiinnovations/laya`, ModernBERT-large, 421M parameters, Apache-2.0 |
| Default checkpoint | `typed-decisions` (the makers' fine-tune) |
| GPU memory | about 2.6 GB resident (fp32) |
| Latency | about 90 ms for 3-4 questions once warm, on an RTX 3060 Laptop GPU |
| Context | 512 tokens (`english`) / 1024 (`typed-decisions`) |
| Question types | `choice`, `score` (ordinal), `noul` (probability that a statement is true) |

## Three things that will bite you

**1. `Router.predict()` ignores the Router's `default=`.** It routes by Unicode script, and English text always lands
on the `english` checkpoint. Asking for `typed-decisions` without passing `model="typed-decisions"` to *every*
`predict()` call silently gets you the base model. This service always passes it.

**2. `preload=True` loads all three checkpoints, about 4.7 GB.** That is most of a 6 GB card for two checkpoints
nothing asks for. This service uses `preload=False, max_loaded=1` (about 2.6 GB).

**3. The question key is `instructions`, not `statement`,** and backticked names inside it refer to keys of the
state. Answer shapes are:

```
choice -> { choice: "<key>", probabilities: {key: p}, confidence }
noul   -> { noul: <p_true>, confidence }
score  -> { score: <float>, legend: {"0": label}, probabilities, confidence }
```

`confidence` is **not** the probability of the chosen answer. For a `noul` it is the distance from a coin flip, so
`noul: 0.466` reports `confidence: 0.534`.

## Rank with it; check before you threshold

The published checkpoints are not calibrated on any particular field. We measured `typed-decisions` on 55 real SEC
8-K filings against a large language model's materiality scores: the rank correlation was 0.09, which is noise.
On clear cases at matched length it did order correctly (a Chapter 11 filing 0.65, a restatement 0.57, a
shareholder-meeting vote 0.41, an investor deck 0.39), but the absolute levels were far from what a calibrated
model would give.

So: use its probabilities to order items, check any cut-off against labelled examples from your own data before
relying on it, and keep an explicit rule underneath anything that must never be missed.

A fine-tune on your own questions changes this. [kaiju-distill-1](https://huggingface.co/RoRoJon/kaiju-distill-1)
is Laya fine-tuned on a larger model's answers to one question about 8-K filings, and it ranks those filings far
better than the published checkpoint (its model card has the tests). It loads with `LAYA_CHECKPOINT_DIR`.

## What it cannot do

No text generation: summaries, extraction and explanations stay with a language model. Laya decides which items
deserve that model's attention; it does not replace it.

## Licence

MIT, see [LICENSE](LICENSE). Laya itself is Apache-2.0 and is downloaded from Hugging Face, not included here.
