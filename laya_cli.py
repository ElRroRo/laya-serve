"""
laya_cli -- one-line typed decisions from any shell, for scripts and coding agents.

Run it, read stdout. It starts the Laya
service on 11436 if it is not already up, waits for the model to load, and
prints JSON.

    laya yesno   "Is `text` a complaint?" --text "..."
    laya choice  "What is `text` about?" --text "..." -o billing=... -o bug=...
    laya score   "How urgent is `text`?" --text "..." -l low -l mid -l high
    laya ask     --state @state.json --questions @questions.json
    laya batch   --input items.jsonl
    laya status

Every command takes `--text`, `--state` (a JSON object), or stdin.
Add `--quiet` for just the number.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.join(HERE, ".venv", "Scripts", "python.exe") if os.name == "nt" else os.path.join(HERE, ".venv", "bin", "python")
SERVE = os.path.join(HERE, "serve.py")
URL = os.environ.get("LAYA_URL", "http://127.0.0.1:11436")

# Measured on this machine: 56s warm disk cache, ~100s if another process is
# still holding the GPU. Do not lower this without re-measuring.
BOOT_TIMEOUT_S = int(os.environ.get("LAYA_BOOT_TIMEOUT", "180"))


def _get(path, timeout=3):
    with urllib.request.urlopen(f"{URL}{path}", timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _post(path, payload, timeout=120):
    req = urllib.request.Request(
        f"{URL}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def is_up():
    try:
        return bool(_get("/health").get("ready"))
    except Exception:
        return False


def ensure_running(verbose=True):
    """Start the service if it is not up, and block until the model is loaded."""
    if is_up():
        return True

    if not os.path.isfile(PY):
        print(f"laya: no venv at {PY}", file=sys.stderr)
        return False

    if verbose:
        print(f"laya: service not up, starting it (first load takes ~60s)...", file=sys.stderr)

    # Detached, so it outlives this CLI invocation and the next call is warm.
    flags = 0
    if os.name == "nt":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "DETACHED_PROCESS", 0)
    subprocess.Popen(
        [PY, SERVE],
        cwd=HERE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=flags,
        start_new_session=os.name != "nt",
    )

    deadline = time.time() + BOOT_TIMEOUT_S
    while time.time() < deadline:
        if is_up():
            if verbose:
                print("laya: ready.", file=sys.stderr)
            return True
        time.sleep(2)

    print(f"laya: did not become ready within {BOOT_TIMEOUT_S}s", file=sys.stderr)
    return False


def read_state(args) -> dict:
    """--state (JSON or @file), --text, or stdin."""
    if args.state:
        raw = args.state
        if raw.startswith("@"):
            with open(raw[1:], encoding="utf-8") as fh:
                raw = fh.read()
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            raise SystemExit("laya: --state must be a JSON object")
        return obj
    if args.text is not None:
        return {"text": args.text}
    if not sys.stdin.isatty():
        piped = sys.stdin.read().strip()
        if piped:
            return {"text": piped}
    raise SystemExit("laya: give me --text, --state, or something on stdin")


def read_json_arg(raw):
    if raw.startswith("@"):
        with open(raw[1:], encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(raw)


def run(state, questions, quiet_key=None, quiet=False):
    if not ensure_running():
        raise SystemExit(2)
    out = _post("/decide", {"state": state, "questions": questions})
    answers = out.get("answers", {})

    if quiet and quiet_key in answers:
        a = answers[quiet_key]
        for k in ("noul", "score", "choice"):
            if k in a:
                print(a[k])
                return
    print(json.dumps(out, indent=2))


def main():
    p = argparse.ArgumentParser(prog="laya", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--text", help="The text to decide about (becomes state key `text`)")
        sp.add_argument("--state", help="A JSON object, or @file.json, for multi-field state")
        sp.add_argument("--quiet", action="store_true", help="Print just the value")

    sp = sub.add_parser("yesno", help="Calibrated P(true) for a statement (Laya's strongest mode)")
    sp.add_argument("question", help="Backtick a state key, e.g. 'Does `text` ask for a refund?'")
    common(sp)

    sp = sub.add_parser("choice", help="Pick one labelled option, with a probability for each")
    sp.add_argument("question")
    sp.add_argument("-o", "--option", action="append", required=True, metavar="KEY=DESCRIPTION",
                    help="Repeatable. Keep the set under ~20 -- it degrades badly above that.")
    common(sp)

    sp = sub.add_parser("score", help="Expected level on an ordered rubric (Laya's WEAKEST mode)")
    sp.add_argument("question")
    sp.add_argument("-l", "--level", action="append", required=True,
                    help="Repeatable, in order from lowest to highest")
    common(sp)

    sp = sub.add_parser("ask", help="Full control: your own questions dict")
    sp.add_argument("--questions", required=True, help="JSON, or @file.json")
    common(sp)

    sp = sub.add_parser("batch", help="One JSON object per line: {state, questions, ref}")
    sp.add_argument("--input", required=True, help="Path to a .jsonl file, or - for stdin")

    sub.add_parser("status", help="Is the service up, on what device, how calibrated")
    sub.add_parser("up", help="Start the service and wait for it to be ready")

    args = p.parse_args()

    if args.cmd == "status":
        if not is_up():
            print(json.dumps({"ready": False, "hint": "run: laya up"}, indent=2))
            raise SystemExit(1)
        print(json.dumps(_get("/health"), indent=2))
        return

    if args.cmd == "up":
        raise SystemExit(0 if ensure_running() else 2)

    if args.cmd == "batch":
        if not ensure_running():
            raise SystemExit(2)
        stream = sys.stdin if args.input == "-" else open(args.input, encoding="utf-8")
        items = [json.loads(line) for line in stream if line.strip()]
        if args.input != "-":
            stream.close()
        # The service caps a batch; chunk rather than making the caller do it.
        cap = _get("/health").get("max_batch", 32)
        for i in range(0, len(items), cap):
            res = _post("/decide_batch", {"items": items[i:i + cap]}, timeout=600)
            for r in res["results"]:
                print(json.dumps(r))
        return

    state = read_state(args)

    if args.cmd == "yesno":
        run(state, {"answer": {"type": "noul", "instructions": args.question}},
            "answer", args.quiet)

    elif args.cmd == "choice":
        criteria = {}
        for opt in args.option:
            if "=" not in opt:
                raise SystemExit(f"laya: --option must be KEY=DESCRIPTION, got {opt!r}")
            k, v = opt.split("=", 1)
            criteria[k.strip()] = v.strip()
        run(state, {"answer": {"type": "choice", "instructions": args.question,
                               "criteria": criteria}}, "answer", args.quiet)

    elif args.cmd == "score":
        run(state, {"answer": {"type": "score", "instructions": args.question,
                               "criteria": args.level}}, "answer", args.quiet)

    elif args.cmd == "ask":
        run(state, read_json_arg(args.questions))


if __name__ == "__main__":
    try:
        main()
    except urllib.error.URLError as exc:
        print(f"laya: cannot reach {URL} ({exc})", file=sys.stderr)
        raise SystemExit(2)
