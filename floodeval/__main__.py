"""Command line entry point.

    python -m floodeval selftest                      offline end-to-end check (no API, no GEE)
    python -m floodeval run   --plan config/pilot.json --models config/models.json
    python -m floodeval grade --run runs/pilot_L1
    python -m floodeval check-l1-code path/to/solution.py   grade one program on L1 (public + hidden)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

from floodeval.tasks import ROOT


def load_dotenv(path: Path = ROOT / ".env") -> None:
    """Minimal .env loader (KEY=VALUE lines). Existing environment variables win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def cmd_run(args) -> int:
    from floodeval.llm import load_models
    from floodeval.runner import run_plan

    load_dotenv()
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    run_dir = run_plan(plan, load_models(args.models))
    print(f"Run directory: {run_dir}\nNext: python -m floodeval grade --run {run_dir}")
    return 0


def cmd_grade(args) -> int:
    from floodeval.grade import grade_run

    out = grade_run(Path(args.run), python=args.python)
    print(f"Summary written to {out}")
    return 0


def cmd_check_l1_code(args) -> int:
    from floodeval import l1
    from floodeval.tasks import load_task

    code = Path(args.path).read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        public = l1.public_check(load_task("L1_kittler"), code, Path(tmp) / "v")
        hidden = l1.hidden_grade("L1_kittler", code, Path(tmp) / "v")
    print(public.feedback)
    print(f"Hidden: {hidden['algorithmic_passed']}/{hidden['algorithmic_total']} algorithmic, "
          f"{hidden['invalid_input_passed']}/{hidden['invalid_input_total']} invalid-input; "
          f"strict success = {hidden['strict_success']}")
    for row in hidden["fixtures"]:
        if not row["passed"]:
            print(f"  FAIL {row['name']}: {'; '.join(row['problems'])}")
    return 0 if hidden["strict_success"] else 1


def cmd_ping(args) -> int:
    """Connectivity check: one tiny call per model, plus an OpenRouter model list. No secrets printed."""
    import urllib.request

    from floodeval.llm import LLMClient, LLMError, load_models
    from floodeval.records import now_iso, write_json

    load_dotenv()
    report = {"at": now_iso(), "models": {}, "openrouter_matches": []}
    for model_id, spec in load_models(args.models).items():
        try:
            r = LLMClient(spec).generate("Reply with the single word OK.", "ping")
            report["models"][model_id] = {"ok": True, "provider": spec.provider, "model": spec.model,
                                          "returned_model": r.returned_model, "text": r.text[:50],
                                          "input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
                                          "latency_s": round(r.latency_s, 2)}
        except (LLMError, ValueError) as error:
            report["models"][model_id] = {"ok": False, "provider": spec.provider, "model": spec.model,
                                          "error": str(error)[:500]}
    try:
        with urllib.request.urlopen("https://openrouter.ai/api/v1/models", timeout=60) as response:
            listing = json.loads(response.read().decode("utf-8"))["data"]
        words = [w.lower() for w in args.find.split(",") if w]
        report["openrouter_matches"] = sorted(
            {m["id"]: m.get("context_length") for m in listing
             if any(w in m["id"].lower() for w in words)}.items())
    except Exception as error:  # listing is informational only
        report["openrouter_list_error"] = str(error)[:300]
    out = ROOT / "runs" / "_ping" / "ping.json"
    write_json(out, report)
    for model_id, row in report["models"].items():
        print(model_id, "OK" if row["ok"] else "FAILED", row.get("returned_model") or row.get("error", ""))
    print(f"OpenRouter matches: {len(report['openrouter_matches'])}; report: {out}")
    return 0 if all(r["ok"] for r in report["models"].values()) else 1


def cmd_pin_openrouter(args) -> int:
    """Amendment A4: pin an OpenRouter model to one upstream provider by a fixed rule.

    Rule: walk OpenRouter's endpoint list in its listed order; keep endpoints whose quantization is
    not fp4/fp8/mxfp4, whose max_completion_tokens >= the model's max_output_tokens and that support
    the `reasoning` parameter; send one tiny pinned request to each and choose the first that is
    accepted under the account's data policy. Every candidate and the reason it was skipped are logged.
    """
    import urllib.request

    from floodeval.llm import LLMClient, LLMError, ModelSpec
    from floodeval.records import now_iso, write_json

    load_dotenv()
    data = json.loads(Path(args.models).read_text(encoding="utf-8"))
    spec = next(m for m in data["models"] if m["id"] == args.model_id)
    slug = spec["model"]
    with urllib.request.urlopen(f"https://openrouter.ai/api/v1/models/{slug}/endpoints", timeout=60) as r:
        listing = json.loads(r.read().decode("utf-8"))
    endpoints = (listing.get("data") or {}).get("endpoints") or []
    log, chosen = [], None
    for e in endpoints:
        name, quant = e.get("provider_name"), (e.get("quantization") or "unknown").lower()
        row = {"provider_name": name, "tag": e.get("tag"), "quantization": quant,
               "max_completion_tokens": e.get("max_completion_tokens")}
        params = e.get("supported_parameters") or []
        if quant in ("fp4", "fp8", "mxfp4", "int4", "int8"):
            row["skipped"] = "quantized"
        elif (e.get("max_completion_tokens") or 0) < spec["max_output_tokens"]:
            row["skipped"] = "max_completion_tokens below cap"
        elif params and "reasoning" not in params:
            row["skipped"] = "no reasoning parameter"
        elif chosen is None:
            trial = dict(spec, extra_body={"provider": {"order": [name], "allow_fallbacks": False}})
            try:
                resp = LLMClient(ModelSpec.from_dict(trial), max_transient_retries=0).generate(
                    "Reply with the single word OK.", "ping")
                row["probe"] = {"ok": True, "upstream_provider": resp.upstream_provider}
                chosen = row
            except LLMError as error:
                row["probe"] = {"ok": False, "error": str(error)[:300]}
        log.append(row)
        print(row, flush=True)
    write_json(ROOT / "runs" / "_ping" / f"openrouter_pin_{args.model_id}.json",
               {"at": now_iso(), "model": slug, "rule": cmd_pin_openrouter.__doc__, "candidates": log, "chosen": chosen})
    if chosen is None:
        print("No provider satisfied the rule; amend before running.")
        return 1
    spec["extra_body"] = {"provider": {"order": [chosen["provider_name"]], "allow_fallbacks": False}}
    Path(args.out).write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Pinned {args.model_id} to provider {chosen['provider_name']}; wrote {args.out}")
    return 0


def cmd_selftest(args) -> int:
    from floodeval.selftest import run_selftest

    keep = Path(args.keep) if args.keep else None
    return run_selftest(keep_dir=keep)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="floodeval")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", help="run a plan against real model APIs")
    p.add_argument("--plan", required=True)
    p.add_argument("--models", required=True)
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("grade", help="hidden grading of a finished run")
    p.add_argument("--run", required=True)
    p.add_argument("--python", default=None, help="interpreter used to run generated code")
    p.set_defaults(func=cmd_grade)
    p = sub.add_parser("check-l1-code", help="grade a single L1 program")
    p.add_argument("path")
    p.set_defaults(func=cmd_check_l1_code)
    p = sub.add_parser("ping", help="check API connectivity for every registered model")
    p.add_argument("--models", required=True)
    p.add_argument("--find", default="deepseek,qwen,kimi,glm,llama,gpt-oss")
    p.set_defaults(func=cmd_ping)
    p = sub.add_parser("pin-openrouter", help="A4: pin an OpenRouter model to its author's provider")
    p.add_argument("--models", required=True)
    p.add_argument("--model-id", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_pin_openrouter)
    p = sub.add_parser("selftest", help="offline end-to-end check with a mock model")
    p.add_argument("--keep", default=None, help="directory to keep the selftest run")
    p.set_defaults(func=cmd_selftest)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
