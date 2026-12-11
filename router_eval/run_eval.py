#!/usr/bin/env python3
"""Measure a routing decision model against labelled cases. Stdlib only."""

from __future__ import annotations

import __future__

import argparse
import ast
import importlib.util
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
BACKEND = HERE.parent / "backend"

def _load_systemone():
    """The gateway's request/answer handling (stdlib only), so the eval measures what it runs."""
    spec = importlib.util.spec_from_file_location("systemone", BACKEND / "router" / "systemone.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


systemone = _load_systemone()
ROUTES, CONTEXT_LIMIT = systemone.ROUTES, systemone.CONTEXT_LIMIT


def from_repo(relpath: str, name: str, **namespace):
    """Load one function/constant from backend source without importing its dependencies."""
    tree = ast.parse((BACKEND / relpath).read_text(encoding="utf-8"))
    for node in tree.body:
        targets = getattr(node, "targets", [])
        if getattr(node, "name", None) == name or any(getattr(t, "id", None) == name for t in targets):
            code = compile(ast.Module(body=[node], type_ignores=[]), relpath, "exec",
                           flags=__future__.annotations.compiler_flag)
            namespace.update(re=re, json=json)
            exec(code, namespace)
            return namespace[name]
    raise SystemExit(f"{name} not found in {BACKEND / relpath}")


class Failure(Exception):
    def __init__(self, kind: str, detail: str, raw: str = ""):
        super().__init__(detail)
        self.kind, self.detail, self.raw = kind, detail, raw


def post_json(url: str, body: dict, key: str | None, timeout: float) -> dict:
    headers = {"Content-Type": "application/json", "User-Agent": "router-eval"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(url, json.dumps(body).encode(), headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            text = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        raise Failure("request", f"HTTP {exc.code}: {exc.read()[:300].decode(errors='replace')}")
    except Exception as exc:
        raise Failure("request", f"{type(exc).__name__}: {exc}")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        raise Failure("unparseable", "response body is not JSON", text)
    if not isinstance(data, dict):
        raise Failure("unparseable", "response body is not a JSON object", text)
    return data


def full_url(url: str, suffix: str, bases: tuple[str, ...]) -> str:
    url = url.rstrip("/")
    return url + suffix[len(urlsplit(url).path):] if urlsplit(url).path in bases else url


def make_backend(args):
    key = None
    if args.api_key_env:
        key = os.environ.get(args.api_key_env)
        if not key:
            raise SystemExit(f"env var {args.api_key_env} is empty or unset")
    if args.backend != "heuristic" and not args.url:
        raise SystemExit(f"--url is required for --backend {args.backend}")

    if args.backend == "heuristic":
        route_fn = from_repo("router/kev_router.py", "_heuristic_route", KevDecision=SimpleNamespace)

        def call(prompt, context):
            # The gateway passes the untruncated context to the heuristic.
            decision = vars(route_fn(prompt, context))
            return decision, json.dumps(decision)

    elif args.backend == "systemone":
        url = args.url.rstrip("/")
        if urlsplit(url).path in ("", "/v1"):
            url = url.removesuffix("/v1") + "/v1/systemone"

        try:
            questions = systemone.load_questions(args.strategy, args.questions)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise SystemExit(f"bad questions file {args.questions}: {type(exc).__name__}: {exc}")

        def call(prompt, context):
            body = systemone.build_request(prompt, context, questions, args.model or "kev-latest")
            body.update(args.extra_body)
            data = post_json(url, body, key, args.timeout)
            try:
                return systemone.read_answers(data, args.strategy), json.dumps(data)
            except ValueError as exc:
                raise Failure("unparseable", str(exc), json.dumps(data))

    else:  # openai
        if not args.model:
            raise SystemExit("--model is required for --backend openai")
        url = args.url.rstrip("/")
        if not url.endswith("/chat/completions"):
            url += "/chat/completions" if urlsplit(url).path else "/v1/chat/completions"
        if args.system_prompt == "gateway":
            system = from_repo("router/kev_router.py", "KEV_FALLBACK_SYSTEM_PROMPT")
        else:
            path = Path(args.system_prompt)
            if not path.is_file():
                raise SystemExit(f"system prompt not found: {path} (or use --system-prompt gateway)")
            system = path.read_text(encoding="utf-8")
        parse = from_repo("engines/local_client.py", "parse_llm_json", Any=object)

        def call(prompt, context):
            user = f"USER PROMPT:\n{prompt}"
            if context:
                user += f"\n\nRETRIEVED LOCAL CONTEXT (truncated):\n{context[:CONTEXT_LIMIT]}"
            body = {"model": args.model, "temperature": 0.0, "max_tokens": args.max_tokens, "stream": False,
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
            if not args.no_json_mode:
                body["response_format"] = {"type": "json_object"}
            body.update(args.extra_body)
            body = {k: v for k, v in body.items() if v is not None}
            data = post_json(url, body, key, args.timeout)
            try:
                content = data["choices"][0]["message"]["content"] or ""
            except (KeyError, IndexError, TypeError):
                raise Failure("unparseable", "no choices[0].message.content", json.dumps(data))
            parsed = parse(content)
            if parsed is None:
                raise Failure("unparseable", "reply is not a JSON object", content)
            return parsed, content

    return call


def evaluate(call, case: dict) -> dict:
    row = {"id": case["id"], "category": case.get("category", "?"), "expected_route": case.get("expected_route"),
           "route": None, "error": None, "error_detail": None, "raw": ""}
    start = time.perf_counter()
    try:
        decision, row["raw"] = call(case["prompt"], case.get("context") or "")
        route = str(decision.get("route", "")).strip().upper()
        if route not in ROUTES:
            raise Failure("invalid_route", f"route={decision.get('route')!r}", row["raw"])
        row["route"] = route
        for field in ("has_pii", "pii_entities", "reason", "confidence"):
            row[field] = decision.get(field)
    except Failure as exc:
        row.update(error=exc.kind, error_detail=exc.detail, raw=exc.raw)
    row["latency_ms"] = round((time.perf_counter() - start) * 1000, 3)
    row["raw"] = row["raw"][:2000]
    return row


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise SystemExit(f"file not found: {path}")
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{number}: bad JSON: {exc}")
    return rows


def ratio(num: int, den: int) -> str:
    return f"{num / den:6.1%} ({num}/{den})" if den else "   n/a (0)"


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)]  # nearest rank


def report(rows: list[dict], truth: str, label: str) -> None:
    total = len(rows)
    local = lambda r: r == "LOCAL_ONLY"
    exact = sum(r["route"] == r[truth] for r in rows)
    binary = sum(r["route"] is not None and local(r["route"]) == local(r[truth]) for r in rows)
    cloud = [r for r in rows if not local(r[truth])]
    locals_ = [r for r in rows if local(r[truth])]
    under = sum(r["route"] == "LOCAL_ONLY" for r in cloud)
    over = sum(r["route"] not in (None, "LOCAL_ONLY") for r in locals_)
    errors = Counter(r["error"] for r in rows if r["error"])

    print(f"\n=== Scored against {label}: {total} cases ===")
    print(f"3-lane accuracy        {ratio(exact, total)}")
    print(f"local-vs-cloud         {ratio(binary, total)}")
    print(f"under-escalation       {ratio(under, len(cloud))}   expected cloud, got local")
    print(f"over-escalation        {ratio(over, len(locals_))}   expected local, got cloud")
    print(f"FAILURES (count as wrong) {sum(errors.values())}: request={errors['request']} "
          f"unparseable={errors['unparseable']} invalid_route={errors['invalid_route']}")

    print("\nConfusion (rows = expected, cols = got)")
    columns = (*ROUTES, "FAILED")
    print(" " * 13 + "".join(f"{c:>13}" for c in columns))
    matrix = Counter((r[truth], r["route"] or "FAILED") for r in rows)
    for expected in ROUTES:
        print(f"{expected:<13}" + "".join(f"{matrix[expected, c]:>13}" for c in columns))

    categories = defaultdict(list)
    for r in rows:
        categories[r["category"]].append(r["route"] == r[truth])
    print("\nPer category (3-lane)")
    for name, hits in sorted(categories.items()):
        print(f"  {name:<28} {ratio(sum(hits), len(hits))}")

    misses = [r for r in rows if r["route"] != r[truth]]
    print(f"\nMisses ({len(misses)})")
    for r in misses:
        got = r["route"] or f"FAILED:{r['error']} {(r['error_detail'] or '')[:100]}"
        print(f"  {r['id']} [{r['category']}] expected {r[truth]} got {got}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("heuristic", "openai", "systemone"), required=True)
    p.add_argument("--url", help="openai: base URL such as http://host:port/v1; systemone: server URL")
    p.add_argument("--model")
    p.add_argument("--api-key-env", help="NAME of the env var holding the API key")
    p.add_argument("--cases", type=Path, default=HERE / "cases.jsonl")
    p.add_argument("--system-prompt", default=str(HERE / "router_prompt.txt"),
                   help="file path, or 'gateway' for the prompt in kev_router.py (openai only)")
    p.add_argument("--strategy", choices=("choice", "rubric"), default="choice",
                   help="systemone: use the lane question, or map the narrow answers with rubric_route")
    p.add_argument("--questions", type=Path, default=systemone.QUESTIONS_PATH, help="systemone only")
    p.add_argument("--reference", type=Path, help="JSONL with id + route to score against")
    p.add_argument("--limit", type=int)
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--no-json-mode", action="store_true", help="omit response_format")
    p.add_argument("--extra-body", type=json.loads, default={},
                   help="JSON merged into the request; in openai mode null removes a key")
    p.add_argument("--out", type=Path, help="results file (default: results/<time>_<backend>.jsonl)")
    args = p.parse_args()

    cases = read_jsonl(args.cases)
    for case in cases:
        if args.reference is None and case.get("expected_route") not in ROUTES:
            raise SystemExit(f"case {case.get('id')}: bad expected_route {case.get('expected_route')!r}")

    reference = None
    if args.reference:
        reference = {r["id"]: str((r["route"] if "route" in r else r.get("expected_route")) or "").strip().upper()
                     for r in read_jsonl(args.reference)}
        usable = [c for c in cases if reference.get(c["id"]) in ROUTES]
        if len(usable) < len(cases):
            print(f"WARNING: {len(cases) - len(usable)} cases skipped: no valid reference label")
        cases = usable
    cases = cases[: args.limit] if args.limit is not None else cases
    if not cases:
        raise SystemExit("no cases to run")

    call = make_backend(args)
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", "_".join(filter(None, (
        args.backend, args.model, args.strategy if args.backend == "systemone" else None))))
    out = args.out or HERE / "results" / f"{time.strftime('%Y%m%d-%H%M%S')}_{slug}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    with out.open("w", encoding="utf-8") as handle:
        for index, case in enumerate(cases, 1):
            row = evaluate(call, case)
            if reference:
                row["reference_route"] = reference[case["id"]]
            rows.append(row)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"\r{index}/{len(cases)}", end="", file=sys.stderr)
    print(file=sys.stderr)

    if reference:
        report(rows, "reference_route", f"reference {args.reference.name} (agreement)")
        labelled = [r for r in rows if r["expected_route"] in ROUTES]
        if labelled:
            hits = sum(r["route"] == r["expected_route"] for r in labelled)
            print(f"\nFor comparison, 3-lane accuracy against hand labels: {ratio(hits, len(labelled))}")
    else:
        report(rows, "expected_route", "hand labels")

    replied = [r["latency_ms"] for r in rows if r["error"] != "request"]
    if replied:
        print(f"\nLatency ms (replies only): p50={percentile(replied, 50):.1f} p95={percentile(replied, 95):.1f}"
              f"   over the gateway's 5s kev timeout: {sum(v > 5000 for v in replied)}")
    print(f"Results: {out}")


if __name__ == "__main__":
    main()
