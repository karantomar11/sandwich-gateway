# Router eval

Scores a routing decision model on `cases.jsonl`. Python 3.9+, no packages needed.

```bash
cd router_eval
python3 run_eval.py --backend heuristic                      # no-model baseline
python3 run_eval.py --backend openai --url http://127.0.0.1:8080/v1 --model gemma-3-4b-it
python3 run_eval.py --backend openai --url https://api.openai.com/v1 --model <MODEL> --api-key-env OPENAI_API_KEY
python3 run_eval.py --backend systemone --url http://127.0.0.1:8009 --model kev-latest --strategy choice
python3 run_eval.py --backend systemone --url http://127.0.0.1:8009 --model kev-latest --strategy rubric
python3 run_eval.py --backend heuristic --reference results/<frontier-run>.jsonl
```

- `--limit 5` for a smoke test. `--system-prompt gateway` uses the prompt in `kev_router.py` instead of `router_prompt.txt`.
- If an API rejects a parameter: `--no-json-mode`, or `--extra-body '{"max_tokens":null,"max_completion_tokens":2000,"temperature":null}'`.
- `systemone` is the typed-decision format (Kev's server, hosted Jev). Questions come from `backend/router/questions.json` (`--questions` to swap); `router_prompt.txt` is not sent and no PII fields come back. For a host with another path (e.g. `/v1/decisions`), pass the full URL.
  - `--strategy choice` (default): sends only the `lane` question and takes its answer.
  - `--strategy rubric`: sends the six yes/no questions; `rubric_route` maps them to a lane. It and its thresholds are in `backend/router/systemone.py`, which the gateway uses too. Each result row's `reason` holds the probabilities.
  - If you change the rubric, update `backend/router/questions.json` too. Don't tune thresholds or wording on the cases you report scores on.
- Request errors, unparseable replies and invalid routes count as wrong and are tallied separately. Nothing defaults to `LOCAL_ONLY`.
- Per-case results go to `results/`. Cloud backends receive the case prompts and context as written, unscrubbed.
