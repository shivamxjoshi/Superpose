# Superpose

[![CI](https://github.com/shivamxjoshi/Superpose/actions/workflows/ci.yml/badge.svg)](https://github.com/shivamxjoshi/Superpose/actions/workflows/ci.yml)

Superpose is a lightweight, open-source Python reasoning layer that keeps
competing explanations active while evidence is gathered. It represents each
hypothesis with a **complex probability amplitude**, uses phase-sensitive
interference to adjust amplitudes, normalizes the state, and measures
probabilities with the Born rule (`|amplitude|²`). It collapses to a winner only
when the configured probability threshold is met; otherwise it returns leading
alternatives and a question that could distinguish them.

The quantum language is an analogy for the math: this project uses ordinary
Python and NumPy, not quantum hardware or a quantum simulation framework.
Interference is a transparent evidence-weighting mechanism, not a claim that
the system has quantum cognition or calibrated real-world confidence.

## Three-layer stack

```text
+------------------------------------------+
| Superpose                                |
| Hypothesis amplitudes, evidence, decision|
+--------------------+---------------------+
                     | verified/contradicted claims
                     v
+------------------------------------------+
| EpistemeOS                               |
| Persistent epistemic graph (SQLite/JSON) |
+--------------------+---------------------+
                     | targeted fresh-evidence crawl request
                     v
+------------------------------------------+
| AutoTune-WebLLM                          |
| Web ingestion / crawl                    |
+------------------------------------------+
```

Superpose is the top-level inference layer. It can read claims from an
EpistemeOS SQLite `claims` table or JSON graph, and can send a targeted crawl
request to AutoTune-WebLLM over HTTP or write a YAML request into a configured
directory. Both integrations are optional; `--offline` and `--demo` work
without either repository.

## Quickstart

```bash
python -m pip install -r requirements.txt
python superpose_cli.py --query "Why is the page showing stale data?" --demo
pytest
ruff check .
```

Run against configured integrations (paths and endpoint are in
`superpose_config.yaml`):

```bash
python superpose_cli.py --query "Why is the page showing stale data?"
```

Use `--offline` to suppress integration reads and crawl requests. Without
`--demo`, Superpose starts with claims found in the configured graph. If none
are available, it uses neutral premise/context/alternative hypotheses rather
than inventing evidence. High remaining entropy triggers a crawl request.

## Configuration

`collapse_threshold` is the minimum Born probability needed to collapse
(default `0.75`). `interference_strength` controls evidence influence
(default `0.8`), and `max_hypotheses` caps state size. EpistemeOS supports a
SQLite database with a `claims` table (at minimum `status` and `claim` or
`text` columns) or JSON containing a `claims` array. Claims with status
`verified` reinforce their `hypothesis_id`; `contradicted` claims suppress it.
Optional fields include `weight`/`confidence`, `source`, and
`decisive_question`.

The AutoTune-WebLLM integration accepts an HTTP endpoint or a directory where
Superpose writes `superpose_crawl_request.yaml`. Configure whichever one is
appropriate for the local deployment.

## Reasoning model

For a selected hypothesis, evidence applies the amplitude modifier
`1 + strength × weight × exp(i × phase)`. Phase `0` is constructive evidence;
phase `π` is destructive evidence. After each update the vector is
renormalized, and the Shannon entropy of the Born probabilities reports
remaining uncertainty. The controller does not collapse when the leading
probability is below the threshold.

MIT licensed.
