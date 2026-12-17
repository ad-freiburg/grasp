# Wikidata query logs (WDQL) runs

The WDQL dataset was generated incrementally since November 2025. Each run
used the GRASP code from the `main` branch as it was when the run's `grasp
serve` process was (re)started, except the runs on the `classes-limits`
branch (see below); this branch only adds the configs and scripts for the
runs. The configs are kept as run: they use `result_max_rows` and
`result_max_columns`, which `main` renamed to `execute_max_rows` and
`execute_max_columns` in #39.

Tags: `wdql-start` (first run) and `wdql-end` (last run).

| Run | Output period | GRASP commit at start | GRASP commits at likely restarts |
|---|---|---|---|
| qwen3-next-80b-a3b | 2025-11-21 – 2026-03-17 | `dc1cc0c` | – |
| qwen35-27b | 2026-03-19 – 2026-06-01 | `8c65868` | `e11264e` (03-31), `dd098e5` (06-01) |
| qwen36-35b-a3b | 2026-06-02 – 2026-06-19 | `9d30f1a` | – |
| qwen36-27b | 2026-06-19 – 2026-07-21 | `c116acd` | `6fc3d3b` (07-12) |
| qwen35-397b | 2026-07-24 – 2026-09-30 | `90b815f` | `5ca846a` (07-28), `3a33d1e` (08-17), `a8f2067` (09-17) |
| deepseek-v41-flash | 2026-10-06 – 2026-11-02 | `a03b0ba` | `f28403b` (10-21) |
| qwen38-flash-next | 2026-11-03 – 2026-11-06 | `f28403b` | – |
| qwen38-flash-next-classes | 2026-11-07 – 2026-11-09 | `c83edb9` (`classes-limits`) | – |
| deepseek-v41-flash-classes | 2026-11-10 – 2026-12-17 | `c83edb9` (`classes-limits`) | `34b6e1d` (11-22) |

The qwen35-397b restart on 2026-09-17 picked up `477e1b0`, which changed the
generation prompt to avoid IRIs in questions. Outputs of that run before and
after this date used different prompts.

deepseek-v41-flash was stopped on 2026-11-03 after it hit the daily
university API budget, to keep that budget for other GRASP work. It continued
as qwen38-flash-next (`ufr/coding-fast`, which is not counted against the
budget), with all earlier output directories as skip dirs.

qwen38-flash-next-classes uses the same model with the `classes-limits` branch
instead of `main` (class index with `search_class` and `get_class_shape`, one
last step after the step or time limit) and a new Wikidata setup with class
and literal indices. Config: `qwen38-flash-next-classes.yaml` (100 steps,
1,200 s, remaining limits shown at each tool call).

deepseek-v41-flash-classes continued with the same setup and
`deepseek-v4.1-flash-llmlb` on 2026-11-10, because `ufr/coding-fast` was down
from 2026-11-09. Config: `deepseek-v41-flash-classes.yaml`. Since 2026-11-22 it
runs on `main` (`34b6e1d`), which includes the `classes-limits` changes.
Retry passes on 2026-11-27 and 2026-11-28 reran its own API and timeout
failures. From 2026-11-29 on, a fourth pass reruns with DeepSeek every
question that has no answer in any output directory, i.e. also the failed
questions of all previous runs (no output, cancel, loop, API or timeout
errors; 138,453 questions; `scripts/retry_noanswer.py`). The new outputs go
to the deepseek-v41-flash-classes output directory; the outputs of the
previous runs stay as they are. A final pass on 2026-12-16 and 2026-12-17
reran the remaining failures (`scripts/retry_final.py`).

Everything from the deepseek-v41-flash restart on is taken from run logs and
image build dates. The rest of the table was reconstructed after
the fact:

- Output periods are from file modification times of the outputs. Files
  rewritten later (e.g. by `scripts/fix_prefixes.py`) carry the rewrite date.
- Restarts are inferred from multi-day gaps in the outputs, not from logs.
- Commits are from the git reflog, resolved per day; a commit made on the
  same day as a restart may be missing.
- Uncommitted local changes at the time are not captured.
- The Wikidata endpoint and search indices were rebuilt during this period;
  which versions each run used is not recorded.
