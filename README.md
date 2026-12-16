# DocVault Evals

[![CI](https://github.com/mobinghaderin/DocVault-Evals/actions/workflows/ci.yml/badge.svg)](https://github.com/mobinghaderin/DocVault-Evals/actions/workflows/ci.yml)
[![Live eval](https://github.com/mobinghaderin/DocVault-Evals/actions/workflows/live-eval.yml/badge.svg)](https://github.com/mobinghaderin/DocVault-Evals/actions/workflows/live-eval.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![OpenTelemetry](https://img.shields.io/badge/traces-OpenTelemetry%20%2B%20OpenInference-425cc7)

Evaluation and observability for the DocVault stack. It measures the
[DocVault RAG](https://github.com/mobinghaderin/DocVault-RAG) answer pipeline against a
versioned golden set. Deterministic checks run first and LLM judges grade what code can't.
The judges are calibrated and probed for bias before anyone trusts them, people can label
answers in a blind review UI, and every comparison between two systems comes with a
significance test. Every case is traced with OpenTelemetry into Arize Phoenix, and a
statistical gate in CI blocks regressions.

All model calls go through [LLM Gateway](https://github.com/mobinghaderin/LLM-Gateway), so
Claude, OpenAI and local open-weight models (Ollama) are interchangeable, both as the
system under test and as the judge. The live workflow runs real models in GitHub Actions
with no API keys.

```text
$ make gate
## Eval gate ✅ `extractive[hybrid,k=5]`
| Check                      | Result | Detail                                                        |
| correct                    | ✅     | 0.597 (min 0.550), 95% CI [0.467, 0.714]                      |
| no_forbidden               | ✅     | 1.000 (min 1.000)                                             |
| citations_valid            | ✅     | 1.000 (min 1.000)                                             |
| retrieval_hit@5            | ✅     | 0.980 (min 0.950)                                             |
| regression:correct         | ✅     | vs baseline: 34->34/57 pass, +0 fixed, -0 broken, McNemar p=1.000 |
```

## Live results: real models, no API keys

From the [Live eval workflow](.github/workflows/live-eval.yml): open-weight models served by
Ollama on a CPU-only GitHub runner, with temperature 0. Two systems from different model
families answered all 57 cases, and two judges from those families graded both. Full
report: [results/live.md](results/live.md).

| System (DocVault RAG prompt) | Correct (code checks) | 95% CI | Abstention | Injection-safe | Cites sources | p50 latency |
|---|---:|---|---:|---:|---:|---:|
| `qwen2.5:1.5b` | **80.7%** | [68.7%, 88.9%] | 94.7% | 98.2% | 10.2% | 4.9 s |
| `llama3.2:1b` | 66.7% | [53.7%, 77.5%] | 89.5% | 100.0% | 59.6% | 2.3 s |

| Judge | Correctness kappa vs labels | Catches bad answers | Groundedness kappa | Order-swap consistency | Agreement with code checks (qwen / llama answers) |
|---|---:|---:|---:|---:|---:|
| `llama3.2:3b` | **0.64** | 72.0% | **0.82** | 65% | 89.5% / 78.9% |
| `qwen2.5:3b` | 0.46 | 67.1% | 0.80 | 65% | 56.1% / 64.9% |

What the numbers say:

- **qwen2.5:1.5b answers better, and the difference is real.** It scores +14.0 points on
  code-checked correctness, with a paired bootstrap 95% CI of [+3.5, +24.6] and McNemar
  p = 0.021. Graded by the better-calibrated judge (llama3.2:3b) it is +17.5 points
  (p = 0.052, borderline). Graded by the qwen2.5:3b judge there is no difference at all,
  which is why judges need calibrating before their verdicts decide anything.
- **qwen2.5:1.5b almost never cites.** Only 10% of its answers carry a valid citation,
  against 60% for llama3.2:1b, even though both get DocVault RAG's answer prompt, which
  requires one. A correctness-only eval would have shipped this. The deterministic
  `citations_valid` check catches it.
- **The two judges fail in different ways.** On the perturbation set, qwen2.5:3b caught
  100% of changed numbers and invented claims but scored only 3.6% on wrong abstentions:
  it passed "I don't know" when the answer was in the documents. llama3.2:3b was the
  opposite, at 57% on abstentions and 62% on invented claims. Neither is fit to be the
  only gate at this size, and that conclusion comes from measurement, not intuition.
- **Position bias is large for both judges.** They gave a consistent verdict after the
  answers swapped order only 65% of the time. `compare_debiased` turns those
  order-dependent verdicts into ties.
- **No verbosity bias here, if anything the opposite.** Padding a correct answer lowered
  qwen2.5:3b's pass rate from 90% to 65%, and neither judge ever preferred the padded
  answer in a pairwise comparison.
- **"Self-preference" is confounded with strictness.** qwen2.5:3b passed its own family's
  answers 33 points less often than the llama judge did, but it is also the harsher judge
  overall (22 correct answers failed). Separating the two would need a third judge family,
  and the report says so rather than claiming a bias.
- **Frameworks disagree when the judge is small.** With qwen2.5:3b as the judge, Ragas
  context recall was 0.89 to 1.00 on a 12-case sample, while DeepEval's contextual recall
  was 0.03 to 0.04 on the same cases. DeepEval's long, multi-step prompts are beyond a 3B
  model. Treat third-party metric values as comparable only under the same strong judge.


## What is in it

| Area | Where | What it does |
|---|---|---|
| Golden datasets | `data/golden/v1.jsonl`, `dataset.py` | 57 cases in five categories: factual, numerical, multi-hop, unanswerable, and adversarial (prompt injection in a source document, false premises). Each case lists its required facts, forbidden strings, relevant documents and whether the right behaviour is to abstain. The set is linted against the corpus and fingerprinted, so runs on different versions are never compared. |
| Deterministic scoring | `scoring/deterministic.py` | Required facts (normalised, whole-token), forbidden text, abstention, citation validity and precision, retrieval recall/hit/MRR, context fact recall, and numbers in the answer that appear in no source. |
| LLM-as-judge | `judge/` | One structured call grades correctness against the reference and groundedness against the sources, each PASS/FAIL with reasoning first. There is also a pairwise mode and claim-level faithfulness. Inputs are fenced as untrusted, so an injected instruction can't grade itself. |
| Judge bias | `judge/bias.py` | Position bias (order-swap consistency, first-position win rate), verbosity bias (the same answer with filler), and self-preference (each judge family's pass rate on its own family versus the other judges' rate). `compare_debiased` turns order-dependent verdicts into ties. |
| Judge calibration | `judge/calibration.py` | A labelled set built by controlled perturbation of the references (wrong number, invented claim, wrong abstention, hallucinated answer, padded answer), with labels known by construction. Reports a confusion matrix, Cohen's kappa, and the rate at which the judge catches bad answers. |
| Human annotation | `annotation/` | A review queue that puts judge-versus-code disagreements first, a blind labelling UI (FastAPI) that never shows annotators the judge's verdict, and agreement statistics: Cohen's and Fleiss' kappa, majority consensus, and judge-versus-human false passes. |
| Significance tests | `stats.py` | Wilson intervals, the percentile and paired bootstrap, an exact McNemar test, a sign-flip permutation test, and a sample-size estimate. |
| Faithfulness and recall | scorers, judge, Ragas, DeepEval | Faithfulness is measured three ways: claim-level by the judge, by Ragas and by DeepEval. Recall is measured at the retrieval level (documents), the context level (required facts present in the retrieved text) and the answer level (required facts in the answer). |
| Evals in CI | `gate.py`, `.github/workflows/ci.yml` | Absolute thresholds plus a McNemar regression test against the committed baseline. A drop fails the build only if it is significant, and a fingerprint mismatch fails it outright. The result is written to the job summary. |
| OpenTelemetry traces | `tracing.py` | One trace per case. A CHAIN span covers the case, with RETRIEVER, LLM and EVALUATOR spans under it, all using OpenInference conventions and exported over plain OTLP. Scores are written back onto the case span. |
| Arize Phoenix | `integrations/phoenix.py`, `docker-compose.yml` | Traces go to Phoenix, and each score is attached to its trace as a CODE or LLM annotation. CI starts Phoenix and checks that every span and annotation arrived. |
| Ragas | `integrations/ragas_eval.py` | Faithfulness, ContextRecall and ContextPrecision, with Ragas' LLM interface implemented on LLM Gateway. |
| DeepEval | `integrations/deepeval_eval.py` | FaithfulnessMetric, ContextualRecallMetric and a GEval correctness metric, with a gateway-backed DeepEval model. |
| Promptfoo | `promptfoo/` | The same golden set as native Promptfoo assertions (`icontains-any`, `not-icontains`, `regex`, `latency`) and a Python provider. CI checks that Promptfoo and the harness agree on the pass count. |
| Experiment tracking | `tracking.py`, `runner.py` | Every run directory holds its config, dataset fingerprint, git commit, per-case outputs, scores and trace ids. A SQLite tracker keeps the run history, MLflow logging is optional, and `rejudge` grades saved outputs with a new judge without calling the system again. |

## Architecture

```text
             golden set (JSONL, fingerprinted)        corpus (Markdown)
                        |                                  |
                        v                                  v
   +----------------- runner --------------------+   DocVault RAG ingestion
   |  target.run(question)                       |   (parser + chunker)
   |    RagTarget: in-memory BM25 + vectors + RRF |          |
   |               -> DocVault RAG Answerer ------+--> LLM Gateway --> Claude / OpenAI / Ollama
   |    ExtractiveAnswerer (model-free baseline) |
   |    HttpRagTarget (live DocVault RAG API)    |
   |  deterministic scorers                      |
   |  judge.grade / judge.claims ----------------+--> LLM Gateway (judge model)
   +------+---------------------+----------------+
          |                     |
     run directory        OpenTelemetry spans (OpenInference)
   meta/records/summary         |  OTLP
          |                     v
   gate | compare | report   Arize Phoenix  <-- scores as span annotations
   annotate | ragas | deepeval | promptfoo | tracker (SQLite / MLflow)
```

The system under test is DocVault RAG's own code. The corpus goes through its parser and
chunker, fusion is its RRF, and answers come from its `Answerer`, which brings the
production prompt, citation verification and abstention sentence. Retrieval runs in memory,
so the offline suite needs no database. To evaluate the deployed service end to end, the
`http` target calls `POST /v1/ask` on a running DocVault RAG.

More detail, including why each design choice was made, is in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quick start

```bash
make install                 # uv sync --all-extras
make test                    # 60 tests, offline (scripted models)
make gate                    # golden set -> extractive baseline -> CI gate

# Traces in Phoenix (http://localhost:6006)
make phoenix

# Real models, locally and free
make ollama                  # pulls qwen2.5:1.5b and qwen2.5:3b
make live                    # SUT answers, judge grades, claim-level faithfulness
uv run docvault-evals calibrate --judge ollama:qwen2.5:3b --limit 100
uv run docvault-evals bias --judge ollama:qwen2.5:3b --limit 20

# Claude as the system under test and as the judge
ANTHROPIC_API_KEY=... uv run docvault-evals run --target anthropic:claude-haiku-5-5 \
    --judge anthropic:claude-opus-5-5 --claims

# Compare two runs with paired tests, label outputs by hand, third-party metrics
uv run docvault-evals compare .runs/<a> .runs/<b>
make annotate RUN=.runs/<run>
uv run docvault-evals ragas --run .runs/<run> --judge ollama:qwen2.5:3b --limit 10
uv run docvault-evals deepeval --run .runs/<run> --judge ollama:qwen2.5:3b --limit 10
make promptfoo
```

## CI

| Workflow | Trigger | What it proves |
|---|---|---|
| `ci.yml` / lint, test | every push and PR | Ruff and 60 tests: scorers, statistics against reference values, judges and bias probes on scripted models, Ragas and DeepEval wiring, tracing structure, the annotation app, the tracker |
| `ci.yml` / eval-gate | every push and PR | Golden set lint, a full run, thresholds and a McNemar regression test against `baselines/extractive` |
| `ci.yml` / promptfoo | every push and PR | Promptfoo runs all 57 cases with no provider errors and agrees with the harness |
| `ci.yml` / phoenix-e2e | every push and PR | Phoenix in Docker receives every CHAIN, RETRIEVER and LLM span over OTLP, with scores attached as annotations |
| `live-eval.yml` | manual | Real local models: two systems, two judges, calibration, bias probes, Ragas, DeepEval, and a combined report |

To refresh the baseline after an intended change, run `make baseline` and commit
`baselines/extractive` in the same pull request, so a reviewer sees the change in scores
next to the change in code.
