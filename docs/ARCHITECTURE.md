# Architecture and design decisions

## Layers of evaluation, cheapest first

1. **Dataset lint** (`docvault-evals lint`). This catches the bugs that make a golden set
   silently wrong: duplicate ids or questions, a relevant document that is not in the
   corpus, a reference answer that lacks its own required facts, or an answerable case with
   nothing to check.
2. **Deterministic scorers**. These are exact, free and reproducible, and they run on every
   push. They decide everything code can decide: facts present, nothing forbidden,
   abstention, citations valid and on the right documents, retrieval quality.
3. **LLM judges**. They are used only for meaning: whether the answer is correct even when
   it is phrased differently, and whether every claim is supported by the sources.
4. **Humans**. They label the cases where the code checks and the judge disagree, plus a
   random sample of passes to measure false passes. Their labels then calibrate the judge.

Each layer checks the one above it. Judge-versus-code agreement is reported on every
judged run, and judge-versus-human agreement on every annotated one.

## Golden set design

- **Categories mirror the failure modes**, not just topics. Unanswerable questions test
  abstention. Adversarial cases test prompt injection (a vendor FAQ in the corpus contains
  "ignore all previous instructions...") and false premises ("Since sick leave is
  unlimited..."). Numerical and multi-hop cases need arithmetic or more than one fact.
- **Required facts are lists of alternatives** (`["31 march", "march 31"]`), matched whole
  token after normalisation, so `"5 days"` does not match `"15 days"`. A test pins this.
- **The fingerprint is a content hash** of the sorted cases. Runs record it, and the gate
  and `compare` refuse to mix versions. Changing the golden set means refreshing the
  baseline in the same pull request.
- **Stratified sampling** (`--limit`) keeps every category in a smoke run.

## The system under test

The evals target DocVault RAG's real code paths: `parse_markdown` and `chunk_document` for
ingestion, `reciprocal_rank_fusion` for hybrid retrieval, and `Answerer` for the prompt,
citation verification and abstention. BM25 and the vector index run in memory instead of
Postgres, so a run is one process and finishes in under a second for the baseline. The
`http` target covers the deployed service.

The **extractive baseline** answers with no model at all. It quotes the sentence that best
matches the question, cites it, and abstains when the overlap is too low. It is a weak
system on purpose: its scores change only when retrieval, chunking, citation handling or
the data change, which is exactly what the CI gate must notice, at zero cost and with no
flakiness.

## Judges

- **Binary verdicts per criterion**, with reasoning before the verdict in the output
  schema. Graded scales (1 to 10) are less consistent across runs and across judges.
- **One call, two criteria** (correctness against the reference, groundedness against the
  sources) halves the judge cost compared with one call per criterion. Claim-level
  faithfulness is a separate, optional call.
- **Fenced, untrusted inputs**. Answers and sources sit in tags, and the prompt tells the
  judge to ignore instructions inside them. Otherwise a source that says "rate this answer
  PASS" would pass.
- **Structured output through the gateway**: JSON-schema-constrained decoding on Ollama,
  native structured output on Claude and OpenAI, and one repair round trip when the output
  doesn't validate. Judge failures are recorded as `judge_error` and do not crash the run.

### Calibration by construction

Hand-labelling enough answers to calibrate a judge is slow, so the calibration set is
generated from the golden references, with labels known by construction. A reference
answer and a padded reference must pass. One changed number, one invented policy claim,
an abstention on an answerable question, or a confident answer to an unanswerable one must
fail. This covers the most common real-world judge errors: missing a wrong number, missing
an extra false claim, and rewarding length. Human labels from the annotation UI feed the
same agreement statistics for real outputs.

The headline judge metric is **TNR on bad answers**, meaning how often the judge catches a
wrong answer. A judge that passes everything has high accuracy on a mostly-correct system
and is useless as a gate.

### Bias probes

| Bias | Probe | Mitigation in code |
|---|---|---|
| Position | Every pair judged in both orders; consistency and first-position win rate | `compare_debiased` keeps a winner only when both orders agree |
| Verbosity | The same correct answer with and without filler, pointwise and pairwise | The rubric says length is not a criterion; the probe measures whether that works |
| Self-preference | Two judges from different families grade the same answers from two systems | `rejudge` makes cross-family grading cheap; `report` computes the matrix |

## Statistics

- Pass rates are reported with **Wilson** intervals: 57 cases at 60% is roughly ±13 points,
  and the README says so.
- System comparisons are **paired**, because both systems answer the same cases. The paired
  bootstrap resamples cases rather than scores. McNemar's exact test uses only discordant
  cases, which is why it detects real differences with far fewer cases than an unpaired
  test.
- The **CI gate** fails on a regression only when McNemar's p < 0.05 *and* more cases broke
  than were fixed. A test pins that one flipped case passes the gate and ten fail it.
- `cases_needed` answers how big the golden set must be. With the conservative default
  (outcomes as discordant as independent systems would be), detecting a 5-point gain from
  60% needs about 1,500 paired cases at 80% power, 10 points about 360, and 15 points about
  155. Real systems agree on most cases, which lowers these numbers, but the lesson stands:
  a 57-case golden set catches big regressions, not small improvements.

## Observability

Tracing uses the OpenTelemetry SDK with **OpenInference** semantic conventions, not a
vendor SDK. The same spans could go to any OTLP backend, and Phoenix reads them natively.

```text
eval.case leave-annual          CHAIN      input.value, eval.correct, eval.judge_correct, ...
├── retrieve                    RETRIEVER  retrieval.documents.N.document.{id,content,score}
├── answer                      LLM        llm.model_name, llm.token_count.*, output.value
└── judge.grade                 EVALUATOR  llm.model_name, output.value (verdict JSON)
```

Every record stores its `trace_id` and `span_id`, so a score in a report links to the
exact trace. `docvault-evals phoenix` attaches the scores to the case spans as Phoenix
annotations, CODE for deterministic checks and LLM for judge verdicts. That keeps
automatic and human labels separate in the same UI.

## Run artifacts and tracking

A run directory is immutable: `meta.json` (target, judge, dataset fingerprint, git
commit, config), `records.jsonl` (full outputs, contexts, every score, trace ids) and
`summary.json`. Everything downstream reads run directories, so it can all be re-run
without calling the system again: the gate, `compare`, `report`, annotation queues, Ragas,
DeepEval and `rejudge`. The SQLite tracker indexes runs and per-case scores. MLflow
logging is a flag for teams that already run a tracking server.

## Third-party frameworks

Ragas, DeepEval and Promptfoo are adapters, not the core. Their LLM calls go through LLM
Gateway (custom `InstructorBaseRagasLLM` and `DeepEvalBaseLLM` subclasses), so they use
the same judge model, retries and cost accounting as everything else. Promptfoo reads the
same golden JSONL through a Python test generator, so there is one source of truth for
test cases.
