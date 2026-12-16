import json

from docvault_evals.integrations.deepeval_eval import GatewayDeepEvalLLM
from docvault_evals.integrations.deepeval_eval import score_run as deepeval_score
from docvault_evals.integrations.ragas_eval import GatewayRagasLLM, summarize
from docvault_evals.integrations.ragas_eval import score_run as ragas_score
from docvault_evals.runner import run_eval
from docvault_evals.targets import extractive_target
from tests.conftest import scripted_gateway

RAGAS_REPLIES = {
    "StatementGeneratorOutput": {"statements": ["Employees get 25 days of leave."]},
    "NLIStatementOutput": {
        "statements": [
            {"statement": "Employees get 25 days of leave.", "reason": "stated", "verdict": 1}
        ]
    },
    "ContextRecallOutput": {
        "classifications": [
            {"statement": "25 days", "reason": "in context", "attributed": 1},
            {"statement": "per year", "reason": "not found", "attributed": 0},
        ]
    },
    "ContextPrecisionOutput": {"reason": "useful", "verdict": 1},
}


async def test_ragas_metrics_run_through_the_gateway(golden, retriever):
    run = await run_eval(extractive_target(retriever), golden.filter(ids=["leave-annual"]))
    gateway, provider = scripted_gateway(
        lambda r, m: json.dumps(RAGAS_REPLIES[r.response_schema_name])
    )
    results = await ragas_score(run, GatewayRagasLLM(gateway, "scripted:judge"))
    scores = {s.name: s.value for s in results["leave-annual"]}
    assert scores["ragas_faithfulness"] == 1.0
    assert scores["ragas_context_recall"] == 0.5
    assert scores["ragas_context_precision"] > 0.9
    assert summarize(results)["ragas_faithfulness"] == {"mean": 1.0, "n": 1}
    assert provider.calls  # every Ragas LLM call went through LLM Gateway


async def test_deepeval_metrics_run_through_the_gateway(golden, retriever):
    run = await run_eval(extractive_target(retriever), golden.filter(ids=["leave-annual"]))
    gateway, _ = scripted_gateway(lambda r, m: "unused")
    # The echo provider returns schema-shaped examples, enough to drive DeepEval's pipeline.
    gateway.providers["scripted"] = gateway.providers["echo"]
    results = await deepeval_score(run, GatewayDeepEvalLLM(gateway, "scripted:judge"))
    names = {s.name for s in results["leave-annual"]}
    assert {"deepeval_correctness", "deepeval_faithfulness", "deepeval_contextual_recall"} <= names
