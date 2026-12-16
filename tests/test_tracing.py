from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from docvault_evals import tracing
from docvault_evals.judge import Judge
from docvault_evals.runner import run_eval
from docvault_evals.targets import llm_target
from tests.conftest import grade_json, scripted_gateway


async def test_each_case_is_one_openinference_trace(golden, retriever):
    exporter = InMemorySpanExporter()
    tracing.setup_tracing(exporter=exporter, project="test-project")

    def model(request, _):
        if request.response_schema is not None:
            return grade_json(True, False)
        return "You get 25 days [1]."

    gateway, _ = scripted_gateway(model)
    run = await run_eval(
        llm_target(retriever, gateway, "scripted:sut"),
        golden.filter(ids=["leave-annual", "un-ceo"]),
        judge=Judge(gateway, "scripted:judge"),
    )
    spans = exporter.get_finished_spans()
    kinds = sorted(s.attributes["openinference.span.kind"] for s in spans)
    assert kinds == sorted(["CHAIN", "RETRIEVER", "LLM", "EVALUATOR"] * 2)
    assert spans[0].resource.attributes["openinference.project.name"] == "test-project"

    record = next(r for r in run.records if r.case_id == "leave-annual")
    trace = [s for s in spans if format(s.context.trace_id, "032x") == record.trace_id]
    assert len(trace) == 4
    case_span = next(s for s in trace if s.attributes["openinference.span.kind"] == "CHAIN")
    assert format(case_span.context.span_id, "016x") == record.span_id
    assert case_span.attributes["eval.correct"] == 1.0
    assert case_span.attributes["eval.judge_grounded"] == 0.0
    retriever_span = next(s for s in trace if s.name == "retrieve")
    assert retriever_span.attributes["retrieval.documents.0.document.id"] == "leave-policy"
    llm_span = next(s for s in trace if s.name == "answer")
    assert llm_span.attributes["llm.model_name"] == "scripted:sut"
    assert llm_span.attributes["llm.token_count.prompt"] == 100
    for s in trace:
        assert s.parent is None or format(s.parent.span_id, "016x") in {
            format(x.context.span_id, "016x") for x in trace
        }
