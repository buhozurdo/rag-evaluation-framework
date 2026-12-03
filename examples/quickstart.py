"""Minimal end-to-end example for rag-evaluation-framework."""

from rag_evaluation import (
    CallableJudge,
    DatasetCase,
    Evaluator,
    GoldenDataset,
    QualityGate,
    RAGResponse,
    evaluate_gates,
)


def main() -> None:
    dataset = GoldenDataset(
        name="product-docs",
        version="0.1.0",
        cases=[
            DatasetCase(
                id="case-1",
                query="What is the default request timeout?",
                expected_doc_ids=["doc-config"],
            ),
            DatasetCase(
                id="case-2",
                query="How do I enable caching?",
                expected_doc_ids=["doc-cache", "doc-config"],
            ),
        ],
    )

    responses = [
        RAGResponse(
            case_id="case-1",
            retrieved_doc_ids=["doc-config", "doc-faq"],
            contexts=["The default request timeout is 30 seconds."],
            answer="The default request timeout is 30 seconds.",
        ),
        RAGResponse(
            case_id="case-2",
            retrieved_doc_ids=["doc-cache", "doc-config"],
            contexts=["Set cache.enabled=true in config.yaml."],
            answer="Enable caching by setting cache.enabled=true in config.yaml.",
        ),
    ]

    # Swap CallableJudge with OpenAIJudge or AnthropicJudge in production.
    judge = CallableJudge(lambda _prompt: '{"score": 0.95, "reason": "Grounded and relevant."}')
    evaluator = Evaluator(k_values=(2,), judge=judge)
    report = evaluator.evaluate(dataset, responses, run_id="local-example")

    gates = [
        QualityGate(metric="recall@2", min_score=0.8),
        QualityGate(metric="faithfulness", min_score=0.85),
    ]
    gate_report = evaluate_gates(report, gates)
    print(gate_report.summary_text())


if __name__ == "__main__":
    main()
