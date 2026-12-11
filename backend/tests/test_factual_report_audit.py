from backend.models.schemas import Citation, CitationStatus, EntailmentVerdict, Paper, ResearchReport
from backend.services.evidence import _parse_structured_table_passage, verify_method_and_task_attribution
from backend.services.nli_verifier import verified_table_differences, verify_answer_sentences
from backend.services.pdf_extractor import _reconstruct_table_from_words
from backend.services.query_planner import fallback_query_planner
from backend.services.report_validator import audit_final_report


def test_writer_and_audit_use_the_same_table_rows(monkeypatch):
    paper = Paper(
        id="paper-1", title="Translation Benchmarks", authors=["A. Author"],
        publicationYear=2020, journalConference="Example", doi="", source="arXiv", abstract="",
    )
    citations = []
    for model, score in (("base", 27.3), ("big", 28.4)):
        claim = f"Transformer {model} scores {score} BLEU on WMT14."
        citations.append(Citation(
            id=model, badgeNumber=1, claim=claim, status=CitationStatus.VERIFIED,
            paperId=paper.id, paperTitle=paper.title, authors="A. Author", year=2020, page=4,
            passage=f"Table 2: WMT14 BLEU\nModel | BLEU\nTransformer {model} | {score}",
            highlightSentence=claim, section="Table 2", evidence_id=f"ev-{model}",
        ))

    verified_pairs = []

    def entailment(pairs):
        verified_pairs.extend(pairs)
        for premise, _ in pairs:
            assert "[Source: Translation Benchmarks, Table 2]" in premise
            assert "Transformer big | 28.4" in premise
            assert "Transformer base | 27.3" in premise
            assert "is 1.1" in premise
        return [(EntailmentVerdict.ENTAILS, 0.95, "Entailment 95.0%.")] * len(pairs)

    monkeypatch.setattr("backend.services.nli_verifier._evaluate_batch_pairs", entailment)
    answer = "On WMT14, big scored 28.4 and base scored 27.3, a difference of 1.1 BLEU points [1]."
    verified, _, _, removed = verify_answer_sentences(answer, citations)
    assert verified == answer and not removed

    report = ResearchReport(executiveSummary=verified, methodology="Fixture.", findings=[], conclusion="", references=[paper])
    audit, rejected = audit_final_report(report, citations)
    assert audit.passed and not rejected
    assert verified_pairs[0] == verified_pairs[1]

    report.executiveSummary = answer.replace("1.1 BLEU", "1.2 BLEU")
    audit, rejected = audit_final_report(report, citations)
    assert not audit.passed
    assert rejected[0]["kind"] == "numerical_mismatch"
    assert len(verified_pairs) == 2

    verified_pairs.clear()
    bound_rows = [
        cite.model_copy(update={
            "claim": f"Transformer ({cite.id}) achieves {score} BLEU on EN-DE (Table 2, page 4).",
        })
        for cite, score in zip(citations, ("27.3", "28.4"))
    ]
    sentence = next(iter(verified_table_differences(bound_rows)))
    report.executiveSummary, _, details, rejected = verify_answer_sentences(f"{sentence} [1].", bound_rows)
    assert not rejected
    assert "a difference of 1.1 BLEU points" in report.executiveSummary
    assert details[0]["support_type"] == "derived_source_answer"
    audit, rejected = audit_final_report(report, bound_rows)
    assert audit.passed and not rejected and not verified_pairs


def test_numeric_single_paper_plan_does_not_require_mechanism():
    question = (
        "In Attention Is All You Need, compare base and big Transformer BLEU on WMT 2014 "
        "English-to-German. Give the difference in BLEU points and cite the table."
    )
    plan = fallback_query_planner(question)
    assert [obj["label"] for obj in plan["objectives"]] == ["Transformer base", "Transformer big"]
    assert all(obj["comparison_dimensions"] == ["structured_table"] for obj in plan["objectives"])


def test_sparse_pdf_rows_keep_unambiguous_cells():
    class Table:
        bbox = (0, 0, 290, 40)

    class Page:
        def get_text(self, *_args, **_kwargs):
            rows = [
                [("Baseline", 10, 50), ("27.0", 70, 90), ("38.0", 120, 140),
                 ("12.0", 190, 210), ("16.0", 260, 280)],
                [("Sparse", 10, 50), ("39.2", 120, 140), ("18.0", 260, 280)],
                [("Shared", 10, 50), ("28.4", 70, 90), ("41.8", 120, 140), ("17.0", 225, 245)],
            ]
            return [
                (left, y * 10, right, y * 10 + 3, value)
                for y, row in enumerate(rows) for value, left, right in row
            ]

    assert _reconstruct_table_from_words(Page(), Table()) == [
        "Baseline | 27.0 | 38.0 | 12.0 | 16.0",
        "Sparse | - | 39.2 | - | 18.0",
        "Shared | 28.4 | 41.8 | - | -",
    ]


def test_named_method_objectives_keep_split_and_latency():
    question = "In Study A, what was F1 on the test split and latency for Method A and Method B?"
    objectives = fallback_query_planner(question)["objectives"]
    assert [objective["label"] for objective in objectives] == ["Method A", "Method B"]
    assert all("test split" in objective["sub_question"] for objective in objectives)
    assert all("runtime" in objective["comparison_dimensions"] for objective in objectives)


def test_evaluation_scope_keeps_requested_split_and_dataset():
    question = "Give XLNet single-model dev EM and F1 on SQuAD 2.0."
    for claim, expected in (
        ("XLNet reports 90.6 F1 on SQuAD2.0 (Dev set results).", True),
        ("XLNet reports 90.689 F1 on SQuAD2.0 (Test set results).", False),
        ("XLNet reports 95.1 F1 on SQuAD1.1 (Dev set results).", False),
    ):
        result = verify_method_and_task_attribution(claim, claim, "XLNet", ["XLNet"], question)
        assert result["benchmark_condition"]["passed"] is expected


def test_two_metrics_for_one_model_stay_in_one_objective():
    question = (
        "In the XLNet paper, give XLNet single-model dev EM and F1 on SQuAD 2.0. "
        "Cite the table and keep the two metrics distinct."
    )
    plan = fallback_query_planner(question)
    assert len(plan["objectives"]) == 1
    assert {"exact match", "F1"} <= {req["metric"] for req in plan["requested_requirements"]}


def test_ranked_retrieval_plan_and_table_keep_metric_cutoff():
    question = (
        "On the SQuAD benchmark, how do BM25, dense retrieval, and fixed-weight hybrid retrieval compare on "
        "Precision@1? Cite the original results table and state whether the study reports latency for each method."
    )
    plan = fallback_query_planner(question)
    assert plan["question_type"] == "factual_lookup"
    assert plan["subjects"] == ["BM25", "Dense retrieval", "Fixed-weight hybrid retrieval"]
    assert plan["expected_titles"][0].startswith("DAT: Dynamic Alpha Tuning")
    assert any(req["metric"] == "precision@1" and req["requires_table"] for req in plan["requested_requirements"])
    table = _parse_structured_table_passage(
        "fixture", 7, "Table 3: Retrieval performance\nSQuAD | DRCD\nMethod\n"
        "Precision@1 | MRR@20 | Precision@1 | MRR@20\nBM25 Only | 0.7594 | 0.8223 | 0.7630 | 0.8134",
    )
    score = table["rows"][0]["cells"][0]
    assert (score["dataset"], score["metric"], score["value"]) == ("SQuAD", "Precision@1", "0.7594")
    for claim in (
        "BM25 achieves 0.7594 Precision@5 on SQuAD.",
        "Other Numeric achieves 62.5% Dev F1 on Logistic Regression.",
    ):
        result = verify_method_and_task_attribution(claim, claim, "BM25", plan["subjects"], question)
        assert not result["method_attribution"]["passed"] or not result["benchmark_condition"]["passed"]
