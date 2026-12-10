"""Pydantic schemas — shared between API request/response and internal services."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel as _PydanticBaseModel, Field


class BaseModel(_PydanticBaseModel):
    """Pydantic v1/v2 compatibility base model."""
    def __setattr__(self, name, value):
        if name.startswith("_"):
            object.__setattr__(self, name, value)
            return
        try:
            super().__setattr__(name, value)
        except ValueError:
            object.__setattr__(self, name, value)
    if not hasattr(_PydanticBaseModel, "model_dump"):
        def model_dump(self, *args, **kwargs):
            return self.dict(*args, **kwargs)

    if not hasattr(_PydanticBaseModel, "model_copy"):
        def model_copy(self, *args, **kwargs):
            return self.copy(*args, **kwargs)


# ─── Enumerations ─────────────────────────────────────────────────────────────


class ResearchDepth(str, Enum):
    QUICK = "Quick"
    STANDARD = "Standard"
    DEEP = "Deep"


class ResearchSource(str, Enum):
    ARXIV = "arXiv"
    SEMANTIC_SCHOLAR = "Semantic Scholar"
    OPENALEX = "OpenAlex"
    UPLOADED = "Uploaded Papers"


class CitationStatus(str, Enum):
    VERIFIED = "verified"
    PARTIALLY_SUPPORTED = "partially_supported"
    UNSUPPORTED = "unsupported"
    CONTRADICTED = "contradicted"


class StepStatus(str, Enum):
    PENDING = "pending"
    ACTIVE = "active"
    COMPLETED = "completed"
    FAILED = "failed"


class EntailmentVerdict(str, Enum):
    ENTAILS = "entails"
    NEUTRAL = "neutral"
    CONTRADICTS = "contradicts"
    UNSUPPORTED = "unsupported"


# ─── Pipeline Step ────────────────────────────────────────────────────────────


class PipelineStep(BaseModel):
    id: str
    name: str
    status: StepStatus
    description: str
    timestamp: Optional[str] = None
    iconName: Optional[str] = None


# ─── Data Contracts (Implementation Plan v1 & v2) ─────────────────────────────


class AcquisitionRecord(BaseModel):
    """Per-paper PDF/abstract acquisition telemetry & provenance contract."""
    paper_id: str
    doi: str = ""
    version: str = ""
    provider: str = ""
    attempted_urls: list[str] = Field(default_factory=list)
    status: str = "failed"  # "full_text" | "abstract_only" | "failed"
    error_code: Optional[str] = None
    http_status: Optional[int] = None
    bytes: int = 0
    page_count: int = 0
    text_chars: int = 0
    document_hash: str = ""
    evidence_source: str = "none"  # "full_text" | "abstract_only" | "none"
    elapsed_ms: int = 0
    cached: bool = False
    extraction_warnings: list[str] = Field(default_factory=list)


class DiagnosticCounters(BaseModel):
    """Reconciled pipeline funnel counters using deduplicated canonical paper IDs."""
    discovered: int = 0
    unique: int = 0
    relevant: int = 0
    attempted: int = 0
    pdf_downloaded: int = 0
    parse_successful: int = 0
    full_text_indexed: int = 0
    abstract_only_indexed: int = 0
    failed: int = 0
    evidence_bearing: int = 0
    final_cited: int = 0
    by_objective: dict[str, dict[str, int]] = Field(default_factory=dict)
    provider_errors: dict[str, list[str]] = Field(default_factory=dict)
    provider_status: dict[str, str] = Field(default_factory=dict)
    reconciled: bool = True


class RequestedRequirement(BaseModel):
    """Linked constraint parsed from a user question so downstream stages verify the whole combination."""
    requirement_id: str
    objective_id: str = "obj-1"
    raw_clause: str
    method: Optional[str] = None
    dataset: Optional[str] = None
    metric: Optional[str] = None
    condition: Optional[str] = None
    population: Optional[str] = None
    source_target: Optional[str] = None
    requires_table: bool = False
    kind: Literal["metric", "runtime", "table", "comparison", "condition", "general"] = "general"


class CandidateTrace(BaseModel):
    """Candidate retrieval + reranking + fetch telemetry trace per candidate source."""
    source_id: str
    title: str = ""
    provider: str = ""
    objective_id: str = "obj-1"
    rank_before_rerank: Optional[int] = None
    rank_after_rerank: Optional[int] = None
    score_before: Optional[float] = None
    score_after: Optional[float] = None
    kept_in_top_k: bool = True
    fetch_status: str = "pending"
    exclusion_reason: Optional[str] = None
    first_lost_stage: Optional[str] = None
    provider_issue: Optional[str] = None


class MissingRequirementTrace(BaseModel):
    """End-to-end diagnostic trace explaining why a requested requirement remained partial or missing."""
    requirement_id: str
    objective_id: str = "obj-1"
    description: str
    status: Literal["satisfied", "verified_absence", "unverified", "missing"] = "missing"
    earliest_failed_stage: str = "evidence_extraction"
    evidence_ids_considered: list[str] = Field(default_factory=list)
    retry_outcome: str = "not_run"
    terminal_reason: str = ""
    confidence_basis: Literal["observed", "inferred", "unknown"] = "observed"
    user_facing_gap: str = ""


class ObjectiveSpec(BaseModel):
    """Structured planning objective for query decomposition & coverage gating."""
    objective_id: str
    label: str
    query: str
    sub_question: str
    comparison_dimensions: list[str] = Field(
        default_factory=lambda: [
            "mechanism",
            "evidence_of_performance",
            "external_tools",
            "failure_modes",
            "experimental_conditions",
        ]
    )
    overlap_note: str = ""
    required_evidence_count: int = 1
    title_guesses: list[str] = Field(default_factory=list)
    requirements: list[RequestedRequirement] = Field(default_factory=list)
    source_targets: list[str] = Field(default_factory=list)


class ObjectiveCoverage(BaseModel):
    """Per-objective retrieval, extraction, and verification coverage summary."""
    objective_id: str
    label: str
    papers_count: int = 0
    full_text_papers_count: int = 0
    abstract_only_papers_count: int = 0
    passages_count: int = 0
    indexed_passages_count: int = 0
    candidate_claims_count: int = 0
    rejected_claims_count: int = 0
    verified_claims_count: int = 0
    full_text_verified_count: int = 0
    abstract_verified_count: int = 0
    status: str = "MISSING"  # "COVERED" | "ABSTRACT_ONLY" | "MISSING"
    anchor_paper_id: Optional[str] = None
    gap_reason: Optional[str] = None
    dimensions: dict[str, "DimensionCoverage"] = Field(default_factory=dict)
    evidence_ids: list[str] = Field(default_factory=list)
    published_claims_count: Optional[int] = None


class DimensionCoverage(BaseModel):
    status: Literal["supported", "partial", "missing"] = "missing"
    supporting_evidence_ids: list[str] = Field(default_factory=list)
    partial_evidence_ids: list[str] = Field(default_factory=list)


class EvidenceRecord(BaseModel):
    """Structured atomic claim + provenance + numerical/NLI verification record."""
    claim_id: str
    objective_id: str = "obj-1"
    claim_text: str
    paper_id: str
    passage_id: str
    source_type: str = "full_text"  # "full_text" | "abstract_only"
    page: Optional[int] = None
    offsets: Optional[tuple[int, int]] = None
    exact_quote: str = ""
    document_hash: str = ""
    metric_name: Optional[str] = None
    value: Optional[str] = None
    unit: Optional[str] = None
    dataset: Optional[str] = None
    model: Optional[str] = None
    baseline: Optional[str] = None
    direction: Optional[str] = None
    nli_label: str = "neutral"
    entailment_score: Optional[float] = None
    nli_confidence: Optional[float] = None
    numerical_check: str = "not_applicable"  # "passed" | "failed" | "not_applicable"
    verdict: str = "unsupported"  # "verified" | "partially_supported" | "unsupported" | "contradicted"
    support_type: Optional[Literal["semantic", "quote"]] = None
    section: Optional[str] = None
    section_number: Optional[str] = None
    dimensions: dict[str, Literal["supported", "partial"]] = Field(default_factory=dict)
    method_attribution: Optional[str] = None
    experimental_condition: Optional[str] = None
    table_id: Optional[str] = None
    row_index: Optional[int] = None
    decimal_convention: Optional[str] = None
    original_language: Optional[str] = None
    original_quote: Optional[str] = None
    verification_checks: Optional[dict[str, Any]] = None
    table_headers: list[str] = Field(default_factory=list)
    column_header: Optional[str] = None
    units: Optional[str] = None
    footnotes: list[str] = Field(default_factory=list)
    source_version: Optional[str] = None
    population: Optional[str] = None
    reconciliation_status: Optional[Literal["consistent", "conflicting", "superseded", "unverified"]] = None
    conflict_group_id: Optional[str] = None
    missing_evidence_kind: Optional[Literal["verified_absence", "unverified_fetch_or_abstract"]] = None
    requirement_ids: list[str] = Field(default_factory=list)


class Passage(BaseModel):
    id: str
    paper_id: str
    page: int
    section: str = ""
    text: str
    embedding_idx: Optional[int] = None
    source_kind: str = "pdf"  # "pdf" or "abstract"
    char_start: int = 0
    char_end: int = 0
    document_hash: Optional[str] = None
    section_number: Optional[str] = None
    extraction_warnings: list[str] = Field(default_factory=list)


class Evidence(BaseModel):
    claim_id: str
    passage_id: str
    nli_label: str  # "entails" | "neutral" | "contradicts"
    entail_prob: float
    rerank_score: float = 0.0


class Claim(BaseModel):
    id: str
    text: str
    sub_question: str = ""
    objective_id: str = "obj-1"
    evidence: list[Evidence] = Field(default_factory=list)
    status: CitationStatus = CitationStatus.UNSUPPORTED


class StageStat(BaseModel):
    name: str
    started_at: str
    duration_ms: int
    in_count: int
    out_count: int
    error: Optional[str] = None
    attempt_id: Optional[str] = None
    attempt_number: Optional[int] = None
    ended_at: Optional[str] = None
    monotonic_start: Optional[float] = None
    monotonic_end: Optional[float] = None


class JobResult(BaseModel):
    papers: list[Paper] = Field(default_factory=list)
    passages_total: int = 0
    claims: list[Claim] = Field(default_factory=list)
    answer_text: str = ""
    status: str = "completed"  # completed | insufficient_evidence | failed
    stage_stats: list[StageStat] = Field(default_factory=list)
    failure_reason: Optional[str] = None


# ─── Paper / Passage ──────────────────────────────────────────────────────────


class PaperPassage(BaseModel):
    id: str
    page: int
    section: str = ""
    text: str
    paper_id: Optional[str] = None
    embedding_idx: Optional[int] = None
    source_kind: str = "pdf"
    char_start: int = 0
    char_end: int = 0
    document_hash: Optional[str] = None
    section_number: Optional[str] = None
    extraction_warnings: list[str] = Field(default_factory=list)


class Paper(BaseModel):
    id: str
    title: str
    authors: list[str]
    publicationYear: int
    journalConference: str
    doi: str
    source: str
    abstract: str
    pdfUrl: Optional[str] = None
    citationCount: int = 0
    claimsSupportedCount: int = 0
    evidenceCount: int = 0
    passages: Optional[list[PaperPassage]] = None
    passages_json: Optional[str] = None
    fullText: Optional[str] = None
    is_anchor: bool = False
    is_abstract_only: bool = False
    is_background: bool = False  # True for backfill papers below the relevance threshold
    internal_id: Optional[str] = None
    canonical_id: Optional[str] = None
    version: Optional[str] = None
    provider_urls: list[str] = Field(default_factory=list)
    document_hash: Optional[str] = None
    evidence_source: str = "none"
    objective_ids: list[str] = Field(default_factory=list)
    source_id: Optional[str] = None
    arxiv_id: Optional[str] = None
    semantic_scholar_id: Optional[str] = None
    openalex_id: Optional[str] = None
    doi_aliases: list[str] = Field(default_factory=list)
    arxiv_aliases: list[str] = Field(default_factory=list)
    paper_url: Optional[str] = None
    venue: Optional[str] = None
    is_open_access: bool = False
    publication_type: str = "article"
    pdf_status: str = "PENDING"
    evidence_status: str = "PENDING"
    relevance_score: float = 0.0
    relevance_reasons: list[str] = Field(default_factory=list)
    badgeNumber: Optional[int] = None

    @property
    def year(self) -> int:
        return self.publicationYear

    @property
    def citation_count(self) -> int:
        return self.citationCount


# ─── Citation & NLI ───────────────────────────────────────────────────────────


class AtomicClaimVerification(BaseModel):
    id: str
    atomicClaim: str
    matchedSentence: str
    verdict: EntailmentVerdict
    confidence: float
    reasoning: str


class Citation(BaseModel):
    id: str
    badgeNumber: int
    claim: str
    status: CitationStatus
    paperId: str
    paperTitle: str
    authors: str
    year: int
    page: int
    passage: str
    highlightSentence: str
    reason: Optional[str] = None
    atomicClaims: Optional[list[AtomicClaimVerification]] = None
    entailmentScore: Optional[float] = None
    extractionConfidence: Optional[float] = None
    evidence_id: Optional[str] = None
    objective_id: Optional[str] = None
    source_type: str = "full_text"
    document_hash: Optional[str] = None
    offsets: Optional[tuple[int, int]] = None
    support_type: Optional[Literal["semantic", "quote"]] = None
    section: Optional[str] = None
    section_number: Optional[str] = None


# ─── Report & Post-Generation Audit ───────────────────────────────────────────


class ComparisonRow(BaseModel):
    model: str
    architectureType: Optional[str] = None
    architectureTypeReason: Optional[str] = None
    dataset: str = "Not extracted"
    f1Score: str = "Not extracted"
    mapScore: str = "Not extracted"
    fpsThroughput: str = "Not extracted"
    parametersM: str = "Not extracted"
    gflops: str = "Not extracted"
    citationId: str = ""
    title: Optional[str] = None
    authors: Optional[str] = None
    year: Optional[str] = None
    venue: Optional[str] = None
    citationCount: Optional[str] = None


class MethodComparisonRow(BaseModel):
    """Evidence-backed method comparison row with benchmark context."""
    objective_id: str = ""
    method: str
    mechanism: str = "Not established"
    benchmark: str = "Not established"
    dataset: str = "Not established"
    model: str = "Not established"
    baseline: str = "Not established"
    reported_result: str = "Not established"
    external_tools: str = "Not established"
    failure_modes: str = "Not established"
    experimental_conditions: str = "Not established"
    limitations: str = "Not established"
    citation_id: str = ""
    evidence_ids: list[str] = Field(default_factory=list)
    source_type: str = "Not established"
    attribution: str = "Author-reported"


class EvidenceAppendixEntry(BaseModel):
    """Traceable claim-to-source provenance entry for the Evidence Appendix."""
    claim_id: str = ""
    claim: str
    citation: str
    paper_id: str = ""
    paper_title: str = ""
    page_or_source: str = "Abstract (Full-text unverified)"
    quote: str
    verdict: str
    entailment_score: Optional[float] = None
    numerical_check: str = "not_applicable"
    nli_label: Optional[str] = None
    verification_basis: Optional[str] = None


class AuditResult(BaseModel):
    """Post-generation final claim audit result computed over the final report."""
    passed: bool = True
    audited_claims_count: int = 0
    supported_claims_count: int = 0
    unsupported_claims_count: int = 0
    contradicted_claims_count: int = 0
    rejected_claims_count: int = 0
    direct_quotes_count: int = 0
    semantic_claims_count: int = 0
    structured_claims_count: int = 0
    citation_links_count: int = 0
    resolvable_citation_links_count: int = 0
    supporting_citation_links_count: int = 0
    published_evidence_ids: list[str] = Field(default_factory=list)
    nonfactual_framing_count: int = 0
    missing_citation_ids: list[str] = Field(default_factory=list)
    stale_citation_ids: list[str] = Field(default_factory=list)
    numerical_mismatches: list[str] = Field(default_factory=list)
    text_hygiene_issues: list[str] = Field(default_factory=list)
    integrity_ratio: Optional[float] = None
    integrity_display: str = "N/A (0/0 audited claims)"
    citation_support_display: str = "N/A (0/0 audited claims)"
    answer_completeness_display: str = "Not assessed"
    unresolved_attribution_count: int = 0
    full_text_claim_share: Optional[float] = None
    abstract_claim_share: Optional[float] = None
    issues: list[str] = Field(default_factory=list)
    repaired_actions: list[str] = Field(default_factory=list)


class RunManifest(BaseModel):
    """Operational telemetry & reproducibility manifest for a pipeline run."""
    run_id: str
    started_at: str
    completed_at: Optional[str] = None
    llm_provider: str = "none"
    llm_model: str = "none"
    nli_model: str = ""
    embedding_model: str = ""
    rerank_model: str = ""
    storage_ephemeral: bool = False
    cache_hits: int = 0
    cache_misses: int = 0
    request_counts: dict[str, int] = Field(default_factory=dict)
    stage_durations_ms: dict[str, int] = Field(default_factory=dict)
    retry_count: int = 0
    repair_count: int = 0
    budget_seconds: float = 240.0
    budget_exceeded: bool = False
    total_elapsed_ms: int = 0
    wall_time_ms: Optional[int] = None
    stage_work_ms: Optional[int] = None
    stage_attempts: list[dict[str, Any]] = Field(default_factory=list)
    retry_attempts: list[dict[str, Any]] = Field(default_factory=list)
    fallback_reason: Optional[str] = None
    planner_config: dict[str, Any] = Field(default_factory=dict)
    schema_validation: dict[str, Any] = Field(default_factory=dict)
    retrieval_trace: list[CandidateTrace] = Field(default_factory=list)
    missing_requirement_traces: list[MissingRequirementTrace] = Field(default_factory=list)
    stop_reasons: list[str] = Field(default_factory=list)
    publication_status: Optional[str] = None
    publication_path: Optional[str] = None


class ReportParagraph(BaseModel):
    text: str
    citations: list[Citation] = Field(default_factory=list)


class ReportSection(BaseModel):
    sectionTitle: str
    paragraphs: list[ReportParagraph]


class ResearchReport(BaseModel):
    original_question: str = ""
    executiveSummary: str
    methodology: str
    findings: list[ReportSection]
    comparisonTable: list[ComparisonRow] = Field(default_factory=list)
    method_comparison: list[MethodComparisonRow] = Field(default_factory=list)
    technique_comparison: list[dict[str, Any]] = Field(default_factory=list)
    research_coverage: str = ""
    insufficient_evidence: list[str] = Field(default_factory=list)
    missing_objectives: list[str] = Field(default_factory=list)
    evidence_limitations: list[str] = Field(default_factory=list)
    contradicted_findings: list[str] = Field(default_factory=list)
    source_distribution: dict[str, int] = Field(default_factory=dict)
    retrieval_warnings: list[str] = Field(default_factory=list)
    concept_coverage: dict[str, str] = Field(default_factory=dict)
    computationalRequirements: str = ""
    contradictoryEvidence: str = ""
    limitations: list[str] = Field(default_factory=list)
    conclusion: str
    references: list[Paper] = Field(default_factory=list)
    cited_references: list[Paper] = Field(default_factory=list)
    sources_consulted: list[Paper] = Field(default_factory=list)
    evidence_appendix: list[EvidenceAppendixEntry] = Field(default_factory=list)
    integrity_definition: str = ""
    integrity_display: str = "N/A"
    integrity_numerator: int = 0
    integrity_denominator: int = 0
    full_text_claim_share: Optional[float] = None
    abstract_claim_share: Optional[float] = None
    audit_frozen: bool = False
    anchor_by_objective: dict[str, str] = Field(default_factory=dict)
    objective_coverage: dict[str, ObjectiveCoverage] = Field(default_factory=dict)
    audit_snapshot: Optional[AuditResult] = None
    publication_status: Optional[str] = None
    publication_path: Optional[str] = None
    stop_reasons: list[str] = Field(default_factory=list)
    requested_requirements: list[RequestedRequirement] = Field(default_factory=list)
    missing_requirement_traces: list[MissingRequirementTrace] = Field(default_factory=list)
    conflicting_findings: list[dict[str, Any]] = Field(default_factory=list)


# ─── Research Investigation ───────────────────────────────────────────────────


class ResearchInvestigation(BaseModel):
    id: str
    question: str
    depth: ResearchDepth
    sources: list[ResearchSource]
    status: str  # in_progress | completed | insufficient_evidence | failed
    papersAnalyzed: int = 0
    totalPapers: int = 0
    evidenceItems: int = 0
    verifiedClaims: int = 0
    partiallySupportedClaims: int = 0
    unsupportedClaims: int = 0
    contradictedClaims: int = 0
    potentialConflicts: int = 0
    citationCoverage: float = 0.0
    
    # ── Detailed Coverage Metrics ──
    papers_discovered: int = 0
    unique_papers: int = 0
    relevant_papers: int = 0
    full_text_papers: int = 0
    evidence_bearing_papers: int = 0
    candidate_claims: int = 0
    verified_claims: int = 0
    contradicted_claims: int = 0
    insufficient_claims: int = 0
    citation_integrity: float = 0.0
    citation_integrity_display: str = "N/A"
    integrity_definition: str = ""
    integrity_denominator: int = 0
    full_text_claim_share: Optional[float] = None
    abstract_claim_share: Optional[float] = None
    evidence_coverage: float = 0.0
    research_depth: float = 0.0
    research_confidence: str = "MEDIUM"
    source_status: dict[str, str] = Field(default_factory=dict)
    concept_coverage: dict[str, str] = Field(default_factory=dict)
    retrieval_warnings: list[str] = Field(default_factory=list)
    acquisition_records: list[AcquisitionRecord] = Field(default_factory=list)
    diagnostic_counters: Optional[DiagnosticCounters] = None
    coverage_by_objective: dict[str, ObjectiveCoverage] = Field(default_factory=dict)
    audit_results: Optional[AuditResult] = None
    manifest: Optional[RunManifest] = None

    uncitedSentences: int = 0
    passages_total: int = 0
    failure_reason: Optional[str] = None
    anchor_paper_id: Optional[str] = None
    stage_stats: list[StageStat] = Field(default_factory=list)
    createdAt: str
    updatedAt: str
    pipeline: list[PipelineStep] = Field(default_factory=list)
    report: Optional[ResearchReport] = None
    debug: Optional[dict[str, Any]] = None

    @property
    def passagesTotal(self) -> int:
        return self.passages_total



# ─── API Request/Response Schemas ─────────────────────────────────────────────


class StartResearchRequest(BaseModel):
    question: str = Field(..., min_length=10, max_length=500)
    depth: ResearchDepth = ResearchDepth.STANDARD
    sources: list[ResearchSource] = Field(
        default=[ResearchSource.ARXIV, ResearchSource.SEMANTIC_SCHOLAR, ResearchSource.OPENALEX]
    )


class GenerateReportRequest(BaseModel):
    investigation_id: str


class IntegrityMetrics(BaseModel):
    citationCoverage: float
    verifiedClaims: int
    partiallySupportedClaims: int
    unsupportedClaims: int
    contradictedClaims: int
    totalAtomicClaims: int
    entailedAtomicClaims: int
    potentialConflicts: int
    uncitedSentences: int
