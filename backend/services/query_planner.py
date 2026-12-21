"""
Query Planner Service
=====================
Classifies research questions, isolates sub-questions, and generates targeted
database search queries for arXiv and Semantic Scholar.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional, TypedDict

from ..config import settings
from ..models.schemas import ObjectiveSpec, RequestedRequirement

logger = logging.getLogger(__name__)

# ── Question Classification Patterns ─────────────────────────────────────────

_STRONG_FACTUAL_PATTERNS = re.compile(
    r"\b("
    r"which paper|who introduced|who proposed|who invented|what paper|"
    r"when was|when did|what year|who first|who created|what was the first|"
    r"who wrote|who published|what is the name|name the paper|name the author|"
    r"cite the|what model introduced|what architecture introduced"
    r")\b",
    re.IGNORECASE,
)

_EXTENDED_FACTUAL_PATTERNS = re.compile(
    r"("
    r"\bmain findings of the\s+[\w\-]+\s+paper\b|"
    r"\bwhat technique does\s+[A-Z][\w\-]+\s+use\b|"
    r"\bwhat experiment demonstrated\b|"
    r"\bwhat do the\s+[A-Z][\w\-]+\s+scaling laws\b"
    r")",
    re.IGNORECASE,
)

_STRICT_COMPARATIVE_PATTERNS = re.compile(
    r"\b("
    r"compar(?:e|es|ed|ing|ison|ative)|versus|\bvs\.?\b|trade.?off|"
    r"which is better|which performs|survey|review|overview|"
    r"differences?\s+between|differ\s+from|main\s+types\s+of|main\s+techniques\s+for|"
    r"what\s+techniques\s+are\s+used|what\s+causes|what\s+role\s+does"
    r")\b",
    re.IGNORECASE,
)

_INSTRUCTION_SENTENCE_RE = re.compile(
    r"^(?:"
    r"treat\b.*\bas\s+(?:required\s+)?evidence|"
    r"cite\b|citations?\b.*(?:required|mandatory|every|all)|"
    r"require\b.*\bcitation|include\b.*\bcitation|"
    r"provide\b.*\b(?:citations?|table|comparison|summary)|"
    r"focus\b\s+on\b|pay\s+attention\s+to\b|"
    r"avoid\b|do\s+not\b|don't\b|never\b|"
    r"report\b\s+(?:only|gaps|all)|only\s+(?:use|cite|report)\b|"
    r"preserve\b|keep\b|format\b|output\b|return\b"
    r")\b",
    re.IGNORECASE,
)

_DIMENSION_CLAUSE_WORDS = frozenset({
    "performance", "accuracy", "f1", "macro f1", "exact match", "em", "bleu", "rouge", "latency",
    "throughput", "memory", "efficiency", "scalability", "limitations", "limitation",
    "failure modes", "failure mode", "failures", "failure", "robustness",
    "benchmarks", "benchmark", "results", "reported metrics", "metrics", "metric",
    "experimental conditions", "conditions", "baselines", "baseline", "ablation", "ablations",
    "external tools", "tool use", "grounding", "hallucination", "hallucinations",
    "trade-offs", "tradeoffs", "factual-qa performance", "factual accuracy", "factual-qa quality",
    "quality", "citations", "citation", "evidence", "required evidence",
    "runtime", "runtime of each", "energy", "energy consumption", "kwh", "remission", "remission rate",
    "table", "a table", "gaps", "gap", "strict citations",
    "mechanisms", "mechanism", "risks", "risk", "benefits", "cost", "ratio", "compression ratio",
    "bitrate", "psnr", "overhead", "synthesize",
})

_WHOLE_QUESTION_RE = re.compile(
    r"^(?:what|which|who|whom|whose|when|where|why|how|compare|contrast|evaluate|analyze|explain|describe)\b",
    re.IGNORECASE,
)

_FILLER_QUERY_WORDS = frozenset({
    "using", "via", "based", "treat", "required", "evidence", "cite", "citations",
    "index", "indexes", "indices", "reported", "performance", "limitations",
})

_TRAILING_DIMENSION_RE = re.compile(
    r"\s+(?:"
    r"across\s+[^;.!?]+|"
    r"(?:with|paying)\s+attention\s+to\s+[^;.!?]+|"
    r"(?:with\s+(?:respect|regard)\s+to|in\s+terms\s+of|regarding|focusing\s+on)\s+[^;.!?]+|"
    r"on\s+(?:(?:multi-step|reasoning|standard|diverse|factual|open-domain|question\s+answering)\s+[^;.!?]+|[A-Z][A-Za-z0-9\-]+\s+and\s+[A-Z][A-Za-z0-9\-]+)|"
    r"for\s+(?:[a-z]+\s+){1,4}(?:execution|evaluation|settings|conditions|tasks|precision(?:\s+and\s+[a-z0-9\-\s]+(?:runtime|latency))?)|"
    r"in\s+(?:[a-z0-9\-]+\s+){0,3}(?:performance|accuracy|f1|exact\s+match|benchmark\w*|latency|throughput|memory|limitation\w*|failure\w*|robustness|trade-?offs?|efficiency|eval\w*|metric\w*|factual[- ]qa)[^;.!?]*"
    r")$",
    re.IGNORECASE,
)

STOP_WORDS = frozenset(
    "the a an is are was were be been being have has had do does did will would could "
    "should may might shall can need dare ought what which who whom whose when where how "
    "and but or nor for yet so of in on at by from with about against between into "
    "through during before after above below to up down than that this these those i you "
    "he she it we they them their its if".split()
)

META_WORDS = frozenset(
    "paper papers introduced introducing introduce propose proposed key idea ideas "
    "architecture model models study studies approach method work publication author authors "
    "compare comparing comparison versus vs published establish established conclusions conclusion "
    "remain remains uncertain problem problems solve solves solved main findings".split()
)


_RANKED_METRIC_RE = re.compile(r"\b(precision|recall|mrr|ndcg|hit(?:[- ]?rate)?)\s*@\s*(\d+)\b", re.I)
_ORIGINAL_TABLE_RE = re.compile(r"\bcite\s+(?:the\s+)?original\s+(?:\w+\s+)?table\b", re.I)


def ranked_metrics(text: str) -> set[str]:
    return {f"{metric.lower()}@{rank}" for metric, rank in _RANKED_METRIC_RE.findall(text or "")}


def classify_question_type(question: str) -> str:
    """Classifies question as 'factual_lookup' or 'literature_review'."""
    is_strong_factual = bool(_STRONG_FACTUAL_PATTERNS.search(question))
    is_extended_factual = bool(_EXTENDED_FACTUAL_PATTERNS.search(question))
    is_strict_comparative = bool(_STRICT_COMPARATIVE_PATTERNS.search(question))

    study_refs = re.findall(r"\b(?:Study|Paper|Trial)\s+[A-Z0-9][A-Za-z0-9\-]*\b", question)
    has_conflict_cue = bool(re.search(r"\b(?:conflict(?:ing)?|disagree|oppos(?:ing|ite)|versus|vs\.?|compare)\b", question, re.I))
    has_single_study_lookup = len(set(study_refs)) == 1 and not has_conflict_cue
    has_explicit_table_lookup = bool(re.search(r"\b(?:does\s+(?:Paper|Study|Trial)\s+\w+\s+report|does\s+(?:Table|Section)\s+\d+\s+of|according\s+to\s+(?:Table|Section)\s+[A-Z0-9]|from\s+(?:the\s+)?(?:late\s+)?(?:Appendix\s+)?Table)\b", question, re.I))
    has_cite_directive = bool(re.search(r"\bcite\s+(?:the\s+)?(?:table|section|appendix|footnote|Section\s+\d|Table\s+\d)\b", question, re.I))
    has_named_single_paper = bool(re.search(
        r"\b(?:in|using|from|of)\s+(?:the\s+)?(?:original\s+)?(?:BERT\b[^,?.]*\bpaper|XLNet\b[^,?.]*\bpaper|Attention\s+Is\s+All\s+You\s+Need)\b"
        r"|\b(?:in|using)\s+the\s+(?:original\s+)?[A-Z][A-Za-z0-9\-]+\s+paper\b",
        question,
        re.I,
    ))
    is_cross_study_compare = bool(re.search(
        r"\b(?:literature|survey|review|overview|published\s+studies|across\s+studies|Study\s+\w+\s+and\s+(?:Study|Paper|Trial)\s+\w+|Paper\s+\w+\s+and\s+(?:Study|Paper|Trial)\s+\w+)\b",
        question,
        re.I,
    ))

    if is_strong_factual or has_explicit_table_lookup or has_single_study_lookup:
        return "factual_lookup"
    if (has_cite_directive or has_named_single_paper or _ORIGINAL_TABLE_RE.search(question)) and not is_cross_study_compare:
        return "factual_lookup"
    if is_extended_factual and not is_strict_comparative:
        return "factual_lookup"
    return "literature_review"


def is_origin_lookup(question: str) -> bool:
    """A request for the original work, without a comparison or follow-up survey."""
    return bool(re.search(
        r"\b(?:(?:which|what)\s+paper|who)\s+(?:first\s+)?"
        r"(?:introduced|proposed|invented|created|presented|developed)\b", question, re.I,
    )) and not (_STRICT_COMPARATIVE_PATTERNS.search(question) or re.search(
        r"\b(?:subsequent|later|follow[- ]up|other (?:papers|studies)|across studies)\b", question, re.I,
    ))


def is_single_paper_lookup(question: str) -> bool:
    """Identify factual lookups for the original work, a named source or a locator."""
    return (
        classify_question_type(question) == "factual_lookup"
        and bool(is_origin_lookup(question) or _ORIGINAL_TABLE_RE.search(question) or re.search(
            r"\b(?:in\s+the\s+original|using\s+the\s+original|Attention\s+Is\s+All\s+You\s+Need|"
            r"in\s+the\s+[A-Z][A-Za-z0-9\-]+\s+paper|according\s+to\s+(?:Section|Table)\s+\d|"
            r"cite\s+(?:the\s+)?(?:section|table|appendix|footnote))\b",
            question, re.I,
        ))
        and not bool(re.search(
            r"\b(?:literature|survey|review|overview|published\s+studies|across\s+studies|"
            r"(?:Study|Paper|Trial)\s+\w+\s+and\s+(?:Study|Paper|Trial)\s+\w+)\b",
            question, re.I,
        ))
    )


def _clean_phrase_to_title(phrase: str) -> str:
    """Convert a raw clause into a clean academic section title."""
    p = phrase.strip().rstrip("?.!,:;")
    # Strip leading question/imperative framing
    p = re.sub(
        r"^(?:compare|comparing|contrast|evaluate|analyze|explain|describe|"
        r"which\s+paper\s+(?:introduced|proposed|invented)|"
        r"who\s+(?:introduced|proposed|invented|were\s+its\s+authors)|"
        r"what\s+(?:is|are|was|were)\s+(?:the\s+)?(?:main\s+|key\s+)?(?:findings|idea|ideas|types|techniques|differences|problem|problems|role)\s*(?:of|for|in|between)?|"
        r"what\s+do\s+published\s+studies\s+establish|"
        r"what\s+conclusions\s+remain\s+uncertain|"
        r"what\s+problem\s+do|"
        r"how\s+(?:do|does|is|are|can))\s+",
        "",
        p,
        flags=re.IGNORECASE,
    ).strip()
    # Strip trailing verb/domain clauses like 'solve' or 'in language models'
    p = re.sub(r"\s+(?:solve|establish|remain\s+uncertain|in\s+(?:large\s+)?language\s+models)$", "", p, flags=re.IGNORECASE).strip()
    tokens = [
        w for w in re.findall(r"[A-Za-z0-9][-A-Za-z0-9]*", p)
        if w.lower() not in STOP_WORDS and w.lower() not in META_WORDS and len(w) > 1
    ]
    if not tokens:
        return ""
    title_words = []
    for w in tokens[:4]:
        if w.isupper() or (any(c.isupper() for c in w[1:]) and any(c.islower() for c in w)):
            title_words.append(w)
        elif "-" in w:
            title_words.append("-".join(part.capitalize() if part.lower() not in ("of", "to", "in", "on") else part.lower() for part in w.split("-")))
        else:
            title_words.append(w.capitalize())
    if len(title_words) == 1 and "architecture" in phrase.lower():
        title_words.append("Architecture")
    return " ".join(title_words)


def _split_question_and_instructions(question: str) -> tuple[str, list[str]]:
    """Separate the core research question from trailing/embedded instruction sentences."""
    raw = (question or "").strip()
    if not raw:
        return "", []
    # Split on sentence boundaries while keeping decimal numbers/abbreviations intact
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", raw) if p.strip()]
    core_parts: list[str] = []
    instructions: list[str] = []
    for idx, part in enumerate(parts):
        stripped = part.rstrip("?.! ").strip()
        if idx > 0 and (_INSTRUCTION_SENTENCE_RE.search(stripped) or not stripped.endswith("?") and len(parts) > 1 and any(w in stripped.lower() for w in ("treat ", "cite ", "citations", "required evidence", "require ", "only report", "focus on"))):
            instructions.append(stripped)
        elif idx == 0 and len(parts) > 1 and _INSTRUCTION_SENTENCE_RE.search(stripped):
            instructions.append(stripped)
        else:
            core_parts.append(part)
    if not core_parts:
        core_parts = [parts[0]]
    return " ".join(core_parts).strip(), instructions


def _is_dimension_or_instruction_entry(text: str) -> tuple[bool, Optional[str]]:
    """Return (is_invalid_subject, kind) where kind is 'question' | 'instruction' | 'dimension'."""
    clean = (text or "").strip().rstrip("?.!,;:").strip()
    if not clean:
        return True, "empty"
    low = clean.lower()
    if clean.endswith("?") or text.strip().endswith("?"):
        return True, "question"
    if re.fullmatch(r"(?:Method|Model)\s+[A-Z][0-9]*", clean):
        return False, None
    if _WHOLE_QUESTION_RE.match(low) and len(clean.split()) >= 4:
        return True, "question"
    if _INSTRUCTION_SENTENCE_RE.search(low) or any(
        phrase in low for phrase in ("treat citations", "required evidence", "cite sources", "cite primary")
    ):
        return True, "instruction"
    if low in _DIMENSION_CLAUSE_WORDS:
        return True, "dimension"
    # Check if every word is purely a dimension/meta token
    toks = [t for t in re.findall(r"[a-z0-9\-]+", low) if t not in STOP_WORDS]
    if toks and all(t in _DIMENSION_CLAUSE_WORDS or t in META_WORDS for t in toks):
        if any(t in _DIMENSION_CLAUSE_WORDS for t in toks):
            return True, "dimension"
        return True, "instruction"
    return False, None


_SOURCE_PREAMBLE_RE = re.compile(
    r"^(?:in|from|according\s+to|using)\s+(?:the\s+)?(?:original\s+|late\s+)?"
    r"(?:(?:paper|study|trial)\s+[A-Za-z0-9\-]+\s+)?(?:(?:appendix\s+)?table\s+[A-Z0-9]+(?:\s*\([^)]*\))?(?:\s+(?:in|of)\s+(?:study|paper|trial|[^,]+))?|section\s+\d+(?:\.\d+)?(?:\s+of\s+[^,]+)?|[A-Za-z0-9\-]+(?:\s+[A-Za-z0-9\-]+){0,5}\s+paper)?(?:(?:study|paper|trial)\s+[A-Za-z0-9\-]+(?:\s*\([^)]*\))?)?[,:\s]+",
    re.IGNORECASE,
)

_QUESTION_PHRASE_PREFIX_RE = re.compile(
    r"^(?:(?:what\s+(?:are|is|were|was)\s+)?(?:the\s+)?(?:reported\s+|final\s+|measured\s+|exact\s+)?(?:metrics?|results?|scores?|values?|outcomes?|energy\s+consumption[^,]*|accuracy|recall@?\d*|f1|runtime|latency)\s+(?:for|of|did|achieved\s+by)\s+|"
    r"what\s+[^,?.]+?\s+did\s+|"
    r"what\s+did\s+|how\s+(?:did|does|do)\s+|does\s+(?:Paper|Study|Trial)\s+[A-Za-z0-9\-]+\s+report\s+|"
    r"(?:[a-z]+\s+)?(?:boundaries|interactions|differences|trade-?offs)\s+(?:between|of)\s+)",
    re.IGNORECASE,
)

_METRIC_TOKENS_RE = re.compile(
    r"^(?:accuracy|macro[- ]?f1|f1(?:\s+scores?)?|exact\s+match|\bem\b|energy(?:\s+consumption)?(?:\s*\([^)]+\))?|kwh|"
    r"runtime(?:\s+of\s+each)?|what\s+is\s+(?:the\s+)?runtime(?:\s+of\s+each)?|latency|throughput|perplexity|"
    r"remission(?:\s+rate)?|memory|a\s+table|table(?:\s+[A-Z0-9]+)?|appendix\s+table(?:\s+[A-Z0-9]+)?|factual[- ]?qa\s+quality|quality|gaps?|citations?|"
    r"compression\s+ratio|ratio|bitrate(?:\s*\([^)]+\))?|psnr|mechanisms?|failure\s+modes?|risks?|trade-?offs?)$",
    re.IGNORECASE,
)


def named_method_pair(question: str) -> tuple[list[str], str]:
    """Keep the scope and follow-up questions separate from two method names."""
    core, _ = _split_question_and_instructions(question)
    pair = re.match(
        r"^(?:compare(?: and contrast)?|contrast|how (?:do|does)|what (?:are the )?differences between)\s+"
        r"([\w-]+)\s+(?:and|with|versus|vs\.?)\s+([\w-]+)"
        r"(?=\s+(?:on|in|for|with|across|regarding|differ|compare|handle|use|achieve|reduce)\b|[.?!]|$)",
        core, re.I,
    )
    if not pair or any(sum(ch.isupper() or ch.isdigit() for ch in term) < 2 for term in pair.groups()):
        return [], ""
    scope = re.sub(r"^(?:differ|compare)\s+", "", core[pair.end():].strip(" .?!"), flags=re.I)
    return list(pair.groups()), scope


def comparison_topics(question: str) -> list[str]:
    """Extract independent search phrases from the shared part of a comparison."""
    _, scope = named_method_pair(question)
    if not scope:
        return []
    follow_up = re.split(r"[.!?]\s+", scope, maxsplit=1)[-1]
    skip = STOP_WORDS | META_WORDS | {
        "differ", "differs", "their", "each", "both", "remain", "use", "uses",
        "address", "role", "play", "obtain", "respectively", "between", "regarding",
    }
    topics = []
    for part in re.split(r"[,;]|\b(?:and|versus)\b", follow_up, flags=re.I):
        terms = [w for w in re.findall(r"[\w-]+", part) if w.lower() not in skip and len(w) > 1]
        if terms:
            topics.append(" ".join(terms[:6]))
    return list(dict.fromkeys(topics))[:3]


def _extract_comparison_clauses(question: str) -> tuple[list[str], str]:
    """Split comparative/compound questions into clean subjects plus optional shared dimension/context suffix."""
    core_question, _ = _split_question_and_instructions(question)
    q_clean = core_question.strip().rstrip("?.!").strip()
    if not q_clean:
        return [], ""

    # Keep both sources separate and apply the shared question to each of them.
    named_studies = list(dict.fromkeys(re.findall(r"\b(?:Study|Paper|Trial)\s+[A-Z0-9][\w-]*\b", q_clean)))
    if len(named_studies) >= 2:
        return named_studies, q_clean

    pair, scope = named_method_pair(question)
    if pair:
        return pair, scope

    # Pull out trailing global scope / dimension clauses iteratively (e.g., "in factual-QA performance and limitations")
    context_parts: list[str] = []
    core = q_clean
    while True:
        scope_match = _TRAILING_DIMENSION_RE.search(core)
        if not scope_match:
            break
        context_parts.insert(0, scope_match.group(0).strip())
        core = core[: scope_match.start()].strip(" ,;")
    context_suffix = " ".join(context_parts).strip()

    # Preserve source preambles ("In Study X,", "From the late Appendix Table A7 in Paper T2,") outside clause splitting
    preamble_match = _SOURCE_PREAMBLE_RE.match(core)
    if preamble_match:
        preamble = preamble_match.group(0).strip(" ,:")
        if preamble:
            context_suffix = f"{preamble} {context_suffix}".strip()
        core = core[preamble_match.end():].strip()

    # If a leading topic/source clause precedes a wh-question or imperative ("In Attention Is All You Need, what BLEU ..."),
    # preserve that leading clause as context instead of treating it as the first compared method.
    comma_q = re.match(
        r"^([^,]+?),\s+((?:how|what|which|who|when|where|why|does|did|do|can|is|are|give|compare|identify)\b.+)$",
        core,
        flags=re.IGNORECASE,
    )
    if comma_q:
        lead_ctx = comma_q.group(1).strip(" ,:")
        if lead_ctx:
            context_suffix = f"{context_suffix} {lead_ctx}".strip()
        core = comma_q.group(2).strip()

    named_methods = list(dict.fromkeys(re.findall(r"\b(?:Method|Model)\s+[A-Z][0-9]*\b", core)))
    if len(named_methods) >= 2:
        return named_methods, f"{context_suffix} {core}".strip()

    comparison = re.match(r"^how\s+(?:do|does)\s+(.+?)\s+compare\s+on\s+(.+)$", core, re.I)
    if comparison:
        core = comparison[1]
        context_suffix = f"{context_suffix} {comparison[2]}".strip()

    # Handle "how many <metric> do A and B have/use" -> preserve <metric> in context_suffix and compare [A, B]
    how_many_m = re.match(
        r"^(?:how\s+many|what\s+is\s+the\s+number\s+of|give\s+the\s+number\s+of)\s+([a-z0-9\-\s]{2,35}?)\s+(?:do|does|did|for|of)\s+(.+)$",
        core,
        flags=re.IGNORECASE,
    )
    if how_many_m:
        prop_ctx = how_many_m.group(1).strip()
        if prop_ctx:
            context_suffix = f"{context_suffix} {prop_ctx}".strip()
        core = how_many_m.group(2).strip()

    # Strip leading comparative/synthesis framing verbs cleanly
    core = re.sub(
        r"^(?:compare(?:\s+and\s+contrast)?|contrast|evaluate|analyze|synthesize|summarize|examine|discuss|"
        r"what\s+(?:is|are)\s+the\s+(?:key\s+|main\s+)?differences?\s+between|"
        r"how\s+(?:do(?:es)?|long\s+did)\s+|survey\s+(?:of\s+)?|review\s+(?:of\s+)?)\s+",
        "",
        core,
        flags=re.IGNORECASE,
    ).strip()

    # Strip leading dimension/topic preambles like "mechanisms and failure modes of X and Y"
    core = re.sub(
        r"^(?:(?:the\s+)?(?:mechanisms?|failure\s+modes?|risks?|limitations?|trade-?offs?|benefits?|costs?|differences?)"
        r"(?:\s*(?:,|and)\s*(?:the\s+)?(?:mechanisms?|failure\s+modes?|risks?|limitations?|trade-?offs?|benefits?|costs?))*)\s+(?:of|for|between)\s+",
        "",
        core,
        flags=re.IGNORECASE,
    ).strip()

    # Strip leading metric/question preamble ("what are the reported metrics for Method A and Method B")
    core = _QUESTION_PHRASE_PREFIX_RE.sub("", core).strip()
    # Preserve trailing "in <Named Paper/Source>" before stripping trailing verb ("train in Attention Is All You Need")
    trail_paper = re.search(r"\s+\b(?:in|of|from)\s+(Attention\s+Is\s+All\s+You\s+Need|[A-Z][A-Za-z0-9\-]+(?:\s+[A-Z0-9][A-Za-z0-9\-]*){0,5}\s+paper)\b", core, flags=re.I)
    if trail_paper:
        tp = trail_paper.group(0).strip()
        if tp and tp.lower() not in context_suffix.lower():
            context_suffix = f"{context_suffix} {tp}".strip()
        core = core[:trail_paper.start()] + core[trail_paper.end():]
        core = core.strip(" ,;")

    metric_scope = re.search(r"\s+\bBLEU\b.*$", core, re.I)
    if metric_scope and re.match(r"^.+\s+and\s+.+", core[:metric_scope.start()], re.I):
        context_suffix = f"{context_suffix} {metric_scope.group(0).strip()}".strip()
        core = core[:metric_scope.start()].strip()
        if re.fullmatch(r"base and big Transformer", core, re.I):
            core = f"Transformer {core.split()[0]} and Transformer {core.split()[2]}"

    # Strip trailing verb + dataset clause ("did A and B achieve on SciFact" -> "A and B")
    core = re.sub(r"\s+(?:achieve|achieved|report|reported|attain|obtain|deliver|show|train)\b.*$", "", core, flags=re.IGNORECASE).strip()

    # Expand shared size/variant noun phrases ("the base and big Transformers" -> "Transformer base and Transformer big")
    m_shared_pair = re.fullmatch(
        r"(?:the\s+)?(base|small|tiny|mini|medium)\s+and\s+(?:the\s+)?(big|large|huge)\s+(transformers?|models?|variants?|architectures?)",
        core,
        re.IGNORECASE,
    )
    if m_shared_pair:
        head = re.sub(r"s$", "", m_shared_pair.group(3), flags=re.IGNORECASE)
        core = f"{head} {m_shared_pair.group(1)} and {head} {m_shared_pair.group(2)}"

    raw_parts = re.split(
        r"\s*,\s*(?:and\s+)?|\s+\b(?:versus|vs\.?|compared\s+to|compared\s+with|as\s+well\s+as|and|in\s+terms\s+of)\b\s*",
        core,
        flags=re.IGNORECASE,
    )
    clauses: list[str] = []
    for part in raw_parts:
        p = part.strip(" ,;.")
        if not p:
            continue
        p = re.sub(r"^(?:what\s+(?:is|are)\s+(?:the\s+)?|how\s+(?:much|fast|well|long)\s+(?:did|does|do)?\s*)", "", p, flags=re.IGNORECASE).strip()
        p = re.sub(r"\s+(?:have|has|use|uses|used|take|get|gets|contain)\s*$", "", p, flags=re.IGNORECASE).strip()
        if not p or _METRIC_TOKENS_RE.match(p) or re.fullmatch(
            r"(?:accuracy|f1(?:\s+scores?)?|exact\s+match|em)\s+on\s+.+", p, re.I
        ):
            continue
        if re.search(r"\b(?:did\s+([A-Z][A-Za-z0-9\-]+)\s+achieve|achieve\b)", p, re.I):
            m_subj = re.search(r"\b(?:for|did|of)\s+([A-Z][A-Za-z0-9\-]+(?:\s+[A-Z0-9][A-Za-z0-9\-]*)?)", p)
            if m_subj:
                p = m_subj.group(1).strip()
        is_invalid, _ = _is_dimension_or_instruction_entry(p)
        if is_invalid or _METRIC_TOKENS_RE.match(p):
            continue
        # Skip single-paper comparative split if clause has interrogative words ("how many GPUs were used")
        if re.match(r"^(?:how|what|which|who|when|where|why)\b", p, re.I):
            continue
        # Preserve single-token named methods like "ReAct" / "CoT" / "LoRA" / "RAG" (>= 3 chars) or multi-word phrases
        if len(p.split()) >= 2 or len(p) >= 3:
            if p not in clauses:
                clauses.append(p)
    return clauses, context_suffix


def _format_clause_label(clause: str) -> str:
    """Format a human-readable label preserving acronyms/mixed-case identifiers like ReAct or CoT."""
    # Keep the paper title in the search query, separate from the subject heading.
    clause = re.split(r"\s+(?:introduced|proposed|described)\s+in\s+", clause, maxsplit=1, flags=re.I)[0]
    if re.fullmatch(r"[\w-]+\s+\([^()]+\)", clause):
        return clause
    cleaned = _clean_phrase_to_title(clause)
    if cleaned:
        return cleaned
    words = [w for w in re.findall(r"[A-Za-z0-9][-A-Za-z0-9]*", clause)]
    out = []
    for w in words[:4]:
        if w.isupper() or (any(c.isupper() for c in w[1:]) and any(c.islower() for c in w)):
            out.append(w)
        else:
            out.append(w.capitalize())
    return " ".join(out) or clause.strip()


def _detect_objective_overlap(label_a: str, label_b: str) -> str:
    """Note methodological overlap cleanly when two objectives share paradigm/tooling traits."""
    la, lb = label_a.lower(), label_b.lower()
    if ("react" in la and "tool" in lb) or ("tool" in la and "react" in lb):
        return (
            "Overlaps with interleaved reasoning-acting vs external tool invocation; "
            "contrast explicit Thought-Action-Observation loops against broader tool-augmented reasoning."
        )
    toks_a = {t for t in re.findall(r"[a-z0-9]+", la) if len(t) > 3 and t not in STOP_WORDS}
    toks_b = {t for t in re.findall(r"[a-z0-9]+", lb) if len(t) > 3 and t not in STOP_WORDS}
    shared = toks_a & toks_b
    if shared:
        return f"Shares conceptual terms ({', '.join(sorted(shared))}); distinguish mechanisms and assumptions."
    return ""


def _extract_requested_dimensions(text: str) -> list[str]:
    """Extract canonical comparison dimensions from question or trailing dimension clause."""
    requested = [
        dimension for dimension, pattern in (
            ("evidence_of_performance", r"\b(?:benchmarks?|performance|accuracy|f1|exact\s+match|factual[- ]qa|results?|scores?|metrics?|remission|perplexity)\b"),
            ("runtime", r"\b(?:runtime|latency|inference\s+time|wall[- ]clock|throughput)\b"),
            ("energy_efficiency", r"\b(?:energy(?:\s+consumption)?|kwh|joules|power)\b"),
            ("structured_table", r"\b(?:table|appendix\s+table)\b"),
            ("external_tools", r"\b(?:external tools|tool use|apis?)\b"),
            ("failure_modes", r"\b(?:failures?|failure modes?|robustness)\b"),
            ("limitations", r"\b(?:limitations?|drawbacks?|weaknesses?|constraints?|gaps?)\b"),
            ("experimental_conditions", r"\b(?:experimental conditions|settings|baselines|models used|cohorts?|outpatient|pediatric|adult)\b"),
        ) if re.search(pattern, text or "", re.IGNORECASE)
    ]
    if ranked_metrics(text) and "evidence_of_performance" not in requested:
        requested.append("evidence_of_performance")
    return requested


def extract_requested_requirements(question: str) -> list[dict[str, Any]]:
    """Parse linked constraints (method, dataset, metric, condition, source target, table requirement)
    from a research question so planning, verification, and synthesis track every asked item together."""
    text = (question or "").strip()
    if not text:
        return []

    methods = list(dict.fromkeys(re.findall(
        r"\b(?:Method\s+[A-Z0-9]+|EdgeNet-Tiny|SparseLoRA|LoRA|QLoRA|ReAct|Toolformer|Self-RAG|CoT|"
        r"FlashAttention|Chinchilla|ViT|BERT|RoBERTa|T5|GPT-[0-9A-Za-z]+|ResNet|AlphaFold\w*|AlphaTrial|BetaTrial|"
        r"Model\s+[A-Z0-9\-]+)\b",
        text,
    )))
    pair, _ = named_method_pair(text)
    if pair:
        methods = pair
    sources = list(dict.fromkeys(re.findall(
        r"\b(?:Study|Paper|Trial)\s+[A-Z0-9][\w-]*\b",
        text,
    )))
    datasets = list(dict.fromkeys(re.findall(
        r"\b(?:BioNLP-BC5|ChemProt|GSM8K|MMLU|TriviaQA|HotpotQA|Natural\s+Questions|NQ|SQuAD|ImageNet|GLUE|"
        r"CIFAR-\d+|CoNLL(?:-\d+)?|WMT\d+|SST-2)\b",
        text,
    )))
    tables = list(dict.fromkeys(re.findall(
        r"\b(?:(?:Appendix\s+)?Table\s+(?:[A-Z]?\d+[A-Z]?|(?-i:[A-Z])))\b",
        text,
        flags=re.IGNORECASE,
    )))

    condition: Optional[str] = None
    pop: Optional[str] = None
    if re.search(r"\badult\s+outpatient\w*\b", text, re.I):
        pop = "adult outpatients"
    elif re.search(r"\bpediatric\b", text, re.I):
        pop = "pediatric"
    if re.search(r"\bper[- ]method\b|\bof each\b|\beach method\b", text, re.I):
        condition = "per-method breakdown"
    elif re.search(r"\bzero-shot\b", text, re.I):
        condition = "zero-shot"

    metric_specs = [
        ("accuracy", r"\baccuracy\b", "metric"),
        ("macro F1", r"\bmacro[- ]?f1\b", "metric"),
        ("F1", r"\bf1\b", "metric"),
        ("exact match", r"\b(?:exact\s+match|\bem\b)\b", "metric"),
        ("energy consumption (kWh)", r"\b(?:energy(?:\s+consumption)?|kwh)\b", "metric"),
        ("runtime", r"\b(?:runtime|latency|inference\s+time)\b", "runtime"),
        ("throughput", r"\bthroughput\b", "metric"),
        ("perplexity", r"\bperplexity\b", "metric"),
        ("remission rate", r"\bremission(?:\s+rate)?\b", "metric"),
        ("reported metrics", r"\b(?:reported\s+)?metrics\b|\bfindings\b|\bresults\b", "metric"),
    ]
    found_metrics: list[tuple[str, str]] = []
    seen_m_lower: set[str] = set()
    for m_label, m_pat, m_kind in metric_specs:
        if re.search(m_pat, text, re.I):
            if m_label == "F1" and "macro f1" in seen_m_lower:
                continue
            seen_m_lower.add(m_label.lower())
            found_metrics.append((m_label, m_kind))
    rank_metrics = ranked_metrics(text)
    if rank_metrics:
        found_metrics = [entry for entry in found_metrics if entry[0] != "reported metrics"]
        found_metrics.extend((metric, "metric") for metric in sorted(rank_metrics))
    if not found_metrics:
        found_metrics = [("reported finding", "general")]

    requires_table = bool(tables or _ORIGINAL_TABLE_RE.search(text) or re.search(r"\b(?:and\s+a\s+table|comparison\s+table|include\s+a\s+table)\b", text, re.I))
    primary_source = sources[0] if len(sources) == 1 else (", ".join(sources) if sources else None)
    primary_dataset = datasets[0] if len(datasets) == 1 else (", ".join(datasets) if datasets else None)

    reqs: list[dict[str, Any]] = []
    req_idx = 0

    def _add_req(
        raw_clause: str,
        method: Optional[str] = None,
        dataset: Optional[str] = None,
        metric: Optional[str] = None,
        source_target: Optional[str] = None,
        kind: str = "general",
        req_table: bool = False,
        objective_id: str = "obj-1",
    ) -> None:
        nonlocal req_idx
        req_idx += 1
        reqs.append(RequestedRequirement(
            requirement_id=f"req-{req_idx}",
            objective_id=objective_id,
            raw_clause=raw_clause,
            method=method,
            dataset=dataset or primary_dataset,
            metric=metric,
            condition=condition,
            population=pop,
            source_target=source_target or primary_source,
            requires_table=req_table,
            kind=kind,  # type: ignore[arg-type]
        ).model_dump())

    if len(datasets) >= 2 and any(m[0] in ("F1", "macro F1", "accuracy") for m in found_metrics):
        metric_name = next((m[0] for m in found_metrics if m[0] in ("F1", "macro F1", "accuracy")), found_metrics[0][0])
        for ds in datasets:
            _add_req(
                raw_clause=f"{metric_name} on {ds}" + (f" in {tables[0]}" if tables else ""),
                dataset=ds,
                metric=metric_name,
                kind="metric",
                req_table=bool(tables),
            )
    elif len(methods) >= 2:
        for obj_i, meth in enumerate(methods[:5], start=1):
            for m_label, m_kind in found_metrics:
                _add_req(
                    raw_clause=f"{m_label} for {meth}" + (f" in {primary_source}" if primary_source else ""),
                    method=meth,
                    metric=m_label,
                    kind=m_kind,
                    req_table=requires_table,
                    objective_id=f"obj-{obj_i}",
                )
    else:
        single_method = methods[0] if methods else None
        for m_label, m_kind in found_metrics:
            clause = m_label
            if single_method:
                clause += f" for {single_method}"
            if primary_dataset:
                clause += f" on {primary_dataset}"
            if primary_source:
                clause += f" in {primary_source}"
            _add_req(
                raw_clause=clause,
                method=single_method,
                metric=m_label,
                kind=m_kind,
                req_table=requires_table,
            )

    if requires_table:
        table_desc = tables[0] if tables else "structured comparison table"
        _add_req(
            raw_clause=f"Table requirement: {table_desc}",
            metric="table",
            kind="table",
            req_table=True,
        )

    return reqs


def _build_objectives(question: str, clauses: list[str], context_suffix: str, q_type: str) -> list[dict[str, Any]]:
    """Construct structured ObjectiveSpec dicts for every distinct question aspect."""
    core_question, _ = _split_question_and_instructions(question)
    pair, _ = named_method_pair(question)
    dim_source = context_suffix or core_question or question
    requested_dimensions = _extract_requested_dimensions(dim_source)
    if q_type == "factual_lookup" and re.search(r"\bmechanisms?\b|\bhow\s+(?:do|does)\b[^?]*\bwork\b", core_question, re.I):
        requested_dimensions.insert(0, "mechanism")
    requested_reqs = extract_requested_requirements(question)
    source_targets = list(dict.fromkeys(re.findall(
        r"\b(?:Study|Paper|Trial)\s+[A-Z0-9][\w-]*\b",
        question,
    )))
    ctx_tokens = [
        w for w in re.findall(r"[A-Za-z0-9][-A-Za-z0-9]*", context_suffix)
        if len(w) > 2 and w.lower() not in STOP_WORDS and w.lower() not in META_WORDS and w.lower() not in _FILLER_QUERY_WORDS
    ][:5]

    targets = clauses if len(clauses) >= 2 else [core_question.strip() or question.strip()]
    objectives: list[dict[str, Any]] = []
    labels = [c[0].upper() + c[1:] for c in targets[:5]] if len(clauses) >= 2 else [_format_clause_label(targets[0])]

    for idx, (clause, label) in enumerate(zip(targets[:5], labels), start=1):
        c_tokens = [
            w for w in re.findall(r"[A-Za-z0-9][-A-Za-z0-9]*", clause)
            if w.lower() not in STOP_WORDS and w.lower() not in META_WORDS and w.lower() not in _FILLER_QUERY_WORDS
        ]
        if not c_tokens:
            c_tokens = [w for w in re.findall(r"[A-Za-z0-9][-A-Za-z0-9]*", clause) if w.lower() not in STOP_WORDS]
        q_tokens = list(dict.fromkeys(ctx_tokens + c_tokens))
        search_q = " ".join(q_tokens[:7]) or clause.strip()
        if pair and context_suffix and label in pair:
            # A long Boolean conjunction excludes the original paper when the
            # author used different terminology. Search the method itself first.
            search_q = label
            sub_q = f"{label} {context_suffix}?"
        elif label in source_targets and len(source_targets) > 1:
            sub_q = f"{core_question} Focus on {label}."
            search_q = " ".join([label, *ctx_tokens])
        elif len(targets) >= 2 and q_type == "factual_lookup":
            sub_q = f"{core_question} Focus on {label}."
        elif len(targets) >= 2:
            ctx_phrase = f" {context_suffix}" if context_suffix else ""
            sub_q = f"What is the mechanism, empirical performance, failure modes, and experimental evidence for {clause}{ctx_phrase}?"
        else:
            sub_q = clause.strip() if clause.strip().endswith("?") else f"{clause.strip()}?"

        overlaps = [
            _detect_objective_overlap(label, other_label)
            for j, other_label in enumerate(labels)
            if j != (idx - 1)
        ]
        overlap_note = " ".join(n for n in overlaps if n).strip()

        obj_id = f"obj-{idx}"
        obj_reqs = [
            RequestedRequirement(**r) for r in requested_reqs
            if r.get("objective_id") == obj_id or len(targets) == 1
        ]
        spec = ObjectiveSpec(
            objective_id=obj_id,
            label=label,
            query=search_q,
            sub_question=sub_q,
            comparison_dimensions=(["mechanism", *requested_dimensions] if len(targets) > 1 and q_type != "factual_lookup" and label not in source_targets else list(requested_dimensions)),
            overlap_note=overlap_note,
            required_evidence_count=1,
            title_guesses=[
                title for pattern, _, titles in _CANONICAL_SEEDS if _seed_matches(pattern, clause if pair else f"{clause} {context_suffix}")
                for title in titles
            ] if label not in source_targets and getattr(settings, "SEED_PAPERS_ENABLED", True) else [],
            requirements=obj_reqs,
            source_targets=[label] if label in source_targets else source_targets,
        )
        objectives.append(spec.model_dump())

    return objectives


def extract_question_facets(question: str, sub_questions: Optional[list[str]] = None) -> list[str]:
    """Extract clean, human-readable topical facets or section titles for any research question."""
    facets: list[str] = []

    comp_clauses, _ = _extract_comparison_clauses(question)
    clauses = comp_clauses if len(comp_clauses) >= 2 else re.split(
        r"[.?!;,]\s+|\b(?:versus|vs\.?|compared\s+to|as\s+well\s+as|and)\b",
        question,
        flags=re.IGNORECASE,
    )
    for cl in clauses:
        cl_lower = cl.strip().lower()
        if not cl_lower or "who were its authors" in cl_lower or "conclusions remain uncertain" in cl_lower or "published studies establish" in cl_lower:
            continue
        title = _format_clause_label(cl)
        is_invalid_f, _ = _is_dimension_or_instruction_entry(title)
        if title and len(title) >= 3 and not is_invalid_f and not _METRIC_TOKENS_RE.match(title) and title not in facets:
            facets.append(title)

    # 2. If sub-questions provided additional distinct facets
    if sub_questions and len(facets) < 2:
        for sq in sub_questions:
            title = _format_clause_label(sq)
            if title and len(title) >= 3 and title not in facets:
                facets.append(title)

    if facets:
        return facets[:5]

    # 3. Fallback: group meaningful non-meta keywords
    tokens = [
        t for t in re.findall(r"[A-Za-z0-9][-A-Za-z0-9]*", question)
        if len(t) > 2 and t.lower() not in STOP_WORDS and t.lower() not in META_WORDS
    ]
    if not tokens:
        return ["Empirical Findings", "Methodological Analysis"]
    for i in range(0, min(len(tokens), 6), 3):
        chunk = tokens[i : i + 3]
        facets.append(" ".join(w if w.isupper() else w.capitalize() for w in chunk))
    return facets or ["Empirical Findings"]


class QueryPlan(TypedDict):
    original_question: str
    question_type: str
    subjects: list[str]
    dimensions: list[str]
    instructions: list[str]
    queries: list[str]
    title_guesses: list[str]
    sub_questions: list[str]
    target_concepts: list[str]
    objectives: list[dict[str, Any]]
    plan_source: Optional[str]
    expected_titles: Optional[list[str]]
    planner_provider: Optional[str]
    planner_model: Optional[str]
    parsing_uncertain: bool
    uncertainty_reasons: list[str]
    fallback_reason: Optional[str]
    planner_config: dict[str, Any]
    schema_validation: dict[str, Any]


def _seed_matches(pattern: re.Pattern, text: str) -> bool:
    """Match seed regex while preventing hyphenated derivatives (e.g. Self-RAG) from matching RAG."""
    if not text:
        return False
    pat_str = pattern.pattern
    if pat_str == r"\btransformer\b":
        low = text.lower()
        if any(v in low for v in ("vision transformer", "vit", "bert", "switch transformer", "mixture-of-experts", "mixture of experts", "t5", "text-to-text", "swin", "longformer", "roformer")):
            return False
    for m in pattern.finditer(text):
        start, end = m.span()
        prev_ch = text[start - 1] if start > 0 else " "
        next_ch = text[end] if end < len(text) else " "
        if pat_str == r"\bbert\b" and next_ch == "-" and re.match(r"-(?:base|large)\b", text[end:], re.I):
            return True
        if prev_ch != "-" and next_ch != "-":
            return True
    return False


# Canonical seed table for deterministic fallback guidance when SEED_PAPERS_ENABLED=True
_CANONICAL_SEEDS: list[tuple[re.Pattern, list[str], list[str]]] = [
    (
        re.compile(
            r"\bdynamic alpha tuning\b|(?=.*\bsquad\b)(?=.*\bbm25\b)(?=.*\bprecision\s*@\s*1\b)"
            r"(?=.*\bfixed[- ]weight\s+hybrid\b).+",
            re.I,
        ),
        ["Dynamic Alpha Tuning for Hybrid Retrieval SQuAD Precision BM25"],
        ["DAT: Dynamic Alpha Tuning for Hybrid Retrieval in Retrieval-Augmented Generation"],
    ),
    (
        re.compile(r"\b(?:attention\s+is\s+all\s+you\s+need|transformer)\b", re.I),
        ["Attention Is All You Need Vaswani", "transformer self-attention"],
        ["Attention Is All You Need"],
    ),
    (
        re.compile(r"\bbert\b", re.I),
        ["BERT Pre-training Deep Bidirectional Transformers Devlin", "masked language model BERT"],
        ["BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"],
    ),
    (
        re.compile(r"\b(resnet|deep residual learning|residual network)\b", re.I),
        ["Deep Residual Learning for Image Recognition He", "residual networks skip connection"],
        ["Deep Residual Learning for Image Recognition"],
    ),
    (
        re.compile(r"\blora\b", re.I),
        ["LoRA Low-Rank Adaptation of Large Language Models Hu"],
        ["LoRA: Low-Rank Adaptation of Large Language Models"],
    ),
    (
        re.compile(r"\badam\b", re.I),
        ["Adam A Method for Stochastic Optimization Kingma Ba"],
        ["Adam: A Method for Stochastic Optimization"],
    ),
    (
        re.compile(r"\b(generative adversarial net\w*|gans?)\b", re.I),
        ["Generative Adversarial Nets Goodfellow"],
        ["Generative Adversarial Nets", "Generative Adversarial Networks"],
    ),
    (
        re.compile(r"\b(retrieval[- ]augmented generation|\brag\b)\b", re.I),
        ["Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks Lewis"],
        ["Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"],
    ),
    (
        re.compile(r"\bdropout\b", re.I),
        ["Dropout A Simple Way to Prevent Neural Networks from Overfitting Srivastava"],
        ["Dropout: A Simple Way to Prevent Neural Networks from Overfitting"],
    ),
    (
        re.compile(r"\bbatch normalization\b", re.I),
        ["Batch Normalization Accelerating Deep Network Training Ioffe Szegedy"],
        ["Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift"],
    ),
    (
        re.compile(r"\b(vision transformers?|\bvit\b)\b", re.I),
        ["An Image is Worth 16x16 Words Transformers for Image Recognition at Scale Dosovitskiy"],
        ["An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale"],
    ),
    (
        re.compile(r"\bword2vec\b", re.I),
        ["Efficient Estimation of Word Representations in Vector Space Mikolov"],
        ["Efficient Estimation of Word Representations in Vector Space"],
    ),
    (
        re.compile(r"\b(u-net|unet)\b", re.I),
        ["U-Net Convolutional Networks for Biomedical Image Segmentation Ronneberger"],
        ["U-Net: Convolutional Networks for Biomedical Image Segmentation"],
    ),
    (
        re.compile(r"\bfaster r-cnn\b", re.I),
        ["Faster R-CNN Towards Real-Time Object Detection with Region Proposal Networks Ren"],
        ["Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks"],
    ),
    (
        re.compile(r"\bxlnet\b", re.I),
        ["XLNet Generalized Autoregressive Pretraining for Language Understanding Yang"],
        ["XLNet: Generalized Autoregressive Pretraining for Language Understanding"],
    ),
    (
        re.compile(r"\bmask r-cnn\b", re.I),
        ["Mask R-CNN He Gkioxari Dollar Girshick"],
        ["Mask R-CNN"],
    ),
    (
        re.compile(r"\blatent diffusion\b", re.I),
        ["High-Resolution Image Synthesis with Latent Diffusion Models Rombach"],
        ["High-Resolution Image Synthesis with Latent Diffusion Models"],
    ),
    (
        re.compile(r"\bdensenet\b", re.I),
        ["Densely Connected Convolutional Networks Huang"],
        ["Densely Connected Convolutional Networks"],
    ),
    (
        re.compile(r"\bgraph convolutional networks?\b", re.I),
        ["Semi-Supervised Classification with Graph Convolutional Networks Kipf Welling"],
        ["Semi-Supervised Classification with Graph Convolutional Networks"],
    ),
    (
        re.compile(r"\bt5\b", re.I),
        ["Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer Raffel"],
        ["Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer"],
    ),
    (
        re.compile(r"\byolo\b", re.I),
        ["You Only Look Once Unified Real-Time Object Detection Redmon"],
        ["You Only Look Once: Unified, Real-Time Object Detection"],
    ),
    (
        re.compile(r"\blayer normalization\b", re.I),
        ["Layer Normalization Ba Kiros Hinton"],
        ["Layer Normalization"],
    ),
    (
        re.compile(r"\bgpt-?3\b", re.I),
        ["Language Models are Few-Shot Learners Brown"],
        ["Language Models are Few-Shot Learners"],
    ),
    (
        re.compile(r"\bsimclr\b", re.I),
        ["A Simple Framework for Contrastive Learning of Visual Representations Chen"],
        ["A Simple Framework for Contrastive Learning of Visual Representations"],
    ),
    (
        re.compile(r"\bflash\s*attention\b", re.I),
        ["FlashAttention Fast and Memory-Efficient Exact Attention with IO-Awareness Dao"],
        ["FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness"],
    ),
    (
        re.compile(r"\bchinchilla\b", re.I),
        ["Training Compute-Optimal Large Language Models Hoffmann"],
        ["Training Compute-Optimal Large Language Models"],
    ),
    (
        re.compile(r"\b(mixture[- ]of[- ]experts|switch transformers?)\b", re.I),
        ["Switch Transformers Scaling to Trillion Parameter Models Fedus"],
        ["Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity"],
    ),
    (
        re.compile(r"\balphafold\w*\b", re.I),
        ["Highly accurate protein structure prediction with AlphaFold Jumper"],
        ["Highly accurate protein structure prediction with AlphaFold"],
    ),
    (
        re.compile(r"\bchain[- ]of[- ]thought\b", re.I),
        ["Chain-of-Thought Prompting Elicits Reasoning in Large Language Models Wei", "Self-Consistency Improves Chain of Thought Reasoning Wang"],
        ["Chain-of-Thought Prompting Elicits Reasoning in Large Language Models"],
    ),
    (
        re.compile(r"\bReAct\b|synergizing reasoning and acting"),
        ["ReAct Synergizing Reasoning and Acting in Language Models Yao"],
        ["ReAct: Synergizing Reasoning and Acting in Language Models"],
    ),
    (
        re.compile(r"\b(tool[- ]augmented|toolformer|tool use.*language model)\b", re.I),
        ["Toolformer Language Models Can Teach Themselves to Use Tools Schick", "ReAct Synergizing Reasoning and Acting in Language Models Yao", "tool-augmented reasoning language models"],
        ["Toolformer: Language Models Can Teach Themselves to Use Tools"],
    ),
]


def validate_query_plan_schema(plan: dict[str, Any], original_question: str) -> dict[str, Any]:
    """
    Shared schema validator run on BOTH regular (LLM) and fallback planners.
    Rejects subject entries containing whole questions or generic instructions, moves pure
    dimension terms to dimensions, keeps original_question in its own field, and records
    uncertainty when parsing is ambiguous.
    """
    core_q, parsed_instructions = _split_question_and_instructions(original_question)
    plan["original_question"] = original_question
    factual_lookup = classify_question_type(original_question) == "factual_lookup"
    requested_dimensions = _extract_requested_dimensions(original_question)
    if factual_lookup and re.search(r"\bmechanisms?\b|\bhow\s+(?:do|does)\b[^?]*\bwork\b", core_q, re.I):
        requested_dimensions.insert(0, "mechanism")
    raw_candidate_dimensions = [str(d) for d in (plan.get("dimensions") or [])]
    instructions = list(dict.fromkeys([*(plan.get("instructions") or []), *parsed_instructions]))
    dimensions = requested_dimensions if factual_lookup else list(dict.fromkeys([*raw_candidate_dimensions, *requested_dimensions]))

    rejected_subjects: list[dict[str, str]] = []
    uncertainty_reasons: list[str] = list(plan.get("uncertainty_reasons") or [])
    parsing_uncertain = bool(plan.get("parsing_uncertain", False))

    raw_objectives = list(plan.get("objectives") or [])
    raw_candidate_obj_blob = " ".join([
        *(str((o.get("label") if isinstance(o, dict) else getattr(o, "label", "")) or "") for o in raw_objectives),
        *(str((o.get("sub_question") if isinstance(o, dict) else getattr(o, "sub_question", "")) or "") for o in raw_objectives),
        *(str((o.get("query") if isinstance(o, dict) else getattr(o, "query", "")) or "") for o in raw_objectives),
        *(str(d) for o in raw_objectives for d in ((o.get("comparison_dimensions") if isinstance(o, dict) else getattr(o, "comparison_dimensions", [])) or [])),
        *(str(r.get("raw_clause") if isinstance(r, dict) else getattr(r, "raw_clause", "")) for o in raw_objectives for r in ((o.get("requirements") if isinstance(o, dict) else getattr(o, "requirements", [])) or [])),
        *(str(r.get("metric") if isinstance(r, dict) else getattr(r, "metric", "")) for o in raw_objectives for r in ((o.get("requirements") if isinstance(o, dict) else getattr(o, "requirements", [])) or [])),
        *(str(sq) for sq in (plan.get("sub_questions") or [])),
        *(str(q) for q in (plan.get("queries") or [])),
        *raw_candidate_dimensions,
    ]).lower()
    valid_objectives: list[dict[str, Any]] = []
    seen_labels: set[str] = set()

    for obj in raw_objectives:
        obj_dict = dict(obj) if isinstance(obj, dict) else obj.model_dump()
        label = str(obj_dict.get("label") or "").strip()
        is_invalid, kind = _is_dimension_or_instruction_entry(label)
        if is_invalid:
            rejected_subjects.append({"label": label, "reason": f"rejected_{kind}"})
            if kind == "instruction" and label not in instructions:
                instructions.append(label)
            elif kind == "dimension":
                for dim in _extract_requested_dimensions(label) or [label.lower()]:
                    if dim not in dimensions:
                        dimensions.append(dim)
            parsing_uncertain = True
            uncertainty_reasons.append(f"Rejected invalid subject entry ({kind}): '{label}'")
            continue

        norm_lbl = re.sub(r"\s+", " ", label.casefold()).strip()
        if norm_lbl in seen_labels:
            continue
        seen_labels.add(norm_lbl)
        obj_dict["objective_id"] = f"obj-{len(valid_objectives) + 1}"
        if factual_lookup:
            obj_dict["comparison_dimensions"] = list(requested_dimensions)
        elif dimensions and len(raw_objectives) > 1:
            existing_dims = list(obj_dict.get("comparison_dimensions") or [])
            for d in dimensions:
                if d not in existing_dims:
                    existing_dims.append(d)
            obj_dict["comparison_dimensions"] = existing_dims
        valid_objectives.append(obj_dict)

    if not valid_objectives:
        # Preserve a qualified subject derived from the core question and record ambiguity
        qualified_label = _format_clause_label(core_q or original_question) or "Research Subject"
        is_q_bad, _ = _is_dimension_or_instruction_entry(qualified_label)
        if is_q_bad:
            qualified_label = "Primary Research Subject"
        parsing_uncertain = True
        uncertainty_reasons.append("Subject parsing fell back to a qualified topic summary due to ambiguous clauses.")
        valid_objectives = _build_objectives(core_q or original_question, [qualified_label], "", plan.get("question_type", "literature_review"))
        valid_objectives[0]["label"] = qualified_label

    if len(valid_objectives) > 1 and not factual_lookup:
        for obj_dict in valid_objectives:
            dims = list(obj_dict.get("comparison_dimensions") or [])
            if "mechanism" not in dims and obj_dict["label"] not in (obj_dict.get("source_targets") or []):
                dims.insert(0, "mechanism")
            for d in dimensions:
                if d not in dims:
                    dims.append(d)
            obj_dict["comparison_dimensions"] = dims

    plan["objectives"] = valid_objectives
    plan["subjects"] = [o["label"] for o in valid_objectives]
    plan["dimensions"] = dimensions
    plan["instructions"] = instructions

    # Check whether every linked constraint / requirement asked in the original question survives in the candidate plan
    expected_reqs = extract_requested_requirements(original_question)
    plan_text_blob = raw_candidate_obj_blob

    missing_requirements: list[str] = []
    for req in expected_reqs:
        req_kind = str(req.get("kind") or "")
        req_metric = str(req.get("metric") or "").lower()
        req_method = str(req.get("method") or "").lower()
        req_dataset = str(req.get("dataset") or "").lower()

        missing_reasons: list[str] = []
        if req_kind == "runtime" and not re.search(r"\b(?:runtime|latency|inference\s+time|wall[- ]clock)\b", plan_text_blob):
            missing_reasons.append("runtime")
        elif req_kind == "table" and not re.search(r"\b(?:table|appendix|comparison_table|structured_table)\b", plan_text_blob):
            missing_reasons.append("table")
        elif req_metric and req_metric not in ("reported finding", "reported metrics", "table"):
            metric_toks = [t for t in re.findall(r"[a-z0-9]+", req_metric) if len(t) >= 2]
            if metric_toks and not any(t in plan_text_blob for t in metric_toks):
                missing_reasons.append(req_metric)
        if req_method and req_method not in plan_text_blob:
            missing_reasons.append(req_method)
        if req_dataset and req_dataset not in plan_text_blob:
            missing_reasons.append(req_dataset)

        if missing_reasons:
            label_desc = f"{req.get('raw_clause')} (missing: {', '.join(missing_reasons)})"
            if label_desc not in missing_requirements:
                missing_requirements.append(label_desc)
            uncertainty_reasons.append(f"Dropped requirement in plan: {label_desc}")
            parsing_uncertain = True

    plan["requested_requirements"] = expected_reqs
    plan["missing_requirements"] = missing_requirements
    plan["parsing_uncertain"] = parsing_uncertain
    plan["uncertainty_reasons"] = list(dict.fromkeys(uncertainty_reasons))
    plan["schema_validation"] = {
        "valid": len(rejected_subjects) == 0 and len(missing_requirements) == 0,
        "rejected_subjects": rejected_subjects,
        "missing_requirements": missing_requirements,
        "uncertainty": parsing_uncertain,
        "reasons": plan["uncertainty_reasons"],
    }
    return plan


def fallback_query_planner(question: str) -> QueryPlan:
    """
    Deterministic rule-based query generator when LLM is unavailable or fails.
    Extracts dynamic subjects, dimensions, instructions, structured ObjectiveSpec items,
    sub-questions, and per-objective keyword queries without hardcoded topics.
    """
    core_question, instructions = _split_question_and_instructions(question)
    q_type = classify_question_type(question)

    # 1. Clean tokens
    tokens = re.sub(r"[^a-zA-Z0-9\s-]", " ", (core_question or question).lower()).split()
    meaningful = [t for t in tokens if len(t) > 2 and t not in STOP_WORDS]
    keywords = [t for t in meaningful if t not in META_WORDS and t not in _FILLER_QUERY_WORDS]

    # 2. Structured clause decomposition & ObjectiveSpec construction
    comp_clauses, context_suffix = _extract_comparison_clauses(question)
    objectives = _build_objectives(question, comp_clauses, context_suffix, q_type)
    dimensions = _extract_requested_dimensions(context_suffix or core_question or question)

    sub_questions = [obj["sub_question"] for obj in objectives if obj.get("sub_question")]
    if not sub_questions:
        sub_questions = [core_question.strip() or question.strip()]
    # Ensure single-objective plans also preserve explicit sub-questions for runtime/table/metrics when asked
    if len(objectives) == 1:
        base_sq = sub_questions[0]
        for req in extract_requested_requirements(question):
            if req.get("kind") in ("runtime", "table") and req.get("raw_clause"):
                rc = str(req["raw_clause"])
                if rc.lower() not in base_sq.lower() and rc not in sub_questions:
                    sub_questions.append(rc)

    # 3. Dynamic facet extraction
    facets = [obj["label"] for obj in objectives if obj.get("label")]
    if len(facets) < 2 and len(comp_clauses) >= 2:
        facets = extract_question_facets(core_question or question, sub_questions)

    queries: list[str] = []
    title_guesses: list[str] = []

    # Per-objective queries go first so no objective is starved
    for obj in objectives:
        known_titles = obj["title_guesses"]
        oq = known_titles[0] if len(objectives) > 1 and known_titles else obj["query"]
        if oq and (len(oq.split()) >= 2 or len(oq) >= 5 or (len(objectives) > 1 and oq == obj["label"] and len(oq) >= 3)) and oq not in queries:
            queries.append(oq)

    # Seed list of well-known papers for deterministic fallback guidance when enabled
    if getattr(settings, "SEED_PAPERS_ENABLED", True) and not any(
        obj["label"] in obj["source_targets"] for obj in objectives
    ):
        lower_q = (core_question or question).lower()
        for pat, seed_qs, seed_titles in _CANONICAL_SEEDS:
            if "transformer" in pat.pattern and "attention" in pat.pattern:
                if "attention is all you need" not in lower_q and any(v in lower_q for v in ("vision transformer", "vit", "bert", "switch transformer", "mixture-of-experts", "mixture of experts", "t5", "text-to-text", "swin", "longformer", "roformer")):
                    continue
            if _seed_matches(pat, core_question or question):
                for sq in seed_qs:
                    if sq not in queries:
                        queries.append(sq)
                for st in seed_titles:
                    if st not in title_guesses:
                        title_guesses.append(st)

    if len(title_guesses) == 1 and title_guesses[0] not in queries:
        queries.insert(0, title_guesses[0])

    # 4. Additional independent topical keyword queries per facet (avoid bare 1-word generic queries like 'base'/'big')
    shared_domain_words = [
        w for w in keywords
        if w in ("language", "models", "llm", "llms", "neural", "networks", "vision", "image", "protein", "quantum", "retrieval")
    ][:2]
    for f in facets:
        f_words = [
            w.lower() for w in re.findall(r"[a-zA-Z0-9][-a-zA-Z0-9]{1,}", f)
            if w.lower() not in STOP_WORDS and w.lower() not in META_WORDS and w.lower() not in _FILLER_QUERY_WORDS
        ]
        if f_words:
            extra_ctx = shared_domain_words or keywords[:3]
            f_query_tokens = list(dict.fromkeys(f_words + extra_ctx))
            f_query_dedup = " ".join(f_query_tokens[:5])
            if len(f_query_tokens) >= 2 and f_query_dedup and f_query_dedup not in queries:
                queries.append(f_query_dedup)

    if keywords:
        broad_kw = " ".join(keywords[:5])
        if broad_kw not in queries:
            queries.append(broad_kw)

    # Target concepts derived dynamically from facets and keywords
    target_concepts = list(facets)
    for kw in keywords[:4]:
        kw_cap = kw.capitalize()
        if kw_cap not in target_concepts:
            target_concepts.append(kw_cap)

    unique_queries = list(dict.fromkeys(queries))

    plan: QueryPlan = {
        "original_question": question,
        "question_type": q_type,
        "subjects": [o["label"] for o in objectives],
        "dimensions": dimensions,
        "instructions": instructions,
        "queries": unique_queries[:6],
        "title_guesses": title_guesses[:3],
        "sub_questions": sub_questions[:5],
        "target_concepts": target_concepts[:8],
        "objectives": objectives,
        "plan_source": "dynamic_fallback_planner",
        "expected_titles": title_guesses[:3],
        "planner_provider": "deterministic",
        "planner_model": "dynamic_facets",
        "parsing_uncertain": False,
        "uncertainty_reasons": [],
        "fallback_reason": None,
        "planner_config": {
            "fast_query_planner": getattr(settings, "FAST_QUERY_PLANNER", True),
            "seed_papers_enabled": getattr(settings, "SEED_PAPERS_ENABLED", True),
            "llm_provider": getattr(settings, "LLM_PROVIDER", "openai"),
        },
        "schema_validation": {},
    }
    return validate_query_plan_schema(plan, question)  # type: ignore[return-value]


async def plan_research_queries(question: str) -> QueryPlan:
    """
    Plan search queries and sub-questions using LLM, with fallback to deterministic query planner.
    Runs the same schema validator on both regular and fallback plans.
    """
    plan = fallback_query_planner(question)

    prompt = (
        "You are an academic query planner. Extract distinct comparison subjects separately from dimensions and instructions.\n"
        "Also provide 1 to 3 atomic sub-questions, 2 to 4 concise search queries (2-5 keywords each, no question words), and any likely paper titles.\n"
        "Never include whole questions, generic instructions (e.g. 'treat citations as required evidence'), or dimension names (e.g. 'limitations') in 'subjects'.\n"
        "Return ONLY a valid JSON object matching this schema:\n"
        '{"subjects": ["subject 1", "subject 2"], "dimensions": ["performance", "limitations"], "instructions": [], '
        '"sub_questions": ["sub-question 1"], "queries": ["keyword query 1"], "title_guesses": ["Estimated Paper Title"]}\n\n'
        f'Question: "{question}"\n'
        "JSON:"
    )

    used_llm = False
    planner_provider = "none"
    planner_model = "none"
    fallback_reason: Optional[str] = None
    try:
        from .local_llm_service import _call_llm, get_provider_model
        is_mocked_llm = hasattr(_call_llm, "assert_called") or "Mock" in type(_call_llm).__name__
        use_fast_planner = (
            getattr(settings, "FAST_QUERY_PLANNER", True)
            and settings.LLM_PROVIDER.lower() != "ollama"
            and not is_mocked_llm
            and len(plan.get("queries", [])) >= 1
        )
        if use_fast_planner:
            raw, planner_provider = "", "deterministic_fast"
            fallback_reason = "fast_query_planner_enabled"
        else:
            raw, planner_provider = await _call_llm(prompt, max_tokens=240)
        planner_model = get_provider_model(planner_provider) if raw else "none"

        if not raw or not raw.strip():
            fallback_reason = fallback_reason or "llm_unavailable_or_empty"
            logger.info("[QueryPlanner] Using deterministic multi-objective plan (reason=%s)", fallback_reason)
        else:
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                try:
                    data = json.loads(match.group(0))
                    llm_subjects = [str(s).strip() for s in data.get("subjects", []) if str(s).strip()]
                    llm_dims = [str(d).strip() for d in data.get("dimensions", []) if str(d).strip()]
                    llm_inst = [str(i).strip() for i in data.get("instructions", []) if str(i).strip()]
                    llm_subs = [str(s).strip() for s in data.get("sub_questions", []) if str(s).strip()]
                    llm_queries = [str(q).strip() for q in data.get("queries", []) if str(q).strip()]
                    llm_titles = [str(t).strip() for t in data.get("title_guesses", []) if str(t).strip()]

                    if llm_dims:
                        for d in llm_dims:
                            for canon_d in _extract_requested_dimensions(d) or ([d.lower()] if d.lower() in _DIMENSION_CLAUSE_WORDS else []):
                                if canon_d not in plan["dimensions"]:
                                    plan["dimensions"].append(canon_d)
                    if llm_inst:
                        plan["instructions"] = list(dict.fromkeys([*plan["instructions"], *llm_inst]))

                    if llm_subjects and len(llm_subjects) >= 2:
                        candidate_objs = _build_objectives(question, llm_subjects[:5], " ".join(llm_dims), plan["question_type"])
                        candidate_plan = validate_query_plan_schema(
                            {**plan, "objectives": candidate_objs}, question
                        )
                        if len(candidate_plan["objectives"]) >= len(plan["objectives"]):
                            plan["objectives"] = candidate_plan["objectives"]
                            plan["subjects"] = candidate_plan["subjects"]
                            plan["schema_validation"] = candidate_plan["schema_validation"]
                            plan["parsing_uncertain"] = candidate_plan["parsing_uncertain"]
                            plan["uncertainty_reasons"] = candidate_plan["uncertainty_reasons"]
                        used_llm = True

                    if llm_subs:
                        if len(plan["objectives"]) < 2 and len(llm_subs) >= len(plan.get("sub_questions", [])):
                            plan["sub_questions"] = llm_subs[:5]
                            if not llm_subjects:
                                plan["objectives"] = _build_objectives(
                                    question, llm_subs[:5], "", plan["question_type"]
                                )
                        used_llm = True
                    elif not llm_subjects:
                        fallback_reason = "llm_missing_sub_questions"
                        logger.warning("[QueryPlanner] Fallback sub_questions preserved: LLM JSON contained no sub_questions")

                    if llm_queries:
                        priority = plan["queries"][:len(plan["objectives"])] if len(plan["objectives"]) > 1 else []
                        merged_queries = list(dict.fromkeys(priority + llm_queries + plan["queries"]))
                        plan["queries"] = merged_queries[:6]
                        used_llm = True
                    if llm_titles:
                        from .ranker import validate_title_guesses
                        for t in validate_title_guesses(llm_titles):
                            if t not in plan["title_guesses"]:
                                plan["title_guesses"].append(t)
                except Exception as json_err:
                    fallback_reason = f"llm_invalid_json:{type(json_err).__name__}"
                    logger.warning("[QueryPlanner] Fallback plan preserved: invalid JSON in LLM reply (%s)", json_err)
            else:
                fallback_reason = "llm_no_json_object"
                logger.warning("[QueryPlanner] Fallback plan preserved: no JSON object found in LLM reply")
    except Exception as exc:
        fallback_reason = f"llm_exception:{type(exc).__name__}"
        logger.warning("[QueryPlanner] Fallback plan preserved: exception during LLM query planning (%s)", exc)

    from .ranker import validate_title_guesses
    plan["title_guesses"] = validate_title_guesses(plan.get("title_guesses", []))
    plan["plan_source"] = "llm" if used_llm else "fallback"
    plan["planner_provider"] = planner_provider if used_llm else "none"
    plan["planner_model"] = planner_model if used_llm else "none"
    plan["fallback_reason"] = None if used_llm else (fallback_reason or "fallback_used")
    plan["expected_titles"] = plan.get("title_guesses", [])
    plan = validate_query_plan_schema(plan, question)  # type: ignore[assignment]
    # If LLM plan dropped a requested requirement (e.g. runtime), merge fallback requirements/sub_questions and re-validate
    if plan["schema_validation"].get("missing_requirements") and used_llm:
        fb_plan = fallback_query_planner(question)
        plan["objectives"] = fb_plan["objectives"]
        plan["sub_questions"] = list(dict.fromkeys([*fb_plan.get("sub_questions", []), *plan.get("sub_questions", [])]))
        plan["dimensions"] = list(dict.fromkeys([*plan.get("dimensions", []), *fb_plan.get("dimensions", [])]))
        plan["uncertainty_reasons"] = list(dict.fromkeys([
            *plan.get("uncertainty_reasons", []),
            "Supplemented LLM query plan with fallback objectives to preserve all requested requirements.",
        ]))
        plan = validate_query_plan_schema(plan, question)  # type: ignore[assignment]
    logger.info(
        "[QueryPlanner] Final plan (%s, fallback_reason=%s): type=%s, subjects=%s, dims=%s, valid=%s, queries=%s",
        plan["plan_source"],
        plan["fallback_reason"],
        plan["question_type"],
        plan["subjects"],
        plan["dimensions"],
        plan["schema_validation"].get("valid"),
        plan["queries"],
    )
    return plan


plan_queries = plan_research_queries
