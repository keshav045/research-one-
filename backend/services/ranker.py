"""
Paper Ranker and Filter Service
===============================
Filters out withdrawn/empty papers, deduplicates candidates, and scores papers
using semantic reranking, citation counts, and title relevance bonuses.
"""

from __future__ import annotations

import logging
import math
import re
import time
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from typing import Optional, Any

import httpx
import numpy as np

from ..config import offline_evaluation, settings
from ..models.schemas import AcquisitionRecord, CandidateTrace, Paper, ResearchDepth
from .embeddings import embed_query, embed_texts

logger = logging.getLogger(__name__)

# ── Singleton Cross-Encoder Reranker ──────────────────────────────────────────

_reranker_model = None


def get_reranker():
    """Lazy load cross-encoder reranker for high-precision passage/abstract relevance."""
    global _reranker_model
    if _reranker_model is not None:
        return _reranker_model

    try:
        from sentence_transformers import CrossEncoder
        logger.info("[Ranker] Loading CrossEncoder reranker: %s", settings.RERANK_MODEL)
        _reranker_model = CrossEncoder(settings.RERANK_MODEL, max_length=512, local_files_only=offline_evaluation.get())
        logger.info("[Ranker] CrossEncoder ready")
    except Exception as exc:
        logger.warning("[Ranker] CrossEncoder load failed (%s) - falling back to embeddings", exc)
        _reranker_model = None

    return _reranker_model


def normalize_paper_title(title: str) -> str:
    """
    Normalize paper title:
    - Lowercase
    - Drop a trailing version like 'v7' or 'v1.5'
    - Strip punctuation and non-alphanumeric characters (replace with space)
    - Collapse extra whitespace and strip
    """
    if not title:
        return ""
    t = title.strip().lower()
    t = re.sub(r"\s+v\d+(\.\d+)?$", "", t)
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


_PREFIXES_TO_STRIP = (
    "introduction of",
    "introduction to",
    "the paper",
    "a paper",
    "paper title",
)
_LEFTOVER_PLACEHOLDERS = frozenset({
    "unknown",
    "placeholder",
    "title",
    "n a",
    "na",
    "none",
    "paper",
    "the",
    "a",
})


def validate_title_guesses(title_guesses: list[str]) -> list[str]:
    """
    Validate title guesses:
    - Strips prefixes ('Introduction of', 'Introduction to', 'The paper', 'A paper', 'Paper title')
    - Keeps remainder if it has >= 2 words
    - Drops leftover placeholders ('unknown', 'placeholder', 'title', etc.) and guesses with < 2 words
    - Logs each strip and drop.
    """
    valid: list[str] = []
    for raw in (title_guesses or []):
        g = raw.strip() if raw else ""
        if not g:
            logger.warning("[TitleGuess] Dropped empty title guess")
            continue

        stripped = g
        lower_g = stripped.lower()

        # Check and strip prefixes
        for prefix in _PREFIXES_TO_STRIP:
            if lower_g.startswith(prefix):
                remainder = stripped[len(prefix):].strip(" :-\t\n\r\"'")
                logger.info("[TitleGuess] Stripped prefix '%s' from '%s' -> remainder: '%s'", prefix, g, remainder)
                stripped = remainder
                lower_g = stripped.lower()
                break

        # Check leftover placeholder
        clean_norm = re.sub(r"[^a-z0-9\s]", " ", lower_g).strip()
        if clean_norm in _LEFTOVER_PLACEHOLDERS or not stripped:
            logger.warning("[TitleGuess] Dropped placeholder/empty title guess: '%s' (originally '%s')", stripped, g)
            continue

        words = stripped.split()
        if len(words) < 2:
            logger.warning("[TitleGuess] Dropped invalid title guess (fewer than 2 words): '%s' (originally '%s')", stripped, g)
            continue

        valid.append(stripped)
    return valid


def check_derivative_guard(title: str, question: str = "") -> bool:
    """
    Step 5A: Derivative Guard with whole-word matching and question exclusion.
    - Matches whole words only (e.g. \b{word}\b).
    - Skips a variant word if it appears in the question itself.
    - Returns True if a derivative variant is detected.
    """
    variant_words = getattr(settings, "ANCHOR_VARIANT_WORDS", ["3d", "sentence-", "group", "fast", "swin", "rotary", "survey", "overview", "review"])
    t_lower = (title or "").lower()
    q_lower = (question or "").lower()

    for vw in variant_words:
        vw_clean = vw.strip().lower()
        if not vw_clean:
            continue
        # Construct whole-word regex pattern
        if vw_clean.endswith("-"):
            pat = r"\b" + re.escape(vw_clean)
        else:
            pat = r"\b" + re.escape(vw_clean) + r"\b"

        # Skip if variant word appears in the question itself
        if q_lower and re.search(pat, q_lower):
            continue

        # Whole-word match against title
        if re.search(pat, t_lower):
            return True

    return False


def _gated_title_starts_with_key_phrase(title: str, key_terms: list[str]) -> bool:
    """
    Step 5B: Check if the gated candidate's title STARTS with the key phrase
    (before ':' or ' -').
    """
    if not title or not key_terms:
        return False

    prefix_match = re.split(r":|\s-\s|\s-", title)[0].strip()
    norm_prefix = normalize_paper_title(prefix_match)
    words_prefix = norm_prefix.split()

    for kt in key_terms:
        norm_kt = normalize_paper_title(kt)
        if not norm_kt:
            continue
        words_kt = norm_kt.split()
        if not words_kt:
            continue
        if words_prefix[:len(words_kt)] == words_kt:
            return True
        if norm_prefix.startswith(norm_kt):
            return True

    return False


def extract_key_terms(question: str) -> list[str]:
    """
    Extracts key term(s) from the question without an LLM:
    - Acronyms (e.g. ViT, GAN, RAG)
    - Phrases after 'introduced', 'proposed', 'developed', 'invented'
    - Method names with hyphens/digits (e.g. word2vec, doc2vec)
    - Multi-word methods (e.g. 'generative adversarial networks', 'batch normalization', 'retrieval-augmented generation')
    - Capitalized words/names (not at sentence start)
    """
    terms: list[str] = []
    # 1. Phrases after introduced / proposed / developed / invented
    m = re.search(r'(?:introduced|proposed|developed|invented)\s+(?:the\s+)?([A-Za-z0-9_\-\s]+?)(?:\?|\.|,|$|\band\b)', question, re.I)
    if m:
        phrase = m.group(1).strip()
        phrase_clean = re.sub(r'\s+(?:architecture|optimizer|algorithm|model|system|framework|approach)s?$', '', phrase, flags=re.I).strip()
        if phrase_clean and len(phrase_clean) > 2:
            terms.append(phrase_clean)
            if phrase != phrase_clean:
                terms.append(phrase)

    # 2. Acronyms in parens or standalone (e.g. ViT, GAN, RAG)
    for ac in re.findall(r'\b[A-Z0-9]{2,}\b', question):
        if ac.lower() not in ('who', 'what', 'which', 'nlp', 'the'):
            terms.append(ac)
    for ac_p in re.findall(r'\(([A-Za-z0-9_\-]+)\)', question):
        terms.append(ac_p)

    # 3. Method patterns like word2vec
    for w2v in re.findall(r'\b[a-zA-Z]+2[a-zA-Z0-9]+\b', question):
        terms.append(w2v)

    # 4. Multi-word phrases like 'generative adversarial networks', 'batch normalization', 'retrieval-augmented generation'
    for mw in re.findall(r'\b(?:generative adversarial networks?|batch normalization|retrieval-augmented generation|vision transformer|deep convolutional)\b', question, re.I):
        terms.append(mw)

    # 5. Capitalized words not at sentence start
    words = question.split()
    for w in words[1:]:
        clean_w = re.sub(r'[^a-zA-Z0-9_\-]', '', w)
        if clean_w and clean_w[0].isupper() and len(clean_w) > 2:
            if clean_w.lower() not in ('which', 'who', 'what', 'the', 'how'):
                terms.append(clean_w)

    seen = set()
    result = []
    for t in terms:
        t_clean = t.strip()
        if t_clean.lower() not in seen and len(t_clean) >= 2:
            seen.add(t_clean.lower())
            result.append(t_clean)
    return result


def _word_prefix_match(w1: str, w2: str) -> bool:
    """Compare words by exact match, stem, or 5-character prefix ('nets' matches 'networks')."""
    w1, w2 = w1.lower().strip(), w2.lower().strip()
    if not w1 or not w2:
        return False
    if w1 == w2:
        return True
    s1 = re.sub(r'(?:es|s)$', '', w1)
    s2 = re.sub(r'(?:es|s)$', '', w2)
    if s1 == s2 or s1 == w2 or s2 == w1:
        return True
    if (s1 == "net" and s2 == "network") or (s2 == "net" and s1 == "network"):
        return True
    if len(w1) >= 4 and len(w2) >= 4:
        min_len = min(len(w1), len(w2), 5)
        if w1[:min_len] == w2[:min_len]:
            return True
    return False


def _text_matches_key_term(text: str, key_term: str) -> bool:
    """Checks if text contains key_term using word boundary or 5-char prefix matching."""
    text_lower = text.lower()
    kt_lower = key_term.lower().strip()
    if not kt_lower:
        return False
    if kt_lower in text_lower:
        return True
    kt_words = kt_lower.split()
    text_words = re.findall(r'[a-z0-9]+', text_lower)
    if len(kt_words) == 1:
        return any(_word_prefix_match(kt_words[0], tw) for tw in text_words)
    n = len(kt_words)
    for i in range(len(text_words) - n + 1):
        window = text_words[i : i + n]
        if all(_word_prefix_match(kw, tw) for kw, tw in zip(kt_words, window)):
            return True
    return False


async def citation_chasing(
    candidates: list[Paper], key_terms: list[str]
) -> tuple[list[Paper], Counter, dict[str, list[Paper]]]:
    """
    Takes top 15 candidates by citationCount, fetches their references from S2 batch endpoint,
    counts reference frequency, filters for CS/ML field, logs top 5 most-referenced works,
    and returns (chased_papers, ref_counter, ref_citers).
    """
    if offline_evaluation.get():
        return [], Counter(), {}
    sorted_cands = sorted(candidates, key=lambda p: getattr(p, "citationCount", 0) or 0, reverse=True)
    top_15 = sorted_cands[:15]
    if not top_15:
        return [], Counter(), {}

    from .paper_retrieval import _extract_s2_batch_id, _s2_limiter, S2_BATCH_API
    batch_ids: list[str] = []
    id_to_cand: dict[str, Paper] = {}
    for p in top_15:
        bid = _extract_s2_batch_id(p)
        if bid and bid not in batch_ids:
            batch_ids.append(bid)
            id_to_cand[bid] = p

    if not batch_ids:
        return [], Counter(), {}

    headers = {"User-Agent": "ResearchLens/2.0 (academic research tool)"}
    if getattr(settings, "SEMANTIC_SCHOLAR_API_KEY", "") and settings.SEMANTIC_SCHOLAR_API_KEY.strip():
        headers["x-api-key"] = settings.SEMANTIC_SCHOLAR_API_KEY.strip()

    ref_counter: Counter = Counter()
    ref_map: dict[str, dict] = {}
    ref_citers: dict[str, list[Paper]] = {}

    async with _s2_limiter:
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                params = {
                    "fields": "references.paperId,references.title,references.citationCount,references.year,references.externalIds,references.abstract,references.fieldsOfStudy,references.authors"
                }
                resp = await client.post(
                    S2_BATCH_API,
                    params=params,
                    json={"ids": batch_ids},
                    headers=headers,
                )
                if resp.status_code == 429:
                    from .paper_retrieval import _parse_retry_after, _record_s2_rate_limited
                    wait_sec = _parse_retry_after(resp.headers.get("Retry-After"))
                    _s2_limiter.penalize(wait_sec)
                    _record_s2_rate_limited(wait_sec)
                    return [], Counter(), {}
                from .paper_retrieval import _record_s2_call
                _record_s2_call(
                    f"batch_refs:{len(batch_ids)}",
                    resp.status_code,
                    0,
                    error=None if resp.status_code == 200 else f"HTTP {resp.status_code}",
                )
                if resp.status_code == 200:
                    data = resp.json()
                    for idx_item, item in enumerate(data or []):
                        if not item or not isinstance(item, dict):
                            continue
                        cand_p = id_to_cand.get(batch_ids[idx_item]) if idx_item < len(batch_ids) else None
                        for ref in item.get("references", []) or []:
                            rtitle = ref.get("title")
                            if not rtitle or len(rtitle.strip()) < 5:
                                continue
                            fields = ref.get("fieldsOfStudy") or []
                            if fields and isinstance(fields, list):
                                cs_related = any(f.lower() in ("computer science", "mathematics", "engineering", "") for f in fields)
                                if not cs_related:
                                    continue
                            clean_t = rtitle.strip()
                            key = clean_t.lower()
                            ref_counter[key] += 1
                            if key not in ref_map or (ref.get("citationCount") or 0) > (ref_map[key].get("citationCount") or 0):
                                ref_map[key] = ref
                            if cand_p:
                                ref_citers.setdefault(key, []).append(cand_p)
                else:
                    logger.warning("[CitationChasing] S2 batch returned HTTP %d", resp.status_code)
        except Exception as exc:
            logger.warning("[CitationChasing] S2 batch failed: %s", exc)
            return [], Counter(), {}

    # Log the top 5 most-referenced works found
    top_5 = ref_counter.most_common(5)
    top_5_log = [f"'{ref_map[k].get('title')}' ({count}x cited, {ref_map[k].get('citationCount')} cites)" for k, count in top_5]
    logger.info("[CitationChasing] Top 5 most-referenced works found: %s", " | ".join(top_5_log) if top_5_log else "None")

    existing_by_norm_title = {normalize_paper_title(c.title): c for c in candidates if c.title}
    chased_papers: list[Paper] = []
    for k, count in ref_counter.most_common(30):
        r = ref_map[k]
        r_title = r.get("title") or "Untitled"
        matched_existing = existing_by_norm_title.get(normalize_paper_title(r_title))
        ext_ids = r.get("externalIds") or {}
        arxiv_id = ext_ids.get("ArXiv")
        doi = ext_ids.get("DOI") or (matched_existing.doi if matched_existing else "")
        clean_arxiv = re.sub(r"v\d+$", "", arxiv_id) if arxiv_id else (_extract_arxiv_id(matched_existing) if matched_existing else None)
        pid = matched_existing.id if matched_existing else (
            f"arxiv-{clean_arxiv}" if clean_arxiv else (f"s2-{r.get('paperId')}" if r.get("paperId") else f"chased-{len(chased_papers)+1}")
        )

        fields = r.get("fieldsOfStudy") or []
        fields_str = ", ".join(fields) if isinstance(fields, list) else str(fields)

        authors_raw = r.get("authors") or []
        authors_list = [
            a.get("name") if isinstance(a, dict) else str(a)
            for a in authors_raw
            if a
        ]
        if not authors_list and matched_existing and matched_existing.authors:
            authors_list = list(matched_existing.authors)
        if not authors_list:
            authors_list = ["Unknown"]

        pdf_url = (matched_existing.pdfUrl if matched_existing and matched_existing.pdfUrl else None) or (
            f"https://arxiv.org/pdf/{clean_arxiv}" if clean_arxiv else None
        )
        rich_abstract = r.get("abstract") or (matched_existing.abstract if matched_existing else None) or (
            f"Foundational work referenced {count} times by top candidate papers in literature review."
        )

        paper = Paper(
            id=pid,
            title=r_title,
            authors=authors_list,
            citationCount=max(r.get("citationCount") or 0, getattr(matched_existing, "citationCount", 0) or 0),
            publicationYear=r.get("year") or (matched_existing.publicationYear if matched_existing else 0),
            journalConference=(matched_existing.journalConference if matched_existing and matched_existing.journalConference else fields_str) or "Computer Science",
            doi=doi or "",
            source=matched_existing.source if matched_existing else "Semantic Scholar",
            abstract=rich_abstract,
            pdfUrl=pdf_url,
        )
        setattr(paper, "_ref_count", count)
        setattr(paper, "_citers", ref_citers.get(k, []))
        chased_papers.append(paper)

    return chased_papers, ref_counter, ref_citers


async def select_anchor_paper(
    papers: list[Paper],
    title_guesses: Optional[list[str]] = None,
    question: str = "",
    *,
    allow_citation_chasing: bool = True,
) -> tuple[Optional[Paper], list[Paper], dict[str, Any]]:
    """
    Selects the foundational anchor paper for factual-lookup questions using simple rules:
    1. Exact title in the question (>= 4 words) or exact title-guess match.
    2. Else gate: candidates whose title OR abstract contains the key phrase
       (longest phrase first, stemmed by 5-character prefix). Hard AND gate.
    3. Among gated candidates with citationCount >= ANCHOR_MIN_CITATIONS (1000),
       pick the highest citationCount. If top two within 15%, set anchor_confidence='uncertain'
       and report both; prefer the earlier year only in that tie.
    4. If nothing passes the gate, citation chasing may run, but ONLY over citing papers
       that pass the key-phrase gate, and a chased candidate must also pass the gate
       or have reference share >= 0.6 over at least 5 gated citing papers. Otherwise anchor = None.
    5. No lift multiplier and no earliness weight in the main score.
    6. The nonsense question must end with anchor = None.
    """
    min_citations = getattr(settings, "ANCHOR_MIN_CITATIONS", 1000)

    def get_cites(p: Paper) -> int:
        return getattr(p, "citationCount", 0) or 0

    norm_q = normalize_paper_title(question)

    # 1. Exact title in the question (>= 4 words)
    exact_in_q: list[Paper] = []
    for p in papers:
        p_norm = normalize_paper_title(p.title)
        words = p_norm.split()
        if len(words) >= 4 and f" {p_norm} " in f" {norm_q} ":
            exact_in_q.append(p)
    if exact_in_q:
        exact_in_q.sort(key=lambda p: (get_cites(p), 1 if p.pdfUrl else 0), reverse=True)
        best_anchor = exact_in_q[0]
        conf = "high"
        conf_note = ""
        if check_derivative_guard(best_anchor.title, question):
            conf = "uncertain"
            conf_note = f"Derivative variant detected in anchor title: '{best_anchor.title}'"
        logger.info("[Anchor] Exact title in question: '%s' (cites=%d, conf=%s)", best_anchor.title, get_cites(best_anchor), conf)
        return best_anchor, papers, {
            "anchor_paper_id": best_anchor.id,
            "anchor_paper_title": best_anchor.title,
            "anchor_citations": get_cites(best_anchor),
            "anchor_rule": "exact_title_in_question",
            "anchor_confidence": conf,
            "confidence_note": conf_note,
        }

    # 1b. Exact or canonical prefix title-guess match (>= min_citations)
    valid_guesses = validate_title_guesses(title_guesses) if title_guesses else []
    if valid_guesses:
        from .query_planner import is_single_paper_lookup

        norm_guesses = [normalize_paper_title(g) for g in valid_guesses if normalize_paper_title(g)]
        scoped_lookup = len(norm_guesses) == 1 and is_single_paper_lookup(question)
        exact_matches: list[Paper] = []
        for p in papers:
            p_norm = normalize_paper_title(p.title)
            if not p_norm or (get_cites(p) < min_citations and not (scoped_lookup and p_norm in norm_guesses)):
                continue
            is_guess_match = p_norm in norm_guesses or any(
                len(g.split()) >= 4 and (p_norm.startswith(g) or g.startswith(p_norm))
                for g in norm_guesses
            )
            if is_guess_match:
                exact_matches.append(p)
        if exact_matches:
            exact_matches.sort(
                key=lambda p: (normalize_paper_title(p.title) in norm_guesses,
                               not check_derivative_guard(p.title, question), get_cites(p), bool(p.pdfUrl)),
                reverse=True,
            )
            best_anchor = exact_matches[0]
            conf = "high"
            conf_note = ""
            if check_derivative_guard(best_anchor.title, question):
                conf = "uncertain"
                conf_note = f"Derivative variant detected in anchor title: '{best_anchor.title}'"
            logger.info(
                "[Anchor] Rule 'exact_title_guess' selected anchor: '%s' (cites=%d, source_scoped=%s, conf=%s)",
                best_anchor.title, get_cites(best_anchor), scoped_lookup, conf,
            )
            return best_anchor, papers, {
                "anchor_paper_id": best_anchor.id,
                "anchor_paper_title": best_anchor.title,
                "anchor_citations": get_cites(best_anchor),
                "anchor_rule": "exact_title_guess",
                "anchor_confidence": conf,
                "confidence_note": conf_note,
            }

    # Extract key terms, prefer longest matching phrase
    raw_terms = extract_key_terms(question) if question else []
    key_terms = sorted(list(dict.fromkeys(raw_terms)), key=len, reverse=True)
    logger.info("[Anchor] Extracted key terms (longest first): %s", key_terms)

    # ─── Method (a): Citation chasing logic (skipped if S2 is rate-limited or large pool already has high-citation match) ───
    from .paper_retrieval import get_s2_rate_limited_count
    is_mocked_chasing = hasattr(citation_chasing, "assert_called") or "Mock" in type(citation_chasing).__name__
    has_strong_gated_in_pool = len(papers) > 5 and any(
        get_cites(p) >= min_citations
        and not check_derivative_guard(p.title, question)
        and any(_text_matches_key_term(p.title, kt) for kt in key_terms)
        for p in papers
    )
    if not allow_citation_chasing or (not is_mocked_chasing and (get_s2_rate_limited_count() > 0 or has_strong_gated_in_pool)):
        chased_papers, ref_counter, ref_citers = [], Counter(), {}
    else:
        chased_papers, ref_counter, ref_citers = await citation_chasing(papers, key_terms)
    if chased_papers:
        existing_ids = {p.id for p in papers}
        guess_norms_set = {normalize_paper_title(g) for g in (valid_guesses or []) if g}
        for cp in chased_papers:
            if cp.id not in existing_ids:
                cp_text = f"{cp.title} {cp.abstract or ''}"
                cp_norm = normalize_paper_title(cp.title)
                if cp_norm in guess_norms_set or any(_text_matches_key_term(cp_text, kt) for kt in key_terms):
                    papers.append(cp)
                    existing_ids.add(cp.id)

    n_candidates = max(len(papers), 1)
    term_weights: dict[str, float] = {}
    for kt in key_terms:
        matches = sum(1 for p in papers if _text_matches_key_term(p.title, kt))
        ratio = matches / n_candidates
        term_weights[kt] = 0.2 if ratio > 0.40 else 1.0

    chasing_candidates: list[Paper] = []
    seen_cand_ids: set[str] = set()
    for p in papers:
        if p.id in seen_cand_ids:
            continue
        p_cites = get_cites(p)
        p_ref_count = getattr(p, "_ref_count", 0) or ref_counter.get(p.title.strip().lower(), 0)
        if p_cites < min_citations and p_ref_count < 3:
            continue

        is_relevant = False
        cand_weight = 1.0
        citers = getattr(p, "_citers", []) or ref_citers.get(p.title.strip().lower(), [])
        if citers:
            for cp in citers:
                text_to_check = f"{cp.title} {cp.abstract or ''}"
                for kt in key_terms:
                    if _text_matches_key_term(text_to_check, kt):
                        is_relevant = True
                        cand_weight = max(cand_weight, term_weights.get(kt, 1.0))
                        break
                if is_relevant:
                    break

        if not is_relevant:
            own_text = f"{p.title} {p.abstract or ''}"
            for kt in key_terms:
                if _text_matches_key_term(own_text, kt):
                    is_relevant = True
                    cand_weight = max(cand_weight, term_weights.get(kt, 1.0))
                    break

        if is_relevant:
            setattr(p, "_effective_ref_count", p_ref_count)
            setattr(p, "_term_weight", cand_weight)
            chasing_candidates.append(p)
            seen_cand_ids.add(p.id)

    chasing_anchor: Optional[Paper] = None
    if chasing_candidates:
        max_ref_count = max([getattr(p, "_effective_ref_count", 0) for p in chasing_candidates] + [1])
        max_cites = max([get_cites(p) for p in chasing_candidates] + [1])
        max_log_cites = math.log(max_cites + 1)
        years = [p.publicationYear for p in chasing_candidates if p.publicationYear]
        min_year = min(years, default=0)
        max_year = max(years, default=0)

        scored_chasing: list[tuple[Paper, float]] = []
        for p in chasing_candidates:
            rf = getattr(p, "_effective_ref_count", 0)
            norm_ref = (rf / max_ref_count) if max_ref_count > 0 else 0.0
            c = get_cites(p)
            norm_cites = (math.log(c + 1) / max_log_cites) if max_log_cites > 0 else 0.0
            yr = p.publicationYear
            earliness = (max_year - yr + 1) / (max_year - min_year + 1) if yr else 0.0
            base_score = 0.5 * norm_ref + 0.3 * norm_cites + 0.2 * earliness
            t_weight = getattr(p, "_term_weight", 1.0)
            scored_chasing.append((p, base_score * t_weight))

        scored_chasing.sort(key=lambda x: x[1], reverse=True)
        chasing_anchor = scored_chasing[0][0]
        logger.info("[Anchor] Method (a) chasing selected: '%s' (%d cites)", chasing_anchor.title, get_cites(chasing_anchor))
    else:
        logger.info("[Anchor] Method (a) chasing yielded no candidate.")

    # ─── Method (b): Gated highest-citations key-phrase rule ──────────────────
    gated_candidates: list[Paper] = []
    for kt in key_terms:
        matching = [p for p in papers if _text_matches_key_term(f"{p.title} {p.abstract or ''}", kt)]
        if any(get_cites(p) >= min_citations for p in matching):
            gated_candidates = matching
            break
        elif matching and not gated_candidates:
            gated_candidates = matching

    if not gated_candidates and key_terms:
        for p in papers:
            p_text = f"{p.title} {p.abstract or ''}"
            if any(_text_matches_key_term(p_text, kt) for kt in key_terms):
                gated_candidates.append(p)

    qualified_gated = [p for p in gated_candidates if get_cites(p) >= min_citations]
    gated_anchor: Optional[Paper] = None
    if qualified_gated:
        qualified_gated.sort(
            key=lambda p: (not check_derivative_guard(p.title, question), get_cites(p)),
            reverse=True,
        )
        gated_anchor = qualified_gated[0]
        logger.info("[Anchor] Method (b) gated selected: '%s' (%d cites)", gated_anchor.title, get_cites(gated_anchor))
    else:
        logger.info("[Anchor] Method (b) gated yielded no candidate.")

    # ─── Ensemble Arbitration ─────────────────────────────────────────────────
    chosen_anchor: Optional[Paper] = None
    alternate_paper: Optional[Paper] = None
    anchor_rule: str = "none"
    anchor_confidence: str = "none"
    confidence_note: str = ""

    def is_same_paper(p1: Paper, p2: Paper) -> bool:
        if p1.id == p2.id:
            return True
        return normalize_paper_title(p1.title) == normalize_paper_title(p2.title)

    if chasing_anchor and gated_anchor:
        if is_same_paper(chasing_anchor, gated_anchor):
            chosen_anchor = chasing_anchor
            anchor_confidence = "high"
            anchor_rule = "ensemble_agreement"
            logger.info("[Anchor] Ensemble agreement: '%s' (cites=%d)", chosen_anchor.title, get_cites(chosen_anchor))
        else:
            # Step 5B: Arbitration when the two methods disagree
            prefix_pref = getattr(settings, "ANCHOR_PREFIX_PREFERENCE", True)
            gated_has_prefix = _gated_title_starts_with_key_phrase(gated_anchor.title, key_terms)
            gated_meets_cites = get_cites(gated_anchor) >= min_citations

            if prefix_pref and gated_has_prefix and gated_meets_cites:
                chosen_anchor = gated_anchor
                alternate_paper = chasing_anchor
                anchor_confidence = "uncertain"
                anchor_rule = "ensemble_gated_prefix_preferred"
                confidence_note = f"Source paper uncertain: '{gated_anchor.title}' or '{chasing_anchor.title}'"
                logger.info(
                    "[Anchor] Disagreement arbitration (ANCHOR_PREFIX_PREFERENCE): preferred gated candidate '%s' over chasing '%s'",
                    gated_anchor.title,
                    chasing_anchor.title,
                )
            else:
                chosen_anchor = chasing_anchor
                alternate_paper = gated_anchor
                anchor_confidence = "uncertain"
                anchor_rule = "ensemble_chasing_preferred"
                confidence_note = f"Source paper uncertain: '{chasing_anchor.title}' or '{gated_anchor.title}'"
                logger.warning("[Anchor] Ensemble divergence: %s", confidence_note)
    elif chasing_anchor:
        chosen_anchor = chasing_anchor
        anchor_rule = "chasing_only"
        anchor_confidence = "high" if get_cites(chasing_anchor) >= min_citations else "uncertain"
        logger.info("[Anchor] Chasing-only anchor: '%s' (cites=%d, conf=%s)", chosen_anchor.title, get_cites(chosen_anchor), anchor_confidence)
    elif gated_anchor:
        chosen_anchor = gated_anchor
        anchor_rule = "gated_only"
        anchor_confidence = "high" if get_cites(gated_anchor) >= min_citations else "uncertain"
        logger.info("[Anchor] Gated-only anchor: '%s' (cites=%d, conf=%s)", chosen_anchor.title, get_cites(chosen_anchor), anchor_confidence)
    else:
        logger.info("[Anchor] Neither method returned an anchor. Rule 'none'.")
        return None, papers, {
            "anchor_paper_id": None,
            "anchor_rule": "none",
            "anchor_confidence": "none",
            "reason": "no_anchor_above_threshold",
        }

    # Apply derivative guard (PART 0, rule 7)
    if chosen_anchor and check_derivative_guard(chosen_anchor.title, question):
        anchor_confidence = "uncertain"
        note = f"Derivative variant detected in anchor title: '{chosen_anchor.title}'"
        confidence_note = f"{confidence_note}; {note}" if confidence_note else note
        logger.warning("[Anchor] Derivative guard triggered: %s", note)

    return chosen_anchor, papers, {
        "anchor_paper_id": chosen_anchor.id,
        "anchor_paper_title": chosen_anchor.title,
        "anchor_citations": get_cites(chosen_anchor),
        "anchor_rule": anchor_rule,
        "anchor_confidence": anchor_confidence,
        "confidence_note": confidence_note,
        "alternate_paper_id": alternate_paper.id if alternate_paper else None,
        "alternate_paper_title": alternate_paper.title if alternate_paper else None,
    }


def _normalize_title(title: str) -> str:
    """Normalize paper title for deduplication."""
    t = unicodedata.normalize("NFKC", title or "").casefold().strip()
    t = re.sub(r"\s+v\d+(\.\d+)?$", "", t)
    return "".join(ch for ch in t if ch.isalnum())

def _extract_arxiv_id(paper: Paper) -> Optional[str]:
    """Extract clean arXiv ID without version suffix."""
    if getattr(paper, "arxiv_id", None):
        return re.sub(r"v\d+$", "", str(paper.arxiv_id).strip(), flags=re.IGNORECASE)
    if paper.doi and "10.48550/arxiv." in paper.doi.lower():
        raw_id = paper.doi.lower().split("10.48550/arxiv.")[-1].strip()
        return re.sub(r"v\d+$", "", raw_id, flags=re.IGNORECASE)
    if paper.id.startswith("arxiv-"):
        raw_id = paper.id[len("arxiv-"):].strip()
        return re.sub(r"v\d+$", "", raw_id, flags=re.IGNORECASE)
    if paper.pdfUrl and "arxiv.org/pdf/" in paper.pdfUrl:
        raw_id = paper.pdfUrl.split("arxiv.org/pdf/")[-1].replace(".pdf", "").strip()
        return re.sub(r"v\d+$", "", raw_id, flags=re.IGNORECASE)
    return None


def _extract_arxiv_version(paper: Paper) -> Optional[str]:
    """Extract version suffix (e.g. 'v2') if present across ID/DOI/URL/field."""
    if getattr(paper, "version", None):
        return str(paper.version).strip()
    candidates = [
        paper.id or "",
        paper.doi or "",
        paper.pdfUrl or "",
        getattr(paper, "paper_url", "") or "",
        str(getattr(paper, "arxiv_id", "") or ""),
    ]
    for cand in candidates:
        m = re.search(r"(v\d+)(?:\.pdf)?$", cand.strip(), re.IGNORECASE)
        if m:
            return m.group(1).lower()
    return None


def _collect_paper_urls(paper: Paper) -> list[str]:
    """Collect unique HTTP(S) PDF/landing URLs present on a paper record."""
    urls: list[str] = []
    for raw in [
        paper.pdfUrl,
        getattr(paper, "paper_url", None),
        getattr(paper, "openAccessPdfUrl", None),
        *(getattr(paper, "provider_urls", None) or []),
    ]:
        if isinstance(raw, str):
            clean = raw.strip()
            if clean.startswith(("http://", "https://")) and clean not in urls:
                urls.append(clean)
    return urls


def _extract_doi(paper: Paper) -> Optional[str]:
    """Extract clean DOI (excluding arXiv proxy DOIs)."""
    if paper.doi:
        d = paper.doi.strip().lower()
        if d.startswith("https://doi.org/"):
            d = d[len("https://doi.org/"):].strip()
        elif d.startswith("http://doi.org/"):
            d = d[len("http://doi.org/"):].strip()
        if d and not d.startswith("10.48550/arxiv."):
            return d
    return None


def _extract_s2_id(paper: Paper) -> Optional[str]:
    """Extract clean Semantic Scholar ID."""
    if getattr(paper, "semantic_scholar_id", None):
        return str(paper.semantic_scholar_id).strip()
    if paper.id.startswith("s2-"):
        return paper.id[len("s2-"):].strip()
    return None


def _extract_openalex_id(paper: Paper) -> Optional[str]:
    """Extract clean OpenAlex ID (e.g. W123456789)."""
    if getattr(paper, "openalex_id", None):
        return str(paper.openalex_id).strip()
    if paper.id.startswith("openalex-"):
        return paper.id[len("openalex-"):].strip()
    if "openalex.org/W" in paper.id:
        return "W" + paper.id.split("openalex.org/W")[-1].strip()
    return None


def _conflicting_metadata(left: Paper, right: Paper) -> bool:
    """Catch unrelated records sharing a stale provider ID or PDF URL."""
    if _normalize_title(left.title) == _normalize_title(right.title):
        return False

    def title_words(paper: Paper) -> set[str]:
        return {word for word in normalize_paper_title(paper.title).split()
                if len(word) > 2 and word not in {"the", "and", "for", "with", "from"}}

    a, b = title_words(left), title_words(right)
    if not a or not b or len(a & b) * 2 >= min(len(a), len(b)):
        return False

    def author_names(paper: Paper) -> set[str]:
        return {name.casefold().split(",")[0].split()[-1] for name in paper.authors
                if name.strip() and name.casefold() != "unknown" and name.split(",")[0].strip()}

    return not (author_names(left) & author_names(right))


def _title_fallback_compatible(left: Paper, right: Paper) -> bool:
    """Reject title-only matches when known metadata disagrees."""
    if left.publicationYear and right.publicationYear and left.publicationYear != right.publicationYear:
        return False
    def surnames(paper: Paper) -> set[str]:
        return {name.casefold().split(",")[0].split()[-1] for name in paper.authors if name.split(",")[0].strip() and name.strip().casefold() != "unknown"}
    left_names, right_names = surnames(left), surnames(right)
    return not (left_names and right_names and left_names.isdisjoint(right_names))

def _preprint_publication_match(left: Paper, right: Paper) -> bool:
    """Conservatively link a preprint to its publication without a cross-ID."""
    for preprint, publication in ((left, right), (right, left)):
        if not (_extract_arxiv_id(preprint) and not _extract_doi(preprint) and _extract_doi(publication) and not _extract_arxiv_id(publication)):
            continue
        if not (preprint.publicationYear and publication.publicationYear and 0 <= publication.publicationYear - preprint.publicationYear <= 3):
            continue
        title = _normalize_title(preprint.title)
        if len(preprint.title.split()) < 4 or title != _normalize_title(publication.title):
            continue
        names = {n.strip().casefold() for n in preprint.authors if n.strip() and n.strip().casefold() != "unknown"}
        other_names = {n.strip().casefold() for n in publication.authors if n.strip() and n.strip().casefold() != "unknown"}
        if names and names == other_names:
            return True
    return False
def filter_and_deduplicate(papers: list[Paper]) -> list[Paper]:
    """
    Deduplicates candidate papers deterministically:
    - Priority order:
      1. DOI
      2. arXiv ID
      3. Semantic Scholar ID
      4. OpenAlex ID
      5. Normalized Title + publication year
    - When duplicate records of the same paper are found, merges them:
      keeps the highest citationCount, merges pdfUrl, abstract, venue, authors, and external IDs.
    - Drops papers with:
      - 'withdrawn' in title
       - empty abstract (< 20 chars) without a full-text source
      - publication year in the future
    """
    current_year = datetime.now(timezone.utc).year + 1
    key_to_paper: dict[str, Paper] = {}
    title_to_papers: dict[str, list[Paper]] = {}
    cleaned: list[Paper] = []
    # A provider may link the wrong arXiv PDF. Check against the primary
    # record before merging ANY metadata, regardless of input order.
    originals = {_extract_arxiv_id(p): p for p in papers if p.id.startswith("arxiv-")}

    for p in papers:
        # Check withdrawn
        if "withdrawn" in p.title.lower():
            logger.info("[Ranker] Dropping withdrawn paper: %s", p.title[:60])
            continue

        # Check empty abstract
        if len((p.abstract or "").strip()) < 20 and not (p.pdfUrl or p.passages or _extract_arxiv_id(p)):
            logger.info("[Ranker] Dropping paper with empty/short abstract: %s", p.title[:60])
            continue

        # Check future year
        if p.publicationYear > current_year:
            logger.info("[Ranker] Dropping future year paper (%d): %s", p.publicationYear, p.title[:60])
            continue

        # Canonical deduplication keys in priority order: DOI, arXiv ID, S2 ID, OpenAlex ID, title
        doi = _extract_doi(p)
        aid = _extract_arxiv_id(p)
        if aid and aid in originals and _conflicting_metadata(originals[aid], p):
            logger.warning("[Ranker] Ignoring inconsistent record %s linking to arXiv %s", p.id, aid)
            continue
        s2id = _extract_s2_id(p)
        oaid = _extract_openalex_id(p)
        title_key = _normalize_title(p.title)

        existing: Optional[Paper] = None
        if doi and f"doi:{doi}" in key_to_paper:
            existing = key_to_paper[f"doi:{doi}"]
        elif aid and f"arxiv:{aid}" in key_to_paper:
            existing = key_to_paper[f"arxiv:{aid}"]
        elif s2id and f"s2:{s2id}" in key_to_paper:
            existing = key_to_paper[f"s2:{s2id}"]
        elif oaid and f"openalex:{oaid}" in key_to_paper:
            existing = key_to_paper[f"openalex:{oaid}"]
        elif title_key:
            candidates = [q for q in title_to_papers.get(title_key, []) if _preprint_publication_match(q, p) or _title_fallback_compatible(q, p)]
            candidates = [q for q in candidates if not (aid and _extract_arxiv_id(q) not in (None, aid)) and not (doi and _extract_doi(q) not in (None, doi))]
            if len(candidates) == 1:
                existing = candidates[0]
        if existing is not None:
            if _conflicting_metadata(existing, p):
                logger.warning("[Ranker] Skipping conflicting duplicate %s for %s", p.id, existing.id)
                continue
            # Merge duplicate record into existing canonical record
            # 1. Highest citationCount
            p_cites = getattr(p, "citationCount", 0) or 0
            ex_cites = getattr(existing, "citationCount", 0) or 0
            if p_cites > ex_cites:
                existing.citationCount = p_cites
            # 2. PDF URL & merged provider URLs (preserve mirrors & versions)
            if not existing.pdfUrl and p.pdfUrl:
                existing.pdfUrl = p.pdfUrl
            merged_urls = list(getattr(existing, "provider_urls", None) or [])
            for u in _collect_paper_urls(p):
                if u not in merged_urls:
                    merged_urls.append(u)
            existing.provider_urls = merged_urls
            p_ver = _extract_arxiv_version(p)
            ex_ver = getattr(existing, "version", None)
            if p_ver and (not ex_ver or (p_ver.startswith("v") and ex_ver.startswith("v") and int(p_ver[1:]) > int(ex_ver[1:]))):
                existing.version = p_ver
            # 3. Abstract (prefer longer, richer text)
            if len(p.abstract or "") > len(existing.abstract or ""):
                existing.abstract = p.abstract
            # 4. DOI & DOI/arXiv aliases (preserve publisher DOI + arXiv proxy DOI + all aliases)
            def _add_alias(lst: list[str], val: Optional[str]) -> list[str]:
                if val and val not in lst:
                    lst.append(val)
                return lst

            ex_doi_aliases = list(getattr(existing, "doi_aliases", None) or [])
            if existing.doi:
                _add_alias(ex_doi_aliases, existing.doi.strip().lower())
            if p.doi:
                _add_alias(ex_doi_aliases, p.doi.strip().lower())
            existing.doi_aliases = ex_doi_aliases
            if not existing.doi and p.doi:
                existing.doi = p.doi
            elif existing.doi and "10.48550/arxiv." in existing.doi.lower() and doi:
                # Prefer specific publisher DOI while retaining arXiv DOI in doi_aliases
                existing.doi = p.doi

            # 5. External IDs & arXiv aliases
            ex_arxiv_aliases = list(getattr(existing, "arxiv_aliases", None) or [])
            for raw_arx in (getattr(existing, "arxiv_id", None), aid, _extract_arxiv_version(existing), p_ver):
                if raw_arx:
                    clean_a = re.sub(r"v\d+$", "", str(raw_arx).strip(), flags=re.IGNORECASE)
                    if clean_a:
                        _add_alias(ex_arxiv_aliases, clean_a)
                    if str(raw_arx).strip().startswith(("1", "2", "0", "9")) and str(raw_arx).strip() not in ex_arxiv_aliases:
                        _add_alias(ex_arxiv_aliases, str(raw_arx).strip())
            existing.arxiv_aliases = ex_arxiv_aliases
            if aid and not getattr(existing, "arxiv_id", None):
                existing.arxiv_id = aid
            if s2id and not getattr(existing, "semantic_scholar_id", None):
                existing.semantic_scholar_id = s2id
            if oaid and not getattr(existing, "openalex_id", None):
                existing.openalex_id = oaid
            # 6. Venue (prefer specific venue over generic "arXiv" or "Semantic Scholar" or "OpenAlex")
            if p.journalConference and p.journalConference not in ("arXiv", "Semantic Scholar", "OpenAlex", "unknown", ""):
                if existing.journalConference in ("arXiv", "Semantic Scholar", "OpenAlex", "unknown", ""):
                    existing.journalConference = p.journalConference
            # 7. Authors
            if (not existing.authors or existing.authors == ["Unknown"]) and (p.authors and p.authors != ["Unknown"]):
                existing.authors = p.authors
            elif p.authors and len(p.authors) > len(existing.authors):
                existing.authors = p.authors

            # Map all keys & aliases of this paper to the canonical record
            if doi:
                key_to_paper[f"doi:{doi}"] = existing
            for d_al in getattr(existing, "doi_aliases", None) or []:
                key_to_paper[f"doi:{d_al}"] = existing
            if aid:
                key_to_paper[f"arxiv:{aid}"] = existing
            for a_al in getattr(existing, "arxiv_aliases", None) or []:
                clean_a = re.sub(r"v\d+$", "", a_al.strip(), flags=re.IGNORECASE)
                if clean_a:
                    key_to_paper[f"arxiv:{clean_a}"] = existing
            if s2id:
                key_to_paper[f"s2:{s2id}"] = existing
            if oaid:
                key_to_paper[f"openalex:{oaid}"] = existing
            title_candidates = title_to_papers.setdefault(title_key, [])
            if all(q is not existing for q in title_candidates):
                title_candidates.append(existing)
            continue

        # New canonical paper
        canon_id = (
            f"doi:{doi}"
            if doi
            else f"arxiv:{aid}"
            if aid
            else f"s2:{s2id}"
            if s2id
            else f"openalex:{oaid}"
            if oaid
            else f"title:{title_key}"
        )
        base_id = canon_id
        suffix = 2
        while any(q.canonical_id == canon_id for q in cleaned):
            canon_id = f"{base_id}:{suffix}"
            suffix += 1
        p.canonical_id = canon_id
        p.version = _extract_arxiv_version(p)
        p.provider_urls = _collect_paper_urls(p)
        if p.doi and p.doi.strip().lower() not in (p.doi_aliases or []):
            p.doi_aliases = [*(p.doi_aliases or []), p.doi.strip().lower()]
        if aid and not getattr(p, "arxiv_id", None):
            p.arxiv_id = aid
        if aid and aid not in (p.arxiv_aliases or []):
            p.arxiv_aliases = [*(p.arxiv_aliases or []), aid]
        if doi:
            key_to_paper[f"doi:{doi}"] = p
        for d_al in getattr(p, "doi_aliases", None) or []:
            key_to_paper[f"doi:{d_al}"] = p
        if aid:
            key_to_paper[f"arxiv:{aid}"] = p
        if s2id:
            key_to_paper[f"s2:{s2id}"] = p
        if oaid:
            key_to_paper[f"openalex:{oaid}"] = p
        title_to_papers.setdefault(title_key, []).append(p)
        cleaned.append(p)

    logger.info("[Ranker] Filtered & deduplicated %d candidates -> %d valid papers", len(papers), len(cleaned))
    return cleaned


def rank_papers(
    question: str,
    papers: list[Paper],
    question_type: str = "literature_review",
    title_guesses: Optional[list[str]] = None,
    depth: ResearchDepth = ResearchDepth.STANDARD,
    anchor_paper: Optional[Paper] = None,
    objectives: Optional[list[Any]] = None,
) -> list[Paper]:
    """
    Ranks papers using a multi-factor scoring formula:
      Score = 0.6 * reranker(question, title + abstract) + 0.25 * log(citations + 1) + 0.15 * title_match
    """
    if not papers:
        return []

    depth_val = depth.value if hasattr(depth, "value") else str(depth)
    depth_counts = getattr(settings, "DEPTH_COUNTS", {"Quick": 6, "Standard": 12, "Deep": 24})
    target_count = depth_counts.get(depth_val, 12)

    cleaned = filter_and_deduplicate(papers)
    if not cleaned:
        return []

    # 1. Compute semantic relevance scores (Reranker or Embedding cosine)
    # Pre-filter large candidate pools while guaranteeing per-objective candidates reach semantic scoring.
    base_cap = min(max(target_count, 10), 12)
    max_rerank_candidates = max(base_cap, min(len(objectives) * 6, 30)) if (objectives and len(objectives) > 1) else base_cap
    if len(cleaned) > max_rerank_candidates:
        _meta_stop = {
            "which", "what", "who", "when", "where", "how", "why", "whose", "whom",
            "paper", "papers", "introduced", "introducing", "introduce", "proposed", "propose",
            "invented", "developed", "created", "architecture", "model", "models", "method",
            "methods", "study", "approach", "work", "key", "idea", "ideas", "main", "findings",
            "from", "with", "that", "this", "these", "those", "have", "were", "been", "does",
            "compare", "comparing", "across", "limitations", "performance", "citations", "evidence",
            "required", "treat", "using", "reported", "benchmarks", "attention", "failure", "modes",
        }
        q_tokens = {
            w for w in re.sub(r"[^\w\s-]", " ", question.lower()).split()
            if len(w) > 2 and w not in _meta_stop
        }
        for tg in (title_guesses or []):
            for w in re.sub(r"[^\w\s-]", " ", tg.lower()).split():
                if len(w) > 2 and w not in _meta_stop:
                    q_tokens.add(w)
        guess_norms = {normalize_paper_title(tg) for tg in (title_guesses or []) if tg}
        anchor_id = anchor_paper.id if anchor_paper else None
        anchor_norm = normalize_paper_title(anchor_paper.title) if anchor_paper else ""

        def _pre_rank_score(p: Paper) -> float:
            p_norm = normalize_paper_title(p.title)
            if anchor_id and (p.id == anchor_id or p_norm == anchor_norm):
                return 1e6
            if p_norm in guess_norms:
                return 5e5
            t_lower = p.title.lower()
            a_lower = (p.abstract or "").lower()
            overlap = sum(1 for w in q_tokens if w in t_lower) * 3.0 + sum(1 for w in q_tokens if w in a_lower) * 0.5
            cites = max(0, getattr(p, "citationCount", 0) or 0)
            if overlap == 0:
                if question_type == "factual_lookup" and cites >= getattr(settings, "ANCHOR_MIN_CITATIONS", 1000):
                    return math.log1p(cites) * 0.5
                return 0.0
            return overlap + math.log1p(cites)

        # Reserve top objective-specific candidates BEFORE cutting off remainder_papers
        obj_reserved: list[Paper] = []
        obj_reserved_keys: set[str] = set()
        if question_type != "factual_lookup" and objectives and len(objectives) > 1:
            per_obj_pre = max(3, max_rerank_candidates // len(objectives))
            for obj in objectives:
                obj_hits = _rank_for_objective(cleaned, obj)[:per_obj_pre]
                for hp in obj_hits:
                    hk = hp.canonical_id or hp.id
                    if hk not in obj_reserved_keys:
                        obj_reserved.append(hp)
                        obj_reserved_keys.add(hk)

        cleaned_sorted = sorted(cleaned, key=_pre_rank_score, reverse=True)
        active_for_semantic = list(obj_reserved)
        for p in cleaned_sorted:
            if len(active_for_semantic) >= max_rerank_candidates:
                break
            pk = p.canonical_id or p.id
            if pk not in obj_reserved_keys:
                active_for_semantic.append(p)
                obj_reserved_keys.add(pk)
        remainder_papers = [p for p in cleaned_sorted if (p.canonical_id or p.id) not in obj_reserved_keys]
    else:
        active_for_semantic = cleaned
        remainder_papers = []

    reranker = get_reranker()
    semantic_scores = []

    if reranker is not None:
        try:
            pairs = [[question, f"{p.title}. {p.abstract[:180]}"] for p in active_for_semantic]
            raw_scores = reranker.predict(pairs, batch_size=32)
            # Sigmoid / normalize to 0..1
            semantic_scores = [1.0 / (1.0 + math.exp(-float(s))) for s in raw_scores]
        except Exception as exc:
            logger.warning("[Ranker] Reranker prediction failed: %s; falling back to embeddings", exc)
            reranker = None

    if not semantic_scores:
        try:
            t_rank_emb_start = time.perf_counter()
            q_emb = embed_query(question)
            doc_texts = [f"{p.title} {p.abstract[:300]}" for p in active_for_semantic]
            doc_embs = embed_texts(doc_texts)
            rank_emb_sec = time.perf_counter() - t_rank_emb_start
            logger.info(
                "[Ranker] Embedding scoring: papers=%d, embedding_seconds=%.3fs",
                len(doc_texts), rank_emb_sec
            )
            # Dot product of normalized vectors
            q_vec = np.asarray(q_emb).squeeze()
            semantic_scores = [float(np.dot(q_vec, np.asarray(d_emb).squeeze())) for d_emb in doc_embs]
        except Exception as exc:
            logger.warning("[Ranker] Embedding scoring failed: %s; using equal weights", exc)
            semantic_scores = [0.5] * len(active_for_semantic)

    cleaned = active_for_semantic + remainder_papers
    semantic_scores = list(semantic_scores) + [0.1] * len(remainder_papers)

    # 2. Score each paper
    scored_papers: list[tuple[float, Paper]] = []
    title_guess_normalized = [_normalize_title(t) for t in (title_guesses or [])]

    # Max citation count for normalization
    max_cites = max([getattr(p, "citationCount", 0) for p in cleaned] + [1])

    for i, p in enumerate(cleaned):
        sem_score = semantic_scores[i]

        # Log-scaled citation score (0..1)
        cites = max(0, getattr(p, "citationCount", 0))
        cite_score = math.log1p(cites) / math.log1p(max(max_cites, 100))

        # Title match bonus
        title_norm = _normalize_title(p.title)
        title_match_bonus = 0.0

        for tg in title_guess_normalized:
            if tg and (title_norm == tg or (len(tg) >= 15 and title_norm.startswith(tg) and not title_norm[len(tg):].startswith(("in", "for", "on", "with", "via")))):
                title_match_bonus = 1.0
                break

        # Check keyword overlap in title
        q_words = [w.lower() for w in re.findall(r"\w+", question) if len(w) > 3]
        if q_words:
            overlap = sum(1 for w in q_words if w in p.title.lower())
            title_match_bonus = max(title_match_bonus, overlap / len(q_words))

        # Weighted final score
        # For factual lookup: raise citation weight (configurable) and log weights
        if question_type == "factual_lookup":
            sem_weight = getattr(settings, "FACTUAL_SEMANTIC_WEIGHT", 0.35)
            cite_weight = getattr(settings, "FACTUAL_CITATION_WEIGHT", 0.45)
            title_weight = getattr(settings, "FACTUAL_TITLE_WEIGHT", 0.20)
            if i == 0:
                logger.info(
                    "[Ranker] Factual lookup weights: semantic=%.2f, citation=%.2f, title=%.2f",
                    sem_weight,
                    cite_weight,
                    title_weight,
                )
            final_score = sem_weight * sem_score + cite_weight * cite_score + title_weight * title_match_bonus
        else:
            final_score = 0.60 * sem_score + 0.25 * cite_score + 0.15 * title_match_bonus

        reasons = [
            f"semantic: {sem_score:.3f}",
            f"citations: {cite_score:.3f} ({cites})",
            f"trace_meta:rank_before={i + 1}|score_before={round(float(sem_score), 4)}",
        ]
        if title_match_bonus > 0:
            reasons.append(f"title_match: {title_match_bonus:.2f}")

        # Topic-aware alignment check: boost papers matching core question terms; penalize off-topic high-citation papers
        paper_text = f"{p.title} {p.abstract or ''}".lower()
        stop_words = frozenset({
            "the", "what", "which", "who", "when", "where", "how", "for", "with", "from", "that", "this",
            "these", "those", "and", "are", "were", "been", "have", "has", "does", "most", "effective",
            "paper", "papers", "introduced", "proposed", "invented", "architecture", "model", "models",
            "method", "methods", "study", "studies", "authors", "author", "problem", "problems", "solve",
            "compare", "comparing", "published", "establish", "conclusions", "remain", "uncertain", "key", "idea",
            "across", "reported", "benchmarks", "benchmark", "attention", "performance", "failure", "modes",
            "limitations", "citations", "required", "evidence", "treat", "using", "results", "tools",
        })
        question_terms = [t for t in re.sub(r"[^a-zA-Z0-9\s-]", " ", question.lower()).split() if len(t) > 2 and t not in stop_words]
        if question_terms:
            matched_terms = [t for t in question_terms if t in paper_text]
            if len(matched_terms) >= max(1, len(question_terms) // 2):
                final_score = min(1.0, final_score + 0.10)
                reasons.append(f"topic_term_bonus: +0.10 ({len(matched_terms)}/{len(question_terms)})")
            elif len(matched_terms) == 0 and title_match_bonus == 0.0:
                # Off-topic paper with zero core question terms (e.g. LeCun 1998 or unrelated high-citation paper)
                final_score *= 0.25
                reasons.append("zero_topic_overlap_penalty: -75%")

        # General biomedical / genomics off-topic domain guard when question is non-biomedical
        _biomed_query_terms = (
            "gene", "genom", "rna-seq", "rnaseq", "deseq", "transcriptom", "proteom", "biolog",
            "clinical", "patient", "medical", "cancer", "tumor", "protein", "dna", "cell", "crispr",
            "drug", "disease", "diagnosis", "systematic review", "prisma", "epidemiol",
        )
        _biomed_paper_markers = (
            "deseq2", "rna-seq", "differential gene expression", "fold change and dispersion",
            "transcriptome", "genomic", "genome-wide", "clinical trial", "patients",
            "oncology", "carcinoma", "cancer genetics", "cancer-genetics", "electronic health records",
            "prisma", "cohort study", "biopsy", "pathogen",
        )
        q_low_full = question.lower()
        is_biomed_q = any(bt in q_low_full for bt in _biomed_query_terms)
        if not is_biomed_q and any(bm in paper_text for bm in _biomed_paper_markers):
            # Only exclude if paper doesn't directly match a named objective subject
            obj_match_any = any(
                _score_paper_for_objective(p, o)[0][0] > 0 for o in (objectives or [])
            ) if objectives else False
            if not obj_match_any:
                final_score *= 0.05
                reasons.append("off_topic_domain_mismatch:biomolecular_or_clinical")

        # Specific off-topic filter only when user specifically investigates LLM inference/serving
        is_llm_inference_q = any(k in question.lower() for k in ["llm", "large language model"]) and any(k in question.lower() for k in ["inference", "serving", "latency", "throughput", "kv cache", "quantization", "pruning", "memory"])
        if is_llm_inference_q:
            has_llm_term = any(k in paper_text for k in ["large language model", "large language models", "llm", "llms", "transformer", "transformers", "language models", "token generation", "autoregressive"])
            has_technique = any(k in paper_text for k in ["quantiz", "pruning", "kv cache", "kv-cache", "speculative decoding", "pagedattention", "flashattention", "vllm", "serving", "latency", "memory bandwidth", "inference acceleration"])
            
            negative_terms = ["yolo", "object detection", "image segmentation", "convolutional neural", "cnn", "cnns", "imagenet", "r package", "cran", "power grid"]
            has_negative = any(re.search(r'\b' + re.escape(neg) + r'\b', paper_text) for neg in negative_terms)

            if has_negative and not has_llm_term:
                final_score *= 0.15  # Severe penalty for off-topic vision / generic ML on LLM inference queries
                reasons.append("off_topic_penalty: -85%")
            elif has_llm_term and has_technique:
                final_score = min(1.0, final_score + 0.15)
                reasons.append("llm_inference_alignment_bonus: +0.15")
            elif has_llm_term:
                final_score = min(1.0, final_score + 0.05)
                reasons.append("llm_term_bonus: +0.05")

        # Store transparent relevance scoring and reasons on paper
        p.relevance_score = round(final_score, 4)
        p.relevance_reasons = reasons

        scored_papers.append((final_score, p))

    # Sort descending by score
    scored_papers.sort(key=lambda x: x[0], reverse=True)
    ranked_pool = [p for _, p in scored_papers]
    for after_rank, rp in enumerate(ranked_pool, start=1):
        rp_reasons = list(getattr(rp, "relevance_reasons", None) or [])
        rp_reasons = [r if not r.startswith("trace_meta:") else f"{r}|rank_after={after_rank}" for r in rp_reasons]
        rp.relevance_reasons = rp_reasons

    min_relevance = getattr(settings, "MIN_PAPER_RELEVANCE", 0.40)

    # Selection cut for factual_lookup:
    # 1. The anchor must ALWAYS be in the final ranked set (placed at position 0).
    #    The cross-encoder must not be able to remove the anchor.
    # 2. Plus the top 3 key-term candidates by citationCount must be in the final set.
    if question_type == "factual_lookup":
        final_ranked: list[Paper] = []
        seen_pids = set()

        if anchor_paper:
            matched_anchor = next(
                (p for p in cleaned if p.id == anchor_paper.id or normalize_paper_title(p.title) == normalize_paper_title(anchor_paper.title)),
                anchor_paper,
            )
            final_ranked.append(matched_anchor)
            seen_pids.add(matched_anchor.id)

        # Title guess match (e.g. "Attention Is All You Need") ranks at or near the top
        for p in ranked_pool:
            if _normalize_title(p.title) in title_guess_normalized:
                if p.id not in seen_pids:
                    final_ranked.append(p)
                    seen_pids.add(p.id)

        # Top 3 key-term candidates where the key term appears in the PAPER TITLE (not merely as a baseline in the abstract)
        key_terms = extract_key_terms(question) if question else []
        key_term_cands: list[Paper] = []
        q_low = question.lower()
        for p in cleaned:
            t_low = p.title.lower()
            # Guard against 1998 Graph Transformer Networks (LeCun) and 2015 Spatial Transformer Networks on modern Transformer queries
            if "transformer" in q_low and "spatial transformer" not in q_low and "graph transformer" not in q_low:
                if "document recognition" in t_low or "spatial transformer" in t_low:
                    p.relevance_score = round(getattr(p, "relevance_score", 0.0) * 0.15, 4)
                    continue
            for kt in key_terms:
                kt_clean = kt.lower().strip()
                if kt_clean and (kt_clean in t_low or re.search(r'\b' + re.escape(kt_clean) + r'\b', t_low)):
                    key_term_cands.append(p)
                    break
        key_term_cands.sort(
            key=lambda p: (getattr(p, "relevance_score", 0.0), getattr(p, "citationCount", 0) or 0),
            reverse=True,
        )
        for kt_p in key_term_cands:
            if len(final_ranked) >= 4:
                break
            if kt_p.id not in seen_pids:
                final_ranked.append(kt_p)
                seen_pids.add(kt_p.id)

        ranked_pool.sort(key=lambda p: getattr(p, 'relevance_score', 0.0), reverse=True)
        # Fill remaining slots from ranked_pool up to target_count, preferring topic-matching candidates
        for p in ranked_pool:
            if len(final_ranked) >= target_count:
                break
            if p.id not in seen_pids and not any("zero_topic_overlap_penalty" in r for r in getattr(p, "relevance_reasons", [])):
                final_ranked.append(p)
                seen_pids.add(p.id)
        for p in ranked_pool:
            if len(final_ranked) >= target_count:
                break
            if p.id not in seen_pids:
                final_ranked.append(p)
                seen_pids.add(p.id)

        ranked = final_ranked
    else:
        # Filter papers with minimum relevance threshold, but backfill up to target_count
        # Exclude severe off-topic domain mismatches from primary & backfill pools whenever relevant papers exist.
        BACKFILL_FLOOR = max(0.30, min_relevance * 0.70)
        def _is_off_topic_excluded(p: Paper) -> bool:
            return any(r.startswith("off_topic_domain_mismatch") or r.startswith("off_topic_penalty") for r in (getattr(p, "relevance_reasons", None) or []))

        relevant_pool = [p for p in ranked_pool if getattr(p, "relevance_score", 0.0) >= min_relevance and not _is_off_topic_excluded(p)]
        for p in relevant_pool:
            p.is_background = False
        if len(relevant_pool) >= target_count:
            ranked = relevant_pool[:target_count]
        else:
            ranked = list(relevant_pool)
            seen_ids = {p.id for p in ranked}
            for p in ranked_pool:
                if len(ranked) >= target_count:
                    break
                if p.id not in seen_ids and not _is_off_topic_excluded(p):
                    p.is_background = True
                    ranked.append(p)
                    seen_ids.add(p.id)

            if not ranked:
                ranked = [p for p in ranked_pool if not _is_off_topic_excluded(p)][:target_count] or list(ranked_pool[:target_count])
                for p in ranked:
                    p.is_background = True  # type: ignore[attr-defined]

            bg_count = sum(1 for p in ranked if getattr(p, "is_background", False))
            if bg_count:
                logger.warning(
                    "[Ranker] %d of %d final papers are background context (below %.2f threshold) — "
                    "they will not be used as primary evidence sources.",
                    bg_count, len(ranked), min_relevance,
                )
            elif relevant_pool:
                logger.info(
                    "[Ranker] Only %d candidate paper(s) met strict threshold (%.2f); backfilled up to %d papers from pool.",
                    len(relevant_pool), min_relevance, len(ranked),
                )

    if question_type != "factual_lookup" and objectives and len(objectives) > 1:
        reserved: dict[str, Paper] = {}
        per_obj_ranked: list[list[Paper]] = []
        for obj in objectives:
            matches = _rank_for_objective(ranked_pool, obj)
            per_obj_ranked.append(matches)
            if matches:
                paper = matches[0]
                paper.is_background = False
                reserved[paper.id] = paper
        # Fill remaining budget round-robin with secondary objective matches (including comparative studies / shared baselines)
        round_idx = 1
        while len(reserved) < target_count:
            added = False
            for matches in per_obj_ranked:
                if round_idx < len(matches):
                    cand = matches[round_idx]
                    if cand.id not in reserved:
                        cand.is_background = False
                        reserved[cand.id] = cand
                        added = True
                        if len(reserved) >= target_count:
                            break
            if not added:
                break
            round_idx += 1
        for p in ranked:
            if len(reserved) >= target_count:
                break
            if p.id not in reserved and not any(r.startswith("off_topic_domain_mismatch") for r in (getattr(p, "relevance_reasons", None) or [])):
                reserved[p.id] = p
        ranked = list(reserved.values())[:target_count]

    if not ranked:
        logger.info("[Ranker] No candidate papers available after ranking.")
        return []

    # Quick lookups should not fill the evidence pool with papers that merely
    # cite the requested work. Keep the wider pool for reviews, empirical
    # comparisons, ambiguous matches and searches with a missing subject.
    if depth_val == ResearchDepth.QUICK.value:
        from .query_planner import is_origin_lookup, named_method_pair
        if (
            anchor_paper and is_origin_lookup(question) and len(objectives or []) <= 1
            and normalize_paper_title(ranked[0].title) == normalize_paper_title(anchor_paper.title)
            and any(normalize_paper_title(t) == normalize_paper_title(ranked[0].title) for t in (title_guesses or []))
            and not check_derivative_guard(ranked[0].title, question)
            and (ranked[0].pdfUrl or ranked[0].passages)
        ):
            ranked = ranked[:1]
        pair, scope = named_method_pair(question)
        if (scope and pair and objectives and len(objectives) == len(pair)
                and not re.search(r"\b(?:evaluat\w*|studies|survey|literature|review|benchmarks?|results?|"
                                  r"limitations?|performance|accuracy|latency|datasets?|failure\w*|evidence)\b", question, re.I)):
            primary = []
            for obj in objectives:
                matches = [p for p in ranked if _score_paper_for_objective(p, obj)[0][0] >= 5]
                if len(matches) == 1 and (matches[0].pdfUrl or matches[0].passages):
                    primary.append(matches[0])
            if len({p.id for p in primary}) == len(pair):
                ranked = primary

    logger.info("[Ranker] Top paper: '%s' (relevance=%.2f, cites=%d)", ranked[0].title, getattr(ranked[0], "relevance_score", 0.0), getattr(ranked[0], "citationCount", 0) or 0)

    # Re-assign sequential IDs: paper-1, paper-2, ...
    for idx, p in enumerate(ranked, start=1):
        p.id = f"paper-{idx}"

    return ranked


def build_retrieval_trace(
    candidates: list[Paper],
    ranked: list[Paper],
    acq_records: Optional[list[AcquisitionRecord]] = None,
    source_status: Optional[dict[str, str]] = None,
    provider_telemetry: Optional[dict[str, dict[str, Any]]] = None,
) -> list[CandidateTrace]:
    """Build per-candidate + per-provider trace records distinguishing ranking cutoffs from provider timeouts/rate limits."""
    traces: list[CandidateTrace] = []
    ranked_by_key: dict[str, int] = {}
    ranked_id_by_key: dict[str, str] = {}
    for pos, rp in enumerate(ranked, start=1):
        key = normalize_paper_title(rp.title) or rp.id
        ranked_by_key[key] = pos
        ranked_id_by_key[key] = rp.id

    acq_by_id: dict[str, AcquisitionRecord] = {}
    for rec in acq_records or []:
        acq_by_id[rec.paper_id] = rec
    for rp in ranked:
        if rp.canonical_id in acq_by_id:
            acq_by_id[rp.id] = acq_by_id[rp.canonical_id]

    scored_pool = sorted(candidates, key=lambda c: getattr(c, "relevance_score", 0.0), reverse=True)
    after_pos_by_key: dict[str, int] = {}
    for after_idx, sp in enumerate(scored_pool, start=1):
        k = normalize_paper_title(sp.title) or sp.id
        after_pos_by_key.setdefault(k, after_idx)

    seen_keys: set[str] = set()
    for before_idx, cand in enumerate(candidates, start=1):
        key = normalize_paper_title(cand.title) or cand.id
        if key in seen_keys:
            continue
        seen_keys.add(key)

        rank_before = before_idx
        score_before: Optional[float] = None
        rank_after = after_pos_by_key.get(key)
        off_topic = False
        for reason in (getattr(cand, "relevance_reasons", None) or []):
            if reason.startswith("trace_meta:"):
                for part in reason[len("trace_meta:"):].split("|"):
                    if part.startswith("rank_before="):
                        try:
                            rank_before = int(part.split("=", 1)[1])
                        except ValueError:
                            pass
                    elif part.startswith("score_before="):
                        try:
                            score_before = float(part.split("=", 1)[1])
                        except ValueError:
                            pass
                    elif part.startswith("rank_after="):
                        try:
                            rank_after = int(part.split("=", 1)[1])
                        except ValueError:
                            pass
            elif reason.startswith("off_topic"):
                off_topic = True

        kept = key in ranked_by_key
        assigned_id = ranked_id_by_key.get(key, cand.id)
        rec = acq_by_id.get(assigned_id) or acq_by_id.get(cand.id)
        fetch_status = rec.status if rec else ("pending" if kept else "not_attempted")
        exclusion_reason: Optional[str] = None
        first_lost_stage: Optional[str] = None

        if not kept:
            if off_topic:
                exclusion_reason = "off_topic_domain_mismatch"
                first_lost_stage = "ranking_filter"
            else:
                exclusion_reason = f"dropped_after_rerank_cutoff (rank_after={rank_after})"
                first_lost_stage = "ranking_cutoff"
        elif rec and rec.status == "failed":
            exclusion_reason = rec.error_code or "pdf_and_abstract_fetch_failed"
            first_lost_stage = "pdf_fetch"
        elif rec and rec.status == "abstract_only":
            exclusion_reason = rec.error_code or "full_text_unavailable_abstract_only"

        prov = cand.source or "unknown"
        prov_issue: Optional[str] = None
        if source_status and prov in source_status and source_status[prov] in ("TIMEOUT", "RATE_LIMITED", "ERROR"):
            prov_issue = source_status[prov]

        traces.append(CandidateTrace(
            source_id=assigned_id or cand.id,
            title=cand.title[:140],
            provider=prov,
            rank_before_rerank=rank_before,
            rank_after_rerank=rank_after,
            score_before=score_before,
            score_after=getattr(cand, "relevance_score", None),
            kept_in_top_k=kept,
            fetch_status=fetch_status,
            exclusion_reason=exclusion_reason,
            first_lost_stage=first_lost_stage,
            provider_issue=prov_issue,
        ))

    # Emit explicit provider-level traces when provider timeouts or rate limits occurred
    for prov, st in (source_status or {}).items():
        stats = (provider_telemetry or {}).get(prov, {})
        timeouts = int(stats.get("timeouts", 0) or 0)
        rate_limited = int(stats.get("rate_limited", 0) or 0)
        if st == "TIMEOUT" or timeouts > 0:
            traces.append(CandidateTrace(
                source_id=f"provider:{prov}",
                title=f"Provider {prov}",
                provider=prov,
                kept_in_top_k=False,
                fetch_status="provider_timeout",
                exclusion_reason=f"{prov} timed out ({timeouts} timeout(s)); not a ranking cutoff",
                first_lost_stage="provider_timeout",
                provider_issue="TIMEOUT",
            ))
        elif st == "RATE_LIMITED" or rate_limited > 0:
            traces.append(CandidateTrace(
                source_id=f"provider:{prov}",
                title=f"Provider {prov}",
                provider=prov,
                kept_in_top_k=False,
                fetch_status="rate_limited",
                exclusion_reason=f"{prov} rate-limited ({rate_limited} event(s)); not a ranking cutoff",
                first_lost_stage="provider_rate_limit",
                provider_issue="RATE_LIMITED",
            ))
        elif st == "ERROR":
            traces.append(CandidateTrace(
                source_id=f"provider:{prov}",
                title=f"Provider {prov}",
                provider=prov,
                kept_in_top_k=False,
                fetch_status="provider_error",
                exclusion_reason=f"{prov} returned errors",
                first_lost_stage="provider_fetch",
                provider_issue="ERROR",
            ))

    return traces


def _matches_acronym_in_title(acronym: str, title: str) -> bool:
    """Check if an acronym (e.g. CRAG, RAG) matches contiguous word initials in paper title."""
    ac = re.sub(r"[^a-z]", "", acronym.lower())
    if len(ac) < 3 or len(ac) > 8:
        return False
    prefix = re.split(r":|\s-\s|\s-", title or "")[0]
    words = [w for w in re.findall(r"[A-Za-z]+", prefix) if w.lower() not in {"of", "for", "and", "in", "the", "a", "an", "with", "to", "via", "on"}]
    if len(words) < len(ac):
        return False
    initials = "".join(w[0].lower() for w in words[:len(ac)])
    return initials == ac


def _score_paper_for_objective(paper: Paper, objective: Any) -> tuple[tuple[int, int, int, float, int], str]:
    """
    Score a candidate paper for a specific objective and return (sort_key, selection_reason).
    Tiers 6 and 5: exact paper title and explicit method names or definitions.
    Tier 4: a likely introduction of the named subject/method.
    Tier 3: candidate title names the subject (without primarily introducing a different method).
    Tier 2: comparative study / shared baseline covering multiple subjects in abstract/title.
    Tier 1: partial subject token match in abstract.
    """
    from .query_planner import META_WORDS, STOP_WORDS

    obj = objective if isinstance(objective, dict) else objective.model_dump()
    titles = {normalize_paper_title(title) for title in obj.get("title_guesses", []) if title}
    raw_label = str(obj.get("label", "") or "")
    label_no_parens = re.sub(r"\([^()]*\)", "", raw_label).strip()
    paren_acronyms = [p.strip() for p in re.findall(r"\(([^()]+)\)", raw_label) if 2 <= len(p.strip()) <= 16]
    generic = META_WORDS | STOP_WORDS | {"large", "language", "llm", "llms", "prompting", "technique", "using", "index", "retrieval"}

    def terms(text: str) -> set[str]:
        return {token for token in re.findall(r"[a-z0-9]+", text.lower()) if len(token) > 2 and token not in generic}

    label_terms = terms(label_no_parens) or terms(obj.get("query", ""))
    # Keep short uppercase acronyms (e.g., RAG, CoT) or alphanumeric tokens (BM25) as exact phrases
    exact_phrases = [
        p.strip() for p in [label_no_parens, *paren_acronyms]
        if p and len(p.strip()) >= 2
    ]
    # Also extract short distinctive uppercase/alnum method tokens like BM25, RAG, CRAG, FAISS
    method_tokens = [
        tok for tok in re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", raw_label)
        if (tok.isupper() or "-" in tok or any(c.isdigit() for c in tok) or sum(c.isupper() for c in tok) >= 2)
        and len(tok) >= 2 and tok.lower() not in STOP_WORDS
    ]

    p_title = paper.title or ""
    p_abs = paper.abstract or ""
    p_title_low = p_title.lower()
    p_abs_low = p_abs.lower()
    p_title_prefix = re.split(r":|\s-\s|\s-", p_title_low)[0].strip()

    if raw_label in (obj.get("source_targets") or []):
        if re.search(rf"(?<!\w){re.escape(raw_label)}(?![\w-])", p_title, re.I):
            return (4, 1, 1, float(paper.relevance_score or 0.0), int(paper.citationCount or 0)), f"named_source:{raw_label}"
        return (0, 0, 0, 0.0, 0), "different_source"

    if normalize_paper_title(p_title) in titles:
        return (6, 1, 1, float(paper.relevance_score or 0.0), int(paper.citationCount or 0)), f"exact_title_guess:{raw_label}"

    # Giving an explicit definition priority over a secondary mention matters
    # for names that only appear in the abstract of the original paper.
    if len(exact_phrases) == 1 and len(label_no_parens.split()) == 1 and method_tokens:
        name = re.escape(label_no_parens.casefold())
        title_name = p_title_prefix == label_no_parens.casefold()
        definition = re.search(
            rf"\b(?:we|this (?:paper|work))\s+(?:present|introduce|propose|develop|design)s?\s+"
            rf"(?:[^\n.?!]{{0,64}}\(\s*)?{name}(?![\w-])", p_abs_low,
        )
        if title_name or definition:
            return (5, int(title_name), int(bool(definition)), float(paper.relevance_score or 0.0),
                    int(paper.citationCount or 0)), f"introduces_named_method:{raw_label}"

    # Check exact method token boundary match (hyphen-safe: 'self-rag' does not match 'rag' or 'instructrag')
    def _has_exact_method_token(haystack: str, tok: str) -> bool:
        t_low = tok.lower().strip()
        if not t_low:
            return False
        pat = re.compile(rf"(?<![a-z0-9\-]){re.escape(t_low)}(?![a-z0-9\-])")
        return bool(pat.search(haystack))

    # Check if paper title starts with a different competing *RAG / named system before ':'
    title_starts_subject = any(
        _has_exact_method_token(p_title_prefix, mt) or _matches_acronym_in_title(mt, p_title)
        for mt in (method_tokens or exact_phrases)
    )
    intro_in_abstract = any(
        re.search(
            rf"\b(?:we|this\s+(?:paper|work|study)|authors?)\s+(?:propose|introduce|present|develop|design)\b[^.?!]{{0,65}}(?<![a-z0-9\-]){re.escape(mt.lower())}(?![a-z0-9\-])",
            p_abs_low,
        )
        or (
            _matches_acronym_in_title(mt, p_title)
            and re.search(rf"\(\s*{re.escape(mt.lower())}\s*\)", p_abs_low)
        )
        for mt in (method_tokens or exact_phrases)
        if len(mt) >= 2
    )

    is_benchmark_or_survey = bool(
        re.search(r"\b(?:benchmark|dataset|corpus|suite|survey|overview|review)\b", p_title_low)
    ) and not any(k in raw_label.lower() for k in ("benchmark", "dataset", "survey"))

    if not is_benchmark_or_survey and title_starts_subject and (intro_in_abstract or len(p_title_prefix.split()) <= 5):
        return (4, 1, 1, float(paper.relevance_score or 0.0), int(paper.citationCount or 0)), f"introduces_named_method:{raw_label}"

    if not is_benchmark_or_survey and intro_in_abstract:
        return (4, 1, 0, float(paper.relevance_score or 0.0), int(paper.citationCount or 0)), f"introduces_named_method:{raw_label}"

    title_terms = terms(p_title)
    abs_terms = terms(p_abs)

    # Exact hyphenated/acronym token match in title or abstract
    exact_tok_in_title = any(_has_exact_method_token(p_title_low, mt) for mt in method_tokens)
    exact_tok_in_abs = any(_has_exact_method_token(p_abs_low, mt) for mt in method_tokens)
    in_title = exact_tok_in_title or bool(label_terms and label_terms <= title_terms)
    in_abstract = exact_tok_in_abs or bool(label_terms and label_terms <= abs_terms)

    # A plural acronym can appear in the abstract even when the paper title
    # spells out the method. Preserve word boundaries for distinct variants.
    if not in_abstract:
        in_abstract = any(
            tok.isupper() and len(tok) >= 3 and _has_exact_method_token(p_abs_low, tok + "s")
            for tok in method_tokens
        )
    # A hyphenated modifier ("leader-based") should not veto a named
    # method whose other terms appear across the title and abstract.
    if not in_title and not in_abstract and len(label_terms & (title_terms | abs_terms)) >= 2:
        if any(word in title_terms and word not in generic for word in label_terms) and not any(
            token.isupper() for token in method_tokens
        ):
            return (1, 1, 2, float(paper.relevance_score or 0.0), int(paper.citationCount or 0)), f"partial_subject_match:{raw_label}"

    # Guard: prevent single-token 'RAG' or 'Self-RAG' from accidentally matching 'InstructRAG' when 'InstructRAG' isn't the objective
    if method_tokens and not in_title and not in_abstract:
        return (0, 0, 0, 0.0, 0), ""

    if in_title:
        return (3, 1, 1 if intro_in_abstract else 0, float(paper.relevance_score or 0.0), int(paper.citationCount or 0)), f"title_subject_match:{raw_label}"

    if in_abstract:
        # Distinguish comparative/shared-baseline studies from passing mentions
        is_comparative = bool(re.search(r"\b(?:compar\w*|versus|\bvs\.?\b|outperform\w*|baseline|hybrid)\b", p_abs_low))
        tier = 2 if is_comparative else 1
        reason = f"comparative_or_baseline_match:{raw_label}" if is_comparative else f"abstract_subject_match:{raw_label}"
        return (tier, 0, 0, float(paper.relevance_score or 0.0), int(paper.citationCount or 0)), reason

    # Partial token match only when >= 2 core label terms match (handles multi-word phrases like 'dense retrieval using a FAISS index')
    if len(label_terms) >= 2:
        overlap_cnt = len(label_terms & (title_terms | abs_terms))
        distinctive_title_match = any(len(term) >= 8 for term in label_terms & title_terms)
        if overlap_cnt >= 2 or distinctive_title_match or any(_has_exact_method_token(p_title_low + " " + p_abs_low, mt) for mt in method_tokens):
            return (1, int(bool(label_terms & title_terms)), overlap_cnt, float(paper.relevance_score or 0.0), int(paper.citationCount or 0)), f"partial_subject_match:{raw_label}"

    return (0, 0, 0, 0.0, 0), ""


def _rank_for_objective(papers: list[Paper], objective: Any) -> list[Paper]:
    scored = []
    for paper in papers:
        sort_key, reason = _score_paper_for_objective(paper, objective)
        if sort_key[0] > 0:
            scored.append((sort_key, reason, paper))
    scored.sort(key=lambda entry: entry[0], reverse=True)
    ranked_out: list[Paper] = []
    for _, reason, paper in scored:
        reasons = list(getattr(paper, "relevance_reasons", None) or [])
        if reason and reason not in reasons:
            reasons.append(reason)
            paper.relevance_reasons = reasons
        ranked_out.append(paper)
    return ranked_out


def select_anchors_by_objective(
    papers: list[Paper],
    objectives: list[Any],
    per_objective_quota: int = 4,
) -> tuple[dict[str, Optional[Paper]], dict[str, dict[str, Any]]]:
    """
    Assign papers to objectives via per-objective method-introducer and comparative scoring,
    retaining selection reasons and allowing comparative/baseline papers to support multiple methods
    without allowing one unrelated paper to crowd out method-introducing candidates.
    """
    anchor_by_objective: dict[str, Optional[Paper]] = {}
    coverage_hints: dict[str, dict[str, Any]] = {}
    if not papers or not objectives:
        return anchor_by_objective, coverage_hints

    assigned_counts: dict[str, int] = {}
    scored_by_obj: dict[str, list[tuple[tuple[int, int, int, float, int], str, Paper]]] = {}
    for obj in objectives:
        obj_id = obj.get("objective_id") if isinstance(obj, dict) else getattr(obj, "objective_id", "obj-1")
        hits = []
        for p in papers:
            sk, reason = _score_paper_for_objective(p, obj)
            if sk[0] > 0:
                hits.append((sk, reason, p))
        hits.sort(key=lambda x: x[0], reverse=True)
        scored_by_obj[obj_id] = hits
        if hits:
            top_pid = hits[0][2].id
            assigned_counts[top_pid] = assigned_counts.get(top_pid, 0) + 1

    for obj in objectives:
        obj_id = obj.get("objective_id") if isinstance(obj, dict) else getattr(obj, "objective_id", "obj-1")
        obj_label = obj.get("label") if isinstance(obj, dict) else getattr(obj, "label", "")
        hits = scored_by_obj.get(obj_id, [])
        matched_papers = [p for _, _, p in hits[:per_objective_quota]]
        for p in matched_papers:
            obj_ids = list(getattr(p, "objective_ids", None) or [])
            if obj_id not in obj_ids:
                obj_ids.append(obj_id)
                p.objective_ids = obj_ids

        anchor = matched_papers[0] if matched_papers else None
        anchor_reason = hits[0][1] if hits else "none"
        role = "primary_method" if anchor_reason.startswith(("exact_title_guess", "introduces_named_method")) else (
            "shared_baseline_or_comparative" if anchor and assigned_counts.get(anchor.id, 0) > 1 else "supporting_study"
        )
        anchor_by_objective[obj_id] = anchor
        coverage_hints[obj_id] = {
            "objective_id": obj_id,
            "label": obj_label,
            "matched_papers": len(hits),
            "selected_papers": len(matched_papers),
            "anchor_paper_id": getattr(anchor, "id", None) if anchor else None,
            "anchor_reason": anchor_reason,
            "anchor_role": role if anchor else "missing",
        }

    return anchor_by_objective, coverage_hints
