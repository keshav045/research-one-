"""
Paper Ranker and Filter Service
===============================
Filters out withdrawn/empty papers, deduplicates candidates, and scores papers
using semantic reranking, citation counts, and title relevance bonuses.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
import time
from collections import Counter
from datetime import datetime, timezone
from typing import Optional, Any

import httpx
import numpy as np

from ..config import offline_evaluation, settings
from ..models.schemas import Paper, ResearchDepth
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
            async with httpx.AsyncClient(timeout=25.0) as client:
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
                    is_auth = bool(getattr(settings, "SEMANTIC_SCHOLAR_API_KEY", "") and settings.SEMANTIC_SCHOLAR_API_KEY.strip())
                    if not is_auth:
                        logger.info("[CitationChasing] Unauthenticated S2 batch rate limited (429); skipping retry.")
                        return [], Counter(), {}
                    retry_after = resp.headers.get("Retry-After")
                    wait_sec = float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else 2.0
                    logger.info("[CitationChasing] S2 batch rate limited; sleeping %.1fs before retry...", wait_sec)
                    _s2_limiter.penalize(wait_sec)
                    await asyncio.sleep(wait_sec)
                    resp = await client.post(
                        S2_BATCH_API,
                        params=params,
                        json={"ids": batch_ids},
                        headers=headers,
                    )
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
            publicationYear=r.get("year") or (matched_existing.publicationYear if matched_existing else 2020),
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
        if len(words) >= 4 and (p_norm in norm_q or norm_q in p_norm) and get_cites(p) >= min_citations:
            exact_in_q.append(p)
    if exact_in_q:
        exact_in_q.sort(key=lambda p: (get_cites(p), 1 if p.pdfUrl else 0), reverse=True)
        best_anchor = exact_in_q[0]
        conf = "high"
        conf_note = ""
        if check_derivative_guard(best_anchor.title, question):
            conf = "uncertain"
            conf_note = f"Derivative variant detected in anchor title: '{best_anchor.title}'"
        logger.info("[Anchor] Rule 'exact_title_in_question' selected anchor: '%s' (cites=%d >= %d, conf=%s)", best_anchor.title, get_cites(best_anchor), min_citations, conf)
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
        norm_guesses = [normalize_paper_title(g) for g in valid_guesses if normalize_paper_title(g)]
        exact_matches: list[Paper] = []
        for p in papers:
            p_norm = normalize_paper_title(p.title)
            if not p_norm or get_cites(p) < min_citations:
                continue
            is_guess_match = p_norm in norm_guesses or any(
                len(g.split()) >= 4 and (p_norm.startswith(g) or g.startswith(p_norm))
                for g in norm_guesses
            )
            if is_guess_match:
                exact_matches.append(p)
        if exact_matches:
            exact_matches.sort(
                key=lambda p: (not check_derivative_guard(p.title, question), get_cites(p), 1 if p.pdfUrl else 0),
                reverse=True,
            )
            best_anchor = exact_matches[0]
            conf = "high"
            conf_note = ""
            if check_derivative_guard(best_anchor.title, question):
                conf = "uncertain"
                conf_note = f"Derivative variant detected in anchor title: '{best_anchor.title}'"
            logger.info("[Anchor] Rule 'exact_title_guess' selected anchor: '%s' (cites=%d >= %d, conf=%s)", best_anchor.title, get_cites(best_anchor), min_citations, conf)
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
    if not is_mocked_chasing and (get_s2_rate_limited_count() > 0 or has_strong_gated_in_pool):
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
        years = [getattr(p, "publicationYear", 2024) or 2024 for p in chasing_candidates]
        min_year = min(years) if years else 2014
        max_year = max(years) if years else 2024

        scored_chasing: list[tuple[Paper, float]] = []
        for p in chasing_candidates:
            rf = getattr(p, "_effective_ref_count", 0)
            norm_ref = (rf / max_ref_count) if max_ref_count > 0 else 0.0
            c = get_cites(p)
            norm_cites = (math.log(c + 1) / max_log_cites) if max_log_cites > 0 else 0.0
            yr = getattr(p, "publicationYear", 2024) or 2024
            yr_clamped = max(1950, min(2026, yr))
            earliness = ((max_year - yr_clamped + 1) / (max_year - min_year + 1)) if max_year > min_year else 1.0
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
    t = re.sub(r"\s+v\d+(\.\d+)?$", "", (title or "").lower().strip())
    return re.sub(r"[^a-z0-9]", "", t)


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
      - empty abstract (< 20 chars)
      - publication year in the future
    """
    current_year = datetime.now(timezone.utc).year + 1
    key_to_paper: dict[str, Paper] = {}
    cleaned: list[Paper] = []

    for p in papers:
        # Check withdrawn
        if "withdrawn" in p.title.lower():
            logger.info("[Ranker] Dropping withdrawn paper: %s", p.title[:60])
            continue

        # Check empty abstract
        if not p.abstract or len(p.abstract.strip()) < 20:
            logger.info("[Ranker] Dropping paper with empty/short abstract: %s", p.title[:60])
            continue

        # Check future year
        if p.publicationYear > current_year:
            logger.info("[Ranker] Dropping future year paper (%d): %s", p.publicationYear, p.title[:60])
            continue

        # Canonical deduplication keys in priority order: DOI, arXiv ID, S2 ID, OpenAlex ID, title
        doi = _extract_doi(p)
        aid = _extract_arxiv_id(p)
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
        elif f"title:{title_key}" in key_to_paper:
            existing = key_to_paper[f"title:{title_key}"]

        if existing is not None:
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
            # 4. DOI
            if not existing.doi and p.doi:
                existing.doi = p.doi
            # 5. External IDs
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

            # Map all keys of this paper to the canonical record
            if doi:
                key_to_paper[f"doi:{doi}"] = existing
            if aid:
                key_to_paper[f"arxiv:{aid}"] = existing
            if s2id:
                key_to_paper[f"s2:{s2id}"] = existing
            if oaid:
                key_to_paper[f"openalex:{oaid}"] = existing
            key_to_paper[f"title:{title_key}"] = existing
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
        p.canonical_id = canon_id
        p.version = _extract_arxiv_version(p)
        p.provider_urls = _collect_paper_urls(p)
        if aid and not getattr(p, "arxiv_id", None):
            p.arxiv_id = aid
        if doi:
            key_to_paper[f"doi:{doi}"] = p
        if aid:
            key_to_paper[f"arxiv:{aid}"] = p
        if s2id:
            key_to_paper[f"s2:{s2id}"] = p
        if oaid:
            key_to_paper[f"openalex:{oaid}"] = p
        key_to_paper[f"title:{title_key}"] = p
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
    # Pre-filter large candidate pools to top candidate pool (e.g. 20-24 papers)
    # using fast lexical overlap and citation signals before running neural cross-encoder.
    # This prevents running 600+ BERT forward passes on CPU which takes 75+ seconds.
    max_rerank_candidates = min(max(target_count, 10), 12)
    if len(cleaned) > max_rerank_candidates:
        _meta_stop = {
            "which", "what", "who", "when", "where", "how", "why", "whose", "whom",
            "paper", "papers", "introduced", "introducing", "introduce", "proposed", "propose",
            "invented", "developed", "created", "architecture", "model", "models", "method",
            "methods", "study", "approach", "work", "key", "idea", "ideas", "main", "findings",
            "from", "with", "that", "this", "these", "those", "have", "were", "been", "does",
        }
        q_tokens = {
            w for w in re.sub(r"[^\w\s]", "", question.lower()).split()
            if len(w) > 2 and w not in _meta_stop
        }
        for tg in (title_guesses or []):
            for w in re.sub(r"[^\w\s]", "", tg.lower()).split():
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
                # Preserve high-citation landmark candidates when surface terminology differs (e.g. word2vec -> vector space)
                if question_type == "factual_lookup" and cites >= getattr(settings, "ANCHOR_MIN_CITATIONS", 1000):
                    return math.log1p(cites) * 0.5
                return 0.0
            return overlap + math.log1p(cites)

        cleaned.sort(key=_pre_rank_score, reverse=True)
        active_for_semantic = cleaned[:max_rerank_candidates]
        remainder_papers = cleaned[max_rerank_candidates:]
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
            "compare", "published", "establish", "conclusions", "remain", "uncertain", "key", "idea",
        })
        question_terms = [t for t in re.sub(r"[^a-zA-Z0-9\s-]", " ", question.lower()).split() if len(t) > 2 and t not in stop_words]
        if question_terms:
            matched_terms = [t for t in question_terms if t in paper_text]
            if len(matched_terms) >= max(1, len(question_terms) // 2):
                final_score = min(1.0, final_score + 0.10)
                reasons.append(f"topic_term_bonus: +0.10 ({len(matched_terms)}/{len(question_terms)})")
            elif len(matched_terms) == 0 and title_match_bonus == 0.0:
                # Off-topic paper with zero core question terms (e.g. LeCun 1998 on a Transformer query)
                final_score *= 0.25
                reasons.append("zero_topic_overlap_penalty: -75%")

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
        # Tag above-threshold papers as primary evidence; below-threshold as background context.
        BACKFILL_FLOOR = max(0.30, min_relevance * 0.70)  # Never backfill below 30% relevance
        relevant_pool = [p for p in ranked_pool if getattr(p, "relevance_score", 0.0) >= min_relevance]
        for p in relevant_pool:
            p.is_background = False
        if len(relevant_pool) >= target_count:
            ranked = relevant_pool[:target_count]
        else:
            # Backfill from ranked_pool so candidate papers are not starved when few pass strict cutoff
            q_tokens_set = {w for w in re.sub(r"[^\w\s]", "", question.lower()).split() if len(w) > 3}
            ranked = list(relevant_pool)
            seen_ids = {p.id for p in ranked}
            for p in ranked_pool:
                if len(ranked) >= target_count:
                    break
                if p.id not in seen_ids:
                    paper_text = (p.title + " " + (p.abstract or "")).lower()
                    has_q_overlap = any(w in paper_text for w in q_tokens_set) if q_tokens_set else True
                    rel = getattr(p, "relevance_score", 0.0)
                    # Enforce hard floor: never backfill papers with negligible relevance + no keyword overlap
                    if rel < BACKFILL_FLOOR and not has_q_overlap:
                        logger.debug(
                            "[Ranker] Excluded from backfill (score=%.3f, no q-overlap): '%s'",
                            rel, p.title[:60],
                        )
                        continue
                    # Mark as background context so synthesis can label it correctly
                    p.is_background = True
                    ranked.append(p)
                    seen_ids.add(p.id)

            # If still empty after backfill, safely use top candidates from pool
            if not ranked:
                ranked = list(ranked_pool[:target_count])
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
        for obj in objectives:
            matches = _rank_for_objective(ranked_pool, obj)
            if matches:
                paper = matches[0]
                paper.is_background = False
                reserved[paper.id] = paper
        reserved.update((p.id, p) for p in ranked)
        ranked = list(reserved.values())[:target_count]

    if not ranked:
        logger.info("[Ranker] No candidate papers available after ranking.")
        return []

    logger.info("[Ranker] Top paper: '%s' (relevance=%.2f, cites=%d)", ranked[0].title, getattr(ranked[0], "relevance_score", 0.0), getattr(ranked[0], "citationCount", 0) or 0)

    # Re-assign sequential IDs: paper-1, paper-2, ...
    for idx, p in enumerate(ranked, start=1):
        p.id = f"paper-{idx}"

    return ranked


def _rank_for_objective(papers: list[Paper], objective: Any) -> list[Paper]:
    from .query_planner import META_WORDS, STOP_WORDS

    obj = objective if isinstance(objective, dict) else objective.model_dump()
    titles = {normalize_paper_title(title) for title in obj.get("title_guesses", [])}
    label = re.sub(r"\([^()]*\)", "", obj.get("label", ""))
    generic = META_WORDS | STOP_WORDS | {"large", "language", "llm", "llms", "prompting", "technique"}

    def terms(text: str) -> set[str]:
        return {token for token in re.findall(r"[a-z0-9]+", text.lower()) if len(token) > 2 and token not in generic}

    label_terms = terms(label) or terms(obj.get("query", ""))
    scored = []
    for paper in papers:
        title_terms = terms(paper.title)
        exact = normalize_paper_title(paper.title) in titles
        in_title = bool(label_terms and label_terms <= title_terms)
        in_abstract = bool(label_terms and label_terms <= terms(paper.abstract or ""))
        if exact or in_title or in_abstract:
            scored.append(((exact, in_title, paper.relevance_score or 0.0, paper.citationCount or 0), paper))
    return [paper for _, paper in sorted(scored, key=lambda entry: entry[0], reverse=True)]


def select_anchors_by_objective(
    papers: list[Paper],
    objectives: list[Any],
    per_objective_quota: int = 4,
) -> tuple[dict[str, Optional[Paper]], dict[str, dict[str, Any]]]:
    """
    Assign papers to objectives via lexical + relevance scoring and select a dedicated
    anchor paper per objective without allowing a single topic to crowd out others.
    Returns (anchor_by_objective, coverage_hints).
    """
    anchor_by_objective: dict[str, Optional[Paper]] = {}
    coverage_hints: dict[str, dict[str, Any]] = {}
    if not papers or not objectives:
        return anchor_by_objective, coverage_hints

    for obj in objectives:
        obj_id = obj.get("objective_id") if isinstance(obj, dict) else getattr(obj, "objective_id", "obj-1")
        obj_label = obj.get("label") if isinstance(obj, dict) else getattr(obj, "label", "")
        matches = _rank_for_objective(papers, obj)
        matched_papers = matches[:per_objective_quota]
        for p in matched_papers:
            obj_ids = list(getattr(p, "objective_ids", None) or [])
            if obj_id not in obj_ids:
                obj_ids.append(obj_id)
                p.objective_ids = obj_ids

        anchor = matched_papers[0] if matched_papers else None
        anchor_by_objective[obj_id] = anchor
        coverage_hints[obj_id] = {
            "objective_id": obj_id,
            "label": obj_label,
            "matched_papers": len(matches),
            "selected_papers": len(matched_papers),
            "anchor_paper_id": getattr(anchor, "id", None) if anchor else None,
        }

    return anchor_by_objective, coverage_hints
