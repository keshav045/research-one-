"""
Evidence Extraction & Provenance Grounding Engine
=================================================
Implements Phase 5 of the architecture blueprint:
Two-Tier Verification Architecture:
- Tier 1 (Evidence Stage): CrossEncoder semantic relevance gating + verbatim source-passage
  provenance verification with exact page number tracking.
- Tier 2 (Synthesis Stage): Answer-level Natural Language Inference (NLI) sentence audit
  using DeBERTa-v3 cross-encoder (see `backend/services/nli_verifier.py`).
"""

from __future__ import annotations

import logging
import math
import re
from typing import Any, List, Tuple, Optional, Dict

from ..models.schemas import (
    Paper,
    Citation,
    CitationStatus,
    Claim,
    Evidence,
    EvidenceRecord,
    ObjectiveCoverage,
    AtomicClaimVerification,
    EntailmentVerdict,
)
from ..config import settings
from .vector_store import VectorStore, PassageRecord
from .ranker import get_reranker
from .text_utils import split_into_sentences
from .nli_verifier import (
    _evaluate_batch_pairs,
    _get_calibrated_thresholds,
    check_numerical_assertion,
    extract_structured_evidence_fields,
)

logger = logging.getLogger(__name__)

# ─── Evidence Filtering Patterns & Removal Counts ─────────────────────────────

_CAPTION_REGEX = re.compile(
    r"^(?:table \d+|figure \d+|fig\.? \d+|chart \d+|diagram \d+|scheme \d+|box \d+)\b",
    re.IGNORECASE,
)
_AUTHOR_NOTE_REGEX = re.compile(
    r"(\S+@\S+\.\S+|\b(?:correspondence to|equal contribution|work done while|department of|school of|university|institute of|laboratory of|author for correspondence|all authors contributed|corresponding author|e-mail:?|crucially involved in every aspect|designed and implemented the first|spent long days|listing order is random|author contributions?)\b)",
    re.IGNORECASE,
)
_REFERENCE_REGEX = re.compile(
    r"(^\[\d+\]|\b(?:references|bibliography)\b|\b(?:vol\.|pp\.|pages|isbn|doi:|arxiv:\d{4}\.\d{4,5})\b|\b(?:in proceedings of|ieee trans|acm comput)\b)",
    re.IGNORECASE,
)
_META_PROCEDURAL_REGEX = re.compile(
    r"^(?:in\s+(?:this\s+section|section\s+\d+|table\s+\d+|appendix|fig(?:ure)?\.?\s*\d+)|"
    r"the\s+rest\s+of\s+(?:this\s+)?paper\s+is\s+organized|"
    r"as\s+(?:discussed|shown|detailed|noted|described|illustrated)\s+in\s+(?:section|table|figure|appendix)|"
    r"we\s+(?:organize|refer\s+the\s+reader|begin\s+by\s+describing|outline\s+the\s+structure))\b",
    re.IGNORECASE,
)
_FIRST_PERSON_CONTRIB_REGEX = re.compile(
    r"\b(?:we|our|this\s+paper|this\s+work|in\s+this\s+study|here\s+we)\b",
    re.IGNORECASE,
)

_last_removal_counts: Dict[str, int] = {
    "captions": 0,
    "author_notes": 0,
    "references": 0,
    "fragments_under_8_words": 0,
    "length_out_of_bounds": 0,
    "procedural_fluff": 0,
}


def get_last_removal_counts() -> Dict[str, int]:
    return dict(_last_removal_counts)


def clean_hyphenated_breaks(text: str) -> str:
    """
    Cleans hyphenated line breaks (e.g. 'en- coder' -> 'encoder', 'trans- former' -> 'transformer')
    while preserving genuine hyphenated compounds (e.g. 'self-attention', 'cross-encoder').
    """
    if not text:
        return ""
    return re.sub(r"\b([a-zA-Z]{2,})-\s+([a-zA-Z]{2,})\b", r"\1\2", text)


def strip_leading_artifacts(text: str) -> str:
    """
    Strip leading footnote numbers, bullet markers, and page artifacts:
    e.g. '7 In this work' -> 'In this work'
    e.g. '[1] In this work' -> 'In this work'
    e.g. '12 We propose' -> 'We propose'
    e.g. '• We propose' -> 'We propose'
    """
    if not text:
        return ""
    t = text.strip()
    # Strip bullet / dash markers
    t = re.sub(r"^[\-\•\*\–\—\>]\s*", "", t)
    # Strip leading footnote numbers (1-3 digits or brackets followed by capital letter)
    t = re.sub(r"^(?:\[\d+\]|\d{1,3}|[\*\u2020\u2021])\s+(?=[A-Z])", "", t)
    # Strip leading page/journal header artifacts
    t = re.sub(r"^(?:page\s+\d+|\d+\s+(?:ieee|acm|arxiv|neurips|icml|cvpr|jmlr|nature|science))\s*", "", t, flags=re.IGNORECASE)
    return t.strip()


def normalize_text_for_match(text: str) -> str:
    """Normalize text for verbatim matching: collapses whitespace, cleans hyphen breaks, normalizes hyphens."""
    if not text:
        return ""
    t = clean_hyphenated_breaks(text)
    t = re.sub(r"\s+", " ", t).strip().lower()
    t = re.sub(r"[\u2010\u2011\u2012\u2013\u2014\u2015]", "-", t)
    return t


def check_verbatim_source_match(claim_text: str, passage_text: str) -> bool:
    """
    Checks that the claim sentence exists verbatim (after whitespace/hyphen normalization)
    in its source passage.
    """
    norm_claim = normalize_text_for_match(claim_text)
    norm_passage = normalize_text_for_match(passage_text)
    return bool(norm_claim) and norm_claim in norm_passage


def _is_malformed_fragment(sent: str) -> bool:
    """Reject broken truncation fragments such as '(e.g [2].' or unbalanced brackets."""
    s = sent.strip()
    if re.search(r"\(\s*(?:e\.g|i\.e)\.?\s*(?:\[\d+\])?\.?$", s, re.IGNORECASE):
        return True
    if s.count("(") != s.count(")") or s.count("[") != s.count("]"):
        return True
    if re.search(r"\b(?:e\.g|i\.e|et\s+al)$", s, re.IGNORECASE):
        return True
    return False


def _filter_and_extract_sentences(text: str, counts: Optional[Dict[str, int]] = None) -> list[str]:
    """Split passage text cleanly into sentences, apply evidence filters, strip artifacts, and track counts."""
    cleaned = re.sub(r"\s+", " ", clean_hyphenated_breaks(text).strip())
    raw_sentences = split_into_sentences(cleaned)

    sentences = []
    for s in raw_sentences:
        s = s.strip()
        if not s:
            continue

        # Strip leading footnote numbers and artifacts first
        s_clean = strip_leading_artifacts(s)

        if _is_malformed_fragment(s_clean):
            if counts is not None:
                counts["fragments_under_8_words"] = counts.get("fragments_under_8_words", 0) + 1
            continue

        # Check fragment under 8 words
        words = s_clean.split()
        if len(words) < 8:
            if counts is not None:
                counts["fragments_under_8_words"] = counts.get("fragments_under_8_words", 0) + 1
            continue

        # Check length
        if len(s_clean) < 30 or len(s_clean) > 350:
            if counts is not None:
                counts["length_out_of_bounds"] = counts.get("length_out_of_bounds", 0) + 1
            continue

        # Check captions
        if _CAPTION_REGEX.search(s_clean):
            if counts is not None:
                counts["captions"] = counts.get("captions", 0) + 1
            continue

        # Check author notes / affiliations
        if _AUTHOR_NOTE_REGEX.search(s_clean):
            if counts is not None:
                counts["author_notes"] = counts.get("author_notes", 0) + 1
            continue

        # Check references / bibliography
        if _REFERENCE_REGEX.search(s_clean):
            if counts is not None:
                counts["references"] = counts.get("references", 0) + 1
            continue

        # Check procedural / meta-text fluff (Section 2 related work, etc.)
        if _META_PROCEDURAL_REGEX.search(s_clean):
            if counts is not None:
                counts["procedural_fluff"] = counts.get("procedural_fluff", 0) + 1
            continue

        sentences.append(s_clean)

    # Sort sentences to prioritize substantive technical assertions
    _INFORMATIVE_KEYWORDS = re.compile(
        r"\b(?:propos|achiev|reduc|increas|improv|outperform|introduc|demonstrat|show|evaluat|find|observ|yield|requir|comput|model|architect|attent|layer|param|loss|accurac|score|speed|latenc|throughput|effici|memor|weight|train|infer|dataset|benchmark)\w*\b",
        re.IGNORECASE,
    )
    sentences.sort(key=lambda s: 1 if _INFORMATIVE_KEYWORDS.search(s) else 0, reverse=True)
    return sentences


def _empty_removal_counts() -> Dict[str, int]:
    return {
        "captions": 0,
        "author_notes": 0,
        "references": 0,
        "fragments_under_8_words": 0,
        "length_out_of_bounds": 0,
        "procedural_fluff": 0,
    }


def _normalize_objective_items(
    question: str,
    sub_questions: list[str],
    objectives: Optional[list[Any]],
) -> list[dict[str, str]]:
    if objectives:
        items = []
        for idx, obj in enumerate(objectives, start=1):
            if isinstance(obj, dict):
                oid = obj.get("objective_id") or f"obj-{idx}"
                label = obj.get("label") or f"Objective {idx}"
                sub_q = obj.get("sub_question") or obj.get("query") or question
                query = obj.get("query") or sub_q
            else:
                oid = getattr(obj, "objective_id", f"obj-{idx}")
                label = getattr(obj, "label", f"Objective {idx}")
                sub_q = getattr(obj, "sub_question", "") or getattr(obj, "query", "") or question
                query = getattr(obj, "query", "") or sub_q
            items.append({"objective_id": oid, "label": label, "sub_question": sub_q, "query": query})
        return items

    queries = sub_questions if sub_questions else [question]
    return [
        {"objective_id": f"obj-{idx}", "label": q[:80], "sub_question": q, "query": q}
        for idx, q in enumerate(queries, start=1)
    ]


def extract_and_verify_evidence_with_records(
    question: str,
    sub_questions: list[str],
    papers: list[Paper],
    vector_store: VectorStore,
    max_citations: int = 15,
    anchor_paper_id: Optional[str] = None,
    objectives: Optional[list[Any]] = None,
    anchor_by_objective: Optional[Dict[str, Optional[Paper]]] = None,
) -> Tuple[
    List[Claim],
    List[Citation],
    List[Dict],
    Dict[str, int],
    List[EvidenceRecord],
    Dict[str, ObjectiveCoverage],
]:
    """
    Two-tier hybrid evidence extraction & verification across ALL objectives:
    1. Hybrid Dense + BM25 + RRF + CrossEncoder reranking per objective (no [:2] truncation).
    2. Tier-1 CrossEncoder relevance gate + verbatim provenance check + NLI entailment +
       deterministic numerical/unit/dataset/polarity verification.
    3. Emits structured EvidenceRecord & ObjectiveCoverage alongside Claim & Citation models.
    """
    obj_items = _normalize_objective_items(question, sub_questions, objectives)
    cov_map: Dict[str, ObjectiveCoverage] = {
        item["objective_id"]: ObjectiveCoverage(
            objective_id=item["objective_id"],
            label=item["label"],
            status="MISSING",
            anchor_paper_id=getattr((anchor_by_objective or {}).get(item["objective_id"]), "id", None),
            gap_reason="No verified evidence extracted for this objective.",
        )
        for item in obj_items
    }

    if not papers:
        logger.warning("[Evidence] No papers available for evidence extraction")
        return [], [], [], _empty_removal_counts(), [], cov_map

    paper_map: Dict[str, Paper] = {p.id: p for p in papers}
    reranker = get_reranker()
    per_obj_passages_k = int(getattr(settings, "PASSAGES_PER_OBJECTIVE", 8))

    logger.info(
        "[Evidence] Extracting evidence across %d objectives/aspects (anchor: %s)...",
        len(obj_items),
        anchor_paper_id or "none",
    )

    global _last_removal_counts
    removal_counts = _empty_removal_counts()

    candidate_claims: List[Dict] = []
    seen_obj_claim_norms: set[str] = set()
    obj_paper_sets: Dict[str, set[str]] = {item["objective_id"]: set() for item in obj_items}
    obj_passage_counts: Dict[str, int] = {item["objective_id"]: 0 for item in obj_items}

    for item in obj_items:
        obj_id = item["objective_id"]
        sub_q = item["sub_question"]
        obj_anchor = (anchor_by_objective or {}).get(obj_id)
        obj_anchor_id = getattr(obj_anchor, "id", None) or anchor_paper_id

        if hasattr(vector_store, "search_hybrid"):
            retrieved_candidates = vector_store.search_hybrid(sub_q, top_k=per_obj_passages_k)
        else:
            retrieved_candidates = vector_store.search(sub_q, top_k=per_obj_passages_k)

        chosen_passages: list[tuple[PassageRecord, float]] = []
        if obj_anchor_id:
            anchor_scored = vector_store.search_paper(obj_anchor_id, sub_q, top_k=5)
            if not anchor_scored:
                anchor_records = [r for r in getattr(vector_store, "records", []) if r.paper_id == obj_anchor_id][:5]
                anchor_scored = [(r, 0.8) for r in anchor_records]
            chosen_passages = list(anchor_scored[:5])
            for r, sc in retrieved_candidates:
                if r.paper_id != obj_anchor_id:
                    if len(chosen_passages) >= per_obj_passages_k:
                        break
                    if not any(r.passage.id == cp[0].passage.id for cp in chosen_passages):
                        chosen_passages.append((r, sc))
        else:
            chosen_passages = list(retrieved_candidates[:per_obj_passages_k])

        seen_p_texts: set[str] = set()
        sub_passages: list[tuple[PassageRecord, float]] = []
        for rec, sc in chosen_passages:
            norm_p = re.sub(r"\s+", " ", clean_hyphenated_breaks(rec.passage.text)).strip().lower()
            if norm_p not in seen_p_texts:
                seen_p_texts.add(norm_p)
                sub_passages.append((rec, sc))
                obj_paper_sets[obj_id].add(rec.paper_id)

        obj_passage_counts[obj_id] = len(sub_passages)

        for rec, sc in sub_passages:
            passage_text = clean_hyphenated_breaks(rec.passage.text)
            sentences = _filter_and_extract_sentences(passage_text, removal_counts)
            rec_paper = paper_map.get(rec.paper_id)
            rec_authors_lower = " ".join(rec_paper.authors).lower() if (rec_paper and rec_paper.authors) else ""

            for sent in sentences[:3]:
                ext_author_matches = re.findall(r"\b([A-Z][a-zA-Z\-]+)\s+(?:et\s+al\.?|\(\d{4}\))", sent)
                has_own_contrib = bool(_FIRST_PERSON_CONTRIB_REGEX.search(sent))
                target_rec = rec
                target_passage_text = passage_text
                target_score = sc

                if ext_author_matches and rec_paper and not has_own_contrib:
                    if not any(a.lower() in rec_authors_lower for a in ext_author_matches):
                        matched_other_paper = None
                        for p in papers:
                            if p.id != rec_paper.id and p.authors:
                                p_auths = " ".join(p.authors).lower()
                                if any(a.lower() in p_auths for a in ext_author_matches):
                                    matched_other_paper = p
                                    break

                        if matched_other_paper is not None:
                            target_passages = vector_store.search_paper(paper_id=matched_other_paper.id, query=sent, top_k=3)
                            verified_target_match = None
                            for tp_rec, tp_sc in target_passages:
                                tp_text = clean_hyphenated_breaks(tp_rec.passage.text)
                                if check_verbatim_source_match(sent, tp_text):
                                    verified_target_match = (tp_rec, tp_text, tp_sc)
                                    break

                            if verified_target_match is not None:
                                target_rec, target_passage_text, target_score = verified_target_match
                            else:
                                continue
                        else:
                            continue

                claim_norm = re.sub(r"[^a-z0-9]", "", sent.lower())
                pair_key = f"{obj_id}::{claim_norm}"
                if pair_key in seen_obj_claim_norms:
                    continue
                seen_obj_claim_norms.add(pair_key)
                candidate_claims.append({
                    "objective_id": obj_id,
                    "sub_q": sub_q,
                    "sentence": sent,
                    "record": target_rec,
                    "passage_text": target_passage_text,
                    "passage_score": target_score,
                })

    _last_removal_counts = dict(removal_counts)
    logger.info(
        "[Evidence] Filtering complete: %d candidate claims retained across %d objectives. Removals: %s",
        len(candidate_claims), len(obj_items), removal_counts,
    )

    if not candidate_claims:
        return [], [], [], removal_counts, [], cov_map

    # Balance candidate claims across objectives so all objectives reach gating/NLI
    cap_candidates = max(24, len(obj_items) * 10)
    if len(candidate_claims) > cap_candidates:
        by_obj: Dict[str, List[Dict]] = {}
        for c in candidate_claims:
            by_obj.setdefault(c["objective_id"], []).append(c)
        balanced: List[Dict] = []
        idx_cursor = 0
        while len(balanced) < cap_candidates:
            added_round = False
            for oid in by_obj:
                if idx_cursor < len(by_obj[oid]):
                    balanced.append(by_obj[oid][idx_cursor])
                    added_round = True
                    if len(balanced) >= cap_candidates:
                        break
            if not added_round:
                break
            idx_cursor += 1
        candidate_claims = balanced

    # CrossEncoder relevance scores
    if reranker is not None:
        rel_pairs = []
        for c in candidate_claims:
            rec_p = paper_map.get(c["record"].paper_id)
            obj_anchor = (anchor_by_objective or {}).get(c["objective_id"])
            is_anc = c["record"].paper_id == (getattr(obj_anchor, "id", None) or anchor_paper_id)
            if is_anc and rec_p:
                rel_pairs.append([c["sub_q"], f"{rec_p.title}: {c['sentence']}"])
            else:
                rel_pairs.append([c["sub_q"], c["sentence"]])
        raw_rel = reranker.predict(rel_pairs, batch_size=32)
        rel_scores = [1.0 / (1.0 + math.exp(-float(s))) for s in raw_rel]
    else:
        rel_scores = [0.5 for _ in candidate_claims]

    # Batch NLI evaluation (falls back cleanly if model cannot load)
    nli_results: Optional[List[Tuple[EntailmentVerdict, float, str]]] = None
    try:
        nli_results = _evaluate_batch_pairs([(c["passage_text"], c["sentence"]) for c in candidate_claims])
    except Exception as exc:
        logger.warning("[Evidence] NLI batch check unavailable (%s); using calibrated provenance+numerical gate", exc)
        nli_results = None

    rel_threshold = getattr(settings, "RELEVANCE_THRESHOLD", 0.30)
    entail_thresh, _, _ = _get_calibrated_thresholds()
    verified_candidates: List[Dict] = []
    rejected_claims: List[Dict] = []

    for idx_c, (item, rel_score) in enumerate(zip(candidate_claims, rel_scores)):
        sub_q = item["sub_q"]
        obj_id = item["objective_id"]
        claim_text = item["sentence"]
        record = item["record"]
        p_text = item["passage_text"]
        paper = paper_map.get(record.paper_id)
        if not paper:
            continue

        is_source_match = check_verbatim_source_match(claim_text, p_text)
        num_status, num_reasons = check_numerical_assertion(claim_text, p_text)
        obj_anchor = (anchor_by_objective or {}).get(obj_id)
        is_anc = record.paper_id == (getattr(obj_anchor, "id", None) or anchor_paper_id)
        eff_threshold = min(rel_threshold, 0.15) if is_anc else rel_threshold
        is_relevant = rel_score >= eff_threshold

        if nli_results is not None:
            nli_verdict, nli_conf, nli_reason = nli_results[idx_c]
            nli_ok = (nli_verdict == EntailmentVerdict.ENTAILS and nli_conf >= entail_thresh) or (
                nli_verdict != EntailmentVerdict.CONTRADICTS and is_source_match
            )
            nli_label = nli_verdict.value.lower() if hasattr(nli_verdict, "value") else str(nli_verdict).lower()
        else:
            nli_conf = rel_score
            nli_reason = "verbatim source provenance verified (NLI model unavailable)"
            nli_ok = is_source_match
            nli_label = "model_unavailable_verbatim"

        if is_relevant and is_source_match and nli_ok and num_status != "failed":
            verified_candidates.append({
                "objective_id": obj_id,
                "record": record,
                "paper": paper,
                "sub_q": sub_q,
                "claim_text": claim_text,
                "rel_score": rel_score,
                "nli_conf": nli_conf,
                "nli_label": nli_label,
                "nli_reason": nli_reason,
                "numerical_check": num_status,
                "p_text": p_text,
            })
        else:
            if num_status == "failed":
                reason = f"numerical check failed: {'; '.join(num_reasons)}"
            elif nli_results is not None and not nli_ok:
                reason = f"NLI check failed ({nli_label}, {nli_conf:.3f})"
            elif not is_relevant and not is_source_match:
                reason = "not relevant to sub-question and no verbatim source match"
            elif not is_relevant:
                reason = f"not relevant to sub-question (relevance {rel_score:.3f} < {eff_threshold:.2f})"
            else:
                reason = "claim not found verbatim in source passage"

            rejected_claims.append({
                "claim": claim_text,
                "reason": reason,
                "sub_question": sub_q,
                "objective_id": obj_id,
                "paper_id": paper.id,
                "paper_title": paper.title,
                "page": None if getattr(record.passage, "source_kind", "pdf") == "abstract" else record.passage.page,
                "relevance_score": round(rel_score, 4),
                "source_match": is_source_match,
                "numerical_check": num_status,
                "check_label": nli_label,
            })

    # Round-robin across objectives after scoring so every covered objective retains badges within max_citations
    by_obj_verified: Dict[str, List[Dict]] = {}
    for vc in verified_candidates:
        vc_is_ft = 1 if getattr(vc["record"].passage, "source_kind", "pdf") == "pdf" else 0
        vc["_rank_key"] = (
            1 if (anchor_paper_id and vc["paper"].id == anchor_paper_id) else 0,
            vc_is_ft,
            vc["rel_score"],
        )
        by_obj_verified.setdefault(vc["objective_id"], []).append(vc)
    for lst in by_obj_verified.values():
        lst.sort(key=lambda x: x["_rank_key"], reverse=True)

    ordered_verified: List[Dict] = []
    if len(by_obj_verified) > 1:
        idx_r = 0
        while len(ordered_verified) < max_citations * 2:
            added_any = False
            for oid in [it["objective_id"] for it in obj_items]:
                lst = by_obj_verified.get(oid, [])
                if idx_r < len(lst):
                    ordered_verified.append(lst[idx_r])
                    added_any = True
            if not added_any:
                break
            idx_r += 1
    else:
        ordered_verified = sorted(verified_candidates, key=lambda x: x["_rank_key"], reverse=True)

    verified_citations: List[Citation] = []
    claims_list: List[Claim] = []
    evidence_records: List[EvidenceRecord] = []
    seen_verified_claims: set[str] = set()

    badge_counter = 1
    for cand in ordered_verified:
        if badge_counter > max_citations:
            break

        c_text = cand["claim_text"]
        c_norm = re.sub(r"[^a-z0-9]", "", c_text.lower())
        if c_norm in seen_verified_claims:
            continue
        seen_verified_claims.add(c_norm)

        paper = cand["paper"]
        record = cand["record"]
        obj_id = cand["objective_id"]
        sub_q = cand["sub_q"]
        rel_sc = cand["rel_score"]
        src_kind = getattr(record.passage, "source_kind", "pdf")
        source_type = "full_text" if src_kind == "pdf" else "abstract_only"
        page_for_record = None if source_type == "abstract_only" else record.passage.page
        page_for_citation = 0 if source_type == "abstract_only" else record.passage.page
        c_start = getattr(record.passage, "char_start", 0)
        c_end = getattr(record.passage, "char_end", len(record.passage.text))
        doc_hash = getattr(record.passage, "document_hash", None) or getattr(paper, "document_hash", None) or ""
        structured = extract_structured_evidence_fields(c_text)

        ev_id = f"ev-{badge_counter}"
        citation_id = f"cite-{badge_counter}"
        authors_str = ", ".join(paper.authors[:2]) + (" et al." if len(paper.authors) > 2 else "")

        v = AtomicClaimVerification(
            id=f"atom-{badge_counter}",
            atomicClaim=c_text,
            matchedSentence=c_text,
            verdict=EntailmentVerdict.ENTAILS,
            confidence=cand["nli_conf"],
            reasoning=cand["nli_reason"],
        )

        ev_rec = EvidenceRecord(
            claim_id=ev_id,
            objective_id=obj_id,
            claim_text=c_text,
            paper_id=getattr(paper, "canonical_id", None) or paper.id,
            passage_id=record.passage.id,
            source_type=source_type,
            page=page_for_record,
            offsets=(c_start, c_end),
            exact_quote=c_text,
            document_hash=doc_hash,
            metric_name=structured.get("metric_name"),
            value=structured.get("value"),
            unit=structured.get("unit"),
            dataset=structured.get("dataset"),
            direction=structured.get("direction"),
            nli_label=cand["nli_label"],
            entailment_score=round(float(cand["nli_conf"]), 3),
            numerical_check=cand["numerical_check"],
            verdict="verified",
        )
        evidence_records.append(ev_rec)

        citation = Citation(
            id=citation_id,
            badgeNumber=badge_counter,
            claim=c_text,
            status=CitationStatus.VERIFIED,
            paperId=paper.id,
            paperTitle=paper.title,
            authors=authors_str,
            year=paper.publicationYear,
            page=page_for_citation,
            passage=record.passage.text,
            highlightSentence=c_text,
            reason=f"{source_type}: verified ({cand['nli_label']}, relevance={rel_sc:.2f}, num={cand['numerical_check']})",
            atomicClaims=[v],
            entailmentScore=cand["nli_conf"],
            extractionConfidence=rel_sc,
            source_type=source_type,
            evidence_id=ev_id,
            objective_id=obj_id,
        )

        claim_obj = Claim(
            id=f"claim-{badge_counter}",
            text=c_text,
            sub_question=sub_q,
            objective_id=obj_id,
            status=CitationStatus.VERIFIED,
            evidence=[
                Evidence(
                    claim_id=f"claim-{badge_counter}",
                    passage_id=record.passage.id,
                    nli_label=cand["nli_label"],
                    entail_prob=cand["nli_conf"],
                    rerank_score=rel_sc,
                )
            ],
        )

        verified_citations.append(citation)
        claims_list.append(claim_obj)
        badge_counter += 1

    # Reconcile ObjectiveCoverage for every objective
    for item in obj_items:
        oid = item["objective_id"]
        obj_evs = [ev for ev in evidence_records if ev.objective_id == oid]
        matched_pids = obj_paper_sets.get(oid, set())
        ft_papers = sum(1 for pid in matched_pids if not getattr(paper_map.get(pid), "is_abstract_only", True))
        ab_papers = max(0, len(matched_pids) - ft_papers)
        ft_claims = sum(1 for ev in obj_evs if ev.source_type == "full_text")
        ab_claims = sum(1 for ev in obj_evs if ev.source_type == "abstract_only")
        if ft_claims > 0:
            cov_status = "COVERED"
            gap_reason = None
        elif ab_claims > 0:
            cov_status = "ABSTRACT_ONLY"
            gap_reason = "Supported only by abstract metadata; full-text PDF was unavailable."
        else:
            cov_status = "MISSING"
            gap_reason = "No verified empirical claims met provenance, numerical, and relevance gates."

        cov_map[oid] = ObjectiveCoverage(
            objective_id=oid,
            label=item["label"],
            papers_count=len(matched_pids),
            full_text_papers_count=ft_papers,
            abstract_only_papers_count=ab_papers,
            passages_count=obj_passage_counts.get(oid, 0),
            verified_claims_count=len(obj_evs),
            full_text_verified_count=ft_claims,
            abstract_verified_count=ab_claims,
            status=cov_status,
            anchor_paper_id=cov_map[oid].anchor_paper_id,
            gap_reason=gap_reason,
        )

    logger.info(
        "[Evidence] Verification complete: %d verified claims across %d/%d covered objectives, %d rejected",
        len(verified_citations),
        sum(1 for c in cov_map.values() if c.status != "MISSING"),
        len(cov_map),
        len(rejected_claims),
    )

    return claims_list, verified_citations, rejected_claims, removal_counts, evidence_records, cov_map


def extract_and_verify_evidence(
    question: str,
    sub_questions: list[str],
    papers: list[Paper],
    vector_store: VectorStore,
    max_citations: int = 15,
    anchor_paper_id: Optional[str] = None,
) -> Tuple[List[Claim], List[Citation], List[Dict], Dict[str, int]]:
    """Backward-compatible 4-tuple wrapper around extract_and_verify_evidence_with_records."""
    claims_list, citations, rejected, removal_counts, _, _ = extract_and_verify_evidence_with_records(
        question=question,
        sub_questions=sub_questions,
        papers=papers,
        vector_store=vector_store,
        max_citations=max_citations,
        anchor_paper_id=anchor_paper_id,
    )
    return claims_list, citations, rejected, removal_counts
