"""
Vector Store Service — FAISS & Semantic Search
===============================================
Builds and queries an in-memory FAISS index (or exact cosine numpy fallback)
over paper passage embeddings. Provides top-k semantic retrieval.

Optimizations:
1. Skip non-body sections (References, Bibliography, Acknowledgements, Appendix) via SKIP_NONBODY_SECTIONS.
2. Deduplicate near-identical / duplicate passages per paper using normalized text hashing.
3. Optional passage cap per paper via MAX_PASSAGES_PER_PAPER (ranked by keyword overlap with query).
4. Detailed performance and token metric telemetry in VectorStore.build.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from ..config import settings
from ..models.schemas import Paper, PaperPassage
from .embeddings import embed_query, embed_texts, get_model

logger = logging.getLogger(__name__)

NONBODY_SECTIONS = {
    "references",
    "bibliography",
    "acknowledgments",
    "acknowledgements",
    "appendix",
    "appendices",
}


def _normalize_passage_text(text: str) -> str:
    """Normalize text for duplicate detection: lowercase, strip punctuation, collapse whitespace."""
    t = re.sub(r"[^\w\s]", "", text.lower())
    return " ".join(t.split())


def _score_passage_overlap(passage_text: str, question_tokens: set[str]) -> int:
    """Fast keyword overlap score between question tokens and passage."""
    p_tokens = set(re.sub(r"[^\w\s]", "", passage_text.lower()).split())
    return len(p_tokens.intersection(question_tokens))


def _tokenize_bm25(text: str) -> list[str]:
    """Tokenize text for BM25 while preserving compound terms and sub-tokens."""
    raw = re.findall(r"[a-z0-9][-a-z0-9]*", (text or "").lower())
    tokens: list[str] = []
    for tok in raw:
        if len(tok) <= 1:
            continue
        tokens.append(tok)
        if "-" in tok:
            tokens.extend(sub for sub in tok.split("-") if len(sub) > 1)
    return tokens


@dataclass
class PassageRecord:
    """Metadata stored alongside each FAISS vector."""
    paper_id: str
    paper_title: str
    passage: PaperPassage


@dataclass
class VectorStore:
    """
    Per-job hybrid retrieval index (FAISS dense + Okapi BM25 + RRF + CrossEncoder rerank).
    Provides backward-compatible `search()`/`search_paper()` alongside `search_hybrid()` and
    `search_per_objective()`.
    """
    records: list[PassageRecord] = field(default_factory=list)
    _index: Optional[object] = field(default=None, repr=False)
    _embeddings: Optional[np.ndarray] = field(default=None, repr=False)
    _bm25_tf: list[Counter] = field(default_factory=list, repr=False)
    _bm25_dl: list[int] = field(default_factory=list, repr=False)
    _bm25_idf: dict[str, float] = field(default_factory=dict, repr=False)
    _bm25_avgdl: float = field(default=0.0, repr=False)

    def build(self, papers: list[Paper], question: Optional[str] = None) -> None:
        """
        Builds the FAISS index from filtered passages across the given papers.
        Must be called before any search.
        """
        self.records.clear()
        texts: list[str] = []

        total_skipped_nonbody = 0
        total_dropped_duplicates = 0
        total_dropped_capped = 0

        skip_nonbody = getattr(settings, "SKIP_NONBODY_SECTIONS", True)
        max_cap = getattr(settings, "MAX_PASSAGES_PER_PAPER", 0)

        q_tokens = set()
        q_sec_reqs: set[str] = set()
        q_tbl_reqs: set[str] = set()
        if question:
            q_tokens = {w for w in re.sub(r"[^\w\s]", "", question.lower()).split() if len(w) > 2}
            q_sec_reqs = set(re.findall(r"\bsection\s+(\d+(?:\.\d+)?)\b", question.lower()))
            q_tbl_reqs = set(re.findall(r"\btable\s+(\d+)\b", question.lower()))

        for paper in papers:
            if not paper.passages:
                continue

            accepted_passages: list[PaperPassage] = []
            seen_hashes: set[str] = set()

            for passage in paper.passages:
                # 1. Skip non-body sections, except Appendix passages with empirical tables/metrics
                if skip_nonbody:
                    sec = (passage.section or "").strip().lower()
                    if sec in NONBODY_SECTIONS or any(sec.startswith(nb) for nb in NONBODY_SECTIONS):
                        is_empirical_appendix = ("appendix" in sec) and bool(
                            re.search(r"\btable\b|\|\s*[-+\d]|\b\d+(?:\.\d+)?\s*(?:%|(?:kwh|ms|s|f1)\b)", passage.text or "", re.I)
                        )
                        if not is_empirical_appendix:
                            total_skipped_nonbody += 1
                            continue

                # 2. Drop duplicate / near-duplicate passages within the same paper
                norm_text = _normalize_passage_text(passage.text)
                text_hash = hashlib.md5(norm_text.encode("utf-8")).hexdigest()
                if text_hash in seen_hashes:
                    total_dropped_duplicates += 1
                    continue
                seen_hashes.add(text_hash)

                accepted_passages.append(passage)

            # 3. Optional passage cap per paper (preserve structured tables & appendix tables on late pages)
            if max_cap > 0 and len(accepted_passages) > max_cap:
                effective_cap = max(max_cap, 15)  # never cap below minimum needed for evidence
                if len(accepted_passages) > effective_cap:
                    orig_count = len(accepted_passages)
                    def _keep_priority(p: PaperPassage) -> tuple[float, float, int]:
                        sec_low = (p.section or "").lower()
                        sec_num = str(getattr(p, "section_number", "") or "").strip().lower()
                        txt_head = (p.text or "")[:120].lower()
                        is_table_or_app = (
                            sec_low.startswith("table")
                            or "appendix" in sec_low
                            or "appendix table" in txt_head
                            or bool(re.match(r"^\s*(?:appendix\s+)?table\s+[a-z0-9]+", txt_head))
                        )
                        req_loc_match = (
                            (bool(q_sec_reqs) and bool(sec_num) and any(sec_num == qn or sec_num.startswith(f"{qn}.") for qn in q_sec_reqs))
                            or (bool(q_tbl_reqs) and any(f"table {tn}" in sec_low or re.match(rf"^\s*table\s+{re.escape(tn)}\b", txt_head) for tn in q_tbl_reqs))
                        )
                        overlap = float(_score_passage_overlap(f"{sec_low} {p.text}", q_tokens)) if q_tokens else 0.0
                        loc_bonus = 6.0 if req_loc_match else (1.5 if is_table_or_app else 0.0)
                        return (overlap + loc_bonus, 1.0 if (req_loc_match or is_table_or_app) else 0.0, -p.page)

                    accepted_passages.sort(key=_keep_priority, reverse=True)
                    total_dropped_capped += orig_count - effective_cap
                    accepted_passages = accepted_passages[:effective_cap]
                    accepted_passages.sort(key=lambda p: p.page)
                    logger.info(
                        "[VectorStore] Capped passages for '%s': %d -> %d (dropped %d)",
                        paper.title[:40], orig_count, len(accepted_passages), orig_count - len(accepted_passages)
                    )

            for passage in accepted_passages:
                self.records.append(
                    PassageRecord(
                        paper_id=paper.id,
                        paper_title=paper.title,
                        passage=passage,
                    )
                )
                texts.append(passage.text)

        if total_skipped_nonbody > 0 or total_dropped_duplicates > 0 or total_dropped_capped > 0:
            logger.info(
                "[VectorStore.build] Filtered passages: nonbody_skipped=%d, duplicates_dropped=%d, "
                "capped_dropped=%d, indexed_passages=%d",
                total_skipped_nonbody, total_dropped_duplicates, total_dropped_capped, len(texts)
            )

        if not texts:
            logger.warning("[FAISS] No passage texts to index")
            self._bm25_tf = []
            self._bm25_dl = []
            self._bm25_idf = {}
            self._bm25_avgdl = 0.0
            return

        # Build lightweight pure-Python Okapi BM25 statistics
        self._bm25_tf = []
        self._bm25_dl = []
        df_counts: Counter = Counter()
        for t in texts:
            toks = _tokenize_bm25(t)
            tf = Counter(toks)
            self._bm25_tf.append(tf)
            self._bm25_dl.append(len(toks))
            for term in tf.keys():
                df_counts[term] += 1
        n_docs = len(texts)
        self._bm25_avgdl = (sum(self._bm25_dl) / n_docs) if n_docs else 0.0
        self._bm25_idf = {
            term: math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for term, df in df_counts.items()
        }

        logger.info("[FAISS] Building index over %d passages", len(texts))
        t_emb_start = time.perf_counter()
        embeddings = embed_texts(texts)                      # (N, D) float32
        embed_sec = time.perf_counter() - t_emb_start
        self._embeddings = embeddings
        dim = embeddings.shape[1]

        faiss_add_sec = 0.0
        try:
            import faiss
            index = faiss.IndexFlatIP(dim)
            t_faiss_start = time.perf_counter()
            index.add(embeddings)
            faiss_add_sec = time.perf_counter() - t_faiss_start
            self._index = index
            logger.info("[FAISS] Index built: %d vectors, dim=%d", index.ntotal, dim)
        except Exception as exc:
            logger.warning("[FAISS] faiss indexing unavailable (%s) - falling back to numpy cosine similarity", exc)
            self._index = None

        tok_counts = [int(len(t.split()) * 1.3) for t in texts]
        mean_tokens = float(np.mean(tok_counts)) if tok_counts else 0.0
        p95_tokens = float(np.percentile(tok_counts, 95)) if tok_counts else 0.0

        logger.info(
            "[VectorStore.build] papers=%d, passages=%d, tokens_per_passage (mean=%.1f, p95=%.1f), "
            "embedding_seconds=%.3fs, faiss_add_seconds=%.3fs",
            len(papers), len(texts), mean_tokens, p95_tokens, embed_sec, faiss_add_sec
        )
        import gc
        gc.collect()

    def search_paper(
        self,
        paper_id: str,
        query: str,
        top_k: int = 5,
    ) -> list[tuple[PassageRecord, float]]:
        """
        Paper-scoped semantic search (Phase 4):
        FIRST restricts corpus strictly to Paper X, then searches within that subset.
        Avoids global search and post-filtering where Paper X might be excluded from global top-k.
        """
        if not self.records:
            return []

        paper_indices = [i for i, r in enumerate(self.records) if r.paper_id == paper_id]
        if not paper_indices:
            logger.info("[FAISS] No passages found for paper_id '%s'", paper_id)
            return []

        q_vec = embed_query(query)  # (1, D)
        q_flat = q_vec.squeeze()

        if hasattr(self, "_embeddings") and self._embeddings is not None:
            paper_embs = self._embeddings[paper_indices]
            sims = np.dot(paper_embs, q_flat)
            ranked_local = np.argsort(sims)[::-1][:min(top_k, len(paper_indices))]
            return [(self.records[paper_indices[idx]], float(sims[idx])) for idx in ranked_local]

        return []

    def search(
        self,
        query: str,
        top_k: int = 5,
        paper_id: Optional[str] = None,
    ) -> list[tuple[PassageRecord, float]]:
        """
        Semantic search: returns the top-k passages most similar to `query`.
        If `paper_id` is provided, strictly restricts retrieval to Paper X first.
        """
        if paper_id:
            return self.search_paper(paper_id, query, top_k=top_k)

        if not self.records:
            logger.warning("[FAISS] VectorStore records empty")
            return []

        q_vec = embed_query(query)                            # (1, D)

        if self._index is not None:
            scores, indices = self._index.search(q_vec, min(top_k, len(self.records)))
            results: list[tuple[PassageRecord, float]] = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= len(self.records):
                    continue
                results.append((self.records[int(idx)], float(score)))
            return results

        # Fallback using numpy dot product
        if hasattr(self, "_embeddings") and self._embeddings is not None:
            sims = np.dot(self._embeddings, q_vec.squeeze())
            top_indices = np.argsort(sims)[::-1][:min(top_k, len(self.records))]
            return [(self.records[int(idx)], float(sims[idx])) for idx in top_indices]

        return []

    def find_best_passage_for_claim(
        self,
        claim: str,
        paper_id: Optional[str] = None,
        top_k: int = 3,
    ) -> Optional[tuple[PassageRecord, float]]:
        """
        Finds the single best passage supporting a claim.
        If `paper_id` is given, strictly scopes retrieval to Paper X first.
        """
        if paper_id:
            candidates = self.search_paper(paper_id, claim, top_k=top_k)
        else:
            candidates = self.search(claim, top_k=top_k)

        return candidates[0] if candidates else None

    def _ensure_bm25_index(self) -> None:
        if len(self._bm25_tf) == len(self.records):
            return
        self._bm25_tf = []
        self._bm25_dl = []
        df_counts: Counter = Counter()
        for rec in self.records:
            toks = _tokenize_bm25(rec.passage.text)
            tf = Counter(toks)
            self._bm25_tf.append(tf)
            self._bm25_dl.append(len(toks))
            for term in tf.keys():
                df_counts[term] += 1
        n_docs = len(self.records)
        self._bm25_avgdl = (sum(self._bm25_dl) / n_docs) if n_docs else 0.0
        self._bm25_idf = {
            term: math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for term, df in df_counts.items()
        }

    def bm25_search_indices(
        self,
        query: str,
        top_k: int = 30,
        paper_id: Optional[str] = None,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> list[tuple[int, float]]:
        """Score indexed passages with Okapi BM25 and return top-k (record_idx, score)."""
        if not self.records:
            return []
        self._ensure_bm25_index()
        q_tokens = _tokenize_bm25(query)
        if not q_tokens:
            return []
        avgdl = self._bm25_avgdl or 1.0
        scored: list[tuple[int, float]] = []
        for idx, rec in enumerate(self.records):
            if paper_id and rec.paper_id != paper_id:
                continue
            tf_map = self._bm25_tf[idx]
            dl = self._bm25_dl[idx]
            score = 0.0
            for tok in q_tokens:
                tf = tf_map.get(tok, 0)
                if tf <= 0:
                    continue
                idf = self._bm25_idf.get(tok, 0.0)
                denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
                score += idf * ((tf * (k1 + 1.0)) / denom)
            if score > 0.0:
                scored.append((idx, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    def _dense_search_indices(
        self,
        query: str,
        top_k: int = 30,
        paper_id: Optional[str] = None,
    ) -> list[tuple[int, float]]:
        """Dense retrieval returning (record_idx, cosine_score) pairs."""
        if not self.records:
            return []
        if paper_id:
            paper_indices = [i for i, r in enumerate(self.records) if r.paper_id == paper_id]
            if not paper_indices:
                return []
            if getattr(self, "_embeddings", None) is not None:
                q_vec = embed_query(query).squeeze()
                sims = np.dot(self._embeddings[paper_indices], q_vec)
                ranked_local = np.argsort(sims)[::-1][: min(top_k, len(paper_indices))]
                return [(paper_indices[int(idx)], float(sims[int(idx)])) for idx in ranked_local]
            return []

        q_vec = embed_query(query)
        if self._index is not None:
            scores, indices = self._index.search(q_vec, min(top_k, len(self.records)))
            return [
                (int(idx), float(sc))
                for sc, idx in zip(scores[0], indices[0])
                if 0 <= int(idx) < len(self.records)
            ]
        if getattr(self, "_embeddings", None) is not None:
            sims = np.dot(self._embeddings, q_vec.squeeze())
            top_indices = np.argsort(sims)[::-1][: min(top_k, len(self.records))]
            return [(int(idx), float(sims[int(idx)])) for idx in top_indices]
        return []

    def search_hybrid(
        self,
        query: str,
        top_k: Optional[int] = None,
        dense_top_k: Optional[int] = None,
        bm25_top_k: Optional[int] = None,
        rrf_k: Optional[int] = None,
        rerank_top_k: Optional[int] = None,
        paper_id: Optional[str] = None,
    ) -> list[tuple[PassageRecord, float]]:
        """
        Hybrid passage retrieval:
          1. Dense cosine top-K (default 30)
          2. Okapi BM25 top-K (default 30)
          3. Reciprocal Rank Fusion (default k=60)
          4. CrossEncoder MS-MARCO reranking of top fused candidates (default 20)
        """
        if not self.records:
            return []

        final_k = top_k or int(getattr(settings, "PASSAGES_PER_OBJECTIVE", 8))
        d_k = dense_top_k or int(getattr(settings, "HYBRID_DENSE_TOP_K", 30))
        b_k = bm25_top_k or int(getattr(settings, "HYBRID_BM25_TOP_K", 30))
        k_rrf = rrf_k or int(getattr(settings, "HYBRID_RRF_K", 60))
        rr_k = rerank_top_k or int(getattr(settings, "HYBRID_RERANK_TOP_K", 20))

        try:
            dense_hits = self._dense_search_indices(query, top_k=d_k, paper_id=paper_id)
        except Exception:
            dense_hits = []
        bm25_hits = self.bm25_search_indices(query, top_k=b_k, paper_id=paper_id)

        rrf_scores: dict[int, float] = {}
        for rank, (idx, _) in enumerate(dense_hits, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k_rrf + rank)
        for rank, (idx, _) in enumerate(bm25_hits, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k_rrf + rank)

        if not rrf_scores:
            return self.search(query, top_k=final_k, paper_id=paper_id)

        fused_indices = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)[:rr_k]

        reranked: list[tuple[int, float]] = []
        try:
            from .ranker import get_reranker
            reranker = get_reranker()
        except Exception:
            reranker = None

        if reranker is not None and fused_indices:
            try:
                pairs = [[query, self.records[i].passage.text] for i in fused_indices]
                ce_scores = reranker.predict(pairs, batch_size=16)
                for idx, sc in zip(fused_indices, ce_scores):
                    norm_sc = 1.0 / (1.0 + math.exp(-float(sc)))
                    full_text_bonus = 0.03 if getattr(self.records[idx].passage, "source_kind", "pdf") == "pdf" else 0.0
                    reranked.append((idx, norm_sc + full_text_bonus))
                reranked.sort(key=lambda item: item[1], reverse=True)
            except Exception:
                reranked = [(idx, rrf_scores[idx]) for idx in fused_indices]
        else:
            reranked = [
                (
                    idx,
                    rrf_scores[idx] + (0.002 if getattr(self.records[idx].passage, "source_kind", "pdf") == "pdf" else 0.0),
                )
                for idx in fused_indices
            ]
            reranked.sort(key=lambda item: item[1], reverse=True)

        return [(self.records[idx], float(sc)) for idx, sc in reranked[:final_k]]

    def search_per_objective(
        self,
        objectives: list[Any],
        top_k_per_objective: Optional[int] = None,
    ) -> dict[str, list[tuple[PassageRecord, float]]]:
        """Run hybrid retrieval separately for each objective so every objective receives passages."""
        per_obj_k = top_k_per_objective or int(getattr(settings, "PASSAGES_PER_OBJECTIVE", 8))
        out: dict[str, list[tuple[PassageRecord, float]]] = {}
        for obj in objectives:
            obj_id = obj.get("objective_id") if isinstance(obj, dict) else getattr(obj, "objective_id", "obj-1")
            obj_query = (
                (obj.get("sub_question") or obj.get("query") or obj.get("label") or "")
                if isinstance(obj, dict)
                else (getattr(obj, "sub_question", "") or getattr(obj, "query", "") or getattr(obj, "label", ""))
            )
            out[obj_id] = self.search_hybrid(obj_query, top_k=per_obj_k)
        return out
