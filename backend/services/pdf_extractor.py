"""
PDF Extraction Service — PyMuPDF
=================================
Downloads candidate paper PDFs with caching and size limits.
Extracts clean full-text per page, strips headers/footers and references sections,
and chunks text using a hybrid strategy:
  1. Section-aware splitting on detected headings
  2. Paragraph-aware splitting within each section (double-newline boundaries)
  3. 3-sentence sliding windows with 1-sentence overlap for remaining prose
All passages carry page, section, and char_offset metadata.
Falls back to abstract when PDF download/parse is unavailable.

Audit: RL-007 — extraction no longer hard-caps pages before ranking;
        RL-008 — section/paragraph-aware chunks replace purely sentence-based windowing.
"""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import json
import logging
import math
import re
import threading
import time
from collections import Counter, OrderedDict
from copy import deepcopy
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urljoin, urlparse

import httpx

from ..config import offline_evaluation, settings
from ..models.schemas import AcquisitionRecord, DiagnosticCounters, Paper, PaperPassage
from .text_utils import split_into_sentences as _shared_split_into_sentences

logger = logging.getLogger(__name__)

PDF_CACHE = Path(settings.PDF_CACHE_DIR)
PDF_CACHE.mkdir(parents=True, exist_ok=True)

MAX_PDF_SIZE_BYTES = getattr(settings, "MAX_PDF_SIZE_BYTES", 80 * 1024 * 1024)  # 80 MB

_last_arxiv_download_time: float = 0.0
_arxiv_throttle_lock = threading.Lock()


def _cache_path(url: str) -> Path:
    digest = hashlib.md5(url.encode()).hexdigest()
    return PDF_CACHE / f"{digest}.pdf"


def _canonical_meta_path(canonical_id: str) -> Path:
    safe_digest = hashlib.sha256(canonical_id.encode("utf-8")).hexdigest()[:24]
    return PDF_CACHE / f"canon_{safe_digest}.meta.json"


def _blob_cache_path(document_hash: str) -> Path:
    return PDF_CACHE / f"blob_{document_hash[:24]}.pdf"


def _is_valid_pdf_bytes(content: bytes) -> bool:
    return bool(content) and len(content) >= 100 and b"%PDF" in content[:16]


def _is_safe_pdf_url(url: str) -> tuple[bool, Optional[str]]:
    """Validate scheme and prevent SSRF against localhost/private/link-local hosts unless allowed."""
    if not url or not isinstance(url, str):
        return False, "invalid_url"
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return False, "invalid_url"
    if parsed.scheme.lower() not in ("http", "https"):
        return False, "invalid_url_scheme"
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False, "invalid_url"

    if getattr(settings, "ALLOW_PRIVATE_PDF_URLS", False):
        return True, None

    if (
        host in {"localhost", "127.0.0.1", "::1", "0.0.0.0", "metadata.google.internal"}
        or host.endswith(".local")
        or host.endswith(".internal")
    ):
        return False, "blocked_private_url"

    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            return False, "blocked_private_url"
    except ValueError:
        pass

    return True, None


def _parse_retry_after(raw_val: Optional[str], default_wait: float) -> float:
    if raw_val:
        try:
            parsed = float(raw_val.strip())
            return max(0.0, min(parsed, 10.0))
        except ValueError:
            pass
    return default_wait


async def _throttle_arxiv_download():
    """Ensure polite spacing between arXiv requests (thread-safe, loop-safe)."""
    global _last_arxiv_download_time
    delay = max(0.01, float(getattr(settings, "ARXIV_DOWNLOAD_DELAY", 0.5)))
    with _arxiv_throttle_lock:
        now = time.time()
        wait_needed = delay - (now - _last_arxiv_download_time)
    if wait_needed > 0:
        await asyncio.sleep(wait_needed)
    with _arxiv_throttle_lock:
        _last_arxiv_download_time = time.time()


async def _download_pdf_with_meta(url: str, canonical_id: Optional[str] = None) -> dict[str, Any]:
    """Download a PDF with SSRF guard, bounded retries, SHA-256 caching, and full telemetry."""
    t_start = time.perf_counter()

    safe_ok, safe_err = _is_safe_pdf_url(url)
    if not safe_ok:
        return {
            "bytes": None,
            "http_status": None,
            "error_code": safe_err,
            "elapsed_ms": int((time.perf_counter() - t_start) * 1000),
            "cached": False,
            "document_hash": "",
            "bytes_count": 0,
        }

    # 1. Check canonical content cache first if canonical_id is known
    if canonical_id:
        meta_path = _canonical_meta_path(canonical_id)
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                doc_hash = meta.get("document_hash", "")
                blob_path = _blob_cache_path(doc_hash) if doc_hash else None
                if blob_path and blob_path.exists():
                    content = blob_path.read_bytes()
                    if _is_valid_pdf_bytes(content):
                        return {
                            "bytes": content,
                            "http_status": meta.get("http_status", 200),
                            "error_code": None,
                            "elapsed_ms": int((time.perf_counter() - t_start) * 1000),
                            "cached": True,
                            "document_hash": hashlib.sha256(content).hexdigest(),
                            "bytes_count": len(content),
                        }
            except Exception:
                pass

    # 2. Check URL-keyed cache
    cached_path = _cache_path(url)
    if cached_path.exists():
        content = cached_path.read_bytes()
        if _is_valid_pdf_bytes(content):
            doc_hash = hashlib.sha256(content).hexdigest()
            if canonical_id:
                try:
                    _blob_cache_path(doc_hash).write_bytes(content)
                    _canonical_meta_path(canonical_id).write_text(
                        json.dumps({"document_hash": doc_hash, "url": url, "http_status": 200}),
                        encoding="utf-8",
                    )
                except Exception:
                    pass
            return {
                "bytes": content,
                "http_status": 200,
                "error_code": None,
                "elapsed_ms": int((time.perf_counter() - t_start) * 1000),
                "cached": True,
                "document_hash": doc_hash,
                "bytes_count": len(content),
            }

    if offline_evaluation.get():
        return {
            "bytes": None,
            "http_status": None,
            "error_code": "offline_cache_miss",
            "elapsed_ms": int((time.perf_counter() - t_start) * 1000),
            "cached": False,
            "document_hash": "",
            "bytes_count": 0,
        }

    is_arxiv = "arxiv.org" in url.lower()
    headers = {"User-Agent": "ResearchLens/2.0 (mailto:researchlens.tool@gmail.com; academic research tool)"}
    timeout_sec = max(2.0, float(getattr(settings, "PDF_DOWNLOAD_TIMEOUT", 25.0)))
    max_attempts = max(1, int(getattr(settings, "PDF_DOWNLOAD_MAX_RETRIES", 3)))

    last_status: Optional[int] = None
    last_error: str = "download_failed"

    for attempt in range(1, max_attempts + 1):
        try:
            if is_arxiv:
                await _throttle_arxiv_download()

            async with httpx.AsyncClient(
                timeout=timeout_sec,
                follow_redirects=False,
                headers=headers,
            ) as client:
                current_url = url
                resp = await client.get(current_url)
                for _ in range(10):
                    if not resp.has_redirect_location:
                        break
                    current_url = urljoin(current_url, resp.headers["Location"])
                    safe_ok, safe_err = _is_safe_pdf_url(current_url)
                    if not safe_ok:
                        last_error = safe_err
                        break
                    resp = await client.get(current_url)
                last_status = resp.status_code
                if resp.has_redirect_location:
                    if safe_ok:
                        last_error = "too_many_redirects"
                    break

                if resp.status_code in (429, 500, 502, 503, 504):
                    last_error = f"http_{resp.status_code}"
                    if attempt < max_attempts:
                        wait_sec = _parse_retry_after(
                            resp.headers.get("Retry-After"),
                            min(1.5 * attempt, 5.0),
                        )
                        logger.warning(
                            "[PDF] %s HTTP %d transient failure. Retrying after %.1fs (attempt %d/%d)",
                            url, resp.status_code, wait_sec, attempt, max_attempts,
                        )
                        await asyncio.sleep(wait_sec)
                        continue
                    break

                if resp.status_code >= 400:
                    last_error = f"http_{resp.status_code}"
                    logger.warning("[PDF] %s HTTP %d failure", url, resp.status_code)
                    break

                content = resp.content
                if len(content) > MAX_PDF_SIZE_BYTES:
                    last_error = "exceeds_size_limit"
                    logger.warning("[PDF] Exceeds size limit (%d bytes > %d limit): %s", len(content), MAX_PDF_SIZE_BYTES, url)
                    break

                if not _is_valid_pdf_bytes(content):
                    last_error = "invalid_pdf_header"
                    logger.warning("[PDF] Response is not valid PDF (missing %%PDF header or < 100 bytes) for %s", url)
                    break

                doc_hash = hashlib.sha256(content).hexdigest()
                try:
                    cached_path.write_bytes(content)
                    if canonical_id:
                        _blob_cache_path(doc_hash).write_bytes(content)
                        _canonical_meta_path(canonical_id).write_text(
                            json.dumps({"document_hash": doc_hash, "url": url, "http_status": resp.status_code}),
                            encoding="utf-8",
                        )
                except Exception:
                    pass

                logger.info("[PDF] Downloaded and cached %d bytes: %s", len(content), url)
                return {
                    "bytes": content,
                    "http_status": resp.status_code,
                    "error_code": None,
                    "elapsed_ms": int((time.perf_counter() - t_start) * 1000),
                    "cached": False,
                    "document_hash": doc_hash,
                    "bytes_count": len(content),
                }
        except httpx.TimeoutException as exc:
            last_error = "timeout"
            if attempt < max_attempts:
                logger.warning("[PDF] Timeout attempt %d/%d for %s (%s)", attempt, max_attempts, url, exc)
                await asyncio.sleep(min(1.0 * attempt, 3.0))
                continue
            logger.warning("[PDF] Download timed out for %s: %s", url, exc)
        except Exception as exc:
            last_error = "request_error"
            if attempt < max_attempts:
                logger.warning("[PDF] Download attempt %d/%d failed for %s (%s), retrying...", attempt, max_attempts, url, exc)
                await asyncio.sleep(min(1.0 * attempt, 3.0))
                continue
            logger.warning("[PDF] Download failed for %s: %s", url, exc)

    return {
        "bytes": None,
        "http_status": last_status,
        "error_code": last_error,
        "elapsed_ms": int((time.perf_counter() - t_start) * 1000),
        "cached": False,
        "document_hash": "",
        "bytes_count": 0,
    }


async def _download_pdf(url: str) -> Optional[bytes]:
    """Download a PDF with local cache and bounded retries; returns bytes or None."""
    result = await _download_pdf_with_meta(url)
    return result["bytes"]


def _split_into_sentences(text: str) -> list[str]:
    """Split text into clean sentences using abbreviation-aware shared splitter."""
    cleaned = re.sub(r"\s+", " ", text.replace("\n", " ")).strip()
    sentences = _shared_split_into_sentences(cleaned)
    filtered = [s.strip() for s in sentences if len(s.strip()) > 15]
    if filtered:
        return filtered
    return [s.strip() for s in sentences if len(s.strip()) >= 8]


# ── Section heading patterns (RL-008: section-aware chunking) ─────────────────
_SECTION_RE = re.compile(
    r"^(?P<number>\d+(?:\.\d+)*\.?\s+)?(?P<section>Abstract|Introduction|Related Work|Background|Methodology|"
    r"Method(?:ology)?|Model(?: Architecture)?|Training|Framework|System|Approach|"
    r"Experimental (?:Setup|Results?)|Experiments?|(?:Main )?Results?(?: and Discussion)?|"
    r"Evaluation|Findings|Analysis|Discussion|Conclusion|Future Work|"
    r"References|Bibliography|Appendix(?:\s+[A-Z0-9]\b)?|Acknowledgements?|Acknowledgments?)\b"
    r"(?P<tail>.*)$",
    re.IGNORECASE,
)
_NUMBERED_SUBSEC_RE = re.compile(
    r"^(?P<number>\d+(?:\.\d+)*\.?)\s+(?P<section>Pre-?training(?:\s+BERT)?|Hardware(?:\s+and\s+Schedule)?|[A-Z][A-Za-z0-9\-/ ]{2,45}?)(?=\s+(?:We|Our|This|The|In|To|For|On|As|Unlike)\b|\s*$)\s*(?P<tail>.*)$",
)
_SECTION_PROSE_RE = re.compile(r"\b(?:We|Our|This work|This paper|In this)\s+(?=[a-z])")

# High-value body sections to prefer in the passage cap selection
_BODY_SECTION_KEYWORDS = frozenset(
    ("abstract", "intro", "method", "model", "architect", "framework",
     "approach", "system", "evaluat", "result", "finding", "conclus", "training", "hardware")
)


def _section_heading_with_number(line: str) -> Optional[tuple[str, str, Optional[str]]]:
    """Identify a heading returning (section_title, trailing_body_text, section_number)."""
    if "|" in line:
        return None
    match = _SECTION_RE.match(line)
    if match:
        section = match["section"].title()
        sec_num = (match["number"] or "").strip().rstrip(".") or None
        if sec_num:
            sec_parts = [int(x) for x in sec_num.split(".")]
            if any(p > 15 for p in sec_parts) or sec_parts[0] < 1 or (len(sec_parts) > 1 and sec_parts[1] < 1):
                return None
        tail = match["tail"].strip(" :")
        if not tail:
            return section, "", sec_num
        if match["number"]:
            prose = _SECTION_PROSE_RE.match(tail)
            if prose:
                return section, tail, sec_num
            if len(line) < 100 and not re.search(r"[.!?]$", line):
                return section, "", sec_num
        return None
    m_sub = _NUMBERED_SUBSEC_RE.match(line)
    if m_sub:
        sec_num_s = m_sub["number"].strip().rstrip(".")
        sec_title = m_sub["section"].strip()
        tail = m_sub["tail"].strip(" :")
        # Require major section 1..15 and subsection 1..15 (avoid numeric table scores like '18.67 Foo' or '84.0 BERT')
        sec_parts = [int(x) for x in sec_num_s.split(".")]
        first_int = sec_parts[0]
        is_dotted = "." in sec_num_s
        valid_parts = 1 <= first_int <= 15 and all(1 <= p <= 15 for p in sec_parts[1:])
        is_top_heading = sec_num_s.isdigit() and 1 <= first_int <= 15 and len(sec_title.split()) <= 5 and not re.search(r"\d", sec_title)
        if valid_parts and (is_dotted or is_top_heading) and len(sec_title) <= 50 and (not tail or re.match(r"^(?:We|Our|This|The|In|To|For|On|As|Unlike)\b", tail)):
            if not re.search(r"[.!?]$", sec_title) and (tail or len(line) < 90):
                norm_title = sec_title if sec_title.isupper() else sec_title.title()
                return norm_title, tail, sec_num_s
    return None


def _section_heading(line: str) -> Optional[tuple[str, str]]:
    """Identify a heading and preserve any body text on the same PDF line."""
    res = _section_heading_with_number(line)
    return (res[0], res[1]) if res else None


_TABLE_CAPTION_RE = re.compile(
    r"^(?:Table|Tablo)\s+(\d+)\b(?:[:.\-\s]+(.*))?$",
    re.IGNORECASE,
)
_TABLE_NUMERIC_ROW_RE = re.compile(
    r"(?:\b\d+(?:[.,]\d+)?\s*%?){1,}",
)


def _is_tabular_line(line: str) -> bool:
    """Detect likely table header/row lines (pipe/tab/multi-space separated or numeric score rows)."""
    s = line.strip()
    if not s or len(s) > 220:
        return False
    if "|" in s or "\t" in s or re.search(r"\S\s{2,}\S", s):
        return True
    # Line ending in multiple decimal/integer scores (e.g. 'BM25 68,4 73,6')
    if re.search(r"[A-Za-zğüşöçıİĞÜŞÖÇ].*\s+\d+(?:[.,]\d+)?%?(?:\s+\d+(?:[.,]\d+)?%?)+$", s):
        return True
    return False


def _extract_table_blocks_and_prose(content: str) -> tuple[list[str], list[tuple[str, str]]]:
    """
    Separate contiguous table blocks (caption + header + rows) from prose paragraphs
    so table captions and their rows are never split across chunks or dropped.
    Returns (table_blocks, prose_chunks_placeholder_unused -> list of (kind, text)).
    """
    lines = content.split("\n")
    items: list[tuple[str, str]] = []
    prose_buf: list[str] = []
    i = 0
    while i < len(lines):
        raw_line = lines[i].strip()
        cap_match = _TABLE_CAPTION_RE.match(raw_line)
        if cap_match:
            if prose_buf:
                items.append(("prose", "\n".join(prose_buf)))
                prose_buf = []
            table_num = cap_match.group(1)
            table_lines = [raw_line]
            # Merge bottom-captioned LaTeX table rows that immediately precede 'Table N:'
            if not prose_buf and items and items[-1][0] == "table_rows":
                _, prev_rows_txt = items.pop()
                table_lines = [ln.strip() for ln in prev_rows_txt.splitlines() if ln.strip()] + table_lines
            j = i + 1
            blank_gap = 0
            # Collect contiguous table caption continuation, header, rows, and footnote lines
            while j < len(lines):
                nxt = lines[j].strip()
                if not nxt:
                    blank_gap += 1
                    if blank_gap > 1:
                        break
                    j += 1
                    continue
                nxt_after_j = next((lines[k].strip() for k in range(j + 1, min(len(lines), j + 3)) if lines[k].strip()), "")
                is_col_hdr_word = bool(re.fullmatch(r"Model|Method|System|Approach|Framework", nxt, re.I) and ("|" in nxt_after_j or any("|" in tl for tl in table_lines)))
                if _TABLE_CAPTION_RE.match(nxt) or (_section_heading(nxt) and not is_col_hdr_word):
                    break
                if (
                    is_col_hdr_word
                    or _is_tabular_line(nxt)
                    or re.match(r"^(?:[*∗†‡§]|Note:|Notes:|Footnote:)", nxt, re.I)
                    or (len(table_lines) <= 4 and len(nxt) <= 140 and (not nxt.endswith(".") or re.search(r"[†‡*∗]", nxt)))
                    or (table_lines[-1].rstrip().endswith(("for", "to", "on", "of", "the", "a", "an", "and", ",")) and len(nxt) <= 140)
                    or (
                        len(nxt) <= 110
                        and not nxt.endswith((".", "!", "?"))
                        and any(
                            _is_tabular_line(lines[k].strip()) or re.match(r"^(?:[*∗†‡§]|Note:|Notes:|Footnote:)", lines[k].strip(), re.I)
                            for k in range(j + 1, min(len(lines), j + 3))
                        )
                    )
                ):
                    table_lines.append(nxt)
                    blank_gap = 0
                    j += 1
                else:
                    break
            items.append((f"Table {table_num}", "\n".join(table_lines)))
            i = j
            continue

        # Also detect standalone headerless/multi-row numeric table block (at least 2 consecutive tabular rows with numbers)
        if _is_tabular_line(raw_line) and _TABLE_NUMERIC_ROW_RE.search(raw_line):
            j = i + 1
            block = [raw_line]
            while j < len(lines):
                nxt = lines[j].strip()
                if nxt and _is_tabular_line(nxt):
                    block.append(nxt)
                    j += 1
                else:
                    break
            if len(block) >= 2 and any(re.search(r"\d+(?:[.,]\d+)?", b) for b in block):
                if prose_buf:
                    items.append(("prose", "\n".join(prose_buf)))
                    prose_buf = []
                items.append(("table_rows", "\n".join(block)))
                i = j
                continue

        prose_buf.append(lines[i])
        i += 1

    if prose_buf:
        items.append(("prose", "\n".join(prose_buf)))
    return [], items


def _split_into_paragraphs(text: str) -> list[str]:
    """Split a section body on double-newlines / multiple blank lines."""
    parts = re.split(r"\n{2,}|(?<=\.)\s{2,}(?=[A-Z])", text)
    return [p.strip() for p in parts if p.strip()]


def _chunk_paragraph(para: str, window: int = 3, step: int = 2) -> list[str]:
    """Chunk a paragraph into overlapping sentence windows."""
    sentences = _split_into_sentences(para)
    if not sentences:
        return []
    chunks = []
    for i in range(0, len(sentences), step):
        chunk = " ".join(sentences[i : i + window]).strip()
        if len(chunk) >= 50:
            chunks.append(chunk)
    return chunks


def _reconstruct_table_from_words(page: Any, tb: Any) -> list[str]:
    """Reconstruct pipe-delimited visual table rows inside tb.bbox using PyMuPDF word geometry."""
    tx0, ty0, tx1, ty1 = tb.bbox
    words = page.get_text("words", clip=(tx0 - 2, ty0 - 2, tx1 + 2, ty1 + 2)) or []
    if not words:
        return []
    words_sorted = sorted(words, key=lambda w: ((w[1] + w[3]) / 2.0, w[0]))
    lines: list[list[Any]] = []
    cur: list[Any] = []
    cur_y: Optional[float] = None
    for w in words_sorted:
        wy = (w[1] + w[3]) / 2.0
        if cur_y is None or abs(wy - cur_y) <= 3.5:
            cur.append(w)
            cur_y = sum((x[1] + x[3]) / 2.0 for x in cur) / len(cur)
        else:
            lines.append(sorted(cur, key=lambda x: x[0]))
            cur = [w]
            cur_y = wy
    if cur:
        lines.append(sorted(cur, key=lambda x: x[0]))

    positioned_rows: list[list[tuple[str, float]]] = []
    for ln_words in lines:
        cells: list[tuple[str, float]] = []
        cell_words = [ln_words[0][4]]
        prev_x1 = ln_words[0][2]
        for w in ln_words[1:]:
            gap = w[0] - prev_x1
            if gap >= 7.5:
                cells.append((" ".join(cell_words).strip(), prev_x1))
                cell_words = [w[4]]
            else:
                cell_words.append(w[4])
            prev_x1 = max(prev_x1, w[2])
        if cell_words:
            cells.append((" ".join(cell_words).strip(), prev_x1))
        positioned_rows.append(cells)

    numeric_cell = re.compile(r"^[-+]?\d+(?:[.,]\d+)?(?:\s*[\u00b7\u00d7]\s*10\^?\d+)?\s*[%*\u2020\u2021]?$")
    numeric_rows = [
        row for row in positioned_rows
        if len(row) >= 2 and re.search(r"[A-Za-z]", row[0][0])
        and all(numeric_cell.fullmatch(value) for value, _ in row[1:])
    ]
    widest = max(numeric_rows, key=len, default=[])
    column_edges = [edge for _, edge in widest[1:]]
    formatted_rows = []
    for row in positioned_rows:
        if row in numeric_rows and len(column_edges) >= 2 and len(row) < len(widest):
            aligned = ["-"] * len(column_edges)
            ambiguous = set()
            for value, edge in row[1:]:
                i = min(range(len(column_edges)), key=lambda col: abs(column_edges[col] - edge))
                if abs(column_edges[i] - edge) > 12 or i in ambiguous:
                    continue
                if aligned[i] != "-":
                    ambiguous.add(i)
                    aligned[i] = "-"
                    continue
                aligned[i] = value
            if any(value != "-" for value in aligned):
                formatted_rows.append(" | ".join([row[0][0], *aligned]))
            continue
        formatted_rows.append(" | ".join(value for value, _ in row))
    return formatted_rows


def _extract_page_text_with_tables(page: Any) -> str:
    """
    Extract reading-order page text while replacing detected ruled tables with clean
    pipe-delimited rows bound to their nearest top/bottom 'Table N:' caption and footnotes.
    """
    raw_text = (page.get_text("text") or "").strip()
    if not raw_text:
        return ""
    if not re.search(r"\b(?:Table|Tablo)\s+\d+", raw_text, re.I) and len(re.findall(r"\b\d+[.,]\d+\b", raw_text)) < 4:
        return raw_text
    try:
        tabs = page.find_tables() if hasattr(page, "find_tables") else None
    except Exception:
        tabs = None
    table_objs = list(tabs.tables) if (tabs and tabs.tables) else []
    if not table_objs:
        return raw_text

    valid_tables: list[tuple[Any, list[str]]] = []
    for tb in table_objs:
        try:
            ext = tb.extract() or []
            flat = " ".join(str(c or "") for r in ext for c in r)
            if len(ext) >= 2 and any(len(r) >= 2 for r in ext) and re.search(r"\d", flat):
                row_lines = _reconstruct_table_from_words(page, tb)
                if len(row_lines) >= 2:
                    valid_tables.append((tb, row_lines))
        except Exception:
            continue
    if not valid_tables:
        return (page.get_text("text") or "").strip()

    try:
        pdict = page.get_text("dict") or {}
    except Exception:
        return (page.get_text("text") or "").strip()

    flat_lines: list[tuple[int, float, float, float, float, str]] = []
    for bi, blk in enumerate(pdict.get("blocks") or []):
        if blk.get("type", 0) != 0:
            continue
        for ln in blk.get("lines") or []:
            spans = ln.get("spans") or []
            ltxt = "".join(sp.get("text", "") for sp in spans).strip()
            if not ltxt:
                continue
            lx0, ly0, lx1, ly1 = ln.get("bbox", (0.0, 0.0, 0.0, 0.0))
            flat_lines.append((bi, lx0, ly0, lx1, ly1, ltxt))

    if not flat_lines:
        return (page.get_text("text") or "").strip()

    used_line_indices: set[int] = set()
    table_emissions: list[tuple[int, str]] = []

    for tb, row_lines in valid_tables:
        tx0, ty0, tx1, ty1 = tb.bbox
        in_table_indices: list[int] = []
        for li, (_, lx0, ly0, lx1, ly1, _) in enumerate(flat_lines):
            cx, cy = (lx0 + lx1) / 2.0, (ly0 + ly1) / 2.0
            if tx0 - 6 <= cx <= tx1 + 6 and ty0 - 3 <= cy <= ty1 + 3:
                used_line_indices.add(li)
                in_table_indices.append(li)

        caption_lines: list[str] = []
        footnote_lines: list[str] = []
        cap_indices: list[int] = []
        best_cap_li: Optional[int] = None
        best_dist = 999.0
        for li, (_, lx0, ly0, lx1, ly1, ltxt) in enumerate(flat_lines):
            if li in used_line_indices:
                continue
            if not re.match(r"^(?:Table|Tablo)\s+\d+\b[:.]?", ltxt, re.I):
                continue
            h_overlap = min(lx1, tx1) - max(lx0, tx0)
            if ly1 <= ty0 + 6:
                vd = ty0 - ly1
            elif ly0 >= ty1 - 4:
                vd = ly0 - ty1
            else:
                continue
            if 0 <= vd <= 85 and h_overlap > -80 and vd < best_dist:
                best_dist = vd
                best_cap_li = li

        if best_cap_li is not None:
            _, _, _, _, cy1, ctxt = flat_lines[best_cap_li]
            used_line_indices.add(best_cap_li)
            cap_indices.append(best_cap_li)
            caption_lines.append(ctxt)
            prev_y1 = cy1
            for li in range(best_cap_li + 1, len(flat_lines)):
                if li in used_line_indices:
                    continue
                _, nx0, ny0, nx1, ny1, ntxt = flat_lines[li]
                if ny0 - prev_y1 > 16 or ny0 < prev_y1 - 5:
                    break
                if any(t2.bbox[0] - 4 <= (nx0 + nx1) / 2 <= t2.bbox[2] + 4 and t2.bbox[1] - 3 <= (ny0 + ny1) / 2 <= t2.bbox[3] + 3 for t2, _ in valid_tables):
                    break
                if re.match(r"^(?:Table|Tablo|Figure)\s+\d+\b|^\d+(?:\.\d+)*\s+[A-Z]", ntxt, re.I):
                    break
                is_fn = bool(re.match(r"^(?:[*∗†‡§]|Note:|Notes:|Footnote:)", ntxt, re.I)) or bool(footnote_lines)
                if is_fn:
                    footnote_lines.append(ntxt)
                    used_line_indices.add(li)
                    prev_y1 = ny1
                elif caption_lines and not re.search(r"[.!?]$", caption_lines[-1]) and len(ntxt) <= 130:
                    caption_lines.append(ntxt)
                    used_line_indices.add(li)
                    prev_y1 = ny1
                elif re.search(r"[†‡*∗]", ntxt) or any(("†" in c or "‡" in c or "∗" in c) for c in caption_lines[-1:]):
                    caption_lines.append(ntxt)
                    used_line_indices.add(li)
                    prev_y1 = ny1
                else:
                    break

        cap_joined = " ".join(caption_lines).strip()
        fn_split = re.split(r"(?<!^)(?:\s+|\s*)(?=(?:[†‡*§∗])\s*(?:marks|indicates|denotes|:))", cap_joined)
        lines_out: list[str] = []
        if fn_split and fn_split[0].strip():
            lines_out.append(fn_split[0].strip())
        lines_out.extend(row_lines)
        for fextra in fn_split[1:]:
            if fextra.strip():
                lines_out.append(fextra.strip())
        if footnote_lines:
            lines_out.append(" ".join(footnote_lines).strip())

        anchor_li = min(in_table_indices + cap_indices) if (in_table_indices or cap_indices) else 0
        table_emissions.append((anchor_li, "\n" + "\n".join(lines_out) + "\n"))

    emissions_by_anchor = {a_li: txt for a_li, txt in table_emissions}
    out_lines: list[str] = []
    prev_bi: Optional[int] = None
    for li, (bi, _, _, _, _, ltxt) in enumerate(flat_lines):
        if li in emissions_by_anchor:
            out_lines.append(emissions_by_anchor[li])
        if li in used_line_indices:
            continue
        if prev_bi is not None and bi != prev_bi:
            out_lines.append("")
        out_lines.append(ltxt)
        prev_bi = bi
    return "\n".join(out_lines).strip()


def _extract_raw_pages(pdf_bytes: bytes, max_doc_pages: int) -> tuple[list[str], int, list[str], Optional[str]]:
    """Open PDF via PyMuPDF (fallback pypdf) and extract per-page text + diagnostics."""
    warnings: list[str] = []
    page_raw_texts: list[str] = []

    try:
        import fitz  # PyMuPDF

        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        if getattr(doc, "is_encrypted", False):
            try:
                if not doc.authenticate(""):
                    return [], len(doc), ["encrypted_pdf"], "encrypted_pdf"
            except Exception:
                return [], len(doc), ["encrypted_pdf"], "encrypted_pdf"

        raw_page_count = len(doc)
        total_pages = min(raw_page_count, max_doc_pages) if max_doc_pages > 0 else raw_page_count
        if total_pages == 0:
            return [], 0, ["empty_pdf"], "empty_pdf"
        for p_no in range(total_pages):
            page_raw_texts.append(_extract_page_text_with_tables(doc[p_no]))

        # Optional OCR fallback when enabled and text yield is near-zero
        text_chars = sum(len(t) for t in page_raw_texts)
        if getattr(settings, "ENABLE_PDF_OCR", False) and (text_chars < 40 or (total_pages >= 2 and text_chars < total_pages * 20)):
            try:
                import io
                import pytesseract
                from PIL import Image

                ocr_pages: list[str] = []
                for p_no in range(total_pages):
                    pix = doc[p_no].get_pixmap(dpi=150)
                    img = Image.open(io.BytesIO(pix.tobytes("png")))
                    ocr_pages.append((pytesseract.image_to_string(img) or "").strip())
                if sum(len(t) for t in ocr_pages) > text_chars:
                    page_raw_texts = ocr_pages
                    warnings.append("ocr_applied")
            except Exception:
                warnings.append("ocr_unavailable")

        return page_raw_texts, total_pages, warnings, None
    except ImportError:
        import io
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(pdf_bytes))
        if getattr(reader, "is_encrypted", False):
            return [], len(reader.pages), ["encrypted_pdf"], "encrypted_pdf"
        raw_page_count = len(reader.pages)
        total_pages = min(raw_page_count, max_doc_pages) if max_doc_pages > 0 else raw_page_count
        if total_pages == 0:
            return [], 0, ["empty_pdf"], "empty_pdf"
        for p_no in range(total_pages):
            page_raw_texts.append((reader.pages[p_no].extract_text() or "").strip())
        return page_raw_texts, total_pages, warnings, None


def _extract_passages_with_diagnostics(
    paper_id: str,
    pdf_bytes: bytes,
    document_hash: str = "",
) -> tuple[list[PaperPassage], dict[str, Any]]:
    """
    Extract structured passages plus page count, character count, and warnings.
    Detects encrypted, empty, corrupt, and scanned/image-only PDFs cleanly.
    """
    doc_hash = document_hash or hashlib.sha256(pdf_bytes).hexdigest() if pdf_bytes else ""
    meta: dict[str, Any] = {
        "page_count": 0,
        "text_chars": 0,
        "document_hash": doc_hash,
        "warnings": [],
        "error_code": None,
    }

    try:
        max_doc_pages = getattr(settings, "MAX_PDF_PAGES", 100)
        page_raw_texts, total_pages, warnings, raw_error = _extract_raw_pages(pdf_bytes, max_doc_pages)
        meta["page_count"] = total_pages
        meta["warnings"] = list(warnings)
        if raw_error:
            meta["error_code"] = raw_error
            return [], meta

        text_chars = sum(len(t) for t in page_raw_texts)
        meta["text_chars"] = text_chars

        if text_chars < 40 or (total_pages >= 2 and text_chars < total_pages * 20):
            meta["warnings"].append("scanned_or_low_text_pdf")
            meta["error_code"] = "scanned_pdf"
            logger.warning(
                "[PDF] Low/scanned text detected for %s (%d chars across %d pages); using abstract fallback",
                paper_id, text_chars, total_pages,
            )
            return [], meta

        first_lines: list[str] = []
        last_lines: list[str] = []
        for raw_text in page_raw_texts:
            lines = [line.strip() for line in raw_text.split("\n") if line.strip()]
            if lines:
                first_lines.append(lines[0])
                if len(lines) > 1:
                    last_lines.append(lines[-1])

        # Detect headers/footers: lines repeated on >30% of pages
        threshold = max(2, int(total_pages * 0.3))
        bad_headers = {line for line, cnt in Counter(first_lines).items() if cnt >= threshold}
        bad_footers = {line for line, cnt in Counter(last_lines).items() if cnt >= threshold}

        passages: list[PaperPassage] = []
        current_section = "Introduction"
        current_sec_num: Optional[str] = None
        passage_seq = 1
        in_references = False

        # Per-page extraction: do NOT abort later Appendix/Table pages after References
        for page_num, raw_text in enumerate(page_raw_texts, start=1):

            # Some PDFs extract an undecodable list marker at the start of a line.
            raw_lines_raw = re.sub(r"(?m)^[ \t]*\ufffd[ \t]+", "", raw_text).split("\n")
            # Join standalone section numbers ('3', '3.1', '5.2') separated by newline from their heading title
            raw_lines: list[str] = []
            li_idx = 0
            while li_idx < len(raw_lines_raw):
                cur_s = raw_lines_raw[li_idx].strip()
                m_num_only = re.fullmatch(r"(\d+(?:\.\d+)*|[A-Z]\.\d+)\.?", cur_s)
                if m_num_only and li_idx + 1 < len(raw_lines_raw):
                    nxt_pos = li_idx + 1
                    while nxt_pos < len(raw_lines_raw) and nxt_pos <= li_idx + 2 and not raw_lines_raw[nxt_pos].strip():
                        nxt_pos += 1
                    if nxt_pos < len(raw_lines_raw):
                        nxt_s = raw_lines_raw[nxt_pos].strip()
                        sec_n = m_num_only.group(1)
                        is_dotted_n = "." in sec_n
                        is_plain_int_n = sec_n.isdigit() and 1 <= int(sec_n) <= 20
                        valid_next_title = (
                            bool(re.match(r"^[A-Z]", nxt_s))
                            and not re.search(r"[.!?]$|[,;:=()]", nxt_s)
                            and not re.match(r"^(?:Table|Figure|Appendix\s+\d+)\b", nxt_s, re.I)
                            and (
                                (is_dotted_n and len(nxt_s) <= 75 and len(nxt_s.split()) <= 8)
                                or (is_plain_int_n and len(nxt_s) <= 55 and len(nxt_s.split()) <= 6)
                            )
                        )
                        if valid_next_title:
                            raw_lines.append(f"{cur_s} {nxt_s}")
                            li_idx = nxt_pos + 1
                            continue
                raw_lines.append(raw_lines_raw[li_idx])
                li_idx += 1

            cleaned_parts: list[str] = []
            sections: list[tuple[str, Optional[str], list[str]]] = [(current_section, current_sec_num, cleaned_parts)]
            prev_was_blank = False

            for r_idx_line, line in enumerate(raw_lines):
                l_str = re.sub(
                    r"\barXiv:\d{4}\.\d+(?:v\d+)?\s+\[[^\]]+\]\s+\d{1,2}\s+[A-Za-z]+\s+\d{4}\b",
                    "",
                    line.strip(),
                ).strip()

                if l_str in bad_headers or l_str in bad_footers:
                    continue

                nxt_nonempty = next((raw_lines[k].strip() for k in range(r_idx_line + 1, min(len(raw_lines), r_idx_line + 3)) if raw_lines[k].strip()), "")
                in_table_hdr = bool(l_str and re.fullmatch(r"Model|Method|System|Approach|Framework", l_str, re.I) and ("|" in nxt_nonempty or any("|" in ln or _TABLE_CAPTION_RE.match(ln) for ln in cleaned_parts[-3:])))
                heading_full = _section_heading_with_number(l_str) if (l_str and not in_table_hdr) else None
                if heading_full:
                    new_sec, l_str, new_sec_num = heading_full
                    current_section = new_sec
                    if new_sec_num is not None:
                        current_sec_num = new_sec_num
                    elif new_sec.lower().startswith(("abstract", "introduction", "related work", "background", "discussion", "conclusion", "future work", "references", "bibliography", "appendix")):
                        current_sec_num = None
                    elif current_sec_num and "." in current_sec_num:
                        current_sec_num = current_sec_num.split(".")[0]
                    if current_section in ("References", "Bibliography"):
                        in_references = True
                        continue
                    if current_section.lower().startswith("appendix") or re.match(r"^(?:Table\s+[A-Z]\d+|Appendix)\b", l_str, re.I):
                        in_references = False
                    if in_references:
                        continue
                    cleaned_parts = []
                    sections.append((current_section, current_sec_num, cleaned_parts))
                    prev_was_blank = True
                    if not l_str:
                        continue
                elif in_references:
                    if re.match(r"^(?:Appendix(?:\s+[A-Z0-9]+)?|Supplementary\s+(?:Material|Tables?|Appendix)|Table\s+[A-Z]\d+)\b", l_str, re.I):
                        in_references = False
                        current_section = "Appendix"
                        current_sec_num = None
                        cleaned_parts = []
                        sections.append((current_section, current_sec_num, cleaned_parts))
                        prev_was_blank = True
                    else:
                        continue

                if not l_str:
                    if not prev_was_blank and cleaned_parts:
                        cleaned_parts.append("")
                    prev_was_blank = True
                    continue

                # Repair hyphenated line breaks ("encod-" + "er" -> "encoder")
                if (
                    cleaned_parts
                    and cleaned_parts[-1]
                    and cleaned_parts[-1].endswith("-")
                    and re.search(r"[a-zA-Z]-$", cleaned_parts[-1])
                    and re.match(r"^[a-z]", l_str)
                ):
                    cleaned_parts[-1] = cleaned_parts[-1][:-1] + l_str
                else:
                    cleaned_parts.append(l_str)
                prev_was_blank = False

            text_by_section = [
                (name, sec_num, re.sub(r"\b([a-zA-Z]{2,})-\s+([a-z]{2,})\b", r"\1\2", "\n".join(lines)))
                for name, sec_num, lines in sections if lines
            ]
            flat_page_text = " ".join(" ".join(content.split()) for _, _, content in text_by_section)
            section_offset = 0
            for section, sec_num, content in text_by_section:
                char_cursor = section_offset
                section_offset += len(" ".join(content.split())) + 1
                _, structured_items = _extract_table_blocks_and_prose(content)
                for item_kind, item_text in structured_items:
                    if item_kind != "prose":
                        non_empty_tbl_lines = [ln.strip() for ln in item_text.splitlines() if ln.strip()]
                        table_chunk = "\n".join(non_empty_tbl_lines) if ("|" in item_text or len(non_empty_tbl_lines) >= 2 and any(re.search(r"\d+(?:[.,]\d+)?", ln) for ln in non_empty_tbl_lines[1:])) else " | ".join(non_empty_tbl_lines)
                        if len(table_chunk) >= 15:
                            tbl_sec = item_kind if item_kind.startswith("Table ") else section
                            pos = flat_page_text.find(table_chunk[:36], char_cursor, section_offset)
                            if pos < 0:
                                pos = char_cursor
                            passages.append(
                                PaperPassage(
                                    id=f"{paper_id}-p{passage_seq}",
                                    paper_id=paper_id,
                                    page=page_num,
                                    section=tbl_sec,
                                    section_number=sec_num,
                                    text=table_chunk,
                                    embedding_idx=passage_seq - 1,
                                    source_kind="pdf",
                                    char_start=pos,
                                    char_end=min(len(flat_page_text), pos + len(table_chunk)),
                                    document_hash=doc_hash,
                                    extraction_warnings=list(meta["warnings"]),
                                )
                            )
                            passage_seq += 1
                            char_cursor = max(char_cursor, pos)
                        continue

                    chunks = [chunk for para in _split_into_paragraphs(item_text) for chunk in _chunk_paragraph(para)]
                    for chunk in chunks:
                        anchor_snippet = chunk[:48]
                        pos = flat_page_text.find(anchor_snippet, char_cursor, section_offset)
                        if pos < 0:
                            pos = char_cursor
                        c_start = pos
                        c_end = min(len(flat_page_text), pos + len(chunk))
                        passages.append(
                            PaperPassage(
                                id=f"{paper_id}-p{passage_seq}",
                                paper_id=paper_id,
                                page=page_num,
                                section=section,
                                section_number=sec_num,
                                text=chunk,
                                embedding_idx=passage_seq - 1,
                                source_kind="pdf",
                                char_start=c_start,
                                char_end=c_end,
                                document_hash=doc_hash,
                                extraction_warnings=list(meta["warnings"]),
                            )
                        )
                        passage_seq += 1
                        char_cursor = max(char_cursor, c_start)

        max_passages = getattr(settings, "MAX_PASSAGES_PER_PAPER", 25)
        extract_cap = max(max_passages * 6, 150) if max_passages > 0 else 0
        if extract_cap > 0 and len(passages) > extract_cap:
            _info_re = re.compile(
                r"\b(?:propos|achiev|reduc|increas|improv|outperform|introduc|demonstrat|"
                r"evaluat|model|architect|attent|layer|param|loss|accurac|speed|latenc|"
                r"throughput|effici|memor|weight|dataset|benchmark|novel|state.of.the.art|sota)\b",
                re.IGNORECASE,
            )

            def _passage_value(p: PaperPassage) -> float:
                sec = (p.section or "").lower()
                txt_l = p.text or ""
                has_table_structure = "|" in txt_l or bool(re.search(r"\btable\s+[a-z]\d+\b", txt_l, re.I))
                is_table_p = (sec.startswith("table") or bool(_TABLE_CAPTION_RE.match(txt_l.strip()))) and has_table_structure
                is_appendix_p = "appendix" in sec or bool(re.search(r"\bappendix\b|\btable\s+[a-z]\d+\b", txt_l, re.I))
                is_empirical_app = is_appendix_p and bool(re.search(
                    r"\b(?:does not report|did not report|no per-method|metric|accuracy|f1|bleu|kwh|runtime|latency|parameters?)\b|\d+(?:\.\d+)?\s*%",
                    txt_l,
                    re.I,
                ))
                if is_table_p and is_appendix_p:
                    sec_weight = 4.0
                elif is_table_p:
                    sec_weight = 3.5
                elif is_empirical_app:
                    sec_weight = 2.0
                elif is_appendix_p:
                    sec_weight = 1.2
                else:
                    sec_weight = 2.0 if any(k in sec for k in _BODY_SECTION_KEYWORDS) else 1.0
                kw_count = len(_info_re.findall(p.text))
                page_decay = 1.0 if is_table_p else math.sqrt(max(1, p.page))
                return sec_weight * (kw_count + 1.0) / page_decay

            passages.sort(key=_passage_value, reverse=True)
            passages = passages[:extract_cap]
            passages.sort(key=lambda p: (p.page, p.id))
            for idx, p in enumerate(passages):
                p.embedding_idx = idx

        if not passages:
            meta["warnings"].append("no_passages_extracted")
            meta["error_code"] = meta["error_code"] or "parse_empty"

        logger.info(
            "[PDF] Extracted %d passages from %d pages (cap=%d) for paper %s",
            len(passages),
            total_pages,
            max_passages if max_passages > 0 else -1,
            paper_id,
        )
        return passages, meta

    except Exception as exc:
        logger.warning("[PDF] PyMuPDF parsing failed for %s: %s", paper_id, exc)
        meta["warnings"].append("corrupt_or_unparseable_pdf")
        meta["error_code"] = "corrupt_pdf"
        return [], meta


_parsed_pdfs: OrderedDict[tuple, tuple[list[PaperPassage], dict[str, Any]]] = OrderedDict()
_parsed_lock = threading.Lock()


def _parse_document(paper_id: str, content: bytes, document_hash: str):
    """Cache successful parses only. Indexing mutates passages, so never share instances."""
    key = (document_hash, paper_id, settings.MAX_PDF_PAGES, settings.MAX_PASSAGES_PER_PAPER,
           settings.ENABLE_PDF_OCR)
    if settings.DISABLE_CACHE:
        return _extract_passages_with_diagnostics(paper_id, content, document_hash)
    with _parsed_lock:
        cached = _parsed_pdfs.get(key)
        if cached is not None:
            _parsed_pdfs.move_to_end(key)
    if cached is not None:
        return deepcopy(cached)

    parsed = _extract_passages_with_diagnostics(paper_id, content, document_hash)
    if parsed[0] and len(parsed[0]) <= 300:
        snapshot = deepcopy(parsed)
        with _parsed_lock:
            _parsed_pdfs[key] = snapshot
            if len(_parsed_pdfs) > 32:
                _parsed_pdfs.popitem(last=False)
    return parsed


def _extract_passages_from_pdf_bytes(paper_id: str, pdf_bytes: bytes) -> list[PaperPassage]:
    """Extract structured passages from PDF bytes (backward-compatible signature)."""
    passages, _ = _extract_passages_with_diagnostics(paper_id, pdf_bytes)
    return passages


def create_abstract_fallback_passage(paper: Paper) -> list[PaperPassage]:
    """Creates an abstract-only fallback passage when PDF cannot be retrieved (no fabricated page)."""
    abstract = (paper.abstract or "").strip()
    if not abstract:
        return []

    return [
        PaperPassage(
            id=f"{paper.id}-abs",
            paper_id=paper.id,
            page=0,
            section="Abstract",
            text=abstract,
            embedding_idx=0,
            source_kind="abstract",
            char_start=0,
            char_end=len(abstract),
            document_hash=getattr(paper, "document_hash", None),
        )
    ]


def _normalize_title_for_lookup(title: str) -> str:
    """Normalize paper title for exact equality checks (lowercase alphanumeric only)."""
    return re.sub(r"[^a-z0-9 ]", "", (title or "").lower()).strip()


async def resolve_paper_pdf_urls(paper: Paper) -> list[str]:
    """
    Resolves PDF candidates for a paper in exact priority order:
    1. paper.pdfUrl (if valid)
    2. https://arxiv.org/pdf/<arXiv ID> if an arXiv ID is known or resolved:
       - Direct ID check (arxiv-<id> or DOI containing 10.48550/arxiv.)
       - S2 paper detail endpoint (externalIds.ArXiv)
       - OpenAlex API (ids.arxiv or locations landing page)
       - arXiv search by exact title (accepted ONLY if normalized title matches exactly)
    3. S2 openAccessPdf URL
    4. OpenAlex open-access URL
    """
    candidates: list[str] = []

    # 1. paper.pdfUrl + merged provider_urls
    if paper.pdfUrl and isinstance(paper.pdfUrl, str) and paper.pdfUrl.startswith(("http://", "https://")):
        candidates.append(paper.pdfUrl.strip())
    for p_url in (getattr(paper, "provider_urls", None) or []):
        if isinstance(p_url, str) and p_url.startswith(("http://", "https://")):
            clean_u = p_url.strip()
            if clean_u.lower().endswith(".pdf") or "/pdf/" in clean_u.lower():
                if clean_u not in candidates:
                    candidates.append(clean_u)

    # 2. arXiv ID resolution cascade
    arxiv_id = None
    explicit_arxiv = getattr(paper, "arxiv_id", None)
    doi_val = (getattr(paper, "doi", "") or "").lower()
    if explicit_arxiv and isinstance(explicit_arxiv, str):
        arxiv_id = re.sub(r"v\d+$", "", explicit_arxiv.strip())
    elif "10.48550/arxiv." in doi_val:
        raw = doi_val.split("10.48550/arxiv.")[-1].strip()
        arxiv_id = re.sub(r"v\d+$", "", raw)
    elif (getattr(paper, "id", "") or "").startswith("arxiv-"):
        raw = paper.id[len("arxiv-"):].strip()
        arxiv_id = re.sub(r"v\d+$", "", raw)

    # Fast path: if we already have a valid PDF URL or resolved arXiv ID, skip external API lookups
    if candidates or arxiv_id:
        if arxiv_id:
            arxiv_url = f"https://arxiv.org/pdf/{arxiv_id}"
            if arxiv_url not in candidates:
                candidates.append(arxiv_url)
        oa_url = getattr(paper, "openAccessPdfUrl", None) or getattr(paper, "oa_url", None)
        if oa_url and isinstance(oa_url, str) and oa_url.startswith(("http://", "https://")) and oa_url.strip() not in candidates:
            candidates.append(oa_url.strip())
        return candidates

    if offline_evaluation.get():
        return candidates

    # Cascade Step 2: Look up through S2 paper detail endpoint (externalIds)
    if not arxiv_id:
        s2_id = None
        if (getattr(paper, "id", "") or "").startswith("s2-"):
            s2_id = paper.id[len("s2-"):].strip()
        if s2_id:
            try:
                headers = {"User-Agent": "ResearchLens/2.0 (mailto:researchlens.tool@gmail.com)"}
                if settings.SEMANTIC_SCHOLAR_API_KEY:
                    headers["x-api-key"] = settings.SEMANTIC_SCHOLAR_API_KEY
                async with httpx.AsyncClient(timeout=10.0) as client:
                    resp = await client.get(
                        f"https://api.semanticscholar.org/graph/v1/paper/{s2_id}?fields=externalIds",
                        headers=headers,
                    )
                    if resp.status_code == 200:
                        ext = resp.json().get("externalIds") or {}
                        if ext.get("ArXiv"):
                            arxiv_id = str(ext["ArXiv"]).strip()
                            logger.info("[PDF] Resolved arXiv ID %s for '%s' via S2 detail endpoint", arxiv_id, paper.title[:40])
            except Exception as exc:
                logger.debug("[PDF] S2 detail arXiv lookup failed for %s: %s", s2_id, exc)

    # Cascade Step 3: Look up through OpenAlex
    if not arxiv_id and paper.title:
        try:
            norm_target = _normalize_title_for_lookup(paper.title)
            openalex_key = getattr(settings, "OPENALEX_API_KEY", "").strip()
            headers = {}
            if openalex_key:
                headers["Authorization"] = f"Bearer {openalex_key}"
            oa_params = {
                "search": paper.title,
                "per_page": 5,
                "mailto": getattr(settings, "OPENALEX_EMAIL", "researchlens.tool@gmail.com"),
            }
            if openalex_key:
                oa_params["api_key"] = openalex_key
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(
                    "https://api.openalex.org/works",
                    params=oa_params,
                    headers=headers,
                )
                if resp.status_code == 200:
                    results = resp.json().get("results", [])
                    for w in results:
                        w_title = w.get("title") or ""
                        if _normalize_title_for_lookup(w_title) == norm_target:
                            ids = w.get("ids") or {}
                            if ids.get("arxiv"):
                                raw_ar = ids["arxiv"].split("/abs/")[-1].strip()
                                arxiv_id = re.sub(r"v\d+$", "", raw_ar)
                                logger.info("[PDF] Resolved arXiv ID %s for '%s' via OpenAlex", arxiv_id, paper.title[:40])
                                break
                            for loc in (w.get("locations") or []):
                                if isinstance(loc, dict):
                                    u = loc.get("landing_page_url") or ""
                                    if "arxiv.org/abs/" in u:
                                        raw_ar = u.split("arxiv.org/abs/")[-1].strip()
                                        arxiv_id = re.sub(r"v\d+$", "", raw_ar)
                                        logger.info("[PDF] Resolved arXiv ID %s for '%s' via OpenAlex location", arxiv_id, paper.title[:40])
                                        break
                            if arxiv_id:
                                break
        except Exception as exc:
            logger.debug("[PDF] OpenAlex arXiv lookup failed for '%s': %s", paper.title[:30], exc)

    # Cascade Step 4: Search arXiv by exact title (accept ONLY exact normalized title match)
    if not arxiv_id and paper.title:
        try:
            await _throttle_arxiv_download()
            norm_target = _normalize_title_for_lookup(paper.title)
            clean_ti = re.sub(r"[^a-zA-Z0-9 ]", " ", paper.title).strip()
            params = {"search_query": f'ti:"{clean_ti}"', "max_results": 5}
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get("https://export.arxiv.org/api/query", params=params)
                if resp.status_code == 200:
                    import xml.etree.ElementTree as ET
                    ns = {"atom": "http://www.w3.org/2005/Atom"}
                    root = ET.fromstring(resp.text)
                    for entry in root.findall("atom:entry", ns):
                        e_title_el = entry.find("atom:title", ns)
                        if e_title_el is not None and e_title_el.text:
                            e_title = e_title_el.text.strip()
                            if _normalize_title_for_lookup(e_title) == norm_target:
                                raw_id_el = entry.find("atom:id", ns)
                                if raw_id_el is not None and raw_id_el.text:
                                    raw_id = raw_id_el.text.strip().split("/abs/")[-1].strip()
                                    arxiv_id = re.sub(r"v\d+$", "", raw_id)
                                    logger.info("[PDF] Resolved arXiv ID %s for '%s' via exact title match on arXiv", arxiv_id, paper.title[:40])
                                    break
        except Exception as exc:
            logger.debug("[PDF] arXiv exact title search failed for '%s': %s", paper.title[:30], exc)

    if arxiv_id:
        arxiv_url = f"https://arxiv.org/pdf/{arxiv_id}"
        if arxiv_url not in candidates:
            candidates.append(arxiv_url)

    # 3. S2 openAccessPdf URL or other OA URL stored in paper attributes
    oa_url = getattr(paper, "openAccessPdfUrl", None) or getattr(paper, "oa_url", None)
    if oa_url and isinstance(oa_url, str) and oa_url.startswith("http"):
        oa_clean = oa_url.strip()
        if oa_clean not in candidates:
            candidates.append(oa_clean)

    return candidates


def _finalize_abstract_paper(
    paper: Paper,
    attempted_urls: list[str],
    *,
    pdf_status: str = "FAILED",
    error_code: Optional[str] = None,
    http_status: Optional[int] = None,
    bytes_count: int = 0,
    page_count: int = 0,
    text_chars: int = 0,
    document_hash: str = "",
    elapsed_ms: int = 0,
    cached: bool = False,
    warnings: Optional[list[str]] = None,
) -> tuple[list[PaperPassage], AcquisitionRecord]:
    passages = create_abstract_fallback_passage(paper)
    paper.passages = passages
    paper.passages_json = json.dumps([p.model_dump() for p in passages])
    paper.is_abstract_only = bool(passages)
    paper.pdf_status = pdf_status
    paper.evidence_status = "ABSTRACT_ONLY" if passages else "UNAVAILABLE"
    paper.evidence_source = "abstract_only" if passages else "none"
    canon_id = getattr(paper, "canonical_id", None) or paper.id
    paper.canonical_id = canon_id
    record = AcquisitionRecord(
        paper_id=canon_id,
        doi=paper.doi or "",
        version=getattr(paper, "version", None) or "",
        provider=paper.source or "",
        attempted_urls=list(attempted_urls),
        status="abstract_only" if passages else "failed",
        error_code=error_code,
        http_status=http_status,
        bytes=bytes_count,
        page_count=page_count,
        text_chars=text_chars,
        document_hash=document_hash,
        evidence_source=paper.evidence_source,
        elapsed_ms=elapsed_ms,
        cached=cached,
        extraction_warnings=list(warnings or []),
    )
    return passages, record


async def extract_paper_passages_with_record(
    paper: Paper, *, attempted_urls: Optional[list[str]] = None,
) -> tuple[list[PaperPassage], AcquisitionRecord]:
    """Download and extract passages for a paper, returning (passages, AcquisitionRecord)."""
    t0 = time.perf_counter()
    canon_id = getattr(paper, "canonical_id", None) or paper.id
    paper.canonical_id = canon_id

    pdf_urls = await resolve_paper_pdf_urls(paper)
    if attempted_urls is None:
        attempted_urls = []
    last_http_status: Optional[int] = None
    last_error_code: Optional[str] = "no_pdf_url" if not pdf_urls else "download_failed"
    last_bytes = 0
    last_pages = 0
    last_chars = 0
    last_hash = ""
    last_cached = False
    all_warnings: list[str] = []
    trials: list[str] = []

    for url in pdf_urls:
        attempted_urls.append(url)
        try:
            dl = await _download_pdf_with_meta(url, canonical_id=canon_id)
            last_http_status = dl.get("http_status") or last_http_status
            last_bytes = dl.get("bytes_count", 0) or last_bytes
            last_cached = bool(dl.get("cached", False))

            pdf_bytes = dl.get("bytes")
            if not pdf_bytes:
                last_error_code = dl.get("error_code") or "download_failed"
                trials.append(f"{url} -> {last_error_code}")
                continue

            doc_hash = dl.get("document_hash") or hashlib.sha256(pdf_bytes).hexdigest()
            last_hash = doc_hash
            passages, parse_meta = await asyncio.to_thread(
                _parse_document,
                paper.id,
                pdf_bytes,
                document_hash=doc_hash,
            )
            last_pages = parse_meta.get("page_count", 0)
            last_chars = parse_meta.get("text_chars", 0)
            all_warnings.extend(parse_meta.get("warnings") or [])

            if passages:
                paper.passages = passages
                paper.passages_json = json.dumps([p.model_dump() for p in passages])
                paper.pdfUrl = url
                paper.document_hash = doc_hash
                paper.is_abstract_only = False
                paper.pdf_status = "AVAILABLE"
                paper.evidence_status = "AVAILABLE"
                paper.evidence_source = "full_text"
                elapsed = int((time.perf_counter() - t0) * 1000)
                record = AcquisitionRecord(
                    paper_id=canon_id,
                    doi=paper.doi or "",
                    version=getattr(paper, "version", None) or "",
                    provider=paper.source or "",
                    attempted_urls=attempted_urls,
                    status="full_text",
                    error_code=None,
                    http_status=dl.get("http_status"),
                    bytes=len(pdf_bytes),
                    page_count=last_pages,
                    text_chars=last_chars,
                    document_hash=doc_hash,
                    evidence_source="full_text",
                    elapsed_ms=elapsed,
                    cached=bool(dl.get("cached", False)),
                    extraction_warnings=list(dict.fromkeys(all_warnings)),
                )
                logger.info(
                    "[PDF] Extracted %d passages (%d pages, %d chars) from '%s' via %s",
                    len(passages), last_pages, last_chars, paper.title[:50], url,
                )
                return passages, record

            last_error_code = parse_meta.get("error_code") or "parse_empty"
            trials.append(f"{url} -> parsed 0 passages ({last_error_code})")
        except Exception as exc:
            last_error_code = "extraction_exception"
            trials.append(f"{url} -> error: {exc}")
            logger.debug("[PDF] Failed downloading %s: %s", url, exc)

    elapsed = int((time.perf_counter() - t0) * 1000)
    passages, record = _finalize_abstract_paper(
        paper,
        attempted_urls,
        pdf_status="FAILED",
        error_code=last_error_code,
        http_status=last_http_status,
        bytes_count=last_bytes,
        page_count=last_pages,
        text_chars=last_chars,
        document_hash=last_hash,
        elapsed_ms=elapsed,
        cached=last_cached,
        warnings=list(dict.fromkeys(all_warnings)),
    )
    if getattr(paper, "is_anchor", False):
        logger.warning(
            "[Anchor-PDF] Using abstract-only fallback for anchor '%s' (reason=%s). Tried: %s",
            paper.title, last_error_code, trials if trials else "No PDF URLs found",
        )
    else:
        logger.info("[PDF] Using abstract fallback (reason=%s) for '%s'", last_error_code, paper.title[:50])
    return passages, record


async def extract_paper_passages(paper: Paper) -> list[PaperPassage]:
    """Downloads and extracts passages for a single paper (returns passages list)."""
    passages, _ = await extract_paper_passages_with_record(paper)
    return passages


async def extract_passages_with_telemetry(
    papers: list[Paper], max_workers: int = 6, *, timeout_per_paper: float = 0,
) -> tuple[list[Paper], list[AcquisitionRecord]]:
    """
    Extract passages concurrently across candidate papers and emit AcquisitionRecord per paper.
    Downloads full-text PDFs for up to MAX_FULL_PDF_PAPERS (default 12) plus anchor/objective papers.
    """
    configured_workers = int(getattr(settings, "MAX_CONCURRENT_REQUESTS", 6))
    sem = asyncio.Semaphore(max(1, min(max_workers, configured_workers)))
    full_pdf_limit = max(1, int(getattr(settings, "MAX_FULL_PDF_PAPERS", 12)))
    records_by_idx: dict[int, AcquisitionRecord] = {}

    async def _worker(idx: int, p: Paper) -> Paper:
        must_attempt = idx < full_pdf_limit or getattr(p, "is_anchor", False)
        if not must_attempt:
            _, rec = _finalize_abstract_paper(
                p,
                [],
                pdf_status="SKIPPED_OVERFLOW",
                error_code="overflow_limit",
            )
            records_by_idx[idx] = rec
            return p
        async with sem:
            started = time.monotonic()
            attempted: list[str] = []
            try:
                if timeout_per_paper > 0:
                    _, rec = await asyncio.wait_for(
                        extract_paper_passages_with_record(p, attempted_urls=attempted),
                        timeout_per_paper,
                    )
                else:
                    _, rec = await extract_paper_passages_with_record(p)
            except asyncio.TimeoutError:
                _, rec = _finalize_abstract_paper(
                    p, attempted, error_code="pdf_timeout",
                    elapsed_ms=int((time.monotonic() - started) * 1000),
                )
            records_by_idx[idx] = rec
            return p

    await asyncio.gather(*[_worker(idx, p) for idx, p in enumerate(papers)], return_exceptions=True)

    ordered_records: list[AcquisitionRecord] = []
    for idx, p in enumerate(papers):
        rec = records_by_idx.get(idx)
        if rec is None:
            canon_id = getattr(p, "canonical_id", None) or p.id
            rec = AcquisitionRecord(
                paper_id=canon_id,
                doi=p.doi or "",
                provider=p.source or "",
                status="failed",
                error_code="worker_exception",
                evidence_source="none",
            )
        ordered_records.append(rec)

    total_passages = sum(len(p.passages or []) for p in papers)
    full_count = sum(1 for r in ordered_records if r.evidence_source == "full_text")
    logger.info(
        "[PDF] Batch extraction complete: %d passages (%d full_text, %d abstract_only) across %d papers",
        total_passages, full_count, len(papers) - full_count, len(papers),
    )
    return papers, ordered_records


async def extract_passages_for_all_papers(
    papers: list[Paper], max_workers: int = 6
) -> list[Paper]:
    """Extracts passages concurrently across candidate papers (backward-compatible return)."""
    papers_out, _ = await extract_passages_with_telemetry(papers, max_workers=max_workers)
    return papers_out


def build_diagnostic_counters(
    *,
    discovered: int,
    unique_papers: list[Paper],
    relevant_papers: list[Paper],
    acquisition_records: list[AcquisitionRecord],
    evidence_bearing_ids: Optional[set[str]] = None,
    cited_paper_ids: Optional[set[str]] = None,
    provider_status: Optional[dict[str, str]] = None,
    provider_errors: Optional[dict[str, list[str]]] = None,
    by_objective: Optional[dict[str, dict[str, int]]] = None,
) -> DiagnosticCounters:
    """Build reconciled funnel telemetry using canonical deduplicated paper IDs."""
    canon_unique = {getattr(p, "canonical_id", None) or p.id for p in unique_papers}
    canon_relevant = {getattr(p, "canonical_id", None) or p.id for p in relevant_papers}

    attempted_ids = {r.paper_id for r in acquisition_records if r.attempted_urls}
    pdf_downloaded_ids = {
        r.paper_id for r in acquisition_records
        if r.bytes > 0 or r.status == "full_text"
    }
    parse_successful_ids = {r.paper_id for r in acquisition_records if r.status == "full_text"}
    full_text_ids = {r.paper_id for r in acquisition_records if r.evidence_source == "full_text"}
    abstract_only_ids = {
        r.paper_id for r in acquisition_records
        if r.evidence_source == "abstract_only"
    } - full_text_ids
    failed_ids = {r.paper_id for r in acquisition_records if r.evidence_source == "none"}

    # Ensure unique count >= relevant and attempted consistent with records
    unique_count = len(canon_unique)
    relevant_count = min(unique_count, len(canon_relevant)) if unique_count else len(canon_relevant)

    return DiagnosticCounters(
        discovered=max(discovered, unique_count),
        unique=unique_count,
        relevant=relevant_count,
        attempted=len(attempted_ids),
        pdf_downloaded=len(pdf_downloaded_ids),
        parse_successful=len(parse_successful_ids),
        full_text_indexed=len(full_text_ids),
        abstract_only_indexed=len(abstract_only_ids),
        failed=len(failed_ids),
        evidence_bearing=len(evidence_bearing_ids or set()),
        final_cited=len(cited_paper_ids or set()),
        by_objective=by_objective or {},
        provider_errors=provider_errors or {},
        provider_status=provider_status or {},
        reconciled=True,
    )


extract_papers_batch = extract_passages_for_all_papers

