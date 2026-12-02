"""
NLI Claim Verification Service — PyTorch & DeBERTa
==================================================
Uses MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli to verify whether
a source passage (premise) entails, contradicts, or is neutral toward
each atomic claim (hypothesis).

Uses AutoTokenizer & AutoModelForSequenceClassification directly to:
1. Avoid Windows Application Control / sklearn Cython DLL blocks.
2. Run on CUDA with batching for high throughput.
3. Enforce strict thresholds per Phase 5.6 of the architecture plan.
"""

from __future__ import annotations

import logging
import re
import uuid
from typing import Any, Optional, List, Tuple

try:
    import torch
    if not hasattr(torch, "accelerator"):
        class _DummyAccelerator:
            @staticmethod
            def current_accelerator():
                return None
        torch.accelerator = _DummyAccelerator()
except ImportError:
    torch = None  # type: ignore[assignment]

try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
except ImportError:
    AutoTokenizer = None  # type: ignore[assignment]
    AutoModelForSequenceClassification = None  # type: ignore[assignment]

from ..models.schemas import AtomicClaimVerification, CitationStatus, EntailmentVerdict
from ..config import offline_evaluation, settings
from .text_utils import literal_report_quote, split_into_sentences, without_literal_quote

logger = logging.getLogger(__name__)

_tokenizer = None
_model = None
_device = None

# Typical id2label for DeBERTa NLI: {0: 'contradiction', 1: 'entailment', 2: 'neutral'}


def get_nli_components():
    """Lazy-load the tokenizer and sequence classification model on CUDA/CPU."""
    global _tokenizer, _model, _device
    if _model is None or _tokenizer is None:
        model_name = settings.NLI_MODEL or "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
        logger.info("[NLI] Loading model and tokenizer: %s", model_name)
        _tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=offline_evaluation.get())
        _model = AutoModelForSequenceClassification.from_pretrained(model_name, local_files_only=offline_evaluation.get())
        
        target_device = settings.NLI_DEVICE if hasattr(settings, "NLI_DEVICE") else "cuda"
        if target_device == "cuda" and torch.cuda.is_available():
            _device = torch.device("cuda:0")
            logger.info("[NLI] Model loaded on CUDA:0")
        else:
            _device = torch.device("cpu")
            logger.info("[NLI] Model loaded on CPU")
            
        _model.to(_device)
        _model.eval()
    return _tokenizer, _model, _device


# ─── NLI Model Inference ──────────────────────────────────────────────────────

# ─── NLI Label Resolution, Thresholds & Deterministic Numerical Verifier ─────

_KNOWN_DATASETS_RE = re.compile(
    r"\b(GSM8K|HotpotQA|TriviaQA|FEVER|SVAMP|StrategyQA|SQuAD|MMLU|HumanEval|MBPP|"
    r"ImageNet|COCO|GLUE|SuperGLUE|WMT\d*|AlpacaEval|MT-Bench|TruthfulQA|ASDiv|ALFWorld|WebShop|(?-i:MATH|AQuA))\b",
    re.IGNORECASE,
)
_NUMERIC_UNIT_RE = re.compile(
    r"(?<!\w)(\d+(?:\.\d+)?)\s*(%|percent|pct|ms|s|sec|seconds|x|times|gb|mb|kb|tb|b|m|k|tokens|layers|epochs|shots)?(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_INCREASE_WORDS = {"increase", "increases", "increased", "higher", "outperform", "outperforms", "outperformed", "improve", "improves", "improved", "gain", "gains", "faster", "beats", "beat", "exceeds", "exceeded"}
_DECREASE_WORDS = {"decrease", "decreases", "decreased", "lower", "worse", "underperform", "underperforms", "degrade", "degrades", "slower", "drops", "dropped", "reduce", "reduces", "reduced"}
_METRIC_RE = re.compile(r"\b(accuracy|exact\s+match|F1|BLEU|ROUGE|latency|throughput|perplexity|loss|speedup|success\s+rate|pass@\d+)\b", re.IGNORECASE)
_NUMERIC_REFERENCE_RE = re.compile(r"\b(?:fig(?:ure)?s?|tables?|sections?|appendix|equations?|listings?)\s*\d+(?:\.\d+)*[a-z]?\b", re.IGNORECASE)


def _measurement_text(text: str) -> str:
    return _NUMERIC_REFERENCE_RE.sub("", re.sub(r"\[\d+(?:[\s,–-]+\d+)*\]", "", text or ""))


def _contextual_measurements(text: str) -> list[tuple[list[tuple[str, str]], set[str], set[str], set[str], str]]:
    measurements = []
    for sentence in split_into_sentences(text):
        for clause in re.split(r"[;]|(?:,\s*)?\b(?:while|whereas)\b|\band\s+(?=\d+(?:\.\d+)?\s*%)", sentence, flags=re.IGNORECASE):
            values = [(m[1], _normalize_unit(m[2])) for m in _NUMERIC_UNIT_RE.finditer(clause) if m[2]]
            metrics = {name.casefold() for name in _METRIC_RE.findall(clause)}
            datasets = {name.casefold() for name in _KNOWN_DATASETS_RE.findall(clause)}
            qualifiers = set(re.findall(r"\b(?:within|absolute|relative|percentage points?)\b", clause.casefold()))
            comparison = re.search(r"\b(?:compared (?:with|to)|relative to|over)\s+([^,.;()]+)", clause, re.IGNORECASE)
            baseline = " ".join(comparison[1].casefold().split()) if comparison else ""
            if values:
                measurements.append((values, metrics, datasets, qualifiers, baseline))
    return measurements


def resolve_nli_label_map(id2label_raw: dict[Any, Any]) -> dict[str, int]:
    """Validate and map model.config.id2label dynamically to entailment/contradiction/neutral."""
    mapping: dict[str, int] = {}
    for raw_idx, raw_label in (id2label_raw or {}).items():
        idx = int(raw_idx)
        name = str(raw_label).strip().lower()
        if "entail" in name:
            mapping["entailment"] = idx
        elif "contradict" in name:
            mapping["contradiction"] = idx
        elif "neutral" in name:
            mapping["neutral"] = idx
    if "entailment" not in mapping or "contradiction" not in mapping:
        raise ValueError(
            f"Unsupported NLI model id2label mapping {id2label_raw!r}; expected entailment and contradiction labels."
        )
    if "neutral" not in mapping and len(id2label_raw or {}) == 3:
        used = {mapping["entailment"], mapping["contradiction"]}
        for raw_idx in id2label_raw:
            if int(raw_idx) not in used:
                mapping["neutral"] = int(raw_idx)
                break
    return mapping


def _get_calibrated_thresholds() -> tuple[float, float, float]:
    fn = getattr(settings, "get_nli_thresholds", None)
    if callable(fn):
        try:
            vals = fn()
            if isinstance(vals, dict):
                return (
                    float(vals.get("entailment", 0.80)),
                    float(vals.get("contradiction", 0.70)),
                    float(vals.get("partial", 0.50)),
                )
            if isinstance(vals, (tuple, list)) and len(vals) == 3:
                return float(vals[0]), float(vals[1]), float(vals[2])
        except Exception:
            pass
    return 0.80, 0.70, 0.50


def _normalize_unit(u: Optional[str]) -> str:
    if not u:
        return ""
    ul = u.lower().strip()
    if ul in {"%", "percent", "pct"}:
        return "%"
    if ul in {"s", "sec", "seconds"}:
        return "s"
    if ul in {"x", "times"}:
        return "x"
    return ul


def check_numerical_assertion(claim_text: str, premise_text: str) -> tuple[str, list[str]]:
    """
    Deterministically check numbers, units, datasets/benchmarks, and comparative polarity
    of `claim_text` against `premise_text`.
    Returns (status, reasons) where status is 'passed' | 'failed' | 'not_applicable'.
    """
    claim_text = _measurement_text(claim_text)
    premise_text = _measurement_text(premise_text)
    claim_nums = [
        (m.group(1), _normalize_unit(m.group(2)))
        for m in _NUMERIC_UNIT_RE.finditer(claim_text or "")
    ]
    # Filter out bare 4-digit publication years like (2023) when checking metric numbers unless paired with unit
    metric_claim_nums = [
        (val, unit)
        for val, unit in claim_nums
        if unit or not (len(val) == 4 and val.isdigit() and 1900 <= int(val) <= 2100)
    ]
    premise_nums = [
        (m.group(1), _normalize_unit(m.group(2)))
        for m in _NUMERIC_UNIT_RE.finditer(premise_text or "")
    ]

    claim_datasets = {d.lower() for d in _KNOWN_DATASETS_RE.findall(claim_text or "")}
    premise_datasets = {d.lower() for d in _KNOWN_DATASETS_RE.findall(premise_text or "")}

    c_toks = set(re.findall(r"[a-z]+", (claim_text or "").lower()))
    p_toks = set(re.findall(r"[a-z]+", (premise_text or "").lower()))
    has_polarity = bool((c_toks & (_INCREASE_WORDS | _DECREASE_WORDS)) and (p_toks & (_INCREASE_WORDS | _DECREASE_WORDS)))

    if not metric_claim_nums and not claim_datasets and not has_polarity:
        return "not_applicable", []

    reasons: list[str] = []

    # 1. Numeric + unit verification
    premise_units = {u for _, u in premise_nums if u}
    for c_val, c_unit in metric_claim_nums:
        try:
            c_f = float(c_val)
        except ValueError:
            continue
        matched = False
        unit_conflict = False
        for p_val, p_unit in premise_nums:
            try:
                p_f = float(p_val)
            except ValueError:
                continue
            if abs(c_f - p_f) <= 1e-4 or (c_unit == "%" and p_unit == "" and abs((c_f / 100.0) - p_f) <= 1e-4):
                if c_unit and c_unit != p_unit and not (c_unit == "%" and not p_unit and abs(c_f / 100.0 - p_f) <= 1e-4):
                    unit_conflict = True
                else:
                    matched = True
                    break
        if not matched:
            if unit_conflict:
                reasons.append(f"unit conflict for value {c_val}{c_unit}")
            elif c_unit and c_unit in premise_units:
                reasons.append(f"numeric conflict: {c_val}{c_unit} differs from premise {c_unit} value")
            else:
                reasons.append(f"numeric attribute {c_val}{c_unit} not stated in source passage")

    # 2. Dataset / benchmark verification
    for ds in sorted(claim_datasets):
        if ds not in premise_datasets:
            if premise_datasets:
                reasons.append(f"benchmark conflict: '{ds}' differs from premise dataset(s) {sorted(premise_datasets)}")
            else:
                reasons.append(f"benchmark/dataset '{ds}' not grounded in source passage")

    # 3. Directional polarity conflict
    c_inc = bool(c_toks & _INCREASE_WORDS)
    c_dec = bool(c_toks & _DECREASE_WORDS)
    p_inc = bool(p_toks & _INCREASE_WORDS)
    p_dec = bool(p_toks & _DECREASE_WORDS)
    if (c_inc and not c_dec and p_dec and not p_inc) or (c_dec and not c_inc and p_inc and not p_dec):
        reasons.append("directional comparison polarity conflicts with source passage")

    if not reasons:
        contexts = _contextual_measurements(premise_text)
        for values, metrics, datasets, qualifiers, baseline in _contextual_measurements(claim_text):
            if not (metrics or datasets or qualifiers or baseline):
                continue
            if not any(
                metrics <= source_metrics and datasets <= source_datasets and qualifiers == source_qualifiers
                and (not baseline or baseline == source_baseline)
                and all(value in source_values for value in values)
                and (len(values) == 1 or [value for value in source_values if value in values] == values)
                for source_values, source_metrics, source_datasets, source_qualifiers, source_baseline in contexts
            ):
                reasons.append("Numeric value and its metric, benchmark, or comparison context do not match a source clause.")
                break

    if reasons:
        return "failed", reasons
    return "passed", []


def check_author_attribution(claim_text: str, premise_text: str) -> Optional[str]:
    """Flag explicit '<Author> et al.' mismatch when premise attributes work to a different author."""
    claim_auths = {m.lower() for m in re.findall(r"\b([A-Z][a-zA-Z\-]+)\s+et\s+al\.?", claim_text or "")}
    prem_auths = {m.lower() for m in re.findall(r"\b([A-Z][a-zA-Z\-]+)\s+et\s+al\.?", premise_text or "")}
    if claim_auths and prem_auths and not (claim_auths & prem_auths):
        return f"author attribution conflict: claim cites {sorted(claim_auths)} vs premise {sorted(prem_auths)}"
    return None


def extract_benchmark_names(text: str) -> list[str]:
    """Return the benchmark names present in the cited text, in source order."""
    return list({match.lower(): match for match in _KNOWN_DATASETS_RE.findall(text or "")}.values())


def extract_structured_evidence_fields(text: str) -> dict[str, Optional[str]]:
    """Extract quantitative metric/value/unit/dataset heuristics cleanly from a sentence."""
    cleaned = _measurement_text(text)
    datasets = extract_benchmark_names(text)
    metric_match = _METRIC_RE.search(cleaned)
    values = list(_NUMERIC_UNIT_RE.finditer(cleaned))
    m_num = next((match for match in values if match[2]), None) or next(
        (match for match in values if not (match[1].isdigit() and 1900 <= int(match[1]) <= 2100)), None,
    )
    dir_match = re.search(
        r"\b(outperform\w*|improv\w*|increas\w*|reduc\w*|lower\w*|higher|faster|slower)\b",
        text or "",
        re.IGNORECASE,
    )
    val_str = None
    unit_str = None
    if m_num:
        cand_v = m_num.group(1)
        cand_u = m_num.group(2)
        if cand_u or (metric_match and not (len(cand_v) == 4 and cand_v.isdigit() and 1900 <= int(cand_v) <= 2100)):
            val_str = cand_v
            unit_str = _normalize_unit(cand_u) if cand_u else None
    return {
        "metric_name": metric_match.group(1) if metric_match else None,
        "value": val_str,
        "unit": unit_str,
        "dataset": datasets[0] if datasets else None,
        "direction": dir_match.group(1).lower() if dir_match else None,
    }


def _evaluate_batch_pairs(pairs: List[Tuple[str, str]]) -> List[Tuple[EntailmentVerdict, float, str]]:
    """
    Run NLI inference on a list of (premise, hypothesis) pairs in batches.
    Returns (verdict, confidence, reasoning) using model-validated id2label and calibrated thresholds.
    """
    if not pairs:
        return []

    tokenizer, model, device = get_nli_components()
    label_map = resolve_nli_label_map(getattr(model.config, "id2label", {}))
    entail_thresh, contra_thresh, partial_thresh = _get_calibrated_thresholds()

    batch_size = 16
    results = []

    for i in range(0, len(pairs), batch_size):
        batch = pairs[i:i + batch_size]
        premises = [p[0] for p in batch]
        hypotheses = [p[1] for p in batch]

        inputs = tokenizer(
            premises,
            hypotheses,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).cpu()

        for j in range(len(batch)):
            row_probs = probs[j]
            entail_prob = float(row_probs[label_map["entailment"]])
            contra_prob = float(row_probs[label_map["contradiction"]])
            neutral_prob = float(row_probs[label_map["neutral"]]) if "neutral" in label_map else max(0.0, 1.0 - entail_prob - contra_prob)

            if contra_prob >= contra_thresh:
                verdict = EntailmentVerdict.CONTRADICTS
                confidence = contra_prob
                reasoning = (
                    f"Contradiction detected: The source passage conflicts with this claim "
                    f"(contradiction {contra_prob:.1%})."
                )
            elif entail_prob >= entail_thresh:
                verdict = EntailmentVerdict.ENTAILS
                confidence = entail_prob
                reasoning = (
                    f"Fully entailed: The source passage directly supports this claim "
                    f"with high confidence (entailment {entail_prob:.1%})."
                )
            elif entail_prob >= partial_thresh:
                verdict = EntailmentVerdict.NEUTRAL
                confidence = entail_prob
                reasoning = (
                    f"Partially supported: The passage aligns with the assertion but lacks complete "
                    f"entailing evidence (entailment {entail_prob:.1%}, neutral {neutral_prob:.1%})."
                )
            else:
                verdict = EntailmentVerdict.NEUTRAL
                confidence = max(neutral_prob, entail_prob)
                reasoning = (
                    f"Unsupported: Insufficient evidence in passage to confirm assertion "
                    f"(neutral {neutral_prob:.1%}, entailment {entail_prob:.1%})."
                )

            results.append((verdict, round(confidence, 3), reasoning))

    import gc
    gc.collect()
    return results


def verify_claim_against_premise(claim_text: str, premise_text: str) -> dict[str, Any]:
    """Verify a single claim against a premise using NLI + deterministic numerical/author checks."""
    num_status, num_reasons = check_numerical_assertion(claim_text, premise_text)
    auth_err = check_author_attribution(claim_text, premise_text)
    if auth_err:
        num_status = "failed"
        num_reasons = list(num_reasons) + [auth_err]
    entail_thresh, _, partial_thresh = _get_calibrated_thresholds()
    model_used = True
    try:
        verdict, conf, reasoning = _evaluate_batch_pairs([(premise_text, claim_text)])[0]
    except Exception as exc:
        model_used = False
        logger.debug("[NLI] Model unavailable in verify_claim_against_premise (%s)", exc)
        verdict, conf, reasoning = _heuristic_entailment(premise_text, claim_text, premise_text)

    nli_label = verdict.value.lower() if hasattr(verdict, "value") else str(verdict).lower()
    if num_status == "failed":
        has_conflict = any("conflict" in r for r in num_reasons)
        final_verdict = "contradicted" if (nli_label == "contradicts" or has_conflict) else "unsupported"
        reasoning = f"{reasoning} Audit failed: {'; '.join(num_reasons)}."
    elif verdict == EntailmentVerdict.CONTRADICTS:
        final_verdict = "contradicted"
    elif verdict == EntailmentVerdict.ENTAILS and conf >= entail_thresh:
        final_verdict = "verified"
    elif conf >= partial_thresh and verdict != EntailmentVerdict.CONTRADICTS:
        final_verdict = "partially_supported"
    else:
        final_verdict = "unsupported"

    return {
        "nli_label": nli_label,
        "entailment_score": conf,
        "numerical_check": num_status,
        "numerical_reasons": num_reasons,
        "verdict": final_verdict,
        "reasoning": reasoning,
        "model_used": model_used,
    }


def _heuristic_entailment(
    premise: str,
    claim: str,
    matched_sentence: str,
) -> tuple[EntailmentVerdict, float, str]:
    """
    Directional heuristic fallback used only if NLI model fails to load.
    CRITICAL RULE (Phase 5.6): Must return NEUTRAL by default, NEVER ENTAILS.
    """
    p_lower = premise.lower()
    c_lower = claim.lower()
    s_lower = matched_sentence.lower()

    nums_in_claim = re.findall(r"\b\d+(?:,\d+)*(?:\.\d+)?(?:x|%|gb|mb|fps|bits?)?\b", c_lower)
    p_lower_clean = p_lower.replace(",", "")
    nums_supported = all(n.replace(",", "") in p_lower_clean for n in nums_in_claim)

    is_claim_pos = bool(re.search(r"\b(improves|increases|speedup|accelerates|higher|outperforms)\b", c_lower))
    is_claim_neg = bool(re.search(r"\b(reduces|decreases|diminishes|degrades|lower)\b", c_lower))
    is_prem_neg  = bool(re.search(r"\b(diminish|plateau|degrade|limit|loss)\b", s_lower))
    is_prem_pos  = bool(re.search(r"\b(improve|increase|speedup|superior|outperform)\b", s_lower))

    if (is_claim_pos and is_prem_neg and not is_prem_pos) or (is_claim_neg and is_prem_pos and not is_prem_neg):
        return EntailmentVerdict.CONTRADICTS, 0.75, "Contradiction indicated by directional keyword conflict."
    
    if nums_in_claim and not nums_supported:
        return EntailmentVerdict.NEUTRAL, 0.60, (
            f"Neutral: numbers ({', '.join(nums_in_claim)}) not confirmed verbatim in passage."
        )

    # Always return NEUTRAL on heuristic fallback to prevent false positives (never ENTAILS)
    return EntailmentVerdict.NEUTRAL, 0.50, "Neutral: heuristic fallback cannot guarantee full entailment."


def verify_atomic_claim(
    premise: str,
    atomic_claim: str,
    matched_sentence: str = "",
) -> AtomicClaimVerification:
    """Verify one atomic claim against a passage."""
    try:
        res = _evaluate_batch_pairs([(premise, atomic_claim)])
        verdict, confidence, reasoning = res[0]
    except Exception as exc:
        logger.warning("[NLI] Model inference failed, falling back to heuristic: %s", exc)
        verdict, confidence, reasoning = _heuristic_entailment(premise, atomic_claim, matched_sentence or premise)

    return AtomicClaimVerification(
        id=f"atomic-{uuid.uuid4().hex[:8]}",
        atomicClaim=atomic_claim,
        matchedSentence=matched_sentence or premise[:120],
        verdict=verdict,
        confidence=confidence,
        reasoning=reasoning,
    )


def verify_claims_batch(
    pairs: list[tuple[str, str, str]],  # (premise, atomic_claim, matched_sentence)
) -> list[AtomicClaimVerification]:
    """Verify multiple (premise, claim, sentence) triples efficiently."""
    if not pairs:
        return []

    try:
        eval_pairs = [(p[0], p[1]) for p in pairs]
        results = _evaluate_batch_pairs(eval_pairs)
        
        verifications = []
        for i, (verdict, confidence, reasoning) in enumerate(results):
            premise, claim, matched = pairs[i]
            verifications.append(
                AtomicClaimVerification(
                    id=f"atomic-{uuid.uuid4().hex[:8]}",
                    atomicClaim=claim,
                    matchedSentence=matched or premise[:120],
                    verdict=verdict,
                    confidence=confidence,
                    reasoning=reasoning,
                )
            )
        return verifications
    except Exception as exc:
        logger.warning("[NLI] Batch inference failed, falling back to individual heuristic: %s", exc)
        verifications = []
        for premise, claim, matched in pairs:
            verdict, confidence, reasoning = _heuristic_entailment(premise, claim, matched)
            verifications.append(
                AtomicClaimVerification(
                    id=f"atomic-{uuid.uuid4().hex[:8]}",
                    atomicClaim=claim,
                    matchedSentence=matched or premise[:120],
                    verdict=verdict,
                    confidence=confidence,
                    reasoning=reasoning,
                )
            )
        return verifications


# ─── Step 6B: Answer-Level NLI Verification ───────────────────────────────────

def _extract_premise_for_citation(cit: Any) -> str:
    """Extract cited claim sentence plus one neighboring sentence on each side from source passage."""
    passage = getattr(cit, "passage", "") or ""
    if not passage:
        return getattr(cit, "claim", "") or getattr(cit, "highlightSentence", "") or ""

    sents = split_into_sentences(passage)
    if not sents:
        return passage

    target = (getattr(cit, "highlightSentence", "") or getattr(cit, "claim", "") or "").strip().lower()
    best_idx = 0
    best_overlap = -1
    target_words = set(re.findall(r"\w+", target))

    for idx, s in enumerate(sents):
        s_words = set(re.findall(r"\w+", s.lower()))
        overlap = len(target_words & s_words)
        if overlap > best_overlap:
            best_overlap = overlap
            best_idx = idx

    start_idx = max(0, best_idx - 1)
    end_idx = min(len(sents), best_idx + 2)
    return " ".join(sents[start_idx:end_idx])


def matches_report_quote(quote: str, citation: Any) -> bool:
    normalized = " ".join(quote.split())
    expected = " ".join((getattr(citation, "highlightSentence", "") or getattr(citation, "claim", "")).split())
    passage = " ".join((getattr(citation, "passage", "") or "").split())
    return bool(normalized and normalized == expected and normalized in passage)


def verify_answer_sentences(
    answer_text: str,
    citations: list[Any],
    anchor_paper: Optional[Any] = None,
    first_sentence: Optional[str] = None,
) -> tuple[str, Optional[float], list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Step 6B Answer-level NLI:
    - First sentence (title, authors, year) is marked type=metadata, not run through NLI,
      and not counted in the integrity denominator.
    - Evaluates substantive claim sentences against cited passage premises + numerical check.
    - Integrity = verified claim sentences / eligible claim sentences (None/N/A if 0 eligible).
    - Returns (verified_answer_text, integrity_ratio, verified_details, removed_details).
    """
    if not answer_text or not answer_text.strip():
        if first_sentence:
            return first_sentence, None, [{"sentence": first_sentence, "type": "metadata", "status": "retained"}], []
        return "", None, [], []

    badge_cites: dict[int, list[Any]] = {}
    for c in citations:
        b_num = getattr(c, "badgeNumber", 0)
        badge_cites.setdefault(b_num, []).append(c)

    raw_sentences = split_into_sentences(answer_text)
    if not raw_sentences:
        if first_sentence:
            return first_sentence, None, [{"sentence": first_sentence, "type": "metadata", "status": "retained"}], []
        return "", None, [], []

    # Step 2a: Identify the first sentence (title, authors, year)
    metadata_sentence = None
    if first_sentence:
        if raw_sentences and raw_sentences[0].strip() == first_sentence.strip():
            metadata_sentence = raw_sentences.pop(0)
        elif raw_sentences and any(q in raw_sentences[0].lower() for q in ("research coverage is insufficient", "research coverage is currently limited")):
            # Answer starts with a dedicated research coverage statement; do not overwrite or prepend
            metadata_sentence = None
        else:
            metadata_sentence = first_sentence.strip()
    elif raw_sentences:
        first = raw_sentences[0]
        # Detect if first sentence is introductory metadata without citations
        if not re.search(r"\[\d+\]", first) and any(
            kw in first.lower() for kw in ("introduced by", "proposed by", "was introduced", "introduced the", "introduces the", "no definitive foundational")
        ):
            metadata_sentence = raw_sentences.pop(0)

    def _is_qualification_sentence(s: str) -> bool:
        low = s.lower().strip()
        kw = (
            "research coverage is currently limited",
            "research coverage is insufficient",
            "insufficient verified evidence",
            "only one relevant paper with usable evidence",
            "only 1 relevant paper",
            "relevant paper(s) with usable evidence",
            "no definitive foundational",
            "foundational anchor paper: not identified",
            "anchor confidence: none",
        )
        return any(k in low for k in kw)

    # Separate substantive claim sentences from scope/qualification statements
    claim_sentences = []
    qualification_sentences = []
    for s in raw_sentences:
        if not re.search(r"\[\d+\]", s) and _is_qualification_sentence(s):
            qualification_sentences.append(s)
        else:
            claim_sentences.append(s)

    cal_entail, _, _ = _get_calibrated_thresholds()
    explicit_thresh = getattr(settings, "NLI_ENTAIL_THRESHOLD", None)
    threshold = float(explicit_thresh) if (explicit_thresh is not None and explicit_thresh != 0.80) else cal_entail
    pairs_to_eval: list[tuple[str, str, str, list[int]]] = []
    directly_supported: dict[str, str] = {}

    for sent in claim_sentences:
        literal = literal_report_quote(sent)
        badges = [int(m) for m in re.findall(r"\[(\d+)\]", without_literal_quote(sent))]
        clean_hypothesis = literal or re.sub(r"\[\d+(?:,\s*\d+)*\]", "", sent).strip()
        if badges and all(b in badge_cites for b in badges):
            # Instead of concatenating ALL citations sharing badge [b] (which exceeds 512 tokens
            # when 6-8 claims come from Paper [1] and truncates later passages), select the single
            # best-matching citation premise per badge based on token overlap with clean_hypothesis.
            h_tokens = set(re.findall(r"[a-z0-9]+", clean_hypothesis.lower()))
            premise_parts = []
            for b in badges:
                c_list = badge_cites.get(b, [])
                if not c_list:
                    continue
                ranked_c = sorted(
                    c_list,
                    key=lambda c: len(
                        h_tokens & set(re.findall(r"[a-z0-9]+", f"{getattr(c, 'claim', '')} {getattr(c, 'passage', '')}".lower()))
                    ),
                    reverse=True,
                )
                for bc in ranked_c[:2]:
                    premise_parts.append(_extract_premise_for_citation(bc))
            premise_text = " ".join(premise_parts) if premise_parts else ""
            if literal:
                if all(any(matches_report_quote(literal, c) for c in badge_cites[b]) for b in badges):
                    directly_supported[sent] = "literal_quote"
                else:
                    premise_text = ""
            else:
                normalized = " ".join(clean_hypothesis.casefold().split()).rstrip(". ")
                if all(any(
                    getattr(c, "support_type", None) != "quote"
                    and " ".join(c.claim.casefold().split()).rstrip(". ") == normalized
                    for c in badge_cites[b]
                ) for b in badges):
                    directly_supported[sent] = "verified_claim"
        else:
            premise_text = ""

        pairs_to_eval.append((premise_text, clean_hypothesis, sent, badges))

    verified_claim_sentences: list[str] = []
    verified_details: list[dict[str, Any]] = []
    removed_details: list[dict[str, Any]] = []

    if metadata_sentence:
        verified_details.append({
            "sentence": metadata_sentence,
            "type": "metadata",
            "status": "retained",
        })

    for q_sent in qualification_sentences:
        verified_details.append({
            "sentence": q_sent,
            "type": "qualification",
            "status": "retained",
        })

    # Evaluate all valid (premise, hypothesis) pairs in a single batch forward pass
    valid_items = [item for item in pairs_to_eval if item[0]]
    invalid_items = [item for item in pairs_to_eval if not item[0]]

    for _, _, original_sent, _ in invalid_items:
        removed_details.append({
            "sentence": original_sent,
            "type": "claim",
            "reason": "Missing supporting citation badges or ground-truth premise",
            "entailment_score": 0.0,
            "verdict": "UNSUPPORTED",
        })
        logger.info("[NLI-Answer] Removed uncited/unsupported claim sentence: '%s'", original_sent[:80])

    if valid_items:
        batch_results: list[tuple[EntailmentVerdict, float, str]] = [None] * len(valid_items)  # type: ignore[list-item]
        neural_indices: list[int] = []
        neural_pairs: list[tuple[str, str]] = []

        for idx_item, (premise, hypothesis, original_sent, _) in enumerate(valid_items):
            num_status, num_reasons = check_numerical_assertion(hypothesis, premise)
            if num_status == "failed":
                batch_results[idx_item] = (
                    EntailmentVerdict.CONTRADICTS,
                    0.0,
                    f"Numerical/benchmark check failed: {'; '.join(num_reasons)}",
                )
                continue
            if original_sent in directly_supported:
                batch_results[idx_item] = (EntailmentVerdict.ENTAILS, 1.0, "Exact match to source quotation or a verified input claim.")
            else:
                neural_indices.append(idx_item)
                neural_pairs.append((premise, hypothesis))

        if neural_pairs:
            try:
                neural_res = _evaluate_batch_pairs(neural_pairs)
            except Exception as exc:
                logger.warning("[NLI-Answer] Batch inference failed for paraphrases: %s", exc)
                neural_res = [_heuristic_entailment(p, h, p) for p, h in neural_pairs]
            for idx_item, res_item in zip(neural_indices, neural_res):
                batch_results[idx_item] = res_item

        for (premise, hypothesis, original_sent, badges), (verdict, confidence, reasoning) in zip(valid_items, batch_results):
            num_status, num_reasons = check_numerical_assertion(hypothesis, premise)
            if num_status != "failed" and verdict == EntailmentVerdict.ENTAILS and confidence >= threshold:
                basis = directly_supported.get(original_sent, "semantic")
                verified_claim_sentences.append(original_sent)
                verified_details.append({
                    "sentence": original_sent,
                    "type": "claim",
                    "entailment_score": None if basis == "literal_quote" else confidence,
                    "numerical_check": num_status,
                    "verdict": "VERIFIED",
                    "badges": badges,
                    "reasoning": reasoning,
                    "support_type": basis,
                })
            else:
                removed_details.append({
                    "sentence": original_sent,
                    "type": "claim",
                    "reason": (
                        f"Numerical/benchmark check failed: {'; '.join(num_reasons)}"
                        if num_status == "failed"
                        else f"Entailment score {confidence:.3f} below threshold {threshold:.2f} ({verdict.value if hasattr(verdict, 'value') else verdict})"
                    ),
                    "entailment_score": confidence,
                    "numerical_check": num_status,
                    "verdict": verdict.value if hasattr(verdict, "value") else str(verdict),
                    "reasoning": reasoning,
                })
                logger.info(
                    "[NLI-Answer] Removed unsupported sentence: '%s' (verdict=%s, conf=%.3f)",
                    original_sent[:80], verdict, confidence
                )

    # Integrity = verified claim sentences / eligible claim sentences (None/N/A if 0 eligible)
    total_claim_sentences = len(claim_sentences)
    integrity: Optional[float]
    if total_claim_sentences > 0:
        integrity = len(verified_claim_sentences) / total_claim_sentences
    else:
        integrity = None

    all_retained_sentences = []
    if metadata_sentence:
        all_retained_sentences.append(metadata_sentence)
    all_retained_sentences.extend(verified_claim_sentences)
    all_retained_sentences.extend(qualification_sentences)

    verified_answer_text = " ".join(all_retained_sentences)

    return verified_answer_text, (round(integrity, 3) if integrity is not None else None), verified_details, removed_details
