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

from ..models.schemas import AtomicClaimVerification, Citation, CitationStatus, EntailmentVerdict
from ..config import offline_evaluation, settings
from .text_utils import literal_report_quote, split_into_sentences, without_literal_quote

logger = logging.getLogger(__name__)

_tokenizer = None
_model = None
_device = None
_loaded_model_version = ""
_NLI_PAIR_CACHE: dict[tuple[str, str, str], dict[str, Any]] = {}
_NLI_CACHE_MAXSIZE = 2048


def clear_nli_cache() -> None:
    """Clear cached NLI verification entries."""
    _NLI_PAIR_CACHE.clear()

# Typical id2label for DeBERTa NLI: {0: 'contradiction', 1: 'entailment', 2: 'neutral'}


def get_nli_components():
    """Lazy-load the tokenizer and sequence classification model on CUDA/CPU."""
    global _tokenizer, _model, _device, _loaded_model_version
    model_name = settings.NLI_MODEL or "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
    if _model is None or _tokenizer is None or _loaded_model_version != model_name:
        logger.info("[NLI] Loading model and tokenizer: %s", model_name)
        _tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=offline_evaluation.get())
        _model = AutoModelForSequenceClassification.from_pretrained(model_name, local_files_only=offline_evaluation.get())
        
        target_device = settings.NLI_DEVICE if hasattr(settings, "NLI_DEVICE") else "cuda"
        if target_device == "cuda" and torch.cuda.is_available():
            _device = torch.device("cuda:0")
            logger.info("[NLI] Model loaded on CUDA:0")
        else:
            _device = torch.device("cpu")
            if settings.TORCH_NUM_THREADS > 0 and torch.get_num_threads() != settings.TORCH_NUM_THREADS:
                torch.set_num_threads(settings.TORCH_NUM_THREADS)
            logger.info("[NLI] Model loaded on CPU")
            
        _model.to(_device)
        _model.eval()
        _loaded_model_version = model_name
    return _tokenizer, _model, _device


# ─── NLI Model Inference ──────────────────────────────────────────────────────

# ─── NLI Label Resolution, Thresholds & Deterministic Numerical Verifier ─────

_KNOWN_DATASETS_RE = re.compile(
    r"\b(GSM8K|HotpotQA|TriviaQA|FEVER|SVAMP|StrategyQA|SQuAD(?:[_\s]*v?(?:1[._]1|2[._]0))?|MMLU|HumanEval|MBPP|"
    r"ImageNet(?:[_\s-]*1K)?|COCO|GLUE|SuperGLUE|WMT(?:[_\s]*\d+)?|AlpacaEval|MT-Bench|TruthfulQA|ASDiv|ALFWorld|WebShop|(?-i:MATH|AQuA))\b",
    re.IGNORECASE,
)
_DATASET_VERSION_MASK_RE = re.compile(
    r"\b(SQuAD|WMT|GLUE|SuperGLUE|ImageNet|SST|CoNLL|BioNLP|TriviaQA)[-\s]*v?(\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)
_NUMERIC_UNIT_RE = re.compile(
    r"(?<![/\w])(\d+(?:\.\d+)?)\s*(%|percent|pct|ms|msec|milliseconds?|s|sec|seconds|hours?|hrs?|hr|days?|x|times|kwh|gb|mb|kb|tb|billion|million|thousand|b|m|k)?(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_INCREASE_WORDS = {"increase", "increases", "increased", "higher", "outperform", "outperforms", "outperformed", "improve", "improves", "improved", "gain", "gains", "faster", "beats", "beat", "exceeds", "exceeded"}
_DECREASE_WORDS = {"decrease", "decreases", "decreased", "lower", "worse", "underperform", "underperforms", "degrade", "degrades", "slower", "drops", "dropped", "reduce", "reduces", "reduced"}
_METRIC_RE = re.compile(r"\b(accuracy|exact\s+match|em|F1|BLEU|ROUGE|latency|runtime|energy|throughput|perplexity|loss|speedup|success\s+rate|pass@\d+|mrr|ndcg|recall|precision)\b", re.IGNORECASE)
_NUMERIC_REFERENCE_RE = re.compile(r"\b(?:fig(?:ure)?s?|tables?|tablo|sections?|pages?|pp\.|appendix(?:\s+table)?|equations?|listings?)\s*[a-z]?\d+(?:\.\d+)*[a-z]?\b", re.IGNORECASE)
_DECIMAL_COMMA_RE = re.compile(r"(?<!\d)(\d{1,3}),(\d{1,2})(?![\d,])")


def normalize_decimal_commas(text: str) -> str:
    """Convert European/Turkish decimal commas (e.g. '75,2') to decimal points ('75.2')."""
    return _DECIMAL_COMMA_RE.sub(r"\1.\2", text or "")


def _norm_dataset_name(name: str) -> str:
    normalized = re.sub(r"[\s\-_]+", "", (name or "").lower())
    if re.fullmatch(r"wmt\d{2}", normalized):
        return f"wmt20{normalized[3:]}"
    return normalized.replace("squadv", "squad").replace("squad20", "squad2.0").replace("squad11", "squad1.1")


def _measurement_text(text: str) -> str:
    normalized = normalize_decimal_commas(text or "")
    masked = _DATASET_VERSION_MASK_RE.sub(lambda m: f"{m.group(1)}_{m.group(2).replace('.', '_')}", normalized)
    return _NUMERIC_REFERENCE_RE.sub("", re.sub(r"\[\d+(?:[\s,–-]+\d+)*\]", "", masked))


def _contextual_measurements(text: str) -> list[tuple[list[tuple[str, str]], set[str], set[str], set[str], str]]:
    measurements = []
    for sentence in split_into_sentences(text):
        for clause in re.split(r"[;]|(?:,\s*)?\b(?:while|whereas)\b|\band\s+(?=\d+(?:\.\d+)?\s*%)", sentence, flags=re.IGNORECASE):
            values = [(m[1], _normalize_unit(m[2])) for m in _NUMERIC_UNIT_RE.finditer(clause) if m[2]]
            metrics = {name.casefold() for name in _METRIC_RE.findall(clause)}
            datasets = {_norm_dataset_name(name) for name in _KNOWN_DATASETS_RE.findall(clause)}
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
    if ul in {"ms", "msec", "millisecond", "milliseconds"}:
        return "ms"
    if ul in {"hour", "hours", "hr", "hrs"}:
        return "hours"
    if ul in {"day", "days"}:
        return "days"
    if ul in {"x", "times"}:
        return "x"
    if ul in {"million", "m"}:
        return "m"
    if ul in {"billion", "b"}:
        return "b"
    if ul in {"thousand", "k"}:
        return "k"
    if ul in {"gpu", "gpus"}:
        return "gpus"
    return ul


def _find_verified_numeric_differences(
    claim_text: str,
    claim_nums: list[tuple[str, str]],
    premise_nums: list[tuple[str, str]],
) -> list[tuple[float, float, str, str]]:
    """Return list of (a, b, diff_val_str, unit) when claim contains difference cue AND both a, b are in claim & premise."""
    if not re.search(
        r"\b(?:difference|gap|margin|higher|lower|more|less|exceed\w*|outperform\w*|improv\w*|increas\w*|decreas\w*|reduc\w*|by)\b",
        claim_text or "",
        re.I,
    ):
        return []
    grounded: list[tuple[float, str]] = []
    for c_val, c_unit in claim_nums:
        try:
            cf = float(c_val)
        except ValueError:
            continue
        for p_val, p_unit in premise_nums:
            try:
                pf = float(p_val)
            except ValueError:
                continue
            if abs(cf - pf) <= 1e-4 and (not c_unit or not p_unit or c_unit == p_unit):
                grounded.append((cf, c_unit or p_unit))
                break
    if len(grounded) < 2:
        return []
    out: list[tuple[float, float, str, str]] = []
    for c_val, c_unit in claim_nums:
        try:
            cf = float(c_val)
        except ValueError:
            continue
        for i in range(len(grounded)):
            ga, ua = grounded[i]
            for j in range(i + 1, len(grounded)):
                gb, ub = grounded[j]
                diff = abs(ga - gb)
                if diff > 1e-6 and abs(diff - cf) <= 1e-3:
                    if not c_unit or c_unit in (ua, ub, "") or not ua or not ub:
                        out.append((max(ga, gb), min(ga, gb), c_val, c_unit))
                        break
            else:
                continue
            break
    return out


def check_numerical_assertion(claim_text: str, premise_text: str) -> tuple[str, list[str]]:
    """
    Deterministically check numbers, units, datasets/benchmarks, and comparative polarity
    of `claim_text` against `premise_text`.
    Returns (status, reasons) where status is 'passed' | 'failed' | 'not_applicable'.
    """
    raw_claim_str = claim_text or ""
    raw_premise_str = premise_text or ""
    raw_ref_nums = set(re.findall(r"\d+(?:\.\d+)?", " ".join(_NUMERIC_REFERENCE_RE.findall(raw_premise_str))))
    raw_is_table_premise = bool("|" in raw_premise_str)
    raw_premise_metrics = {m.casefold() for m in _METRIC_RE.findall(raw_premise_str)}
    raw_premise_datasets = {_norm_dataset_name(d) for d in _KNOWN_DATASETS_RE.findall(raw_premise_str)}
    claim_datasets = {_norm_dataset_name(d) for d in _KNOWN_DATASETS_RE.findall(raw_claim_str)}
    premise_datasets = {_norm_dataset_name(d) for d in _KNOWN_DATASETS_RE.findall(raw_premise_str)}
    claim_text = _measurement_text(raw_claim_str)
    premise_text = _measurement_text(raw_premise_str)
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

    c_toks = set(re.findall(r"[a-z]+", (claim_text or "").lower()))
    p_toks = set(re.findall(r"[a-z]+", (premise_text or "").lower()))
    has_polarity = bool((c_toks & (_INCREASE_WORDS | _DECREASE_WORDS)) and (p_toks & (_INCREASE_WORDS | _DECREASE_WORDS)))

    if not metric_claim_nums and not claim_datasets and not has_polarity:
        return "not_applicable", []

    reasons: list[str] = []

    # 1. Numeric + unit verification
    derived_diffs = _find_verified_numeric_differences(claim_text, metric_claim_nums, premise_nums)
    derived_diff_vals = {dv for _, _, dv, _ in derived_diffs}
    premise_units = {u for _, u in premise_nums if u}
    for c_val, c_unit in metric_claim_nums:
        if c_val in derived_diff_vals:
            continue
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
        if not matched and not c_unit and c_val in raw_ref_nums and re.search(
            rf"\b(?:WSJ|PTB|Section|Sec\.?|Table|Fig(?:ure)?|Part|Chapter|Appendix)\s+{re.escape(c_val)}\b",
            raw_claim_str,
            re.I,
        ):
            matched = True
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
            if raw_is_table_premise:
                vals_ok = all(
                    v in derived_diff_vals or any(abs(float(v) - float(pv)) <= 1e-4 or (u == "%" and pu == "" and abs(float(v) / 100.0 - float(pv)) <= 1e-4) for pv, pu in premise_nums)
                    for v, u in values
                )
                metrics_ok = metrics <= raw_premise_metrics
                datasets_ok = datasets <= (premise_datasets | raw_premise_datasets)
                if vals_ok and metrics_ok and datasets_ok:
                    continue
            if derived_diff_vals:
                non_diff_vals = [(v, u) for v, u in values if v not in derived_diff_vals]
                if non_diff_vals and any(
                    metrics <= source_metrics and datasets <= source_datasets and qualifiers == source_qualifiers
                    and (not baseline or baseline == source_baseline)
                    and all(value in source_values for value in non_diff_vals)
                    for source_values, source_metrics, source_datasets, source_qualifiers, source_baseline in contexts
                ):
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


def _parse_class_probs_from_reasoning(
    verdict: EntailmentVerdict, confidence: float, reasoning: str
) -> dict[str, Optional[float]]:
    """Extract entailment, neutral, and contradiction probabilities without conflating neutral confidence with entailment."""
    entail_p: Optional[float] = None
    neutral_p: Optional[float] = None
    contra_p: Optional[float] = None
    if reasoning:
        if m := re.search(r"entailment\s+(\d+(?:\.\d+)?)%", reasoning, re.IGNORECASE):
            entail_p = round(float(m.group(1)) / 100.0, 4)
        if m := re.search(r"neutral\s+(\d+(?:\.\d+)?)%", reasoning, re.IGNORECASE):
            neutral_p = round(float(m.group(1)) / 100.0, 4)
        if m := re.search(r"contradiction\s+(\d+(?:\.\d+)?)%", reasoning, re.IGNORECASE):
            contra_p = round(float(m.group(1)) / 100.0, 4)
    if verdict == EntailmentVerdict.ENTAILS and entail_p is None:
        entail_p = round(float(confidence), 4)
    elif verdict == EntailmentVerdict.NEUTRAL and neutral_p is None and entail_p is None:
        # When reasoning lacks explicit percentages, keep entailment unknown rather than equating neutral confidence to entailment
        neutral_p = round(float(confidence), 4)
    elif verdict == EntailmentVerdict.CONTRADICTS and contra_p is None:
        contra_p = round(float(confidence), 4)
    return {
        "entailment_prob": entail_p,
        "neutral_prob": neutral_p,
        "contradiction_prob": contra_p,
    }


def _evaluate_batch_pairs_detailed(pairs: List[Tuple[str, str]]) -> List[dict[str, Any]]:
    """
    Run NLI inference on a list of (premise, hypothesis) pairs with caching by
    (model_version, premise, hypothesis) and full class-probability / class-map diagnostics.
    """
    if not pairs:
        return []

    tokenizer, model, device = get_nli_components()
    label_map = resolve_nli_label_map(getattr(model.config, "id2label", {}))
    entail_thresh, contra_thresh, partial_thresh = _get_calibrated_thresholds()
    model_name = getattr(getattr(model, "config", None), "_name_or_path", None) or settings.NLI_MODEL or "unknown"
    commit_hash = getattr(getattr(model, "config", None), "_commit_hash", "") or ""
    model_version = f"{model_name}@{commit_hash[:8]}" if commit_hash else str(model_name)

    cached_results: dict[int, dict[str, Any]] = {}
    uncached_indices: list[int] = []
    first_index_by_pair: dict[tuple[str, str], int] = {}
    duplicate_indices: dict[int, int] = {}
    for idx_p, (prem, hyp) in enumerate(pairs):
        ckey = (model_version, prem, hyp)
        if ckey in _NLI_PAIR_CACHE:
            cached_results[idx_p] = dict(_NLI_PAIR_CACHE[ckey])
        elif (prem, hyp) in first_index_by_pair:
            duplicate_indices[idx_p] = first_index_by_pair[(prem, hyp)]
        else:
            first_index_by_pair[(prem, hyp)] = idx_p
            uncached_indices.append(idx_p)

    batch_size = 16
    for i in range(0, len(uncached_indices), batch_size):
        sub_indices = uncached_indices[i : i + batch_size]
        premises = [pairs[idx_p][0] for idx_p in sub_indices]
        hypotheses = [pairs[idx_p][1] for idx_p in sub_indices]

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

        for j, orig_idx in enumerate(sub_indices):
            row_probs = probs[j]
            entail_prob = float(row_probs[label_map["entailment"]])
            contra_prob = float(row_probs[label_map["contradiction"]])
            neutral_prob = float(row_probs[label_map["neutral"]]) if "neutral" in label_map else max(0.0, 1.0 - entail_prob - contra_prob)

            if contra_prob >= contra_thresh:
                verdict = EntailmentVerdict.CONTRADICTS
                selected_class = "contradiction"
                confidence = contra_prob
                reasoning = (
                    f"Contradiction detected: The source passage conflicts with this claim "
                    f"(contradiction {contra_prob:.1%}, entailment {entail_prob:.1%}, neutral {neutral_prob:.1%})."
                )
            elif entail_prob >= entail_thresh:
                verdict = EntailmentVerdict.ENTAILS
                selected_class = "entailment"
                confidence = entail_prob
                reasoning = (
                    f"Fully entailed: The source passage directly supports this claim "
                    f"with high confidence (entailment {entail_prob:.1%}, neutral {neutral_prob:.1%})."
                )
            elif entail_prob >= partial_thresh:
                verdict = EntailmentVerdict.NEUTRAL
                selected_class = "neutral"
                confidence = neutral_prob if neutral_prob >= entail_prob else entail_prob
                reasoning = (
                    f"Partially supported: The passage aligns with the assertion but lacks complete "
                    f"entailing evidence (entailment {entail_prob:.1%}, neutral {neutral_prob:.1%}, contradiction {contra_prob:.1%})."
                )
            else:
                verdict = EntailmentVerdict.NEUTRAL
                selected_class = "neutral"
                confidence = neutral_prob
                reasoning = (
                    f"Neutral: Insufficient evidence in passage to confirm assertion "
                    f"(neutral {neutral_prob:.1%}, entailment {entail_prob:.1%}, contradiction {contra_prob:.1%})."
                )

            logger.debug(
                "[NLI-Diagnostics] model=%s id2label=%s selected=%s probs={entailment:%.4f, neutral:%.4f, contradiction:%.4f} "
                "thresholds={entailment:%.2f, contradiction:%.2f, partial:%.2f}",
                model_version,
                label_map,
                selected_class,
                entail_prob,
                neutral_prob,
                contra_prob,
                entail_thresh,
                contra_thresh,
                partial_thresh,
            )

            entry = {
                "verdict": verdict,
                "selected_class": selected_class,
                "confidence": round(confidence, 3),
                "entailment_prob": round(entail_prob, 4),
                "neutral_prob": round(neutral_prob, 4),
                "contradiction_prob": round(contra_prob, 4),
                "class_probs": {
                    "entailment": round(entail_prob, 4),
                    "neutral": round(neutral_prob, 4),
                    "contradiction": round(contra_prob, 4),
                },
                "class_map": dict(label_map),
                "thresholds": {
                    "entailment": entail_thresh,
                    "contradiction": contra_thresh,
                    "partial": partial_thresh,
                },
                "model_version": model_version,
                "reasoning": reasoning,
            }
            if len(_NLI_PAIR_CACHE) >= _NLI_CACHE_MAXSIZE:
                _NLI_PAIR_CACHE.pop(next(iter(_NLI_PAIR_CACHE)))
            _NLI_PAIR_CACHE[(model_version, pairs[orig_idx][0], pairs[orig_idx][1])] = entry
            cached_results[orig_idx] = dict(entry)

    if uncached_indices:
        import gc
        gc.collect()

    return [cached_results[duplicate_indices.get(idx_p, idx_p)] for idx_p in range(len(pairs))]


def _evaluate_batch_pairs(pairs: List[Tuple[str, str]]) -> List[Tuple[EntailmentVerdict, float, str]]:
    """
    Run NLI inference on a list of (premise, hypothesis) pairs in batches.
    Returns (verdict, confidence, reasoning) using model-validated id2label and calibrated thresholds.
    """
    detailed = _evaluate_batch_pairs_detailed(pairs)
    return [(d["verdict"], d["confidence"], d["reasoning"]) for d in detailed]


def verify_claim_against_premise(claim_text: str, premise_text: str) -> dict[str, Any]:
    """Verify a single claim against a premise using NLI + deterministic numerical/author checks."""
    num_status, num_reasons = check_numerical_assertion(claim_text, premise_text)
    auth_err = check_author_attribution(claim_text, premise_text)
    if auth_err:
        num_status = "failed"
        num_reasons = list(num_reasons) + [auth_err]
    entail_thresh, _, partial_thresh = _get_calibrated_thresholds()
    model_used = True
    diag: dict[str, Any] = {}
    try:
        res_pair = _evaluate_batch_pairs([(premise_text, claim_text)])[0]
        verdict, conf, reasoning = res_pair
        parsed = _parse_class_probs_from_reasoning(verdict, conf, reasoning)
        diag = {
            "selected_class": "entailment" if verdict == EntailmentVerdict.ENTAILS else ("contradiction" if verdict == EntailmentVerdict.CONTRADICTS else "neutral"),
            "class_probs": {
                "entailment": parsed["entailment_prob"],
                "neutral": parsed["neutral_prob"],
                "contradiction": parsed["contradiction_prob"],
            },
            "thresholds": {"entailment": entail_thresh, "partial": partial_thresh},
        }
    except Exception as exc:
        model_used = False
        logger.debug("[NLI] Model unavailable in verify_claim_against_premise (%s)", exc)
        verdict, conf, reasoning = _heuristic_entailment(premise_text, claim_text, premise_text)
        parsed = _parse_class_probs_from_reasoning(verdict, conf, reasoning)

    entail_score = parsed.get("entailment_prob")
    effective_entail = entail_score if entail_score is not None else (conf if verdict == EntailmentVerdict.ENTAILS else 0.0)
    nli_label = verdict.value.lower() if hasattr(verdict, "value") else str(verdict).lower()
    if num_status == "failed":
        has_conflict = any("conflict" in r for r in num_reasons)
        final_verdict = "contradicted" if (nli_label == "contradicts" or has_conflict) else "unsupported"
        reasoning = f"{reasoning} Audit failed: {'; '.join(num_reasons)}."
    elif verdict == EntailmentVerdict.CONTRADICTS:
        final_verdict = "contradicted"
    elif verdict == EntailmentVerdict.ENTAILS and effective_entail >= entail_thresh:
        final_verdict = "verified"
    elif effective_entail >= partial_thresh and verdict != EntailmentVerdict.CONTRADICTS:
        final_verdict = "partially_supported"
    else:
        final_verdict = "unsupported"

    return {
        "nli_label": nli_label,
        "selected_class": diag.get("selected_class", nli_label),
        "entailment_score": round(float(effective_entail), 4),
        "neutral_prob": parsed.get("neutral_prob"),
        "contradiction_prob": parsed.get("contradiction_prob"),
        "class_probs": diag.get("class_probs"),
        "thresholds": diag.get("thresholds"),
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

def _extract_premise_for_citation(cit: Any, target_hint: str = "") -> str:
    """Extract cited claim sentence plus neighboring sentences or table lines from source passage."""
    passage = getattr(cit, "passage", "") or ""
    if not passage:
        return getattr(cit, "claim", "") or getattr(cit, "highlightSentence", "") or ""

    hint = (target_hint or getattr(cit, "highlightSentence", "") or getattr(cit, "claim", "") or "").strip()
    if "|" in passage and "\n" in passage:
        raw_lines = [ln.strip() for ln in passage.splitlines() if ln.strip()]
        hint_words = set(re.findall(r"[a-z0-9.]+", hint.lower()))
        hint_nums = set(re.findall(r"\d+(?:\.\d+)?", hint))
        header_lines = [
            ln for ln in raw_lines[:5]
            if not re.search(r"\|\s*\d+(?:\.\d+)?", ln)
        ][:4]
        def _tbl_line_score(ln: str) -> tuple[int, int]:
            ln_nums = set(re.findall(r"\d+(?:\.\d+)?", ln))
            ln_words = set(re.findall(r"[a-z0-9.]+", ln.lower()))
            return (len(hint_nums & ln_nums), len(hint_words & ln_words))

        scored_body = sorted(
            [ln for ln in raw_lines if ln not in header_lines],
            key=_tbl_line_score,
            reverse=True,
        )[:4]
        excerpt = " | ".join(list(dict.fromkeys([*header_lines, *scored_body])))
        try:
            from .evidence import _parse_structured_table_passage
            parsed_tbl = _parse_structured_table_passage(
                getattr(cit, "paperId", "") or "paper",
                int(getattr(cit, "page", 0) or 0),
                passage,
            )
            tbl_num = parsed_tbl.get("table_num") or "1"
            tbl_page = parsed_tbl.get("page") or getattr(cit, "page", 0) or 0
            hdrs = parsed_tbl.get("headers") or []
            prose_bits: list[str] = []
            if hdrs and re.search(r"\breports?\s+columns\b", hint, re.I):
                prose_bits.append(f"Table {tbl_num} reports columns {', '.join(hdrs)}.")
            tbl_rows = parsed_tbl.get("rows") or []
            if tbl_rows:
                def _parsed_row_score(row: dict[str, Any]) -> tuple[int, int]:
                    row_blob = f"{row.get('method', '')} {' '.join(str(c.get('value', '')) + ' ' + str(c.get('dataset', '')) + ' ' + str(c.get('metric', '')) for c in row.get('cells', []))}".lower()
                    row_nums = set(re.findall(r"\d+(?:\.\d+)?", row_blob))
                    row_words = set(re.findall(r"[a-z0-9.]+", row_blob))
                    return (len(hint_nums & row_nums), len(hint_words & row_words))

                top_rows = sorted(tbl_rows, key=_parsed_row_score, reverse=True)[:3]
                for tr in top_rows:
                    c_parts = []
                    for cell in tr.get("cells") or []:
                        unit_p = cell["unit"] if cell.get("unit") == "%" else (f" {cell['unit']}" if cell.get("unit") and cell["unit"] != "score" else "")
                        ds_p = f" on {cell['dataset']}" if cell.get("dataset") else ""
                        c_parts.append(f"{cell['value']}{unit_p} {cell['metric']}{ds_p}")
                    if c_parts:
                        prose_bits.append(
                            f"In Table {tbl_num} (page {tbl_page}), {tr.get('method', '')} achieves {' and '.join(c_parts)}."
                        )
            if prose_bits:
                excerpt = f"{excerpt} {' '.join(prose_bits)}"
        except Exception:
            pass
        excerpt = re.sub(r"\b(\d+(?:\.\d+)?)M\b", r"\1M (\1 million)", excerpt)
        excerpt = re.sub(r"\b(\d+(?:\.\d+)?)B\b", r"\1B (\1 billion)", excerpt)
        return excerpt

    sents = split_into_sentences(passage)
    if not sents:
        return passage

    target = hint.lower()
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
    excerpt = " ".join(sents[start_idx:end_idx])
    excerpt = re.sub(r"\b(\d+(?:\.\d+)?)M\b", r"\1M (\1 million)", excerpt)
    excerpt = re.sub(r"\b(\d+(?:\.\d+)?)B\b", r"\1B (\1 billion)", excerpt)
    sec_num = getattr(cit, "section_number", None)
    sec_name = getattr(cit, "section", None) or ""
    cit_page = getattr(cit, "page", None)
    loc_tags: list[str] = []
    if sec_num and re.search(r"\b(?:section|sec\.?)\s+" + re.escape(str(sec_num)), hint, re.I):
        loc_tags.append(f"Section {sec_num} ({sec_name})" if sec_name else f"Section {sec_num}")
    if cit_page and re.search(r"\bpage\s+" + re.escape(str(cit_page)) + r"\b", hint, re.I):
        loc_tags.append(f"page {cit_page}")
    if loc_tags:
        excerpt = f"[{', '.join(loc_tags)}] {excerpt}"
    authors = (getattr(cit, "authors", "") or "").strip()
    if authors and re.search(r"\b(?:we|our|us)\b", excerpt, re.I) and (
        re.search(r"\b(?:authors?|et\s+al)\b", hint, re.I)
        or any(tok in hint.lower() for tok in re.findall(r"[a-z]{3,}", authors.lower()))
    ):
        return f"Authors ({authors}): {excerpt}"
    return excerpt


def matches_report_quote(quote: str, citation: Any) -> bool:
    normalized = " ".join(quote.split())
    expected = " ".join((getattr(citation, "highlightSentence", "") or getattr(citation, "claim", "")).split())
    passage = " ".join((getattr(citation, "passage", "") or "").split())
    return bool(normalized and normalized == expected and normalized in passage)


def select_report_evidence(clean_hypothesis: str, citations: list[Any]) -> list[Any]:
    """Select a bounded set of passages covering the claim and its source locators."""
    def _canon_num(n: str) -> str:
        return n.rstrip("0").rstrip(".") if "." in n else n

    h_tokens = set(re.findall(r"[a-z0-9]+", clean_hypothesis.lower()))
    h_nums = {_canon_num(n) for n in re.findall(r"\d+(?:\.\d+)?", _measurement_text(clean_hypothesis))}
    h_datasets = {_norm_dataset_name(d) for d in _KNOWN_DATASETS_RE.findall(clean_hypothesis)}
    h_sec_refs = set(re.findall(r"\bsection\s+(\d+(?:\.\d+)?)\b", clean_hypothesis.lower()))
    h_tbl_refs = set(re.findall(r"\btable\s+(\d+)\b", clean_hypothesis.lower()))

    def _cite_score(c: Any) -> tuple[int, int, int, int]:
        c_blob = f"{getattr(c, 'claim', '')} {getattr(c, 'passage', '')} {getattr(c, 'section', '')}".lower()
        c_nums = {_canon_num(n) for n in re.findall(r"\d+(?:\.\d+)?", _measurement_text(c_blob))}
        c_ds = {_norm_dataset_name(d) for d in _KNOWN_DATASETS_RE.findall(c_blob)}
        c_words = set(re.findall(r"[a-z0-9]+", c_blob))
        c_snum = str(getattr(c, "section_number", "") or "").strip().lower()
        loc_hit = int(
            (bool(h_sec_refs) and c_snum in h_sec_refs)
            or any(f"table {tn}" in c_blob for tn in h_tbl_refs)
        )
        return (loc_hit, len(h_nums & c_nums), len(h_datasets & c_ds), len(h_tokens & c_words))

    ranked_c = sorted(citations, key=_cite_score, reverse=True)
    selected_c: list[Any] = []
    covered_nums: set[str] = set()
    covered_ds: set[str] = set()
    for rc in ranked_c:
        rc_blob = f"{getattr(rc, 'claim', '')} {getattr(rc, 'passage', '')}"
        rc_nums = {_canon_num(n) for n in re.findall(r"\d+(?:\.\d+)?", _measurement_text(rc_blob))}
        rc_ds = {_norm_dataset_name(d) for d in _KNOWN_DATASETS_RE.findall(rc_blob)}
        needs_more = bool(((h_nums - covered_nums) & rc_nums) or ((h_datasets - covered_ds) & rc_ds))
        if len(selected_c) < 3 or needs_more:
            selected_c.append(rc)
            covered_nums |= (h_nums & rc_nums)
            covered_ds |= (h_datasets & rc_ds)
            if len(selected_c) >= 4:
                break
    return selected_c


def report_evidence_premise(hypothesis: str, citations: list[Any]) -> tuple[str, list[str]]:
    excerpts = []
    source_tags = []
    for bc in citations:
        excerpts.append(_extract_premise_for_citation(bc, target_hint=hypothesis))
        p_ti = (getattr(bc, "paperTitle", "") or "").strip()
        s_num = getattr(bc, "section_number", None)
        s_nm = (getattr(bc, "section", "") or "").strip()
        sec_part = f", Section {s_num}" if s_num else (f", {s_nm}" if s_nm else "")
        if p_ti:
            source_tags.append(f"{p_ti}{sec_part}")
    return " ".join(dict.fromkeys(excerpts)), list(dict.fromkeys(source_tags))


def contextual_report_premise(premise: str, hypothesis: str, src_tags: list[str]) -> str:
    """Add source identity and independently checked arithmetic for NLI."""
    nli_premise = premise
    if src_tags:
        nli_premise = f"[Source: {' | '.join(src_tags[:2])}] {nli_premise}"
    diffs_for_nli = _find_verified_numeric_differences(
        _measurement_text(hypothesis),
        [(m.group(1), _normalize_unit(m.group(2))) for m in _NUMERIC_UNIT_RE.finditer(_measurement_text(hypothesis))],
        [(m.group(1), _normalize_unit(m.group(2))) for m in _NUMERIC_UNIT_RE.finditer(_measurement_text(premise))],
    )
    if diffs_for_nli:
        diff_notes = " ".join(f"The difference between {a:g} and {b:g} is {dv}{u}." for a, b, dv, u in diffs_for_nli[:2])
        nli_premise = f"{nli_premise} {diff_notes}"
    return nli_premise


def _report_claim_body(txt: str, c_obj: Any) -> str:
    t = " ".join(txt.casefold().split()).rstrip(". ")
    t = re.sub(r"\s*::\s*", " :: ", t)
    # Strip trailing parenthetical locator(s) only when every present locator agrees with citation metadata.
    locator = re.search(r"\s*\(([^()]{3,60})\)$", t)
    if locator:
        loc_inner = locator.group(1).strip()
        loc_parts = [p.strip() for p in loc_inner.split(",")]
        actual_sec = str(getattr(c_obj, "section_number", None) or "").strip().lower()
        actual_page = str(getattr(c_obj, "page", None) or "").strip().lower()
        actual_blob = f"{getattr(c_obj, 'section', '')} {getattr(c_obj, 'claim', '')} {getattr(c_obj, 'passage', '')}".lower()
        all_ok = True
        matched_any = False
        for part in loc_parts:
            m_sec = re.fullmatch(r"(?:section|sec\.?)\s+(\d+(?:\.\d+)?)", part)
            m_pg = re.fullmatch(r"page\s+(\d+)", part)
            m_tbl = re.fullmatch(r"(?:appendix\s+)?table\s+([a-z]?\d+)", part)
            if m_sec:
                if actual_sec == m_sec.group(1):
                    matched_any = True
                else:
                    all_ok = False
                    break
            elif m_pg:
                if actual_page == m_pg.group(1):
                    matched_any = True
                else:
                    all_ok = False
                    break
            elif m_tbl:
                if f"table {m_tbl.group(1)}" in actual_blob:
                    matched_any = True
                else:
                    all_ok = False
                    break
            else:
                all_ok = False
                break
        if matched_any and all_ok:
            t = t[:locator.start()].strip()
    t = re.sub(r"^(?:we|our\s+work|the\s+authors|this\s+study|this\s+paper)\s+", "", t).strip()
    auth_raw = (getattr(c_obj, "authors", "") or "").lower()
    if auth_raw:
        m_lead = re.match(r"^([a-z][a-z\-\s]{1,40}?)(?:\s+et\s+al\.?)?\s+((?:primarily\s+|further\s+)?(?:report|show|find|propose|introduce|demonstrate|observe|train|use|achieve|eval|measur|found|present|conclude|describe)\w*\b.*)$", t)
        if m_lead and any(tok in auth_raw for tok in re.findall(r"[a-z]{3,}", m_lead.group(1))):
            t = m_lead.group(2).strip()
    return t


def matches_verified_report_claim(hypothesis: str, citation: Any) -> bool:
    if citation.status != CitationStatus.VERIFIED or citation.support_type == "quote":
        return False
    from .local_llm_service import _normalize_third_person_claim, strip_internal_pdf_citations

    source_claim = strip_internal_pdf_citations(citation.claim)
    target = _report_claim_body(hypothesis, citation)
    if not target:
        return False
    candidates = {
        _report_claim_body(source_claim, citation),
        _report_claim_body(_normalize_third_person_claim(source_claim, citation), citation),
    }
    if target in candidates:
        return True
    # Also match exact column-schema summaries when writer omits the truncated caption note (e.g. "(Table 2: ...)")
    if re.match(r"^table\s+\d+\s+reports\s+columns\b", target):
        stripped_cands = {re.sub(r"\s*\((?:appendix\s+)?table\s+\d+:[^)]*\)\s*$", "", c).strip() for c in candidates}
        stripped_target = re.sub(r"\s*\((?:appendix\s+)?table\s+\d+:[^)]*\)\s*$", "", target).strip()
        if stripped_target and stripped_target in stripped_cands:
            return True
    return False


def verified_table_differences(citations: list[Citation]) -> dict[str, list[Citation]]:
    """Render score gaps supported by two verified rows in the same table column."""
    from decimal import Decimal
    from itertools import combinations

    row_pattern = re.compile(
        r"(?P<model>.+?) achieves (?P<value>\d+(?:\.\d+)?) (?P<metric>BLEU|ROUGE(?:-[A-Z0-9]+)?)"
        r" on (?P<dataset>.+?) \(Table (?P<table>\d+), page (?P<page>\d+)\)\.?",
        re.I,
    )
    columns: dict[tuple[str, str, str, str, str], list[tuple[str, str, Citation]]] = {}
    for citation in citations:
        if citation.status != CitationStatus.VERIFIED or citation.source_type != "full_text":
            continue
        row = row_pattern.fullmatch(citation.claim.strip())
        if not row or str(citation.page) != row["page"]:
            continue
        if not re.match(rf"\s*Table\s+{row['table']}\b", citation.passage, re.I):
            continue
        key = (citation.paperId, row["table"], row["page"], row["metric"].upper(), row["dataset"])
        columns.setdefault(key, []).append((row["model"], row["value"], citation))

    differences: dict[str, list[Citation]] = {}
    for (_, table, page, metric, dataset), rows in columns.items():
        for first, second in combinations(rows, 2):
            if first[0].casefold() == second[0].casefold():
                continue
            gap = abs(Decimal(first[1]) - Decimal(second[1]))
            for left, right in ((first, second), (second, first)):
                text = (
                    f"On {dataset}, {left[0]} scored {left[1]} {metric} and {right[0]} scored {right[1]} {metric}, "
                    f"a difference of {gap.normalize():f} {metric} points (Table {table}, page {page})"
                )
                differences[text] = [left[2], right[2]]
    return differences


def layer_counts(passage: str) -> dict[str, str]:
    symbol = re.search(r"\bnumber of (?:encoder )?layers(?:\s*\([^)]*\))?\s+as\s+([A-Z])\b", passage)
    if not symbol:
        return {}
    return dict(re.findall(
        rf"\b([A-Za-z][\w-]*(?:\s+(?:base|big|large|small))?)\s*\(\s*{symbol[1]}\s*=\s*(\d+)\b",
        passage,
    ))


def table_latency_description(table: str, headers: list[str]) -> str:
    names = " ".join(headers)
    if not re.search(r"\btraining cost\s*\(FLOPs\)", names, re.I) or re.search(
        r"\b(?:latency|inference time|query time|runtime|ms|milliseconds?)\b", names, re.I
    ):
        return ""
    return (
        f"Table {table} does not report per-query inference latency in milliseconds "
        "and its cost columns measure training cost in floating-point operations (FLOPs)"
    )


def verified_locator_answers(citations: list[Citation]) -> dict[str, list[Citation]]:
    """Render narrowly scoped counts and column descriptions from the cited source."""
    from .evidence import _parse_structured_table_passage

    answers: dict[str, list[Citation]] = {}
    for citation in citations:
        if citation.status != CitationStatus.VERIFIED or citation.source_type != "full_text":
            continue
        if citation.section_number and (counts := layer_counts(citation.passage)):
            counts = {name: value for name, value in counts.items() if name in citation.claim}
            if len(counts) == 2:
                summary = " and ".join(f"{name} has {value} encoder layers" for name, value in counts.items())
                answers[f"{summary} (Section {citation.section_number})"] = [citation]
        locator = re.match(r"Table (\d+) reports columns\b", citation.claim, re.I)
        if not locator or not re.match(rf"\s*Table\s+{locator[1]}\b", citation.passage, re.I):
            continue
        table = _parse_structured_table_passage(citation.paperId, citation.page, citation.passage)
        if table["resolved"] and (summary := table_latency_description(locator[1], table["headers"])):
            answers[summary] = [citation]
    return answers


def match_derived_report_answer(hypothesis: str, citations: list[Citation]) -> list[Citation] | None:
    claim = hypothesis.rstrip(". ")
    if "a difference of" in claim:
        return verified_table_differences(citations).get(claim)
    if "encoder layers" in claim or "its cost columns measure" in claim:
        return verified_locator_answers(citations).get(claim)
    return None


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
            "does not report a value",
            "we could not verify",
            "full text was unavailable",
            "verified evidence remains insufficient",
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
    pairs_to_eval: list[tuple[str, str, str, list[int], list[str]]] = []
    directly_supported: dict[str, str] = {}

    for sent in claim_sentences:
        literal = literal_report_quote(sent)
        badges = [int(m) for m in re.findall(r"\[(\d+)\]", without_literal_quote(sent))]
        clean_hypothesis = literal or re.sub(r"\[\d+(?:,\s*\d+)*\]", "", sent).strip()
        nli_source_tags: list[str] = []
        if badges and all(b in badge_cites for b in badges):
            derived = [match_derived_report_answer(clean_hypothesis, badge_cites[b]) for b in badges]
            if all(derived):
                directly_supported[sent] = "derived_source_answer"
            selected = [
                c for badge, table_pair in zip(badges, derived)
                for c in (table_pair or select_report_evidence(clean_hypothesis, badge_cites[badge]))
            ]
            premise_text, nli_source_tags = report_evidence_premise(clean_hypothesis, selected)
            if literal:
                if all(any(matches_report_quote(literal, c) for c in badge_cites[b]) for b in badges):
                    directly_supported[sent] = "literal_quote"
                else:
                    premise_text = ""
            else:
                if all(any(matches_verified_report_claim(clean_hypothesis, c) for c in badge_cites[b]) for b in badges):
                    directly_supported[sent] = "verified_claim"
        else:
            premise_text = ""

        pairs_to_eval.append((premise_text, clean_hypothesis, sent, badges, list(dict.fromkeys(nli_source_tags))))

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

    for _, _, original_sent, _, _ in invalid_items:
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

        for idx_item, (premise, hypothesis, original_sent, _, src_tags) in enumerate(valid_items):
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
                nli_premise = contextual_report_premise(premise, hypothesis, src_tags)
                neural_indices.append(idx_item)
                neural_pairs.append((nli_premise, hypothesis))

        if neural_pairs:
            try:
                neural_res = _evaluate_batch_pairs(neural_pairs)
            except Exception as exc:
                logger.warning("[NLI-Answer] Batch inference failed for paraphrases: %s", exc)
                neural_res = [_heuristic_entailment(p, h, p) for p, h in neural_pairs]
            for idx_item, res_item in zip(neural_indices, neural_res):
                batch_results[idx_item] = res_item

        for (premise, hypothesis, original_sent, badges, _), (verdict, confidence, reasoning) in zip(valid_items, batch_results):
            num_status, num_reasons = check_numerical_assertion(hypothesis, premise)
            parsed_probs = _parse_class_probs_from_reasoning(verdict, confidence, reasoning)
            entail_prob = parsed_probs.get("entailment_prob")
            neutral_prob = parsed_probs.get("neutral_prob")
            contra_prob = parsed_probs.get("contradiction_prob")
            effective_entail = entail_prob if entail_prob is not None else (confidence if verdict == EntailmentVerdict.ENTAILS else 0.0)
            if num_status != "failed" and verdict == EntailmentVerdict.ENTAILS and effective_entail >= threshold:
                basis = directly_supported.get(original_sent, "semantic")
                verified_claim_sentences.append(original_sent)
                verified_details.append({
                    "sentence": original_sent,
                    "type": "claim",
                    "entailment_score": None if basis == "literal_quote" else round(effective_entail, 3),
                    "class_probs": parsed_probs,
                    "selected_class": "entailment",
                    "threshold": threshold,
                    "numerical_check": num_status,
                    "verdict": "VERIFIED",
                    "badges": badges,
                    "reasoning": reasoning,
                    "support_type": basis,
                })
            else:
                sel_class = "contradiction" if verdict == EntailmentVerdict.CONTRADICTS else ("neutral" if verdict == EntailmentVerdict.NEUTRAL else "entailment")
                if num_status == "failed":
                    rej_reason = f"Numerical/benchmark check failed: {'; '.join(num_reasons)}"
                elif verdict == EntailmentVerdict.NEUTRAL:
                    neut_disp = f"{neutral_prob:.3f}" if neutral_prob is not None else f"{confidence:.3f}"
                    ent_disp = f"{effective_entail:.3f}"
                    rej_reason = f"Selected class 'neutral' (neutral {neut_disp}, entailment {ent_disp} below threshold {threshold:.2f})"
                else:
                    rej_reason = f"Selected class '{sel_class}' (entailment {effective_entail:.3f} below threshold {threshold:.2f}, confidence {confidence:.3f})"
                removed_details.append({
                    "sentence": original_sent,
                    "type": "claim",
                    "reason": rej_reason,
                    "entailment_score": round(effective_entail, 3),
                    "neutral_prob": neutral_prob,
                    "contradiction_prob": contra_prob,
                    "selected_class": sel_class,
                    "selected_probability": confidence,
                    "threshold": threshold,
                    "class_probs": parsed_probs,
                    "numerical_check": num_status,
                    "verdict": verdict.value if hasattr(verdict, "value") else str(verdict),
                    "reasoning": reasoning,
                })
                logger.info(
                    "[NLI-Answer] Removed unsupported sentence: '%s' (selected=%s, entail=%.3f, neutral=%s, conf=%.3f)",
                    original_sent[:80], sel_class, effective_entail, neutral_prob, confidence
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
