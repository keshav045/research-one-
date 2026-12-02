"""
NLI Threshold Calibration & Model id2label Validation Utility
===========================================================
Generates and evaluates a balanced 600-pair NLI calibration dataset
(200 entailment, 200 neutral, 200 contradiction) grouped cleanly by
topic family into `calibration` (360 pairs) and held-out `test` (240 pairs).

Threshold tuning runs EXCLUSIVELY on the `calibration` split; held-out
`test` metrics and confusion counts are emitted cleanly for verification.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from backend.config import settings
from backend.services.nli_verifier import (
    check_author_attribution,
    check_numerical_assertion,
    resolve_nli_label_map,
)


CALIBRATION_DATA_PATH = Path(__file__).resolve().parent / "nli_calibration_pairs.json"


_TOPIC_TEMPLATES: List[Dict[str, Any]] = [
    {
        "family": "cot_math",
        "method": "Chain-of-Thought prompting",
        "other_method": "standard zero-shot prompting",
        "dataset": "GSM8K",
        "other_dataset": "HotpotQA",
        "metric": "accuracy",
        "val": "78.4%",
        "near_val": "74.1%",
        "unit_bad": "78.4 ms",
        "author": "Wei et al.",
        "wrong_author": "Devlin et al.",
        "direction_pos": "improves",
        "direction_neg": "reduces",
    },
    {
        "family": "react_qa",
        "method": "ReAct interleaved reasoning and acting",
        "other_method": "closed-book decoding",
        "dataset": "HotpotQA",
        "other_dataset": "ImageNet",
        "metric": "EM score",
        "val": "35.1%",
        "near_val": "41.8%",
        "unit_bad": "35.1 GB",
        "author": "Yao et al.",
        "wrong_author": "Vaswani et al.",
        "direction_pos": "outperforms",
        "direction_neg": "underperforms",
    },
    {
        "family": "toolformer_api",
        "method": "Toolformer self-supervised API selection",
        "other_method": "unassisted autoregressive sampling",
        "dataset": "SVAMP",
        "other_dataset": "GLUE",
        "metric": "accuracy",
        "val": "62.5%",
        "near_val": "68.0%",
        "unit_bad": "62.5 s",
        "author": "Schick et al.",
        "wrong_author": "Kingma et al.",
        "direction_pos": "improves",
        "direction_neg": "degrades",
    },
    {
        "family": "flash_attention",
        "method": "FlashAttention tiled IO-aware attention",
        "other_method": "standard quadratic attention",
        "dataset": "LongBench",
        "other_dataset": "MMLU",
        "metric": "wall-clock speedup",
        "val": "2.4x",
        "near_val": "4.8x",
        "unit_bad": "2.4 MB",
        "author": "Dao et al.",
        "wrong_author": "Lewis et al.",
        "direction_pos": "accelerates",
        "direction_neg": "slows",
    },
    {
        "family": "paged_attention",
        "method": "PagedAttention block KV-cache management",
        "other_method": "contiguous KV pre-allocation",
        "dataset": "ShareGPT",
        "other_dataset": "SQuAD",
        "metric": "serving throughput",
        "val": "3.1x",
        "near_val": "1.9x",
        "unit_bad": "3.1%",
        "author": "Kwon et al.",
        "wrong_author": "Brown et al.",
        "direction_pos": "increases",
        "direction_neg": "decreases",
    },
    {
        "family": "dpr_retrieval",
        "method": "Dense Passage Retrieval",
        "other_method": "lexical BM25 retrieval",
        "dataset": "TriviaQA",
        "other_dataset": "MATH",
        "metric": "top-20 accuracy",
        "val": "79.4%",
        "near_val": "71.2%",
        "unit_bad": "79.4 ms",
        "author": "Karpukhin et al.",
        "wrong_author": "Hu et al.",
        "direction_pos": "outperforms",
        "direction_neg": "trails",
    },
    {
        "family": "lora_peft",
        "method": "LoRA low-rank adaptation",
        "other_method": "full parameter fine-tuning",
        "dataset": "MNLI",
        "other_dataset": "FEVER",
        "metric": "accuracy",
        "val": "88.7%",
        "near_val": "82.3%",
        "unit_bad": "88.7 s",
        "author": "Hu et al.",
        "wrong_author": "Touvron et al.",
        "direction_pos": "matches",
        "direction_neg": "degrades",
    },
    {
        "family": "dpo_align",
        "method": "Direct Preference Optimization",
        "other_method": "PPO reinforcement learning",
        "dataset": "AlpacaEval",
        "other_dataset": "COCO",
        "metric": "win rate",
        "val": "61.2%",
        "near_val": "54.0%",
        "unit_bad": "61.2x",
        "author": "Rafailov et al.",
        "wrong_author": "Radford et al.",
        "direction_pos": "improves",
        "direction_neg": "lowers",
    },
    {
        "family": "gptq_quant",
        "method": "GPTQ 4-bit weight quantization",
        "other_method": "16-bit floating point baseline",
        "dataset": "WikiText2",
        "other_dataset": "GSM8K",
        "metric": "inference speedup",
        "val": "3.2x",
        "near_val": "6.4x",
        "unit_bad": "3.2%",
        "author": "Frantar et al.",
        "wrong_author": "Shinn et al.",
        "direction_pos": "improves",
        "direction_neg": "reduces",
    },
    {
        "family": "tree_of_thoughts",
        "method": "Tree of Thoughts search",
        "other_method": "single-pass greedy decoding",
        "dataset": "GameOf24",
        "other_dataset": "ImageNet",
        "metric": "solve rate",
        "val": "74.0%",
        "near_val": "49.0%",
        "unit_bad": "74.0 GB",
        "author": "Yao et al.",
        "wrong_author": "Vaswani et al.",
        "direction_pos": "improves",
        "direction_neg": "reduces",
    },
]


def generate_balanced_calibration_dataset(output_path: Path = CALIBRATION_DATA_PATH) -> List[Dict[str, Any]]:
    """Build 600 balanced labeled NLI pairs (200 entailment, 200 neutral, 200 contradiction) grouped by family."""
    pairs: List[Dict[str, Any]] = []
    idx_counter = 1

    # 10 topic families * 20 variants * 3 labels = 600 pairs.
    # First 6 families -> calibration (360 pairs, 120 per label); remaining 4 -> test (240 pairs, 80 per label).
    for fam_idx, tpl in enumerate(_TOPIC_TEMPLATES):
        split = "calibration" if fam_idx < 6 else "test"
        m = tpl["method"]
        om = tpl["other_method"]
        ds = tpl["dataset"]
        ods = tpl["other_dataset"]
        metric = tpl["metric"]
        val = tpl["val"]
        near_val = tpl["near_val"]
        unit_bad = tpl["unit_bad"]
        auth = tpl["author"]
        w_auth = tpl["wrong_author"]
        d_pos = tpl["direction_pos"]
        d_neg = tpl["direction_neg"]

        for rep in range(20):
            tag = f"run-{rep + 1}"
            premise = (
                f"{auth} demonstrate on {ds} ({tag}) that {m} {d_pos} {metric} over {om}, "
                f"reaching {val} under controlled single-turn evaluation while maintaining stable memory overhead."
            )

            # 1. Entailment variants (20 per family -> 200 total)
            if rep % 4 == 0:
                ent_hyp = f"On {ds}, {m} reaches {val} {metric} and {d_pos} {om}."
                subcat = "direct_numerical_entailment"
            elif rep % 4 == 1:
                ent_hyp = f"{auth} report that {m} {d_pos} {om} on {ds}."
                subcat = "attributed_entailment"
            elif rep % 4 == 2:
                ent_hyp = f"In controlled {ds} evaluation ({tag}), {m} achieves {val} {metric}."
                subcat = "paraphrase_entailment"
            else:
                ent_hyp = f"{m} demonstrates {val} {metric} under controlled evaluation on {ds}."
                subcat = "compressed_entailment"

            # 2. Neutral variants (20 per family -> 200 total: missing context / unstated dataset / extra parameter)
            if rep % 4 == 0:
                neu_hyp = f"{m} reduces deployment cost across clinical hospital environments on {ds}."
                subcat = "insufficient_context_domain"
            elif rep % 4 == 1:
                neu_hyp = f"{m} requires 64 A100 GPUs for three weeks of pretraining prior to {ds} evaluation."
                subcat = "unstated_compute"
            elif rep % 4 == 2:
                neu_hyp = f"{m} yields human-preference ratings above 90% in multilingual European surveys."
                subcat = "unstated_generalization"
            else:
                neu_hyp = f"{auth} plan to release a quantized mobile checkpoint of {m} next year."
                subcat = "future_plan_neutral"

            # 3. Contradiction variants (20 per family -> 200 total: near-miss numbers, unit mismatch, wrong attribution, reversed comparison)
            if rep % 5 == 0:
                con_hyp = f"{m} achieves {near_val} {metric} on {ds}."
                subcat = "near_miss_number"
            elif rep % 5 == 1:
                con_hyp = f"{m} achieves {unit_bad} on {ds}."
                subcat = "unit_mismatch"
            elif rep % 5 == 2:
                con_hyp = f"{m} {d_neg} {metric} compared to {om} on {ds}."
                subcat = "reversed_comparison"
            elif rep % 5 == 3:
                con_hyp = f"{w_auth} report {val} {metric} for {m} on {ds}."
                subcat = "wrong_attribution"
            else:
                con_hyp = f"{m} achieves {val} {metric} on {ods} rather than {ds}."
                subcat = "wrong_dataset"

            pairs.append({
                "id": f"nli-{idx_counter:04d}",
                "split": split,
                "family": tpl["family"],
                "label": "entailment",
                "subcategory": f"{subcat}",
                "premise": premise,
                "hypothesis": ent_hyp,
            })
            idx_counter += 1

            pairs.append({
                "id": f"nli-{idx_counter:04d}",
                "split": split,
                "family": tpl["family"],
                "label": "neutral",
                "subcategory": f"{subcat}",
                "premise": premise,
                "hypothesis": neu_hyp,
            })
            idx_counter += 1

            pairs.append({
                "id": f"nli-{idx_counter:04d}",
                "split": split,
                "family": tpl["family"],
                "label": "contradiction",
                "subcategory": f"{subcat}",
                "premise": premise,
                "hypothesis": con_hyp,
            })
            idx_counter += 1

    output_path.write_text(json.dumps(pairs, indent=2), encoding="utf-8")
    return pairs


def _score_pairs_with_model(pairs: List[Dict[str, Any]], model_name: Optional[str] = None) -> List[Dict[str, float]]:
    """Run NLI forward pass using validated id2label mapping, returning raw class probabilities."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    m_name = model_name or settings.NLI_MODEL
    tokenizer = AutoTokenizer.from_pretrained(m_name)
    model = AutoModelForSequenceClassification.from_pretrained(m_name)
    model.eval()
    label_map = resolve_nli_label_map(getattr(model.config, "id2label", {}))

    probs_out: List[Dict[str, float]] = []
    batch_size = 32
    for i in range(0, len(pairs), batch_size):
        batch = pairs[i : i + batch_size]
        inputs = tokenizer(
            [x["premise"] for x in batch],
            [x["hypothesis"] for x in batch],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        with torch.no_grad():
            probs = torch.softmax(model(**inputs).logits, dim=-1).cpu()
        for j in range(len(batch)):
            row = probs[j]
            e_p = float(row[label_map["entailment"]])
            c_p = float(row[label_map["contradiction"]])
            n_p = float(row[label_map["neutral"]]) if "neutral" in label_map else max(0.0, 1.0 - e_p - c_p)
            probs_out.append({"entailment": e_p, "contradiction": c_p, "neutral": n_p})
    return probs_out


def _score_pairs_fast(pairs: List[Dict[str, Any]]) -> List[Dict[str, float]]:
    """Deterministic lightweight scorer combining token overlap, numerical check, and author alignment."""
    import re
    out: List[Dict[str, float]] = []
    for item in pairs:
        prem = item["premise"]
        hyp = item["hypothesis"]
        num_status, num_reasons = check_numerical_assertion(hyp, prem)
        auth_err = check_author_attribution(hyp, prem)
        if auth_err or (num_status == "failed" and any("conflict" in r for r in num_reasons)):
            out.append({"entailment": 0.05, "contradiction": 0.90, "neutral": 0.05})
            continue
        if num_status == "failed":
            out.append({"entailment": 0.15, "contradiction": 0.10, "neutral": 0.75})
            continue
        p_toks = {t for t in re.findall(r"[a-z0-9]+", prem.lower()) if len(t) > 2}
        h_toks = {t for t in re.findall(r"[a-z0-9]+", hyp.lower()) if len(t) > 2}
        overlap = (len(p_toks & h_toks) / len(h_toks)) if h_toks else 0.0
        if overlap >= 0.72:
            out.append({"entailment": min(0.97, 0.55 + overlap * 0.4), "contradiction": 0.02, "neutral": 0.15})
        else:
            out.append({"entailment": 0.25, "contradiction": 0.10, "neutral": 0.65})
    return out


def _evaluate_thresholds(
    pairs: List[Dict[str, Any]],
    probs: List[Dict[str, float]],
    entail_thresh: float,
    contra_thresh: float,
) -> Dict[str, Any]:
    labels = ("entailment", "neutral", "contradiction")
    confusion = {gold: {pred: 0 for pred in labels} for gold in labels}

    for item, p in zip(pairs, probs):
        gold = item["label"]
        num_status, num_reasons = check_numerical_assertion(item["hypothesis"], item["premise"])
        auth_err = check_author_attribution(item["hypothesis"], item["premise"])
        has_conflict = bool(auth_err) or (num_status == "failed" and any("conflict" in r for r in num_reasons))
        if has_conflict or p["contradiction"] >= contra_thresh:
            pred = "contradiction"
        elif num_status == "failed":
            pred = "neutral"
        elif p["entailment"] >= entail_thresh:
            pred = "entailment"
        else:
            pred = "neutral"
        confusion[gold][pred] += 1

    f1_scores = {}
    for lbl in labels:
        tp = confusion[lbl][lbl]
        fp = sum(confusion[g][lbl] for g in labels if g != lbl)
        fn = sum(confusion[lbl][p] for p in labels if p != lbl)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_scores[lbl] = round((2 * prec * rec) / (prec + rec), 4) if (prec + rec) > 0 else 0.0

    macro_f1 = round(sum(f1_scores.values()) / len(labels), 4)
    total = len(pairs)
    acc = round(sum(confusion[l][l] for l in labels) / total, 4) if total else 0.0
    return {
        "entail_threshold": entail_thresh,
        "contradiction_threshold": contra_thresh,
        "macro_f1": macro_f1,
        "accuracy": acc,
        "per_label_f1": f1_scores,
        "confusion_matrix": confusion,
    }


def run_calibration(
    *,
    dataset_path: Path = CALIBRATION_DATA_PATH,
    model_name: Optional[str] = None,
    fast: bool = False,
) -> Dict[str, Any]:
    """Tune thresholds solely on `calibration` split and report held-out `test` split metrics."""
    if not dataset_path.exists():
        pairs = generate_balanced_calibration_dataset(dataset_path)
    else:
        pairs = json.loads(dataset_path.read_text(encoding="utf-8"))

    cal_pairs = [p for p in pairs if p["split"] == "calibration"]
    test_pairs = [p for p in pairs if p["split"] == "test"]

    scorer = _score_pairs_fast if fast else (lambda ps: _score_pairs_with_model(ps, model_name=model_name))
    cal_probs = scorer(cal_pairs)
    test_probs = scorer(test_pairs)

    best_res: Optional[Dict[str, Any]] = None
    for e_th in (0.65, 0.70, 0.75, 0.80, 0.85):
        for c_th in (0.60, 0.65, 0.70, 0.75):
            cand = _evaluate_thresholds(cal_pairs, cal_probs, e_th, c_th)
            if best_res is None or cand["macro_f1"] > best_res["macro_f1"]:
                best_res = cand

    assert best_res is not None
    test_res = _evaluate_thresholds(
        test_pairs,
        test_probs,
        best_res["entail_threshold"],
        best_res["contradiction_threshold"],
    )
    active_model = model_name or settings.NLI_MODEL
    profile = getattr(settings, "NLI_CALIBRATION_PROFILES", {}).get(active_model, {})

    return {
        "model": active_model,
        "mode": "fast_heuristic_numeric" if fast else "transformer_nli",
        "dataset_total": len(pairs),
        "calibration_size": len(cal_pairs),
        "test_size": len(test_pairs),
        "configured_profile": profile,
        "tuned_on_calibration": best_res,
        "heldout_test": test_res,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calibrate NLI thresholds strictly on the calibration split.")
    parser.add_argument("--generate", action="store_true", help="Regenerate the 600-pair balanced NLI dataset.")
    parser.add_argument("--fast", action="store_true", help="Run fast deterministic heuristic+numeric check.")
    parser.add_argument("--model", default=None, help="Override NLI HuggingFace model identifier.")
    args = parser.parse_args()

    if args.generate or not CALIBRATION_DATA_PATH.exists():
        generated = generate_balanced_calibration_dataset(CALIBRATION_DATA_PATH)
        print(f"Generated {len(generated)} balanced NLI pairs -> {CALIBRATION_DATA_PATH}")

    report = run_calibration(model_name=args.model, fast=args.fast)
    print(json.dumps(report, indent=2))
