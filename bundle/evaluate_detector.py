import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd
from gradio_client import Client


def clamp_score(value):
    try:
        num = float(value)
    except (TypeError, ValueError):
        return 0.0
    scaled = num * 100 if 0 <= num <= 1 else num
    return round(min(100.0, max(0.0, scaled)), 1)


def predict_with_retry(client, api_name, *args, retries=3):
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            return client.predict(*args, api_name=api_name)
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                wait = min(10, 2 ** attempt)
                print(
                    f"    Attempt {attempt} failed: {exc}. Retrying in {wait}s.",
                    file=sys.stderr,
                )
                time.sleep(wait)
    raise RuntimeError(
        f"Gradio call {api_name} failed after {retries} attempts: {last_err}"
    )


def load_test_set(path):
    df = pd.read_excel(path, sheet_name="Test Set")
    required = {"sample_id", "text", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required test-set columns: {missing}")

    df = df.copy()
    df["label"] = df["label"].astype(str).str.strip()
    bad = set(df["label"].unique()) - {"Human", "AI"}
    if bad:
        raise ValueError(
            f"Unexpected label values: {bad}. Expected only Human or AI."
        )

    if df["text"].isna().any() or df["text"].astype(str).str.strip().eq("").any():
        raise ValueError("The test set contains empty text rows.")
    if df["sample_id"].duplicated().any():
        raise ValueError("The test set contains duplicate sample_id values.")
    return df


def detect_one(client, text, threshold, retries):
    response = predict_with_retry(
        client, "/detect", text, float(threshold), retries=retries
    )
    # detect_api returns (detection JSON, chunks JSON) to the two UI outputs.
    if isinstance(response, (tuple, list)):
        response = response[0]
    if not isinstance(response, dict):
        raise TypeError(f"Unexpected /detect response type: {type(response).__name__}")
    return response


def evaluate_detector(df, client, threshold, retries):
    rows = []
    for _, row in df.iterrows():
        data = detect_one(client, str(row["text"]), threshold, retries)
        score = clamp_score(data.get("overall_ai_score", 0))
        predicted = "AI" if score >= threshold else "Human"
        correct = predicted == row["label"]

        rows.append({
            "sample_id": row["sample_id"],
            "true_label": row["label"],
            "overall_ai_score": score,
            "predicted_label": predicted,
            "correct": bool(correct),
        })
        mark = "PASS" if correct else f"FAIL (predicted {predicted})"
        print(
            f"  {row['sample_id']}: actual={row['label']:<5} "
            f"score={score:5.1f}%  {mark}"
        )
    return rows


def confusion_and_f1(rows):
    """Calculate metrics with AI as the positive class."""
    tp = sum(
        1 for r in rows
        if r["true_label"] == "AI" and r["predicted_label"] == "AI"
    )
    fp = sum(
        1 for r in rows
        if r["true_label"] == "Human" and r["predicted_label"] == "AI"
    )
    fn = sum(
        1 for r in rows
        if r["true_label"] == "AI" and r["predicted_label"] == "Human"
    )
    tn = sum(
        1 for r in rows
        if r["true_label"] == "Human" and r["predicted_label"] == "Human"
    )

    total = tp + fp + fn + tn
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) else 0.0
    )
    accuracy = (tp + tn) / total if total else 0.0

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round(accuracy, 4),
        "test_size": total,
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def evaluate_humanizer(df, client, threshold, retries, sample_n):
    ai_rows = df[df["label"] == "AI"].head(sample_n)
    results = []

    for _, row in ai_rows.iterrows():
        data = detect_one(client, str(row["text"]), threshold, retries)
        before_score = clamp_score(data.get("overall_ai_score", 0))
        chunks = data.get("chunks", [])
        if not chunks:
            print(f"  {row['sample_id']}: /detect returned no chunks. Skipping.")
            continue

        hum_data = predict_with_retry(
            client, "/humanize", chunks, float(threshold), retries=retries
        )
        after_score = clamp_score(hum_data.get("overall_ai_score", before_score))
        hum_chunks = hum_data.get("chunks", [])
        rewritten = sum(1 for chunk in hum_chunks if chunk.get("was_rewritten"))
        unchanged_pct = (
            round((1 - rewritten / len(hum_chunks)) * 100, 1)
            if hum_chunks else 100.0
        )

        results.append({
            "sample_id": row["sample_id"],
            "before": before_score,
            "after": after_score,
            "chunks_total": len(hum_chunks),
            "chunks_rewritten": rewritten,
            "unchanged_chunk_pct": unchanged_pct,
            "flagged_before": before_score >= threshold,
            "flagged_after": after_score >= threshold,
        })
        print(
            f"  {row['sample_id']}: {before_score:5.1f}% -> {after_score:5.1f}% "
            f"({rewritten}/{len(hum_chunks)} chunks rewritten)"
        )
    return results


def summarize_humanizer(results):
    if not results:
        return None
    return {
        "samples_tested": len(results),
        "chunks_tested": sum(r["chunks_total"] for r in results),
        "flagged_before": sum(1 for r in results if r["flagged_before"]),
        "flagged_after": sum(1 for r in results if r["flagged_after"]),
        "avg_score_drop": round(
            sum(r["before"] - r["after"] for r in results) / len(results), 1
        ),
        "unchanged_chunk_pct": round(
            sum(r["unchanged_chunk_pct"] for r in results) / len(results), 1
        ),
    }


def build_score_reduction(results, top_n=4):
    ranked = sorted(
        results, key=lambda row: row["before"] - row["after"], reverse=True
    )
    return [
        {"name": row["sample_id"], "before": row["before"], "after": row["after"]}
        for row in ranked[:top_n]
    ]


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the Arabic AI detector and optional humanizer."
    )
    parser.add_argument(
        "--space",
        default="https://omnia-nakip-mirsad-backend.hf.space",
        help="Hugging Face Space URL or repo ID.",
    )
    parser.add_argument(
        "--test-file", default="Arabic_AI_Detector_Test_Set_40.xlsx"
    )
    parser.add_argument("--threshold", type=float, default=60.0)
    parser.add_argument("--humanize-sample", type=int, default=20)
    parser.add_argument("--out-json", default="benchmarks_measured.json")
    parser.add_argument("--out-csv", default="detector_predictions.csv")
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument(
        "--skip-humanizer",
        action="store_true",
        help="Evaluate only the detector while AraT5 is unavailable.",
    )
    args = parser.parse_args()

    df = load_test_set(args.test_file)
    n_ai = int((df["label"] == "AI").sum())
    n_human = int((df["label"] == "Human").sum())

    print(f"Connecting to Gradio Space: {args.space}")
    client = Client(args.space)
    print(f"Samples: {len(df)} ({n_ai} AI / {n_human} Human)")
    print(f"Threshold: {args.threshold}%")
    print("The first request may take longer while the Space wakes up.\n")

    print("== Detector evaluation ==")
    detector_rows = evaluate_detector(
        df, client, args.threshold, args.retries
    )
    detector_metrics = confusion_and_f1(detector_rows)

    print("\n== Detector results ==")
    print(json.dumps(detector_metrics, ensure_ascii=False, indent=2))

    humanizer_summary = None
    score_reduction = []
    if not args.skip_humanizer:
        print("\n== Humanizer evaluation ==")
        humanizer_results = evaluate_humanizer(
            df, client, args.threshold, args.retries, args.humanize_sample
        )
        humanizer_summary = summarize_humanizer(humanizer_results)
        if humanizer_summary:
            print("\n== Humanizer results ==")
            print(json.dumps(humanizer_summary, ensure_ascii=False, indent=2))
            score_reduction = build_score_reduction(humanizer_results)

    benchmarks = {
        "schema_version": 1,
        "is_placeholder": False,
        "updated_at": date.today().isoformat(),
        "dataset": (
            f"AIRABIC - {len(df)} provisional external samples "
            f"({n_ai} AI / {n_human} Human); check for overlap with training data."
        ),
        "models": {
            "detector": "AraBERTv02",
            "humanizer": "AraT5-base",
            "threshold": args.threshold,
        },
        "detector": detector_metrics,
        "notes": (
            "Measured using the deployed Gradio Space and the AIRABIC 40-sample "
            "provisional test set. Confirm no exact or near-duplicate overlap "
            "with training data before presenting as a final benchmark."
        ),
    }
    if humanizer_summary:
        benchmarks["humanizer"] = humanizer_summary
    if score_reduction:
        benchmarks["score_reduction"] = score_reduction

    Path(args.out_json).write_text(
        json.dumps(benchmarks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    pd.DataFrame(detector_rows).to_csv(
        args.out_csv, index=False, encoding="utf-8-sig"
    )

    print("\nSaved output files:")
    print(f"  - {args.out_json}")
    print(f"  - {args.out_csv}")


if __name__ == "__main__":
    main()
