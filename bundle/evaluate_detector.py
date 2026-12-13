#!/usr/bin/env python3
"""
مِرصد — تقييم الكاشف والمُحسّن (Detector & Humanizer Evaluation)
==================================================================
يستدعي نقطتي /detect و /humanize من خادم الـFastAPI المنشور (العقد الموثّق في
README.md لمستودع NLU-BFCAI)، يقيس أداء الكاشف (Precision / Recall / F1 /
Accuracy + مصفوفة الالتباس) على مجموعة اختبار AIRABIC، ثم يقيس فعالية المُحسّن
(نسبة خفض درجة الذكاء الاصطناعي)، ويكتب النتائج في ملف بنفس شكل benchmarks.json
تماماً — جاهز لاستبدال النسخة التوضيحية (is_placeholder) في المستودع مباشرة.

التثبيت:
    pip install pandas openpyxl requests

الاستخدام الأساسي:
    python evaluate_detector.py --api-base https://YOUR-SPACE.hf.space \
        --test-file Arabic_AI_Detector_Test_Set_40.xlsx

ملاحظات:
    - الـSpace الساكن (مجاني) قد يستغرق حتى ~45 ثانية ليستيقظ على أول طلب؛
      هذا طبيعي ولا يعني تعطل الخادم (رفعنا المهلة الافتراضية لتستوعب ذلك).
    - النسب في الاستجابة تُقرأ 0-100 وتُصحَّح تلقائياً لو وصلت بصيغة 0-1،
      بنفس منطق clampScore في api.js.
    - لتقييم الكاشف فقط بدون المُحسّن: أضف --skip-humanizer.
    - تذكّري ملاحظة ملف الاختبار: تأكدي إن مفيش overlap بين نصوص الاختبار
      وبيانات تدريب الـdetector قبل اعتماد الأرقام النهائية في العرض.
"""
import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests


# ---------------------------------------------------------------------------
# أدوات مساعدة
# ---------------------------------------------------------------------------

def clamp_score(value):
    """يطابق clampScore في api.js: يقبل 0-1 أو 0-100 ويعيد نسبة بمنزلة عشرية واحدة."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return 0.0
    scaled = num * 100 if 0 <= num <= 1 else num
    return round(min(100.0, max(0.0, scaled)), 1)


def call_with_retry(session, url, payload, timeout, retries):
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            resp = session.post(url, json=payload, timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:  # noqa: BLE001 - نريد إعادة المحاولة لأي خطأ شبكة/HTTP
            last_err = exc
            if attempt < retries:
                wait = min(10, 2 ** attempt)
                print(f"    (محاولة {attempt} فشلت: {exc} — إعادة المحاولة بعد {wait}s)", file=sys.stderr)
                time.sleep(wait)
    raise RuntimeError(f"فشل الاتصال بـ {url} بعد {retries} محاولات: {last_err}")


def load_test_set(path):
    df = pd.read_excel(path, sheet_name="Test Set")
    required = {"sample_id", "text", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"الأعمدة الناقصة في ملف الاختبار: {missing}")
    df["label"] = df["label"].astype(str).str.strip()
    bad = set(df["label"].unique()) - {"Human", "AI"}
    if bad:
        raise ValueError(f"قيم غير متوقعة في عمود label: {bad} (المتوقع Human أو AI فقط)")
    return df


# ---------------------------------------------------------------------------
# تقييم الكاشف
# ---------------------------------------------------------------------------

def evaluate_detector(df, api_base, threshold, session, timeout, retries):
    rows = []
    for _, row in df.iterrows():
        data = call_with_retry(
            session, f"{api_base}/detect",
            {"text": str(row["text"]), "threshold": float(threshold)},
            timeout, retries,
        )
        score = clamp_score(data.get("overall_ai_score", 0))
        predicted = "AI" if score >= threshold else "Human"
        correct = predicted == row["label"]
        rows.append({
            "sample_id": row["sample_id"],
            "true_label": row["label"],
            "overall_ai_score": score,
            "predicted_label": predicted,
            "correct": correct,
            "_chunks": data.get("chunks", []),
        })
        mark = "✓" if correct else f"✗ توقع {predicted}"
        print(f"  {row['sample_id']}: الحقيقي={row['label']:<5} الدرجة={score:5.1f}%  {mark}")
    return rows


def confusion_and_f1(rows):
    """AI هي الفئة الموجبة (positive class)، كما في منهجية ملف الاختبار."""
    tp = sum(1 for r in rows if r["true_label"] == "AI" and r["predicted_label"] == "AI")
    fp = sum(1 for r in rows if r["true_label"] == "Human" and r["predicted_label"] == "AI")
    fn = sum(1 for r in rows if r["true_label"] == "AI" and r["predicted_label"] == "Human")
    tn = sum(1 for r in rows if r["true_label"] == "Human" and r["predicted_label"] == "Human")
    total = tp + fp + fn + tn
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy = (tp + tn) / total if total else 0.0
    return {
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "accuracy": round(accuracy, 3),
        "test_size": total,
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


# ---------------------------------------------------------------------------
# تقييم المُحسّن (نسب التحسن / الخفض)
# ---------------------------------------------------------------------------

def evaluate_humanizer(df, api_base, threshold, session, timeout, retries, sample_n):
    ai_rows = df[df["label"] == "AI"].head(sample_n)
    results = []
    for _, row in ai_rows.iterrows():
        text = str(row["text"])
        detect_data = call_with_retry(
            session, f"{api_base}/detect",
            {"text": text, "threshold": float(threshold)},
            timeout, retries,
        )
        before_score = clamp_score(detect_data.get("overall_ai_score", 0))
        chunks = detect_data.get("chunks", [])
        if not chunks:
            print(f"  {row['sample_id']}: لا توجد مقاطع من /detect — تم تخطيها")
            continue

        hum_data = call_with_retry(
            session, f"{api_base}/humanize",
            {"chunks": chunks, "threshold": float(threshold)}, timeout, retries,
        )
        after_score = clamp_score(hum_data.get("overall_ai_score", before_score))
        hum_chunks = hum_data.get("chunks", [])
        rewritten = sum(1 for c in hum_chunks if c.get("was_rewritten"))
        # This measures unchanged chunks, not semantic meaning preservation.
        unchanged_chunk_pct = round((1 - rewritten / len(hum_chunks)) * 100, 1) if hum_chunks else 100.0

        results.append({
            "sample_id": row["sample_id"],
            "before": before_score,
            "after": after_score,
            "chunks_total": len(hum_chunks),
            "chunks_rewritten": rewritten,
            "unchanged_chunk_pct": unchanged_chunk_pct,
            "flagged_before": before_score >= threshold,
            "flagged_after": after_score >= threshold,
        })
        print(f"  {row['sample_id']}: {before_score:5.1f}% → {after_score:5.1f}%  "
              f"(أُعيدت صياغة {rewritten}/{len(hum_chunks)} مقطع)")
    return results


def summarize_humanizer(results):
    if not results:
        return None
    return {
        "chunks_tested": sum(r["chunks_total"] for r in results),
        "flagged_before": sum(1 for r in results if r["flagged_before"]),
        "flagged_after": sum(1 for r in results if r["flagged_after"]),
        "avg_score_drop": round(sum(r["before"] - r["after"] for r in results) / len(results), 1),
        "unchanged_chunk_pct": round(sum(r["unchanged_chunk_pct"] for r in results) / len(results), 1),
    }


def build_score_reduction(humanizer_results, top_n=4):
    ranked = sorted(humanizer_results, key=lambda r: r["before"] - r["after"], reverse=True)
    return [{"name": r["sample_id"], "before": r["before"], "after": r["after"]} for r in ranked[:top_n]]


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="تقييم كاشف ومُحسّن النصوص العربية (مِرصد) على مجموعة اختبار AIRABIC",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--api-base", required=True, help="رابط الخادم، مثال: https://your-space.hf.space")
    parser.add_argument("--test-file", default="Arabic_AI_Detector_Test_Set_40.xlsx")
    parser.add_argument("--threshold", type=float, default=60.0, help="نفس عتبة الواجهة (افتراضياً 60)")
    parser.add_argument("--humanize-sample", type=int, default=20,
                         help="كم عينة AI تُستخدم لتقييم المُحسّن (افتراضياً كل عينات AI)")
    parser.add_argument("--out-json", default="benchmarks_measured.json")
    parser.add_argument("--out-csv", default="detector_predictions.csv")
    parser.add_argument("--timeout", type=float, default=60.0,
                         help="مهلة الطلب بالثواني (الـSpace الساكن يحتاج وقتاً ليستيقظ)")
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--skip-humanizer", action="store_true", help="تقييم الكاشف فقط")
    args = parser.parse_args()

    api_base = args.api_base.rstrip("/")
    session = requests.Session()

    print(f"تحميل مجموعة الاختبار من {args.test_file} ...")
    df = load_test_set(args.test_file)
    n_ai = int((df["label"] == "AI").sum())
    n_human = int((df["label"] == "Human").sum())
    print(f"عدد العينات: {len(df)}  ({n_ai} AI / {n_human} Human)\n")
    print("تنبيه: أول طلب قد يستغرق حتى 45 ثانية لو الـSpace نايم — الانتظار طبيعي.\n")

    print("== تقييم الكاشف (Detector) ==")
    detector_rows = evaluate_detector(df, api_base, args.threshold, session, args.timeout, args.retries)
    detector_metrics = confusion_and_f1(detector_rows)
    print("\n== نتائج الكاشف ==")
    print(json.dumps(detector_metrics, ensure_ascii=False, indent=2))

    humanizer_summary, score_reduction = None, []
    if not args.skip_humanizer:
        print("\n== تقييم المُحسّن (Humanizer) ==")
        humanizer_results = evaluate_humanizer(
            df, api_base, args.threshold, session, args.timeout, args.retries, args.humanize_sample
        )
        humanizer_summary = summarize_humanizer(humanizer_results)
        if humanizer_summary:
            print("\n== نتائج المُحسّن ==")
            print(json.dumps(humanizer_summary, ensure_ascii=False, indent=2))
            score_reduction = build_score_reduction(humanizer_results)

    benchmarks = {
        "schema_version": 1,
        "is_placeholder": False,
        "updated_at": date.today().isoformat(),
        "dataset": f"AIRABIC — {len(df)} عينة خارجية ({n_ai} AI / {n_human} Human، فصحى)، غير مُستخدمة في تدريب النموذج (يُرجى التأكيد)",
        "models": {"detector": "AraBERTv02", "humanizer": "AraT5-base", "threshold": args.threshold},
        "detector": detector_metrics,
    }
    if humanizer_summary:
        benchmarks["humanizer"] = humanizer_summary
    if score_reduction:
        benchmarks["score_reduction"] = score_reduction
    benchmarks["notes"] = (
        "نتائج مقاسة فعلياً على مجموعة اختبار AIRABIC الخارجية عبر evaluate_detector.py. "
        "راجعي ملاحظة احتمال التداخل مع بيانات التدريب في ملف الاختبار قبل اعتماد الأرقام في العرض النهائي."
    )

    Path(args.out_json).write_text(json.dumps(benchmarks, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(detector_rows).drop(columns=["_chunks"], errors="ignore").to_csv(
        args.out_csv, index=False, encoding="utf-8-sig"
    )

    print(f"\nتم الحفظ:")
    print(f"  - {args.out_json}  → انسخي محتواه مباشرة فوق benchmarks.json في المستودع")
    print(f"  - {args.out_csv}   → تفاصيل كل عينة (للمراجعة أو للعرض)")


if __name__ == "__main__":
    main()
