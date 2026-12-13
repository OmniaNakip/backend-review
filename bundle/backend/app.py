"""
مِرصد — خادم الكاشف والمُحسّن (FastAPI)
==========================================
يطابق العقد الموثّق في README.md لمستودع NLU-BFCAI بالظبط:
  POST /detect    {text}                       -> {overall_ai_score, chunks:[{id,text,ai_prob,is_ai}]}
  POST /humanize  {chunks, threshold}           -> {previous_ai_score, overall_ai_score, chunks:[{..., was_rewritten}]}

الكاشف (AraBERTv02):
  - مبني بالظبط على detector_training.ipynb: aubmindlab/bert-base-arabertv02 + ArabertPreprocessor
    + AutoModelForSequenceClassification (id2label={0:"human",1:"ai"}).
  - الأوزان تتحمّل تلقائياً من Google Drive (DETECTOR_FOLDER_ID) أول مرة السيرفر يشتغل.

المُحسّن (AraT5-base):
  - لسه مش موصول — HUMANIZER_FOLDER_ID فاضي. حطي رابط مجلد آلاء في متغير البيئة ده
    (أو عدّلي DEFAULT_HUMANIZER_FOLDER_ID تحت) وهيشتغل من غير أي تعديل تاني في الكود.
    لحد ما يتحط، /humanize بترجع 503 برسالة واضحة بدل ما تكسر.

التشغيل محلياً:
    pip install -r requirements.txt
    uvicorn app:app --host 0.0.0.0 --port 7860
"""
import os
import re
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# الإعدادات
# ---------------------------------------------------------------------------

# من رابط Drive اللي بعتيه: drive.google.com/drive/folders/<ID>
DEFAULT_DETECTOR_FOLDER_ID = "1idp3TCcHrkog56Y5PuMBff9nF76G0ngf"
DEFAULT_HUMANIZER_FOLDER_ID = ""  # هتحطي هنا (أو في env) رابط مجلد آلاء لما يوصلك

DETECTOR_FOLDER_ID = os.environ.get("DETECTOR_FOLDER_ID", DEFAULT_DETECTOR_FOLDER_ID).strip()
HUMANIZER_FOLDER_ID = os.environ.get("HUMANIZER_FOLDER_ID", DEFAULT_HUMANIZER_FOLDER_ID).strip()

DETECTOR_DIR = Path(os.environ.get("DETECTOR_DIR", "models/detector"))
HUMANIZER_DIR = Path(os.environ.get("HUMANIZER_DIR", "models/humanizer"))

DETECTOR_BASE_MODEL = "aubmindlab/bert-base-arabertv02"  # لازم يفضل نفسه بتاع التدريب (علشان الـ preprocessor)
MAX_LEN = 256
AI_LABEL_PREFIX = "ai"  # id2label في النوتبوك: {0:"human", 1:"ai"} — المقارنة case-insensitive تحت

ALLOWED_ORIGINS = [
    o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "https://ahmed-hazem-1.github.io").split(",") if o.strip()
]

app = FastAPI(title="مِرصد API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# تحميل الأوزان (مرة واحدة، عند أول استخدام — lazy loading)
# ---------------------------------------------------------------------------

_detector_pipeline = None
_detector_prep = None
_humanizer_tokenizer = None
_humanizer_model = None


def _download_drive_folder(folder_id: str, dest: Path) -> bool:
    """يحمّل مجلد Drive بالكامل (gdown) لو لسه مش محمّل. يرجع False لو مفيش ID."""
    if not folder_id:
        return False
    if dest.exists() and any(dest.iterdir()):
        return True
    dest.mkdir(parents=True, exist_ok=True)
    import gdown  # استيراد هنا عشان السيرفر يشتغل حتى لو gdown مش مستخدمة فعلياً بعد

    gdown.download_folder(id=folder_id, output=str(dest), quiet=False, use_cookies=False)
    if not any(dest.iterdir()):
        raise RuntimeError(
            f"فشل تحميل مجلد Drive ({folder_id}) — تأكدي إن صلاحية المشاركة 'Anyone with the link'."
        )
    return True


def get_detector():
    """يرجّع (pipeline تصنيف, ArabertPreprocessor) محمّلين مرة واحدة فقط."""
    global _detector_pipeline, _detector_prep
    if _detector_pipeline is None:
        ok = _download_drive_folder(DETECTOR_FOLDER_ID, DETECTOR_DIR)
        if not ok:
            raise HTTPException(503, "نموذج الكاشف غير مهيأ: DETECTOR_FOLDER_ID مفقود.")
        import torch
        from transformers import pipeline
        from arabert.preprocess import ArabertPreprocessor

        _detector_prep = ArabertPreprocessor(model_name=DETECTOR_BASE_MODEL)
        _detector_pipeline = pipeline(
            "text-classification",
            model=str(DETECTOR_DIR),
            tokenizer=str(DETECTOR_DIR),
            truncation=True,
            max_length=MAX_LEN,
            device=0 if torch.cuda.is_available() else -1,
        )
    return _detector_pipeline, _detector_prep


def get_humanizer():
    """يرجّع (tokenizer, model) بتاع AraT5. يرمي 503 واضح لو HUMANIZER_FOLDER_ID لسه فاضي."""
    global _humanizer_tokenizer, _humanizer_model
    if _humanizer_model is None:
        if not HUMANIZER_FOLDER_ID:
            raise HTTPException(
                503,
                "نموذج المُحسّن غير متاح بعد — ابعتي رابط مجلد Drive بتاع آلاء (AraT5-base) "
                "وحطيه في HUMANIZER_FOLDER_ID.",
            )
        _download_drive_folder(HUMANIZER_FOLDER_ID, HUMANIZER_DIR)
        import torch
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

        _humanizer_tokenizer = AutoTokenizer.from_pretrained(str(HUMANIZER_DIR))
        _humanizer_model = AutoModelForSeq2SeqLM.from_pretrained(str(HUMANIZER_DIR))
        if torch.cuda.is_available():
            _humanizer_model = _humanizer_model.to("cuda")
    return _humanizer_tokenizer, _humanizer_model


# ---------------------------------------------------------------------------
# منطق الكشف
# ---------------------------------------------------------------------------

def ai_score_for_text(text: str) -> float:
    """نسبة AI من 0 إلى 100 لنص كامل (مقطع أو نص بأكمله)."""
    text = text.strip()
    if not text:
        return 0.0
    pipe, prep = get_detector()
    clean = prep.preprocess(text)
    if not clean.strip():
        return 0.0
    out = pipe(clean, truncation=True, max_length=MAX_LEN)[0]
    score = float(out["score"]) * 100.0
    is_ai_label = str(out["label"]).lower().startswith(AI_LABEL_PREFIX)
    return round(score if is_ai_label else 100.0 - score, 1)


_SENTENCE_RE = re.compile(r"[^.!؟\n]+[.!؟]?")


def split_into_chunks(text: str, min_len: int = 20) -> List[str]:
    """تقسيم بسيط لجمل/مقاطع عربية، مع دمج الأجزاء القصيرة جداً بالمقطع التالي."""
    blocks = [b for b in re.split(r"\n+", text) if b.strip()]
    raw_parts: List[str] = []
    for block in blocks:
        raw_parts.extend(m.strip() for m in _SENTENCE_RE.findall(block) if m.strip())
    if not raw_parts:
        return [text.strip()] if text.strip() else []

    merged = [raw_parts[0]]
    for part in raw_parts[1:]:
        if len(merged[-1]) < min_len:
            merged[-1] = f"{merged[-1]} {part}".strip()
        else:
            merged.append(part)
    return merged


# ---------------------------------------------------------------------------
# نماذج الطلب/الاستجابة — نفس أسماء الحقول الموجودة في README بالظبط
# ---------------------------------------------------------------------------

class DetectRequest(BaseModel):
    text: str = Field(..., max_length=20000)
    # Keep chunk labels consistent with the threshold selected in the frontend.
    threshold: float = Field(60.0, ge=30.0, le=90.0)


class Chunk(BaseModel):
    id: int
    text: str
    ai_prob: float
    is_ai: bool


class HumanizedChunk(Chunk):
    was_rewritten: bool


class DetectResponse(BaseModel):
    overall_ai_score: float
    chunks: List[Chunk]


class HumanizeRequest(BaseModel):
    chunks: List[Chunk]
    threshold: float = Field(60.0, ge=30.0, le=90.0)


class HumanizeResponse(BaseModel):
    previous_ai_score: float
    overall_ai_score: float
    chunks: List[HumanizedChunk]


# ---------------------------------------------------------------------------
# المسارات
# ---------------------------------------------------------------------------

@app.get("/")
def health():
    return {
        "status": "ok",
        "service": "مِرصد API",
        "detector_ready": _detector_pipeline is not None,
        "humanizer_configured": bool(HUMANIZER_FOLDER_ID),
    }


@app.post("/detect", response_model=DetectResponse)
def detect(req: DetectRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(400, "النص فارغ.")

    overall = ai_score_for_text(text)
    chunk_texts = split_into_chunks(text)
    chunks: List[Chunk] = []
    for i, chunk_text in enumerate(chunk_texts):
        # Run AraBERT once per chunk; reuse the score for both the score and label.
        chunk_score = ai_score_for_text(chunk_text)
        chunks.append(Chunk(
            id=i,
            text=chunk_text,
            ai_prob=chunk_score,
            is_ai=chunk_score >= req.threshold,
        ))
    return DetectResponse(overall_ai_score=overall, chunks=chunks)


def rewrite_chunk(text: str) -> str:
    """إعادة صياغة مقطع واحد بـ AraT5-base، بنفس معاملات التوليد المتفق عليها."""
    import torch

    tok, model = get_humanizer()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    inputs = tok(text, return_tensors="pt", truncation=True, max_length=MAX_LEN).to(device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_length=MAX_LEN,
            do_sample=True,
            temperature=0.85,
            top_p=0.92,
            num_return_sequences=1,
        )
    rewritten = tok.decode(out[0], skip_special_tokens=True).strip()
    return rewritten or text  # لو التوليد رجع فاضي، نحافظ على النص الأصلي بدل ما نمسحه


@app.post("/humanize", response_model=HumanizeResponse)
def humanize(req: HumanizeRequest):
    # Fail deterministically before running detection, even when no chunk crosses the threshold.
    if not HUMANIZER_FOLDER_ID:
        raise HTTPException(
            status_code=503,
            detail="نموذج المُحسّن غير متاح بعد — لم يتم ضبط HUMANIZER_FOLDER_ID.",
        )
    if not req.chunks:
        raise HTTPException(400, "لا توجد مقاطع لإعادة الصياغة.")

    prev_text = " ".join(c.text for c in req.chunks)
    prev_overall = ai_score_for_text(prev_text)

    new_chunks: List[HumanizedChunk] = []
    for c in req.chunks:
        if c.ai_prob >= req.threshold:
            new_text = rewrite_chunk(c.text)
            new_score = ai_score_for_text(new_text)
            new_chunks.append(HumanizedChunk(
                id=c.id, text=new_text,
                ai_prob=new_score,
                is_ai=new_score >= req.threshold,
                was_rewritten=True,
            ))
        else:
            new_chunks.append(HumanizedChunk(
                id=c.id, text=c.text, ai_prob=c.ai_prob,
                is_ai=c.ai_prob >= req.threshold, was_rewritten=False,
            ))

    new_overall = ai_score_for_text(" ".join(c.text for c in new_chunks))
    return HumanizeResponse(previous_ai_score=prev_overall, overall_ai_score=new_overall, chunks=new_chunks)


# ---------------------------------------------------------------------------
# Hugging Face Gradio Space entrypoint
# ---------------------------------------------------------------------------

import gradio as gr
import uvicorn

# Keep the existing FastAPI endpoints (/ , /detect, /humanize) unchanged.
# The Gradio UI is mounted separately at /ui for a quick manual smoke test.
with gr.Blocks(title="Mirsad Arabic AI Detector") as gradio_demo:
    gr.Markdown("# Mirsad — Arabic AI Detector")
    gr.Markdown("واجهة اختبار بسيطة. الواجهة الأساسية تتصل بمسارات FastAPI: /detect و /humanize.")
    sample_text = gr.Textbox(label="Arabic text", lines=8, placeholder="الصقي النص العربي هنا...")
    detect_button = gr.Button("Detect")
    detect_output = gr.JSON(label="Detection result")
    def _gradio_detect(text):
        if not text or not text.strip():
            return {"error": "النص فارغ"}
        result = detect(DetectRequest(text=text))
        return result.model_dump()
    detect_button.click(_gradio_detect, inputs=sample_text, outputs=detect_output, api_name="detect_ui")

# Hugging Face Gradio Spaces execute app.py. Uvicorn serves the FastAPI app,
# while Gradio is mounted at /ui and the existing JSON API stays at /detect,/humanize.
app = gr.mount_gradio_app(app, gradio_demo, path="/ui")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
