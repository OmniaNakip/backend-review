
import os
import re
from pathlib import Path
from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

DEFAULT_DETECTOR_FOLDER_ID = "1idp3TCcHrkog56Y5PuMBff9nF76G0ngf"
DEFAULT_HUMANIZER_FOLDER_ID = ""

DETECTOR_FOLDER_ID = os.environ.get("DETECTOR_FOLDER_ID", DEFAULT_DETECTOR_FOLDER_ID).strip()
HUMANIZER_FOLDER_ID = os.environ.get("HUMANIZER_FOLDER_ID", DEFAULT_HUMANIZER_FOLDER_ID).strip()

DETECTOR_DIR = Path(os.environ.get("DETECTOR_DIR", "models/detector"))
HUMANIZER_DIR = Path(os.environ.get("HUMANIZER_DIR", "models/humanizer"))

DETECTOR_BASE_MODEL = "aubmindlab/bert-base-arabertv02"
MAX_LEN = 256
AI_LABEL_PREFIX = "ai"

ALLOWED_ORIGINS = [
    o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "https://ahmed-hazem-1.github.io").split(",") if o.strip()
]

app = FastAPI(title="Mirsad API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

_detector_pipeline = None
_detector_prep = None
_humanizer_tokenizer = None
_humanizer_model = None

def _download_drive_folder(folder_id: str, dest: Path) -> bool:
    """Download a Google Drive folder if it is not already available."""
    if not folder_id:
        return False
    if dest.exists() and any(dest.iterdir()):
        return True
    dest.mkdir(parents=True, exist_ok=True)
    import gdown

    gdown.download_folder(id=folder_id, output=str(dest), quiet=False, use_cookies=False)
    if not any(dest.iterdir()):
        raise RuntimeError(
            f"Failed to download Google Drive folder ({folder_id}). Make sure link sharing is enabled."
        )
    return True

def get_detector():
    """Load and cache the detector pipeline and AraBERT preprocessor."""
    global _detector_pipeline, _detector_prep
    if _detector_pipeline is None:
        ok = _download_drive_folder(DETECTOR_FOLDER_ID, DETECTOR_DIR)
        if not ok:
            raise HTTPException(503, "Detector is not configured: DETECTOR_FOLDER_ID is missing.")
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
    global _humanizer_tokenizer, _humanizer_model
    if _humanizer_model is None:
        if not HUMANIZER_FOLDER_ID:
            raise HTTPException(
                503,
                "The humanizer is unavailable. Configure HUMANIZER_FOLDER_ID with the AraT5 model folder. "
                "Set the folder ID in HUMANIZER_FOLDER_ID.",
            )
        _download_drive_folder(HUMANIZER_FOLDER_ID, HUMANIZER_DIR)
        import torch
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

        _humanizer_tokenizer = AutoTokenizer.from_pretrained(str(HUMANIZER_DIR))
        _humanizer_model = AutoModelForSeq2SeqLM.from_pretrained(str(HUMANIZER_DIR))
        if torch.cuda.is_available():
            _humanizer_model = _humanizer_model.to("cuda")
    return _humanizer_tokenizer, _humanizer_model

def ai_score_for_text(text: str) -> float:
    """Return the AI probability percentage for a text."""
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
    """Split text into sentence-like chunks and merge very short parts."""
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

class DetectRequest(BaseModel):
    text: str = Field(..., max_length=20000)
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

@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "Mirsad API",
        "detector_ready": _detector_pipeline is not None,
        "humanizer_configured": bool(HUMANIZER_FOLDER_ID),
    }

@app.post("/detect", response_model=DetectResponse)
def detect(req: DetectRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(400, "Text cannot be empty.")

    overall = ai_score_for_text(text)
    chunk_texts = split_into_chunks(text)
    chunks: List[Chunk] = []
    for i, chunk_text in enumerate(chunk_texts):
        chunk_score = ai_score_for_text(chunk_text)
        chunks.append(Chunk(
            id=i,
            text=chunk_text,
            ai_prob=chunk_score,
            is_ai=chunk_score >= req.threshold,
        ))
    return DetectResponse(overall_ai_score=overall, chunks=chunks)

def rewrite_chunk(text: str) -> str:
    """Rewrite one text chunk using AraT5-base."""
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
    return rewritten or text

@app.post("/humanize", response_model=HumanizeResponse)
def humanize(req: HumanizeRequest):
    if not HUMANIZER_FOLDER_ID:
        raise HTTPException(
            status_code=503,
            detail="The humanizer is unavailable because HUMANIZER_FOLDER_ID is not configured.",
        )
    if not req.chunks:
        raise HTTPException(400, "No text chunks were provided for rewriting.")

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

import gradio as gr
import uvicorn

with gr.Blocks(title="Mirsad Arabic AI Detector") as gradio_demo:
    gr.Markdown("# Mirsad — Arabic AI Detector")
    gr.Markdown("Use this page to test the Arabic AI detector. The frontend can call the FastAPI endpoints: /detect and /humanize.")
    sample_text = gr.Textbox(label="Arabic text", lines=8, placeholder="Paste Arabic text here...")
    detect_button = gr.Button("Detect")
    detect_output = gr.JSON(label="Detection result")
    def _gradio_detect(text):
        if not text or not text.strip():
            return {"error": "Text cannot be empty."}
        result = detect(DetectRequest(text=text))
        return result.model_dump()
    detect_button.click(_gradio_detect, inputs=sample_text, outputs=detect_output, api_name="detect_ui")

app = gr.mount_gradio_app(app, gradio_demo, path="/", gradio_api_url="http://localhost:7860/")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
