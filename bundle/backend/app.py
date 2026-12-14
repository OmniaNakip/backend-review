import os
import re
from pathlib import Path
from typing import List

import gradio as gr
import spaces
import torch
from pydantic import BaseModel, Field
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline
from arabert.preprocess import ArabertPreprocessor

DETECTOR_FOLDER_ID = os.environ.get(
    "DETECTOR_FOLDER_ID", "1idp3TCcHrkog56Y5PuMBff9nF76G0ngf"
).strip()
HUMANIZER_FOLDER_ID = os.environ.get("HUMANIZER_FOLDER_ID", "").strip()

DETECTOR_DIR = Path(os.environ.get("DETECTOR_DIR", "models/detector"))
HUMANIZER_DIR = Path(os.environ.get("HUMANIZER_DIR", "models/humanizer"))
DETECTOR_BASE_MODEL = "aubmindlab/bert-base-arabertv02"
MAX_LEN = 256  # Detector input length
HUMANIZER_MAX_LEN = 128
HUMANIZER_GENERATION_KWARGS = {
    "do_sample": True,
    "temperature": 0.85,
    "top_p": 0.92,
    "top_k": 0,
    "max_new_tokens": HUMANIZER_MAX_LEN,
}
AI_LABEL_PREFIX = "ai"

_detector_pipeline = None
_detector_prep = None
_humanizer_tokenizer = None
_humanizer_model = None


def download_drive_folder(folder_id: str, destination: Path) -> bool:
    if not folder_id:
        return False
    if destination.exists() and any(destination.iterdir()):
        return True

    destination.mkdir(parents=True, exist_ok=True)
    import gdown

    gdown.download_folder(
        id=folder_id,
        output=str(destination),
        quiet=False,
        use_cookies=False,
    )
    if not any(destination.iterdir()):
        raise RuntimeError(
            "Could not download the model folder. Check Google Drive link sharing."
        )
    return True


def get_detector():
    global _detector_pipeline, _detector_prep

    if _detector_pipeline is None:
        if not download_drive_folder(DETECTOR_FOLDER_ID, DETECTOR_DIR):
            raise gr.Error("The detector model is not configured.")

        _detector_prep = ArabertPreprocessor(model_name=DETECTOR_BASE_MODEL)
        _detector_pipeline = pipeline(
            "text-classification",
            model=str(DETECTOR_DIR),
            tokenizer=str(DETECTOR_DIR),
            truncation=True,
            max_length=MAX_LEN,
            device=0,
        )

    return _detector_pipeline, _detector_prep


def get_humanizer():
    global _humanizer_tokenizer, _humanizer_model

    if _humanizer_model is None:
        if not HUMANIZER_FOLDER_ID:
            raise gr.Error(
                "The humanizer is not configured yet. Set HUMANIZER_FOLDER_ID "
                "to the AraT5 model folder ID in Space Variables."
            )

        download_drive_folder(HUMANIZER_FOLDER_ID, HUMANIZER_DIR)
        _humanizer_tokenizer = AutoTokenizer.from_pretrained(str(HUMANIZER_DIR))
        _humanizer_model = AutoModelForSeq2SeqLM.from_pretrained(
            str(HUMANIZER_DIR)
        ).to("cuda" if torch.cuda.is_available() else "cpu")
        _humanizer_model.eval()

        embedding_size = _humanizer_model.get_input_embeddings().weight.shape[0]
        tokenizer_size = len(_humanizer_tokenizer)
        if tokenizer_size > embedding_size:
            raise RuntimeError(
                "AraT5 tokenizer has more tokens than the model embeddings: "
                f"tokenizer={tokenizer_size}, embeddings={embedding_size}. "
                "The deployed tokenizer and model files may not belong together."
            )

        print("HUMANIZER TOKENIZER CLASS:", type(_humanizer_tokenizer).__name__)
        print("TOKENIZER VOCAB SIZE:", _humanizer_tokenizer.vocab_size)
        print("TOKENIZER LENGTH:", len(_humanizer_tokenizer))
        print("MODEL VOCAB SIZE:", _humanizer_model.config.vocab_size)
        print(
            "MODEL EMBEDDING SIZE:",
            _humanizer_model.get_input_embeddings().weight.shape[0]
        )
        print("PAD TOKEN ID:", _humanizer_tokenizer.pad_token_id)
        print("EOS TOKEN ID:", _humanizer_tokenizer.eos_token_id)

    return _humanizer_tokenizer, _humanizer_model


def ai_score_for_text(text: str) -> float:
    text = text.strip()
    if not text:
        return 0.0

    detector, preprocessor = get_detector()
    cleaned_text = preprocessor.preprocess(text)
    if not cleaned_text.strip():
        return 0.0

    prediction = detector(
        cleaned_text,
        truncation=True,
        max_length=MAX_LEN,
    )[0]
    score = float(prediction["score"]) * 100.0
    is_ai_label = str(prediction["label"]).lower().startswith(AI_LABEL_PREFIX)
    return round(score if is_ai_label else 100.0 - score, 1)


_SENTENCE_RE = re.compile(r"[^.!؟\n]+[.!؟]?")


def split_into_chunks(text: str, min_len: int = 20) -> List[str]:
    blocks = [block for block in re.split(r"\n+", text) if block.strip()]
    parts: List[str] = []

    for block in blocks:
        parts.extend(
            match.strip()
            for match in _SENTENCE_RE.findall(block)
            if match.strip()
        )

    if not parts:
        return [text.strip()] if text.strip() else []

    merged = [parts[0]]
    for part in parts[1:]:
        if len(merged[-1]) < min_len:
            merged[-1] = f"{merged[-1]} {part}".strip()
        else:
            merged.append(part)

    return merged


class Chunk(BaseModel):
    id: int
    text: str
    ai_prob: float
    is_ai: bool


class HumanizedChunk(Chunk):
    was_rewritten: bool


def detect_text(text: str, threshold: float = 60.0) -> dict:
    text = text.strip()
    if not text:
        raise gr.Error("Text cannot be empty.")

    overall_score = ai_score_for_text(text)
    chunks = []
    for index, chunk_text in enumerate(split_into_chunks(text)):
        chunk_score = ai_score_for_text(chunk_text)
        chunks.append(
            Chunk(
                id=index,
                text=chunk_text,
                ai_prob=chunk_score,
                is_ai=chunk_score >= threshold,
            ).model_dump()
        )

    return {"overall_ai_score": overall_score, "chunks": chunks}


def rewrite_chunk(text: str) -> str:
    tokenizer, model = get_humanizer()
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=HUMANIZER_MAX_LEN,
    ).to(model.device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            **HUMANIZER_GENERATION_KWARGS,
            num_return_sequences=1,
        )

    rewritten = tokenizer.decode(output[0], skip_special_tokens=True).strip()
    return rewritten or text


def humanize_chunks(chunks: list, threshold: float = 60.0) -> dict:
    if not chunks:
        raise gr.Error("No text chunks were provided.")

    parsed_chunks = [Chunk.model_validate(chunk) for chunk in chunks]
    previous_text = " ".join(chunk.text for chunk in parsed_chunks)
    previous_score = ai_score_for_text(previous_text)

    result_chunks = []
    for chunk in parsed_chunks:
        if chunk.ai_prob >= threshold:
            rewritten_text = rewrite_chunk(chunk.text)
            rewritten_score = ai_score_for_text(rewritten_text)
            result_chunks.append(
                HumanizedChunk(
                    id=chunk.id,
                    text=rewritten_text,
                    ai_prob=rewritten_score,
                    is_ai=rewritten_score >= threshold,
                    was_rewritten=True,
                ).model_dump()
            )
        else:
            result_chunks.append(
                HumanizedChunk(
                    **chunk.model_dump(),
                    was_rewritten=False,
                ).model_dump()
            )

    final_text = " ".join(chunk["text"] for chunk in result_chunks)
    final_score = ai_score_for_text(final_text)

    return {
        "previous_ai_score": previous_score,
        "overall_ai_score": final_score,
        "chunks": result_chunks,
    }


@spaces.GPU
def detect_api(text: str, threshold: float):
    result = detect_text(text, threshold)
    return result, result["chunks"]


@spaces.GPU
def humanize_api(chunks: list, threshold: float):
    return humanize_chunks(chunks, threshold)


with gr.Blocks(title="Mirsad Arabic AI Detector") as demo:
    gr.Markdown("# Mirsad — Arabic AI Detector")
    gr.Markdown(
        "Detect AI-generated Arabic text and rewrite selected chunks. "
        "The frontend can call the named Gradio API endpoints."
    )

    with gr.Tab("Detect"):
        input_text = gr.Textbox(
            label="Arabic text",
            lines=8,
            placeholder="Paste Arabic text here...",
        )
        detect_threshold = gr.Slider(
            minimum=30,
            maximum=90,
            value=60,
            step=1,
            label="AI detection threshold",
        )
        detect_button = gr.Button("Detect")
        detect_output = gr.JSON(label="Detection result")

    with gr.Tab("Humanize"):
        chunks_input = gr.JSON(label="Detection chunks")
        humanize_threshold = gr.Slider(
            minimum=30,
            maximum=90,
            value=60,
            step=1,
            label="AI detection threshold",
        )
        humanize_button = gr.Button("Humanize")
        humanize_output = gr.JSON(label="Humanization result")
        humanize_button.click(
            humanize_api,
            inputs=[chunks_input, humanize_threshold],
            outputs=humanize_output,
            api_name="humanize",
        )

    detect_button.click(
        detect_api,
        inputs=[input_text, detect_threshold],
        outputs=[detect_output, chunks_input],
        api_name="detect",
    )




# REST compatibility layer for the project frontend.
# The frontend sends ordinary JSON requests to /detect and /humanize.
# Keep the Gradio UI and its named endpoints available as well.
from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute


class DetectRequest(BaseModel):
    text: str = Field(min_length=1)
    threshold: float = 60.0


class HumanizeRequest(BaseModel):
    chunks: list[dict]
    threshold: float = 60.0


_ALLOWED_ORIGINS = {
    origin.strip()
    for origin in os.environ.get(
        "ALLOWED_ORIGINS", "https://ahmed-hazem-1.github.io"
    ).split(",")
    if origin.strip()
}


def _cors_headers(origin: str | None) -> dict:
    if origin and origin in _ALLOWED_ORIGINS:
        return {
            "Access-Control-Allow-Origin": origin,
            "Vary": "Origin",
            "Access-Control-Allow-Methods": "POST, OPTIONS",
            "Access-Control-Allow-Headers": "Content-Type, Authorization",
        }
    return {}


def _api_error(exc: Exception, origin: str | None):
    message = str(exc)
    status = 400 if isinstance(exc, (gr.Error, ValueError)) else 500
    return JSONResponse(
        status_code=status,
        content={"detail": message},
        headers=_cors_headers(origin),
    )


def detect_rest(payload: DetectRequest, request: Request):
    origin = request.headers.get("origin")
    try:
        result, _ = detect_api(payload.text, payload.threshold)
        return JSONResponse(content=result, headers=_cors_headers(origin))
    except Exception as exc:
        return _api_error(exc, origin)


def humanize_rest(payload: HumanizeRequest, request: Request):
    origin = request.headers.get("origin")
    try:
        result = humanize_api(payload.chunks, payload.threshold)
        return JSONResponse(content=result, headers=_cors_headers(origin))
    except Exception as exc:
        return _api_error(exc, origin)


def cors_preflight(request: Request):
    origin = request.headers.get("origin")
    return JSONResponse(
        content={"ok": True},
        headers=_cors_headers(origin),
    )


if __name__ == "__main__":
    # Disable Gradio's Node SSR proxy so custom FastAPI routes reach Python.
    demo.queue().launch(prevent_thread_lock=True, ssr_mode=False)

    # Gradio creates its FastAPI app during launch().
    # Put REST routes before Gradio catch-all routes.
    api_routes = [
        APIRoute("/detect", detect_rest, methods=["POST"]),
        APIRoute("/humanize", humanize_rest, methods=["POST"]),
        APIRoute("/detect", cors_preflight, methods=["OPTIONS"]),
        APIRoute("/humanize", cors_preflight, methods=["OPTIONS"]),
    ]
    demo.app.router.routes[0:0] = api_routes

    # Keep the process alive after registering the REST routes.
    import time
    while True:
        time.sleep(3600)
