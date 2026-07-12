import os
import base64
import re

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import google.generativeai as genai

# ---- Config ----
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY environment variable is not set")

genai.configure(api_key=GEMINI_API_KEY)
MODEL_NAME = "gemini-2.0-flash"
model = genai.GenerativeModel(MODEL_NAME)

app = FastAPI()

# ---- Enable CORS (required so the grader's Cloudflare Worker can call this) ----
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ImageQARequest(BaseModel):
    image_base64: str
    question: str


class ImageQAResponse(BaseModel):
    answer: str


PROMPT_TEMPLATE = """You are an expert at reading data from images such as tables, \
bar charts, pie charts, invoices, and receipts.

Look carefully at the image and answer the following question:
"{question}"

Rules for your answer:
- Reply with ONLY the raw answer value. No explanations, no extra words, no labels.
- Do NOT include currency symbols, units, or commas (e.g. write 4089.35, not $4,089.35).
- If the answer is a number, output just the number as plain text.
- If the answer is text (e.g. a name or category), output just that text, nothing else.
"""


def clean_answer(text: str) -> str:
    """Post-process the model's raw text into a clean answer string."""
    text = text.strip()
    text = text.strip("`\"' \n")
    match = re.fullmatch(r"[\$₹€£]?\s*(-?[\d,]+\.?\d*)\s*", text)
    if match:
        number = match.group(1).replace(",", "")
        return number
    return text


@app.post("/answer-image", response_model=ImageQAResponse)
async def answer_image(req: ImageQARequest):
    try:
        image_bytes = base64.b64decode(req.image_base64)
    except Exception:
        return {"answer": ""}

    prompt = PROMPT_TEMPLATE.format(question=req.question)

    try:
        response = model.generate_content(
            [
                {"mime_type": "image/png", "data": image_bytes},
                prompt,
            ]
        )
        raw_answer = response.text or ""
    except Exception as e:
        return {"answer": f"error: {str(e)}"}

    return {"answer": clean_answer(raw_answer)}


@app.get("/")
async def root():
    return {"status": "ok", "message": "Image QA API is running"}
