from fastapi import FastAPI, Request, Form, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pathlib import Path
import io
import os
import json

from PIL import Image
import pytesseract
import pdfplumber

import ollama
from dotenv import load_dotenv
load_dotenv()

# If Tesseract isn't on PATH, set the full path here:
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

app = FastAPI()

BASE_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

# ------------------ Ollama client ------------------

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral")
client = ollama.Client(host=os.getenv("OLLAMA_HOST", "http://localhost:11434"))


def _chat_with_ollama(messages: list[dict]) -> dict:
    """Call Ollama chat API with clearer errors for missing models."""

    try:
        return client.chat(
            model=OLLAMA_MODEL,
            messages=messages,
        )
    except Exception as exc:  # noqa: BLE001 - we need to inspect the error message
        error_text = str(exc).lower()
        if "not found" in error_text or "404" in error_text:
            raise ValueError(
                (
                    f"Ollama model '{OLLAMA_MODEL}' is not available. "
                    f"Install it with `ollama pull {OLLAMA_MODEL}` or set the "
                    "OLLAMA_MODEL environment variable to a model present on the Ollama server "
                    "(for example, export OLLAMA_MODEL=mistral)."
                )
            ) from exc

        raise

# --------- Temporary In-Memory Restaurant (for demo only) ---------

DEMO_RESTAURANT = {
    "slug": "demo",
    "name": "Demo Bistro",
    "allergens": ["gluten", "sesame", "peanuts", "milk", "eggs"],
    "menu": [
        {
            "id": 1,
            "name": "Beef Burger",
            "description": "Sesame bun, cheese",
            "allergens": ["gluten", "sesame", "milk"]
        },
        {
            "id": 2,
            "name": "Chicken Salad",
            "description": "No allergens",
            "allergens": []
        },
        {
            "id": 3,
            "name": "Peanut Brownie",
            "description": "Contains peanuts, eggs, milk",
            "allergens": ["peanuts", "eggs", "milk"]
        },
    ]
}


def get_restaurant(slug: str):
    if slug == DEMO_RESTAURANT["slug"]:
        return DEMO_RESTAURANT
    return None


# --------- Helper: extract text from uploaded file ---------

def extract_text_from_upload(upload: UploadFile) -> str:
    """
    Extract text from an uploaded image or PDF file.
    For now we just return raw text for you to inspect.
    """
    content_type = (upload.content_type or "").lower()

    try:
        data = upload.file.read()
        if not data:
            return "No data read from file."

        # Image types (png, jpeg, etc.)
        if content_type.startswith("image/"):
            image = Image.open(io.BytesIO(data))
            text = pytesseract.image_to_string(image)
            return text or "[No text detected by OCR]"

        # PDF
        if content_type == "application/pdf" or (upload.filename or "").lower().endswith(".pdf"):
            text_parts = []
            with pdfplumber.open(io.BytesIO(data)) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text() or ""
                    text_parts.append(page_text)
            full_text = "\n".join(text_parts).strip()
            return full_text or "[No text extracted from PDF]"

        # Fallback: treat as plain text
        return data.decode(errors="ignore")

    except Exception as e:
        return f"[Error while extracting text: {e}]"

    finally:
        upload.file.close()


# --------- Helper: AI structuring step (text → JSON) ---------

def call_llm_to_structure_allergens(raw_text: str) -> str:
    """
    Takes raw OCR text and returns structured allergen JSON as a string.
    JSON schema:
    [
      {
        "dish_name": str,
        "description": str | null,
        "allergens": [str],
        "may_contain": [str]
      }
    ]
    """
    # If the text is clearly useless, skip calling the model
    if not raw_text or raw_text.strip().startswith("[Error"):
        raise ValueError("OCR did not produce valid text to parse.")

    system_prompt = (
        "You convert messy OCR text from restaurant allergen sheets into clean JSON.\n"
        "Output ONLY valid JSON. No explanations.\n"
        "Schema:\n"
        "[{\n"
        '  "dish_name": "string",\n'
        '  "description": "string or null",\n'
        '  "allergens": ["string"],\n'
        '  "may_contain": ["string"]\n'
        "}]\n"
    )

    user_prompt = f"""
Extract allergen information from the following text.

TEXT:
\"\"\"{raw_text}\"\"\"

Rules:
- Identify each dish or menu item.
- "allergens": allergens clearly present in the dish (e.g. gluten, milk, sesame, peanuts).
- "may_contain": allergens listed as "may contain", "traces of", "can contain", etc.
- If you are unsure about an allergen, do NOT invent it.
- If you cannot find any dishes, return an empty list: [].
- Return ONLY JSON, no markdown, no extra text.
"""

    response = _chat_with_ollama(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )

    content = response.get("message", {}).get("content", "")

    # Sometimes with json_object format, the model wraps in an object.
    # We normalize so that what we return is always a JSON string for a list.
    try:
        parsed = json.loads(content)
        # If the model returned an object like {"items": [...]}, pull out the list
        if isinstance(parsed, dict):
            # Heuristic: look for first list value
            list_value = None
            for v in parsed.values():
                if isinstance(v, list):
                    list_value = v
                    break
            if list_value is None:
                # Fall back to empty list if no list found
                list_value = []
            return json.dumps(list_value, ensure_ascii=False, indent=2)

        # If it's already a list, just re-dump
        if isinstance(parsed, list):
            return json.dumps(parsed, ensure_ascii=False, indent=2)

        # Fallback: wrap in a list
        return json.dumps([parsed], ensure_ascii=False, indent=2)

    except json.JSONDecodeError:
        # If content isn't valid JSON, raise to show in UI instead of crashing
        raise ValueError(f"Model did not return valid JSON: {content[:200]}...")


# ------------------------- PUBLIC ROUTES -------------------------

@app.get("/r/{slug}", response_class=HTMLResponse)
async def restaurant_page(request: Request, slug: str):
    restaurant = get_restaurant(slug)
    if not restaurant:
        return HTMLResponse("Restaurant not found", status_code=404)

    return templates.TemplateResponse(
        "restaurant_menu.html",
        {
            "request": request,
            "restaurant": restaurant,
            "selected_allergens": [],
            "safe_items": restaurant["menu"],
            "unsafe_items": []
        }
    )


@app.post("/r/{slug}", response_class=HTMLResponse)
async def filter_allergens(
    request: Request,
    slug: str,
    allergens: list[str] = Form(default=[])
):
    restaurant = get_restaurant(slug)
    if not restaurant:
        return HTMLResponse("Restaurant not found", status_code=404)

    selected = allergens

    safe_items = []
    unsafe_items = []

    for item in restaurant["menu"]:
        if set(item["allergens"]).intersection(selected):
            unsafe_items.append(item)
        else:
            safe_items.append(item)

    return templates.TemplateResponse(
        "restaurant_menu.html",
        {
            "request": request,
            "restaurant": restaurant,
            "selected_allergens": selected,
            "safe_items": safe_items,
            "unsafe_items": unsafe_items,
        }
    )


# ------------------------- ADMIN UPLOAD ROUTES -------------------------

@app.get("/admin/upload_allergens", response_class=HTMLResponse)
async def upload_allergens_page(request: Request):
    """
    Simple page where a restaurant can upload an allergen list (image or PDF).
    """
    return templates.TemplateResponse(
        "upload_allergens.html",
        {
            "request": request,
            "extracted_text": None,
            "structured_json": None,
            "filename": None,
            "error": None,
        }
    )


@app.post("/admin/upload_allergens", response_class=HTMLResponse)
async def upload_allergens_process(
    request: Request,
    file: UploadFile = File(...),
):
    """
    Handle file upload, extract text, send to AI to structure, and show the result.
    """
    extracted_text = extract_text_from_upload(file)

    structured_json = None
    error_msg = None

    try:
        structured_json = call_llm_to_structure_allergens(extracted_text)
    except Exception as e:
        # Don't crash; just surface the error in the UI
        error_msg = f"AI parsing error: {e}"

    return templates.TemplateResponse(
        "upload_allergens.html",
        {
            "request": request,
            "extracted_text": extracted_text,
            "structured_json": structured_json,
            "filename": file.filename,
            "error": error_msg,
        }
    )
