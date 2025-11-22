import os, re, io, base64, json
from functools import lru_cache
from dotenv import load_dotenv

from pypdf import PdfReader
from pdf2image import convert_from_path
from PIL import Image
import pytesseract

from openai import OpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores.pgvector import PGVector

load_dotenv()

# ENV
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PDF_PATH = os.getenv("PDF_PATH", "data/tn11_english.pdf")

NEON_DATABASE_URL = os.getenv("NEON_DATABASE_URL")
VECTOR_COLLECTION = os.getenv("VECTOR_COLLECTION", "tn11_english_chunks")

TESSERACT_PATH = os.getenv("TESSERACT_PATH")
if TESSERACT_PATH:
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

client = OpenAI(api_key=OPENAI_API_KEY)


# -------------------------------------------------------
# FAST MODE: check if PDF page has selectable text
# -------------------------------------------------------
def pdf_page_has_text(pdf_reader, page_index):
    try:
        text = pdf_reader.pages[page_index].extract_text() or ""
        return len(text.strip()) > 40   # threshold
    except:
        return False


# -------------------------------------------------------
# Detect image-heavy pages (simple variance heuristic)
# -------------------------------------------------------
def page_is_image_heavy(pil_image):
    img_gray = pil_image.convert("L")
    histogram = img_gray.histogram()
    variance = sum((i - 128)**2 * c for i, c in enumerate(histogram)) / max(1, sum(histogram))
    return variance > 15000


# -------------------------------------------------------
# GPT-4o-mini Vision captioning (2024 correct format)
# -------------------------------------------------------
def generate_caption_from_image(pil_image):
    img_buffer = io.BytesIO()
    pil_image.save(img_buffer, format="PNG")
    img_bytes = img_buffer.getvalue()

    img_b64 = base64.b64encode(img_bytes).decode("utf-8")
    img_data_url = f"data:image/png;base64,{img_b64}"

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text",
                     "text": "Describe this textbook page clearly and extract any visible text. Keep it factual."},
                    {"type": "image_url",
                     "image_url": {"url": img_data_url}}
                ]
            }
        ],
        temperature=0
    )
    return response.choices[0].message.content.strip()


# -------------------------------------------------------
# AI Auto Chapter Detection (cached + smart trigger)
# -------------------------------------------------------
@lru_cache(maxsize=512)
def ai_detect_chapter_title(text_snippet):
    """
    Called only on likely 'header-ish' snippets.
    Returns dict: {chapter_title, type, unit} or None.
    """
    if len(text_snippet.strip()) < 30:
        return None

    prompt = f"""
You are analyzing Tamil Nadu Higher Secondary First Year English textbook.

From the text below, detect if a NEW chapter/section starts here.

Return ONLY JSON:
{{
  "chapter_title": "... or null",
  "type": "Prose/Poem/Supplementary/Grammar/Warm-up/Other or null",
  "unit": "Unit number if present else null"
}}

Text:
\"\"\"{text_snippet[:1200]}\"\"\"
"""

    try:
        res = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role":"user","content":[{"type":"text","text":prompt}]}],
            temperature=0
        )
        return json.loads(res.choices[0].message.content)
    except:
        return None


def looks_like_chapter_header(text):
    """
    Cheap local heuristic to decide whether to call AI.
    """
    t = text.strip()
    if not t:
        return False
    if re.search(r"\b(Unit\s*\d+|Prose\s*[-–]|Poem\s*[-–]|Supplementary\s*[-–]|Grammar\s*[-–])", t, re.I):
        return True
    # short upper-ish line often a title
    first_line = t.splitlines()[0][:80]
    if 5 < len(first_line) < 70 and sum(c.isupper() for c in first_line) > len(first_line) * 0.5:
        return True
    return False


# -------------------------------------------------------
# FAST MODE extraction:
# - text pages: take selectable text
# - image-heavy pages: GPT caption
# - others: OCR fallback
# -------------------------------------------------------
def extract_fast_mode(pdf_path):
    reader = PdfReader(pdf_path)
    images = convert_from_path(pdf_path, dpi=150)
    total = len(images)

    results = []
    page_chapter_meta = []  # store chapter info per page

    print(f"📘 FAST MODE: Processing {total} pages...")

    current_chapter = "General"
    current_type = "Unknown"
    current_unit = None

    for i, img in enumerate(images):
        print(f"➡ Page {i+1}/{total}")

        if pdf_page_has_text(reader, i):
            page_text = reader.pages[i].extract_text() or ""
        else:
            page_text = ""

        # ---- auto chapter detection on header-ish pages
        if looks_like_chapter_header(page_text):
            ai_info = ai_detect_chapter_title(page_text[:1500])
            if ai_info and ai_info.get("chapter_title"):
                current_chapter = ai_info["chapter_title"]
                current_type = ai_info.get("type") or current_type
                current_unit = ai_info.get("unit") or current_unit

        page_chapter_meta.append({
            "chapter": current_chapter,
            "section_type": current_type,
            "unit": current_unit
        })

        # ---- FAST MODE content extraction
        if page_text.strip():
            # Text page → no OCR, no GPT
            results.append(page_text)
            continue

        # No selectable text → decide image vs OCR
        if page_is_image_heavy(img):
            print("   🖼 Image-heavy → GPT captioning...")
            caption = generate_caption_from_image(img)
            results.append(f"[IMAGE_PAGE_{i+1}]\n{caption}")
        else:
            print("   🔍 OCR fallback...")
            ocr_text = pytesseract.image_to_string(img)
            results.append(f"[OCR_PAGE_{i+1}]\n{ocr_text}")

    return "\n\n".join(results), page_chapter_meta


# -------------------------------------------------------
# MAIN
# -------------------------------------------------------
def main():
    pdf_path = PDF_PATH

    print("📘 Reading PDF (FAST MODE)...")
    full_text, page_meta = extract_fast_mode(pdf_path)

    print("🔪 Chunking...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=150)
    raw_chunks = splitter.split_text(full_text)

    # attach chapter metadata to each chunk by nearest match:
    chunks, metadatas = [], []
    current_chapter = "General"
    current_type = "Unknown"
    current_unit = None

    for ch in raw_chunks:
        # update running chapter if header-ish text appears in chunk
        if looks_like_chapter_header(ch):
            ai_info = ai_detect_chapter_title(ch[:1200])
            if ai_info and ai_info.get("chapter_title"):
                current_chapter = ai_info["chapter_title"]
                current_type = ai_info.get("type") or current_type
                current_unit = ai_info.get("unit") or current_unit

        chunks.append(ch)
        metadatas.append({
            "chapter": current_chapter,
            "section_type": current_type,
            "unit": current_unit
        })

    print("🧠 Uploading to Neon pgvector...")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    PGVector.from_texts(
        texts=chunks,
        metadatas=metadatas,
        embedding=embeddings,
        collection_name=VECTOR_COLLECTION,
        connection_string=NEON_DATABASE_URL,
    )

    print(f"✅ DONE: {len(chunks)} chunks uploaded with AI chapter metadata.")


if __name__ == "__main__":
    main()
