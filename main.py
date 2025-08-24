import os
import io
import json
import hashlib
from urllib.parse import urlparse
import requests
import fitz  # PyMuPDF
from tqdm import tqdm
import pdfplumber

# Embeddings + Vector DB
from sentence_transformers import SentenceTransformer
import chromadb

DATA_DIR = "Data"
LINKS_FILE = os.path.join(DATA_DIR, "PDF_links", "links.txt")
OUTPUT_JSON = os.path.join(DATA_DIR, "pdf_index.json")
CHROMA_DIR = os.path.join(DATA_DIR, "chroma_store")
COLLECTION_NAME = "bray_pdfs"
MODEL_NAME = "all-MiniLM-L6-v2"

def read_links(path: str) -> list[str]:
    if not os.path.exists(path):
        print(f"Links file not found: {path}")
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]

def fetch_pdf(url: str) -> bytes | None:
    try:
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        if "application/pdf" not in r.headers.get("Content-Type", "") and not url.lower().endswith(".pdf"):
            print(f"Warning: URL does not look like a PDF: {url}")
        return r.content
    except Exception as e:
        print(f"Failed to fetch {url}: {e}")
        return None

def sha256_bytes(data: bytes) -> str:
    return "sha256-" + hashlib.sha256(data).hexdigest()

def url_basename(url: str) -> str:
    return os.path.basename(urlparse(url).path) or "document.pdf"

def build_page_deeplink_template(url: str) -> str:
    return f"{url}#page={{n}}"

def extract_toc(doc: fitz.Document) -> list[dict]:
    # PyMuPDF TOC: [level, title, page_number]
    toc_raw = doc.get_toc(simple=True) or []
    toc = []
    for _, title, page in toc_raw:
        # PyMuPDF pages are 1-based already
        toc.append({"heading": title, "page": int(page)})
    return toc

def nearest_section_for_page(toc: list[dict], page_number: int) -> str | None:
    # Pick the last TOC entry whose page <= page_number
    best = None
    for item in toc:
        if item.get("page", 0) <= page_number:
            best = item.get("heading")
    return best

def extract_metadata_from_filename(filename: str) -> tuple[str, str, str]:
    """Extract category and product series from filename.
    Returns: (title, category, product_series)
    """
    name = os.path.splitext(filename)[0].lower()
    
    # Default values
    title = name.replace("_", " ").title()
    category = ""
    product_series = ""
    
    # Extract category from common patterns
    if "iom" in name:
        category = "iom"
    elif "quick" in name and "start" in name:
        category = "quick_start"
    elif any(x in name for x in ["weight", "dim", "dimension"]):
        category = "weights_dims"
    
    # Extract product series
    series_patterns = ["series_70", "series_30", "series_31", "series 70", "series 30", "series 31"]
    for pattern in series_patterns:
        if pattern.replace(" ", "_") in name:
            product_series = pattern.replace("_", " ").title()
            break
    
    # Clean up title
    title = title.replace("Iom", "IOM")
    if product_series and product_series in title:
        title = title.replace(product_series, "").strip(" -_").strip()
        title = f"{product_series} - {title}" if title else product_series
    
    return title, category, product_series

def parse_pdf(pdf_bytes: bytes, source_url: str) -> dict:
    doc = fitz.open(stream=io.BytesIO(pdf_bytes), filetype="pdf")
    doc_id = url_basename(source_url)
    page_count = doc.page_count
    toc = extract_toc(doc)
    page_deeplink_template = build_page_deeplink_template(source_url)
    
    # Extract metadata from filename
    title, category, product_series = extract_metadata_from_filename(doc_id)

    pages = []
    # Open with pdfplumber for table extraction
    try:
        plumber = pdfplumber.open(io.BytesIO(pdf_bytes))
    except Exception as e:
        print(f"Failed to open pdfplumber for {doc_id}: {e}")
        plumber = None

    for i in range(page_count):
        page = doc.load_page(i)
        page_number = i + 1

        # Text
        full_text = page.get_text("text").strip()
        chunks = []
        if full_text:
            # Create a single chunk per page for now
            chunks.append({
                "id": f"{doc_id}:p{page_number}:c01",
                "type": "text",
                "section": nearest_section_for_page(toc, page_number) or "",
                "text": full_text,
                "tags": [],
                "lang": "en"
            })

        # Extract figures
        figures = []
        try:
            # Get image blocks
            img_blocks = [b for b in page.get_text("rawdict").get("blocks", []) 
                         if b.get("type") == 1 and "bbox" in b]
            
            for idx, img in enumerate(img_blocks, 1):
                bbox = [int(round(float(x))) for x in img["bbox"]]
                figures.append({
                    "figure_id": f"{doc_id}:p{page_number}:f{idx:02d}",
                    "type": "photo",  # Default to photo type
                    "caption": "",  # Would need ML model for captioning
                    "bbox_pdf": bbox
                })
        except Exception as e:
            print(f"Error extracting figures from {doc_id} page {page_number}: {e}")

        # Tables via pdfplumber
        tables = []
        try:
            if plumber is not None and i < len(plumber.pages):
                plumber_page = plumber.pages[i]
                # Find tables with default settings
                found_tables = plumber_page.find_tables()
                for t_idx, t in enumerate(found_tables, start=1):
                    try:
                        data = t.extract()
                    except Exception:
                        data = []
                    # Heuristic for columns
                    columns = []
                    if data and len(data) > 0:
                        header = data[0]
                        for col_name in header:
                            n = (col_name or "").strip()
                            unit = ""
                            # extract unit in parentheses, e.g., A (in)
                            if "(" in n and ")" in n:
                                try:
                                    unit = n[n.index("(")+1:n.index(")")]
                                except Exception:
                                    unit = ""
                                n = n.split("(")[0].strip()
                            columns.append({"name": n or "col", "type": "string", "unit": unit} if unit else {"name": n or "col", "type": "string"})
                    # Rows text
                    rows_text = []
                    body_rows = data[1:] if data and len(data) > 1 else []
                    for row in body_rows:
                        parts = []
                        for ci, val in enumerate(row):
                            coln = columns[ci]["name"] if ci < len(columns) else f"c{ci+1}"
                            v = (val or "").strip()
                            parts.append(f"{coln}={v}")
                        rows_text.append(" | ".join(parts))
                    bbox = [int(round(t.bbox[0])), int(round(t.bbox[1])), int(round(t.bbox[2])), int(round(t.bbox[3]))] if getattr(t, "bbox", None) else [0,0,0,0]
                    tables.append({
                        "table_id": f"{doc_id}:p{page_number}:t{t_idx:02d}",
                        "name": f"Table p{page_number} #{t_idx}",
                        "bbox_pdf": bbox,
                        "columns": columns,
                        "rows_text": rows_text,
                        "rows": []
                    })
        except Exception as e:
            print(f"Error extracting tables from {doc_id} page {page_number}: {e}")
        
        pages.append({
            "page_number": page_number,
            "page_url": page_deeplink_template.replace("{n}", str(page_number)),
            "text_chunks": chunks,
            "tables": tables,
            "figures": figures
        })

    # Document metadata
    meta = {
        "doc_id": doc_id,
        "title": title,
        "category": category,
        "product_series": product_series,
        "language": "en",
        "source_url": source_url,
        "page_deeplink_template": page_deeplink_template,
        "checksum_sha256": sha256_bytes(pdf_bytes),
        "page_count": page_count,
        "toc": toc,
        "pages": pages
    }
    
    # Add version_date if available in first page text (would need custom parsing)
    doc.close()
    try:
        if plumber is not None:
            plumber.close()
    except Exception:
        pass
    return meta

def build_json(urls: list[str]) -> dict:
    pdfs = []
    for url in tqdm(urls, desc="Processing PDFs"):
        data = fetch_pdf(url)
        if not data:
            continue
        try:
            pdf_meta = parse_pdf(data, url)
            pdfs.append(pdf_meta)
        except Exception as e:
            print(f"Failed to parse {url}: {e}")
    return {"pdfs": pdfs}

def to_chunks_for_embeddings(pdf_index: dict):
    ids, texts, metadatas = [], [], []
    for pdf in pdf_index.get("pdfs", []):
        doc_id = pdf.get("doc_id", "")
        src = pdf.get("source_url", "")
        for p in pdf.get("pages", []):
            for ch in p.get("text_chunks", []):
                chunk_id = ch.get("id", f"{doc_id}:p{p.get('page_number', 0)}:c{len(ids)+1:02d}")
                ids.append(chunk_id)
                texts.append(ch.get("text", ""))
                
                # Ensure all metadata values are valid for ChromaDB
                metadata = {
                    "doc_id": doc_id or "",
                    "page_number": int(p.get("page_number", 0)),
                    "source_url": src or "",
                    "section": str(ch.get("section", "")),
                    "type": str(ch.get("type", "text")),
                    "tags": ",".join(map(str, ch.get("tags", []))),  # Convert list to comma-separated string
                    "lang": str(ch.get("lang", "en"))
                }
                
                # Remove any None values as they can cause issues
                metadata = {k: v for k, v in metadata.items() if v is not None}
                metadatas.append(metadata)
    
    return ids, texts, metadatas

def main():
    urls = read_links(LINKS_FILE)
    if not urls:
        print(f"No links to process. Please add URLs to {LINKS_FILE}")
        return

    pdf_index = build_json(urls)

    # Save JSON
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(pdf_index, f, ensure_ascii=False, indent=2)
    print(f"Wrote {OUTPUT_JSON}")

    # Embeddings + ChromaDB
    model = SentenceTransformer(MODEL_NAME)
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    ids, texts, metadatas = to_chunks_for_embeddings(pdf_index)
    if not texts:
        print("No text chunks found; skipping vector storage.")
        return

    # Batch to avoid memory spikes
    BATCH = 256
    for i in tqdm(range(0, len(texts), BATCH), desc="Embedding & upserting"):
        batch_ids = ids[i:i+BATCH]
        batch_texts = texts[i:i+BATCH]
        batch_meta = metadatas[i:i+BATCH]
        embeddings = model.encode(batch_texts, normalize_embeddings=True)
        collection.add(ids=batch_ids, documents=batch_texts, metadatas=batch_meta, embeddings=embeddings.tolist())

    print(f"Stored {len(texts)} chunks in Chroma at: {CHROMA_DIR}")

if __name__ == "__main__":
    main()