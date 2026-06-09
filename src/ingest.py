import re
import time
from pathlib import Path

import chromadb
from pypdf import PdfReader
from tqdm import tqdm
from mistralai import Mistral
from dotenv import load_dotenv
import os

from src.config import (
    DATA_RAW_DIR,
    CHROMA_DIR,
    CHROMA_COLLECTION,
    EMBEDDING_MODEL,
)

load_dotenv()


def load_pdf_text(pdf_path: Path) -> str:
    reader = PdfReader(pdf_path)
    pages = [page.extract_text() or "" for page in reader.pages]
    text = "\n".join(pages)
    return clean_pdf_text(text)


def clean_pdf_text(text: str) -> str:
    # EUR-Lex PDFs insert spaces within words due to ligature handling.
    # Fix the specific patterns we need for chunking to work.
    text = re.sub(r"Ar ticles?", "Article", text)
    text = re.sub(r"Ar\nticles?", "Article", text)
    return text


def chunk_by_article(text: str, source: str) -> list[dict]:
    """
    Split text into chunks at Article boundaries.
    Each chunk: {text, source, article_number, paragraph_number}

    YOUR JOB: implement this function.

    Hints:
    - Use re.split() or re.finditer() to find "Article N" boundaries
    - Within each article, split further on paragraph markers like "(1)", "(2)"
    - Each returned dict needs: text, source, article_number, paragraph_number
    - article_number and paragraph_number should be strings, e.g. "6", "2"
    - For text before the first Article, you can skip it or label it "preamble"
    """
    chunks = []

    # Split at "Article N" boundaries, keeping the delimiter
    article_pattern = re.compile(r"(?=\bArticle\s+(\d+)\b)", re.IGNORECASE)
    article_splits = article_pattern.split(text)

    # article_splits alternates: [pre-article text, article_num, article_body, article_num, article_body, ...]
    # index 0 is preamble, then pairs of (article_number, article_body)
    i = 1
    while i < len(article_splits) - 1:
        article_number = article_splits[i].strip()
        article_body = article_splits[i + 1]
        i += 2

        # Split article body at paragraph markers "(1)", "(2)" at start of line
        para_pattern = re.compile(r"(?=^\s*\((\d+)\))", re.MULTILINE)
        para_splits = para_pattern.split(article_body)

        # para_splits alternates: [pre-para text, para_num, para_body, ...]
        if len(para_splits) == 1:
            # No paragraph markers -- treat whole article as one chunk
            body = para_splits[0].strip()
            if body:
                chunks.append({
                    "text": f"Article {article_number}\n{body}",
                    "source": source,
                    "article_number": article_number,
                    "paragraph_number": "0",
                })
        else:
            j = 1
            while j < len(para_splits) - 1:
                para_number = para_splits[j].strip()
                para_body = para_splits[j + 1].strip()
                j += 2
                if para_body:
                    chunks.append({
                        "text": f"Article {article_number}, Paragraph {para_number}\n{para_body}",
                        "source": source,
                        "article_number": article_number,
                        "paragraph_number": para_number,
                    })

    return chunks


def embed_chunks(chunks: list[dict], client: Mistral) -> list[list[float]]:
    texts = [c["text"] for c in chunks]
    embeddings = []
    batch_size = 32
    for i in tqdm(range(0, len(texts), batch_size), desc="Embedding"):
        batch = texts[i : i + batch_size]
        response = client.embeddings.create(model=EMBEDDING_MODEL, inputs=batch)
        embeddings.extend([e.embedding for e in response.data])
        time.sleep(0.2)
    return embeddings


def store_in_chroma(chunks: list[dict], embeddings: list[list[float]]) -> None:
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    try:
        chroma_client.delete_collection(CHROMA_COLLECTION)
    except Exception:
        pass

    collection = chroma_client.create_collection(CHROMA_COLLECTION)

    ids = [f"chunk_{i}" for i in range(len(chunks))]
    documents = [c["text"] for c in chunks]
    metadatas = [
        {
            "source": c["source"],
            "article_number": c["article_number"],
            "paragraph_number": c["paragraph_number"],
        }
        for c in chunks
    ]

    collection.add(ids=ids, documents=documents, embeddings=embeddings, metadatas=metadatas)
    print(f"Stored {len(chunks)} chunks in ChromaDB collection '{CHROMA_COLLECTION}'")


def ingest(pdf_paths: list[Path]) -> None:
    client = Mistral(api_key=os.getenv("MISTRAL_API_KEY"))

    all_chunks = []
    for pdf_path in pdf_paths:
        print(f"Loading {pdf_path.name}...")
        text = load_pdf_text(pdf_path)
        source = pdf_path.stem
        chunks = chunk_by_article(text, source)
        print(f"  {len(chunks)} chunks from {pdf_path.name}")
        all_chunks.extend(chunks)

    print(f"\nTotal chunks: {len(all_chunks)}")

    t0 = time.time()
    embeddings = embed_chunks(all_chunks, client)
    print(f"Embedding took {time.time() - t0:.1f}s")

    store_in_chroma(all_chunks, embeddings)


if __name__ == "__main__":
    pdfs = list(DATA_RAW_DIR.glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found in {DATA_RAW_DIR}")
    else:
        ingest(pdfs)
