"""Chunk every PDF page, embed the chunks locally, store them in Chroma."""

from pathlib import Path

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from agent_evals.llm import embed

PDFS, INDEX = Path("data/pdfs"), Path("data/index")
splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150)


def chunks_for(pdf: Path):
    doc = pdf.stem
    for page_num, page in enumerate(
        PdfReader(pdf).pages
    ):  # zero-indexed, like FinanceBench
        text = page.extract_text() or ""
        for i, chunk in enumerate(splitter.split_text(text)):
            yield f"{doc}-p{page_num}-c{i}", chunk, {"doc_name": doc, "page": page_num}


def main() -> None:
    client = chromadb.PersistentClient(path=str(INDEX))
    if "filings" in [getattr(c, "name", c) for c in client.list_collections()]:
        client.delete_collection("filings")  # rebuild
    col = client.create_collection("filings", metadata={"hnsw:space": "cosine"})

    for pdf in sorted(PDFS.glob("*.pdf")):
        items = list(chunks_for(pdf))
        for start in range(0, len(items), 64):  # embed in batches of 64
            ids, docs, metas = zip(*items[start : start + 64])
            vectors = embed([f"search_document: {d}" for d in docs])
            col.add(
                ids=list(ids),
                documents=list(docs),
                metadatas=list(metas),
                embeddings=vectors,
            )
        print(f"{pdf.stem}: {len(items)} chunks")
    print(f"total chunks: {col.count()}")


if __name__ == "__main__":
    main()
