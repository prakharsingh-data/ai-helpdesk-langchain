from pathlib import Path

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_pdf_chunks(
    directory: str | Path | None = None,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
):
    pdf_dir = Path(directory) if directory else PROJECT_ROOT / "knowledge"
    if not pdf_dir.is_absolute():
        pdf_dir = PROJECT_ROOT / pdf_dir
    if not pdf_dir.exists():
        return []

    loader = PyPDFDirectoryLoader(str(pdf_dir))
    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = text_splitter.split_documents(documents)
    for chunk in chunks:
        source = Path(str(chunk.metadata.get("source", "unknown")))
        chunk.metadata["title"] = source.stem
        chunk.metadata["source"] = source.name
        chunk.metadata["category"] = _category_from_filename(source.stem)
    return chunks


def _category_from_filename(filename: str) -> str:
    normalized = filename.lower()
    if any(term in normalized for term in ("hr", "employee", "handbook", "leave", "benefit")):
        return "HR"
    if any(term in normalized for term in ("vpn", "network", "it", "technology")):
        return "IT"
    if any(term in normalized for term in ("security", "incident", "phishing")):
        return "Security"
    if any(term in normalized for term in ("payroll", "finance", "expense")):
        return "Payroll"
    return "General"


if __name__ == "__main__":
    chunks = load_pdf_chunks()
    print(f"\nLoaded {len(chunks)} chunks from PDF knowledge base.\n")
    for i, chunk in enumerate(chunks[:5], start=1):
        print("=" * 80)
        print(f"Chunk {i}")
        print("-" * 80)
        print("Source :", chunk.metadata.get("source"))
        print("Page   :", chunk.metadata.get("page", 0) + 1)
        print()
        print(chunk.page_content)
        print()