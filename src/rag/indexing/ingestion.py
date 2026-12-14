from pathlib import Path
from pypdf import PdfReader


def load_document(file_path: Path) -> list[dict]:
    """
    Extract text from a document.
    Returns one record per page or text file.
    """

    suffix = file_path.suffix.lower()
    documents = []

    if suffix == ".pdf":
        reader = PdfReader(str(file_path))

        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""

            if text.strip():
                documents.append({
                    "text": text,
                    "source": file_path.name,
                    "page": page_number
                })

    elif suffix in [".txt", ".md"]:
        text = file_path.read_text(encoding="utf-8")

        if text.strip():
            documents.append({
                "text": text,
                "source": file_path.name,
                "page": None
            })

    else:
        raise ValueError(f"Unsupported file type: {suffix}")

    return documents