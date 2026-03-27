from pathlib import Path
from pypdf import PdfReader

def extract_text_from_pdf(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    pages = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages.append(text)
    return "\n".join(pages)

def load_documents_from_folder(folder_path: str) -> list[dict]:
    folder = Path(folder_path)
    documents = []

    for pdf_file in folder.glob("*.pdf"):
        text = extract_text_from_pdf(str(pdf_file))
        documents.append({
            "source": pdf_file.name,
            "text": text
        })

    return documents
