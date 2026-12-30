from pathlib import Path
import json
import fitz #pymupdf

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"

OUTPUT_DIR = ROOT_DIR / "vectorstore"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_pdf(pdf_path: Path) -> list[dict]:
    """ Extraire le texte de chaque PDF """
    if not pdf_path.exists():
        raise FileNotFoundError(
                f"PDF not found: { pdf_path}"
        )

    pages = []

    with fitz.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()

            if text:
                pages.append({
                    "text": text,
                    "metadata": {
                        "source": pdf_path.name,
                        "page": page_number

                    }
                })
    return pages


def main():
    all_pages = []

    for pdf_path in DATA_DIR.glob("*.pdf"):
        print(f"Extracting text from: {pdf_path.name}")

        pages = extract_pdf(pdf_path)
        all_pages.extend(pages)

        print(f"Pages contained in {pdf_path.name}: {len(pages)}")

    if not all_pages:
        raise ValueError("No pages extracted from any PDF.")

    output_path = OUTPUT_DIR / "pages.json"
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(all_pages, file, ensure_ascii=False, indent=2)

    print(f"\n Extraction completed. Total pages extracted: {len(all_pages)}")
    print(f"\n Pages saved to: {output_path}")

if __name__ == "__main__":
    main()