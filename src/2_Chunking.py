from pathlib import Path
import json
import re

ROOT_DIR = Path(__file__).resolve().parent.parent
STORE_DIR = ROOT_DIR / "vectorstore"

INPUT_PATH = STORE_DIR / "pages.json"
OUTPUT_PATH = STORE_DIR / "chunks.json"

def chunk_text(text: str,
               chunk_size: int = 1000,
               overlap: int = 150) -> list[str]:
    """ Diviser le texte en morceaux avec chevauchement"""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    
    if not 0<= overlap < chunk_size:
        raise ValueError("overlap must be a non-negative integer less than chunk_size.")

    # Normalisation des espaces
    text = re.sub(r"\s+", " ", text).strip()

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        # Essayer de terminer a une fronitere de mot
        if end < len(text):
            space_position = text.rfind(" ", start, end)

            if space_position> start:
                end = space_position
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        # Avancer en conservant le chevauchement
        start = end -overlap
    return chunks

def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_PATH}")

    with open(INPUT_PATH, "r", encoding="utf-8") as file:
        pages = json.load(file)

    all_chunks = []

    for page in pages:
        page_chunks = chunk_text(page["text"])

        for chunk_number, chunk in enumerate(page_chunks, start=1):
            all_chunks.append({
                "text": chunk,
                "metadata": {
                    **page["metadata"],
                    "chunk_id": chunk_number
                }
            })
    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(all_chunks, file, ensure_ascii=False, indent=2)

    print(f"\n Chunking completed. Total chunks created: {len(all_chunks)}")
    print(f"\n Chunks saved to: {OUTPUT_PATH}")
    print(f"\n Each chunk has a maximum of 1000 characters with an overlap of 150 characters.")

    if all_chunks:
        print("\nExemple de chunk :")
        print(all_chunks[0]["text"])
        print("Métadonnées :", all_chunks[0]["metadata"])

if __name__ == "__main__":
    main()