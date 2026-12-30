from pathlib import Path
import json

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

ROOT_DIR = Path(__file__).resolve().parent.parent
STORE_DIR = ROOT_DIR / "vectorstore"

CHUNKS_PATH = STORE_DIR / "chunks.json"
INDEX_PATH = STORE_DIR / "index.faiss"
MODEL_NAME_PATH = STORE_DIR / "embedding_model.txt"

EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"


def main():
    STORE_DIR.mkdir(parents=True, exist_ok=True)

    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(f"chunks file not found: {CHUNKS_PATH}")

    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not chunks:
        raise ValueError("Chunks file is empty.")

    texts=  [chunk["text"] for chunk in chunks]

    print(f"Generating embeddings for {len(texts)} chunks using model '{EMBEDDING_MODEL}'...")


    model = SentenceTransformer(EMBEDDING_MODEL)

    vectors = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    vectors = np.array(vectors, dtype="float32")

    # chaque vecteur doit avoir la même dimension
    # le produit scalaire devient alors la similarité cos

    dimension = vectors.shape[1]
    index = faiss.IndexFlatIP(dimension)

    index.add(vectors)

    # Sauvgarder l'index FAISS pour une utilisation future
    faiss.write_index(index, str(INDEX_PATH))

    MODEL_NAME_PATH.write_text(
        EMBEDDING_MODEL,
        encoding="utf-8"
    )

    print("\n Indexation terminée.  ")
    print(f"Nombre de vecteurs: {index.ntotal}")
    print(f"Dimension : {dimension}")
    print(f"Index sauvegardé dans : {INDEX_PATH}")

if __name__ == "__main__":
    main()