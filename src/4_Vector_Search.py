
from pathlib import Path
from functools import lru_cache
import json

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


ROOT_DIR = Path(__file__).resolve().parent.parent
STORE_DIR = ROOT_DIR / "vectorstore"

CHUNKS_PATH = STORE_DIR / "chunks.json"
INDEX_PATH = STORE_DIR / "index.faiss"
MODEL_NAME_PATH = STORE_DIR / "embedding_model.txt"


@lru_cache(maxsize=1)
def load_resources():
    """Charge une seule fois les ressources du moteur de recherche."""

    for path in [CHUNKS_PATH, INDEX_PATH, MODEL_NAME_PATH]:
        if not path.exists():
            raise FileNotFoundError(
                f"{path.name} absent. Exécute les étapes précédentes."
            )

    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    index = faiss.read_index(str(INDEX_PATH))

    model_name = MODEL_NAME_PATH.read_text(
        encoding="utf-8"
    ).strip()

    if not model_name:
        raise ValueError("Le nom du modèle d'embeddings est vide.")

    if index.ntotal == 0:
        raise ValueError("L'index FAISS est vide.")

    if index.ntotal != len(chunks):
        raise ValueError(
            "L'index FAISS et chunks.json ne correspondent pas."
        )

    model = SentenceTransformer(model_name)

    if model.get_embedding_dimension() != index.d:
        raise ValueError(
            "La dimension des embeddings ne correspond pas "
            "à celle de l'index FAISS."
        )

    return chunks, index, model


def search(query: str, top_k: int = 4) -> list[dict]:
    """Retourne les chunks les plus proches de la question."""

    if not isinstance(query, str) or not query.strip():
        raise ValueError("La question ne peut pas être vide.")

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k doit être un entier positif.")

    chunks, index, model = load_resources()

    query_vector = model.encode(
        [query.strip()],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_vector = np.asarray(
        query_vector,
        dtype="float32"
    )

    k = min(top_k, index.ntotal)

    scores, indices = index.search(query_vector, k)

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx < 0:
            continue

        chunk = chunks[int(idx)]

        results.append({
            "text": chunk.get("text", ""),
            "metadata": chunk.get("metadata", {}),
            "score": float(score)
        })

    return results


if __name__ == "__main__":

    question = input("Posez votre question : ")

    results = search(question, top_k=4)

    for rank, result in enumerate(results, start=1):

        metadata = result["metadata"]

        print(f"\n--- Résultat {rank} ---")
        print(f"Score : {result['score']:.4f}")
        print(f"Source : {metadata.get('source', 'Inconnue')}")
        print(f"Page : {metadata.get('page', 'Inconnue')}")
        print(result["text"])
