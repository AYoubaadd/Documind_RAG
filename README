# DocuMind RAG

Assistant de recherche documentaire qui extrait le texte de fichiers PDF, le
transforme en vecteurs, puis utilise une recherche sémantique et un modèle local
pour répondre aux questions à partir des documents.

## Sommaire

- [Fonctionnalités](#fonctionnalités)
- [Fonctionnement](#fonctionnement)
- [Prérequis](#prérequis)
- [Installation](#installation)
- [Ajouter des documents et créer l’index](#ajouter-des-documents-et-créer-lindex)
- [Poser une question](#poser-une-question)
- [Configuration](#configuration)
- [Dépannage](#dépannage)
- [Confidentialité](#confidentialité)

## Fonctionnalités

- Extraction du texte des PDF et conservation des références de page.
- Découpage du texte en segments avec chevauchement.
- Recherche sémantique avec des embeddings multilingues et FAISS.
- Génération de réponses à partir du contexte récupéré, avec Ollama en local.
- Réponses limitées au contenu documentaire fourni au modèle.

## Fonctionnement

Le traitement est organisé en étapes :

1. `src/1_Extract.py` extrait le texte des PDF présents dans `data/` et écrit
   les pages dans `vectorstore/pages.json`.
2. `src/2_Chunking.py` découpe les pages en segments et écrit
   `vectorstore/chunks.json`.
3. `src/3_Embeddings.py` calcule les embeddings et crée l’index
   `vectorstore/index.faiss`.
4. `src/4_Vector_Search.py` permet de tester la recherche sémantique seule.
5. `src/5_Rag.py` récupère les passages pertinents et demande une réponse au
   modèle Ollama.


## Prérequis

- Windows et Python 3.10 ou supérieur.
- [Ollama](https://ollama.com/download) installé et démarré.
- Le modèle Ollama `llama3.2:3b`.
- Une connexion Internet lors du premier téléchargement du modèle d’embeddings
  Hugging Face.

## Installation

Depuis la racine du projet, créez et activez un environnement virtuel :

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Installez les dépendances :

```powershell
python -m pip install pymupdf faiss-cpu numpy requests sentence-transformers
```

Téléchargez le modèle de génération utilisé par le projet :

```powershell
ollama pull llama3.2:3b
ollama list
```

Si Ollama n’est pas déjà démarré, lancez-le dans un autre terminal :

```powershell
ollama serve
```

## Ajouter des documents et créer l’index

Placez les PDF à traiter dans `data/`, puis exécutez les étapes dans l’ordre,
depuis la racine du projet :

```powershell
python src\1_Extract.py
python src\2_Chunking.py
python src\3_Embeddings.py
```

L’extraction actuelle porte sur le texte présent dans les PDF ; elle ne réalise
pas de reconnaissance optique de caractères (OCR) pour les documents numérisés.

## Poser une question

Lancez l’assistant depuis la racine du projet :

```powershell
python src\5_Rag.py
```

Saisissez ensuite votre question à l’invite. Pour examiner les passages récupérés
et leurs scores sans générer de réponse :

```powershell
python src\4_Vector_Search.py
```

La recherche utilise au maximum quatre passages. Dans `src/5_Rag.py`, le seuil
`MIN_SCORE` vaut `0.30` : les résultats dont le score est inférieur sont écartés.
Ce seuil peut être ajusté selon les documents et les questions.

## Configuration

Les principaux paramètres se trouvent dans `src/5_Rag.py` :

| Paramètre | Valeur actuelle | Rôle |
| --- | --- | --- |
| `OLLAMA_URL` | `http://localhost:11434/api/generate` | Adresse de l’API Ollama locale |
| `LLM_MODEL` | `llama3.2:3b` | Modèle de génération |
| `MIN_SCORE` | `0.30` | Score minimal pour conserver un passage |

Le modèle d’embeddings est défini dans `src/3_Embeddings.py`. Il est téléchargé
automatiquement lors de la création de l’index.

## Dépannage

- **Modèle Ollama introuvable** : vérifiez `ollama list` et installez le modèle
  configuré avec `ollama pull llama3.2:3b`.
- **Ollama inaccessible** : démarrez l’application Ollama ou lancez `ollama
  serve` dans un autre terminal.
- **Aucune information pertinente** : vérifiez que les PDF sont dans `data/`,
  relancez les trois étapes de création de l’index et contrôlez les scores avec
  `src/4_Vector_Search.py`. Un seuil `MIN_SCORE` trop élevé peut écarter des
  passages utiles.
- **Avertissement Hugging Face sur `HF_TOKEN`** : il concerne les limites de
  téléchargement ; un jeton n’est pas nécessaire pour une utilisation normale.
