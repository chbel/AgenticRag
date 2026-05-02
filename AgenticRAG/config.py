import os
from dotenv import load_dotenv

load_dotenv()

# ── Clés et URLs ──────────────────────────────────────────
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "test_rag_fr")

# ── Modèle LLM ────────────────────────────────────────────
# Llama 3.1 70B via OpenRouter
# Excellent en français, raisonnement avancé
LLM_MODEL = "meta-llama/llama-3.1-70b-instruct"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# ── Modèle Embeddings ─────────────────────────────────────
# paraphrase-multilingual-mpnet-base-v2
# Entraîné sur 50+ langues dont le français
# Comprend le sens des phrases en français parfaitement
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"

# ── Paramètres RAG ────────────────────────────────────────
CHUNK_SIZE = 600        # taille de chaque morceau de texte
CHUNK_OVERLAP = 100     # chevauchement pour ne pas perdre le contexte
TOP_K_RETRIEVAL = 6     # nombre de chunks récupérés par recherche