from langchain_community.embeddings import HuggingFaceEmbeddings
from qdrant_client import QdrantClient
from rich.console import Console
import config

console = Console()


def search_similar_chunks(query: str, org_id: str = "test", top_k: int = None) -> list[dict]:
    """
    Recherche sémantique dans Qdrant.
    Transforme la question en vecteur et trouve
    les chunks les plus similaires en sens.
    """
    if top_k is None:
        top_k = config.TOP_K_RETRIEVAL

    # Charge le modèle d'embeddings — même modèle qu'à l'ingestion
    embeddings_model = HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    # Transforme la question en vecteur
    query_vector = embeddings_model.embed_query(query)

    # Connexion Qdrant
    client = QdrantClient(url=config.QDRANT_URL)
    collection_name = f"{config.COLLECTION_NAME}_{org_id}"

    # Recherche des chunks similaires
    results = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        limit=top_k,
        with_payload=True,
        score_threshold=0.3
    ).points

    # Formate les résultats
    chunks = []
    for result in results:
        chunks.append({
            "text": result.payload["text"],
            "source": result.payload.get("source", "Unknown"),
            "page": result.payload.get("page", 0),
            "score": round(result.score, 3)
        })

    return chunks


def format_context(chunks: list[dict]) -> str:
    """
    Formate les chunks en contexte lisible pour le LLM
    avec numéros de source pour citations
    """
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        source_name = chunk["source"].split("\\")[-1].split("/")[-1]
        context_parts.append(
            f"[Source {i} — {source_name}, Page {chunk['page']}]\n"
            f"{chunk['text']}"
        )
    return "\n\n---\n\n".join(context_parts)