import pdfplumber
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from rich.console import Console
from rich.progress import track
import uuid
import config

console = Console()

def load_pdf(file_path: str) -> list[Document]:
    """
    Charge un PDF avec pdfplumber.
    Meilleur que PyPDFLoader pour les PDFs en français
    car il gère mieux les caractères spéciaux (accents, etc.)
    """
    documents = []

    with pdfplumber.open(file_path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text()

            # Ignore les pages vides
            if not text or len(text.strip()) < 50:
                continue

            # Crée un Document LangChain avec métadonnées
            doc = Document(
                page_content=text,
                metadata={
                    "source": file_path,
                    "page": i + 1,
                    "total_pages": len(pdf.pages)
                }
            )
            documents.append(doc)

    console.print(f"[green]PDF chargé : {len(documents)} pages[/green]")
    return documents


def split_documents(documents: list[Document]) -> list[Document]:
    """
    Découpe les documents en chunks.
    RecursiveCharacterTextSplitter respecte la structure du texte :
    essaie de couper aux paragraphes → phrases → mots
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        # Séparateurs adaptés au français
        separators=["\n\n", "\n", ".", "!", "?", ";", ",", " "]
    )

    chunks = splitter.split_documents(documents)
    console.print(f"[green]Découpage : {len(chunks)} chunks créés[/green]")
    return chunks


def get_embeddings_model():
    """
    Charge le modèle d'embeddings multilingue.
    paraphrase-multilingual-mpnet-base-v2 :
    - Entraîné sur 50+ langues
    - Excellent pour le français
    - Vecteurs de 768 dimensions
    """
    console.print("[yellow]Chargement du modèle d'embeddings...[/yellow]")
    embeddings = HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
        # normalize=True améliore la qualité de la recherche cosine
    )
    console.print("[green]Modèle d'embeddings chargé[/green]")
    return embeddings


def index_documents(file_path: str, org_id: str = "test") -> int:
    """
    Pipeline complet d'ingestion :
    1. Charge le PDF
    2. Découpe en chunks
    3. Génère les embeddings
    4. Stocke dans Qdrant
    """
    # 1. Charge le PDF
    documents = load_pdf(file_path)

    # 2. Découpe en chunks
    chunks = split_documents(documents)

    # 3. Charge le modèle d'embeddings
    embeddings_model = get_embeddings_model()

    # 4. Génère les vecteurs pour tous les chunks
    console.print("[yellow]Génération des embeddings...[/yellow]")
    texts = [chunk.page_content for chunk in chunks]
    vectors = embeddings_model.embed_documents(texts)

    # 5. Connexion à Qdrant
    client = QdrantClient(url=config.QDRANT_URL)
    collection_name = f"{config.COLLECTION_NAME}_{org_id}"

    # 6. Crée la collection si elle n'existe pas
    # 768 = dimension des vecteurs de paraphrase-multilingual-mpnet
    existing = [c.name for c in client.get_collections().collections]
    if collection_name not in existing:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=768,           # dimension du modèle mpnet
                distance=Distance.COSINE  # similarité cosine = meilleure pour texte
            )
        )
        console.print(f"[green]Collection '{collection_name}' créée[/green]")

    # 7. Stocke les vecteurs avec métadonnées
    points = []
    for i, (chunk, vector) in enumerate(track(
        zip(chunks, vectors),
        description="Indexation...",
        total=len(chunks)
    )):
        point = PointStruct(
            id=str(uuid.uuid4()),  # ID unique pour chaque chunk
            vector=vector,
            payload={
                "text": chunk.page_content,
                "source": chunk.metadata.get("source", ""),
                "page": chunk.metadata.get("page", 0),
                "org_id": org_id
            }
        )
        points.append(point)

    # Upload par batch de 100 pour performance
    batch_size = 100
    for i in range(0, len(points), batch_size):
        batch = points[i:i + batch_size]
        client.upsert(collection_name=collection_name, points=batch)

    console.print(f"[bold green]{len(points)} chunks indexés dans Qdrant[/bold green]")
    return len(points)