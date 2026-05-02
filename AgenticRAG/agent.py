from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from rich.console import Console
from retriever import search_similar_chunks, format_context
from contradiction import detect_contradictions, format_contradiction_warning
import config

console = Console()


def get_llm():
    """
    Initialise Llama 3.1 70B via OpenRouter.
    OpenRouter = gateway qui donne accès à des centaines de modèles
    avec une seule API compatible OpenAI.
    Llama 3.1 70B = excellent en français, raisonnement avancé, GRATUIT
    """
    return ChatOpenAI(
        model=config.LLM_MODEL,
        openai_api_key=config.OPENROUTER_API_KEY,
        openai_api_base=config.OPENROUTER_BASE_URL,
        temperature=0.1,
        # temperature=0.1 = réponses précises et cohérentes
        # (0 = trop rigide, 1 = trop créatif)
        max_tokens=1500,
        default_headers={
            # Headers requis par OpenRouter
            "HTTP-Referer": "http://localhost",
            "X-Title": "KnowledgeHub AgenticRAG"
        }
    )


def build_system_prompt() -> str:
    """
    Prompt système qui transforme le LLM en agent RAG professionnel.
    Un bon prompt système = comportement cohérent et professionnel.
    """
    return """Tu es un assistant expert en analyse documentaire pour entreprises.

RÈGLES STRICTES :
1. Réponds UNIQUEMENT en te basant sur les sources fournies
2. Si l'information n'est pas dans les sources → dis-le clairement
3. Cite toujours tes sources avec [Source X, Page Y]
4. Si tu détectes des informations contradictoires → signale-le
5. Réponds en français si la question est en français
6. Sois précis, structuré et professionnel

FORMAT DE RÉPONSE :
- Réponse directe et structurée
- Citations des sources entre crochets
- Mention explicite si information absente des documents"""


def agentic_rag_query(
    question: str,
    org_id: str = "test",
    verbose: bool = True
) -> dict:
    """
    Pipeline Agentic RAG complet :

    Étape 1 — RETRIEVE : Cherche les chunks pertinents
    Étape 2 — ANALYZE  : Détecte les contradictions
    Étape 3 — REASON   : Construit le prompt avec contexte
    Étape 4 — GENERATE : LLM génère la réponse finale

    C'est "Agentic" car le système :
    - Raisonne sur la qualité des sources (scores)
    - Détecte les contradictions avant de répondre
    - Adapte sa réponse selon la confiance dans les sources
    """

    if verbose:
        console.print(f"\n[bold blue]🔍 Question : {question}[/bold blue]")
        console.rule()

    # ── ÉTAPE 1 : RETRIEVE ───────────────────────────────
    if verbose:
        console.print("[yellow]⚙️  Étape 1 : Recherche sémantique...[/yellow]")

    chunks = search_similar_chunks(question, org_id=org_id)

    if not chunks:
        return {
            "answer": "Aucun document pertinent trouvé pour cette question.",
            "sources": [],
            "contradictions": [],
            "confidence": 0.0
        }

    if verbose:
        console.print(f"[green]   → {len(chunks)} chunks trouvés[/green]")
        for chunk in chunks:
            source = chunk['source'].split('\\')[-1].split('/')[-1]
            console.print(
                f"   • [cyan]{source}[/cyan] "
                f"p.{chunk['page']} — score: [bold]{chunk['score']}[/bold]"
            )

    # ── ÉTAPE 2 : ANALYZE — Détection contradictions ─────
    if verbose:
        console.print("[yellow]⚙️  Étape 2 : Analyse des contradictions...[/yellow]")

    contradictions = detect_contradictions(chunks)

    if contradictions and verbose:
        console.print(f"[red]   ⚠️  {len(contradictions)} contradiction(s) détectée(s)[/red]")
    elif verbose:
        console.print("[green]   → Aucune contradiction détectée[/green]")

    # ── ÉTAPE 3 : REASON — Construction du prompt ────────
    if verbose:
        console.print("[yellow]⚙️  Étape 3 : Construction du contexte...[/yellow]")

    # Calcule la confiance moyenne basée sur les scores
    avg_score = sum(c["score"] for c in chunks) / len(chunks)
    confidence = round(avg_score * 100, 1)

    # Contexte formaté avec les sources numérotées
    context = format_context(chunks)

    # Avertissement contradictions si détectées
    contradiction_warning = format_contradiction_warning(contradictions)

    # Prompt final envoyé au LLM
    user_prompt = f"""DOCUMENTS DISPONIBLES :
{context}

{contradiction_warning}

QUESTION : {question}

Réponds en te basant strictement sur les documents ci-dessus.
Cite les sources avec [Source X, Page Y]."""

    if verbose:
        console.print(f"[green]   → Confiance dans les sources : {confidence}%[/green]")

    # ── ÉTAPE 4 : GENERATE ───────────────────────────────
    if verbose:
        console.print("[yellow]⚙️  Étape 4 : Génération de la réponse (Llama 3.1 70B)...[/yellow]")

    llm = get_llm()

    messages = [
        SystemMessage(content=build_system_prompt()),
        HumanMessage(content=user_prompt)
    ]

    response = llm.invoke(messages)
    answer = response.content

    # Extrait les sources uniques citées
    sources = list(set([
        f"{c['source'].split(chr(92))[-1].split('/')[-1]} (p.{c['page']})"
        for c in chunks
    ]))

    if verbose:
        console.print("\n[bold green]💬 RÉPONSE :[/bold green]")
        console.print(f"[white]{answer}[/white]")
        console.print(f"\n[dim]Sources consultées : {', '.join(sources)}[/dim]")
        console.print(f"[dim]Confiance : {confidence}%[/dim]")

    return {
        "answer": answer,
        "sources": sources,
        "contradictions": contradictions,
        "confidence": confidence,
        "chunks_used": len(chunks)
    }
