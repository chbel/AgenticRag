"""
Point d'entrée pour tester l'Agentic RAG en console.
Lance ce fichier pour indexer un PDF et poser des questions.
"""

import os
import sys
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt, Confirm
from ingestion import index_documents
from agent import agentic_rag_query

console = Console()


def print_banner():
    console.print(Panel.fit(
        "[bold blue]KnowledgeHub — Agentic RAG[/bold blue]\n"
        "[dim]Llama 3.1 70B + paraphrase-multilingual-mpnet[/dim]\n"
        "[dim]Optimisé pour documents en français[/dim]",
        border_style="blue"
    ))


def index_mode():
    """Mode indexation : charge un PDF dans Qdrant"""
    console.print("\n[bold]📄 MODE INDEXATION[/bold]")

    # Demande le chemin du PDF
    pdf_path = Prompt.ask("Chemin du PDF à indexer")

    # Vérifie que le fichier existe
    if not os.path.exists(pdf_path):
        console.print(f"[red]❌ Fichier non trouvé : {pdf_path}[/red]")
        return

    # Demande l'org_id
    org_id = Prompt.ask("Organisation ID", default="test")

    # Lance l'indexation
    console.print(f"\n[yellow]⏳ Indexation de '{pdf_path}'...[/yellow]")
    count = index_documents(pdf_path, org_id=org_id)
    console.print(f"[bold green]✅ {count} chunks indexés avec succès ![/bold green]")


def chat_mode():
    """Mode chat : pose des questions en boucle"""
    console.print("\n[bold]💬 MODE CHAT[/bold]")
    console.print("[dim]Tape 'exit' pour quitter, 'new' pour changer d'organisation[/dim]\n")

    org_id = Prompt.ask("Organisation ID", default="test")

    while True:
        # Demande la question
        question = Prompt.ask("\n[bold blue]❓ Question[/bold blue]")

        if question.lower() == "exit":
            console.print("[yellow]Au revoir ![/yellow]")
            break

        if question.lower() == "new":
            org_id = Prompt.ask("Nouveau Organisation ID")
            continue

        if not question.strip():
            continue

        # Lance le pipeline Agentic RAG
        result = agentic_rag_query(
            question=question,
            org_id=org_id,
            verbose=True
        )

        # Affiche un résumé final
        console.rule()
        console.print(f"[dim]📊 Résumé : {result.get('chunks_used', 0)} chunks utilisés | "
                      f"Confiance : {result.get('confidence', 0)}% | "
                      f"Contradictions : {len(result.get('contradictions', []))}[/dim]")


def main():
    print_banner()

    console.print("\n[bold]Que veux-tu faire ?[/bold]")
    console.print("  [cyan]1[/cyan] — Indexer un PDF")
    console.print("  [cyan]2[/cyan] — Poser des questions (chat)")
    console.print("  [cyan]3[/cyan] — Indexer puis chatter")

    choice = Prompt.ask("\nChoix", choices=["1", "2", "3"])

    if choice == "1":
        index_mode()

    elif choice == "2":
        chat_mode()

    elif choice == "3":
        index_mode()
        if Confirm.ask("\nVeux-tu passer en mode chat maintenant ?"):
            chat_mode()


if __name__ == "__main__":
    main()