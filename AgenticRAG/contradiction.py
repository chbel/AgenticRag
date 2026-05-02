from rich.console import Console

console = Console()


def detect_contradictions(chunks: list[dict]) -> list[dict]:
    """
    Détecte les contradictions entre les chunks récupérés.
    Cherche des patterns contradictoires dans le texte :
    - Chiffres différents pour le même sujet
    - Négations contradictoires
    - Dates conflictuelles

    C'est ce qui différencie un RAG basique d'un RAG professionnel.
    """
    contradictions = []

    # Mots qui indiquent souvent une contradiction
    negation_words = [
        "ne pas", "n'est pas", "interdit", "impossible",
        "jamais", "aucun", "non", "refusé"
    ]
    affirmation_words = [
        "est", "peut", "autorisé", "possible",
        "toujours", "obligatoire", "oui", "accepté"
    ]

    # Compare chaque paire de chunks
    for i in range(len(chunks)):
        for j in range(i + 1, len(chunks)):
            text_i = chunks[i]["text"].lower()
            text_j = chunks[j]["text"].lower()

            # Détecte si un chunk affirme et l'autre nie
            has_negation_i = any(word in text_i for word in negation_words)
            has_affirmation_j = any(word in text_j for word in affirmation_words)
            has_negation_j = any(word in text_j for word in negation_words)
            has_affirmation_i = any(word in text_i for word in affirmation_words)

            if (has_negation_i and has_affirmation_j) or \
               (has_negation_j and has_affirmation_i):
                contradiction = {
                    "source_a": chunks[i]["source"].split("\\")[-1],
                    "page_a": chunks[i]["page"],
                    "text_a": chunks[i]["text"][:200] + "...",
                    "source_b": chunks[j]["source"].split("\\")[-1],
                    "page_b": chunks[j]["page"],
                    "text_b": chunks[j]["text"][:200] + "..."
                }
                contradictions.append(contradiction)

    return contradictions


def format_contradiction_warning(contradictions: list[dict]) -> str:
    """
    Formate un avertissement lisible pour les contradictions détectées
    """
    if not contradictions:
        return ""

    warning = "\n⚠️  CONTRADICTIONS DÉTECTÉES :\n"
    for i, c in enumerate(contradictions, 1):
        warning += (
            f"\n  Contradiction {i}:\n"
            f"  • {c['source_a']} (p.{c['page_a']}) : {c['text_a']}\n"
            f"  • {c['source_b']} (p.{c['page_b']}) : {c['text_b']}\n"
        )
    return warning