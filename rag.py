"""Assistant documentaire, version express : pypdf + sentence-transformers + FAISS + modèle de langage (API Groq).

Les 6 étapes du RAG :
1. lire les PDF page par page      -> lire_pdf, lire_dossier
2. découper en morceaux            -> lire_pdf
3. vectoriser (embeddings)         -> encoder
4. indexer                         -> Index.__init__
5. chercher les morceaux proches   -> Index.chercher
6. faire répondre le LLM           -> appeler_llm, repondre
"""
from pathlib import Path

import faiss
import numpy as np
import requests
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# Réglages (comparés avec evaluer.py)
TAILLE_MORCEAU = 900      # nombre de caractères par morceau
CHEVAUCHEMENT = 150       # caractères repris du morceau précédent
K = 4                     # nombre d'extraits envoyés au LLM
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

CONSIGNE_RAG = (
    "Tu es l'assistant d'une PME. Réponds en français, en 5 phrases maximum, "
    "UNIQUEMENT à partir des extraits fournis. Cite tes sources sous la forme "
    "[nom du fichier, p. X], en recopiant le nom exact du fichier écrit en tête de l'extrait. Si la réponse n'est pas dans les extraits, réponds exactement : "
    "« Je ne trouve pas cette information dans les documents. »"
)

_modele = None  # le modèle d'embeddings, chargé une seule fois


def lire_pdf(chemin: Path) -> list[dict]:
    """Lit un PDF page par page et coupe chaque page en morceaux de TAILLE_MORCEAU
    caractères qui se chevauchent de CHEVAUCHEMENT."""
    morceaux = []
    pas = TAILLE_MORCEAU - CHEVAUCHEMENT  # de combien on avance à chaque morceau
    for numero, page in enumerate(PdfReader(chemin).pages, start=1):  # page 1 = 1re page du fichier
        texte = " ".join((page.extract_text() or "").split())  # retire les retours à la ligne en trop
        for debut in range(0, len(texte), pas):
            morceau = texte[debut:debut + TAILLE_MORCEAU]
            if len(morceau) > 50:  # on ignore les miettes (numéro de page seul, etc.)
                morceaux.append({"fichier": chemin.name, "page": numero, "texte": morceau})
            if debut + TAILLE_MORCEAU >= len(texte):
                break
    return morceaux


def lire_dossier(dossier: Path) -> list[dict]:
    """Applique lire_pdf à tous les PDF du dossier et met tous les morceaux dans une seule liste."""
    morceaux = []
    for pdf in sorted(Path(dossier).glob("*.pdf")):
        morceaux.extend(lire_pdf(pdf))
    return morceaux


def encoder(textes: list[str]) -> np.ndarray:
    """Transforme chaque texte en vecteur de nombres (embedding) de longueur 1."""
    global _modele
    if _modele is None:
        _modele = SentenceTransformer(EMBED_MODEL)
    vecteurs = _modele.encode(textes, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(vecteurs, dtype="float32")


class Index:
    """La base de recherche : les morceaux et leurs vecteurs rangés dans FAISS."""

    def __init__(self, dossier: Path):
        """Lit le dossier, vectorise tous les morceaux et les range dans un index FAISS."""
        self.morceaux = lire_dossier(dossier)
        if not self.morceaux:
            raise ValueError(f"Aucun PDF lisible dans {dossier}")
        vecteurs = encoder([m["texte"] for m in self.morceaux])
        self.faiss = faiss.IndexFlatIP(vecteurs.shape[1])  # IP = produit scalaire = cosinus ici
        self.faiss.add(vecteurs)

    def chercher(self, question: str, k: int = K) -> list[dict]:
        """Renvoie les k morceaux dont le sens est le plus proche de la question, avec leur score."""
        scores, positions = self.faiss.search(encoder([question]), k)
        return [
            {**self.morceaux[p], "score": float(s)}
            for s, p in zip(scores[0], positions[0])
            if p != -1
        ]


def appeler_llm(messages: list[dict], base_url: str, modele: str, cle: str) -> str:
    """Envoie les messages à l'API du modèle de langage (Groq, compatible OpenAI) et renvoie le texte de la réponse."""
    reponse = requests.post(
        f"{base_url}/chat/completions",
        headers={"Authorization": f"Bearer {cle}"},
        json={"model": modele, "messages": messages, "temperature": 0.1},
        timeout=60,
    )
    reponse.raise_for_status()  # s'arrête avec une erreur claire si la clé est fausse (401) ou trop de requêtes (429)
    return reponse.json()["choices"][0]["message"]["content"]


def repondre(index: Index, question: str, config: dict, k: int = K) -> tuple[str, list[dict]]:
    """Cherche les extraits utiles, les colle dans le prompt avec la consigne,
    et renvoie la réponse du LLM et les extraits utilisés."""
    extraits = index.chercher(question, k)
    contexte = "\n\n".join(f"[{e['fichier']}, p. {e['page']}]\n{e['texte']}" for e in extraits)
    messages = [
        {"role": "system", "content": CONSIGNE_RAG},
        {"role": "user", "content": f"Extraits :\n{contexte}\n\nQuestion : {question}"},
    ]
    texte = appeler_llm(messages, config["LLM_BASE_URL"], config["LLM_MODEL"], config["LLM_API_KEY"])
    return texte, extraits
