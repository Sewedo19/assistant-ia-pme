"""Mesure la recherche : pour chaque question, la bonne page est-elle dans les K extraits ?

Lance : python evaluer.py   (n'appelle pas le modèle de langage, donc gratuit et rapide)
"""
from pathlib import Path

import pandas as pd

from rag import CHEVAUCHEMENT, K, TAILLE_MORCEAU, Index

ICI = Path(__file__).parent
questions = pd.read_csv(ICI / "evaluation" / "questions.csv")
index = Index(ICI / "docs")

lignes = []
for q in questions.itertuples():
    extraits = index.chercher(q.question, K)
    pages = [(e["fichier"], e["page"]) for e in extraits]
    lignes.append({
        "question": q.question,
        "page_attendue": q.page,
        "pages_trouvees": ", ".join(f"p.{p}" for _, p in pages),
        "bonne_page_trouvee": (q.fichier, int(q.page)) in pages,
    })

resultats = pd.DataFrame(lignes)
resultats.to_csv(ICI / "evaluation" / "resultats.csv", index=False)
print(resultats.to_string(index=False))
print(f"\nRéglage : morceaux de {TAILLE_MORCEAU} caractères, chevauchement {CHEVAUCHEMENT}, k = {K}")
print(f"Bonne page retrouvée : {resultats['bonne_page_trouvee'].mean():.0%} des questions")
