# Assistant documentaire IA pour PME

Une PME a des documents que personne ne lit, et les salariés posent toujours les mêmes questions.
Cet assistant répond en français aux questions sur ces documents et cite la page, pour qu'on puisse vérifier.

La démo utilise un document public : le *Guide pratique de sensibilisation au RGPD* de la CNIL et de Bpifrance (54 pages).

## Comment ça marche

Le principe est le RAG (génération augmentée par la recherche) : le modèle de langage ne répond pas de mémoire, il lit d'abord les bons passages.

1. **Lecture** des PDF page par page (pypdf)
2. **Découpage** de chaque page en morceaux de 900 caractères, avec un chevauchement de 150 caractères
3. **Embeddings** : chaque morceau devient un vecteur de nombres qui représente son sens (sentence-transformers, modèle multilingue `paraphrase-multilingual-MiniLM-L12-v2`)
4. **Index vectoriel** FAISS (similarité cosinus)
5. **Recherche** des 4 morceaux les plus proches de la question
6. **Réponse** d'un modèle de langage (`openai/gpt-oss-120b` via l'API Groq) à partir de ces extraits uniquement, avec citation des pages. S'il ne trouve pas l'information, il le dit au lieu d'inventer.

```
PDF ──► morceaux ──► vecteurs ──► index FAISS
                                      ▲
question ──► vecteur ─────────────────┘ 4 extraits les plus proches
                                      │
                                      ▼
                   modèle de langage ──► réponse + [fichier, p. X]
```

## Résultats mesurés

Évaluation de la recherche sur 15 questions de test (`evaluation/questions.csv`) : la bonne page fait-elle partie des extraits retrouvés ?

| Réglage | Bonne page retrouvée |
|---|---|
| Morceaux de 900 caractères, k = 4 extraits | **93 %** (14 / 15) |
| Morceaux de 900 caractères, k = 2 extraits | 80 % (12 / 15) |

Réglage retenu : k = 4. Avec 2 extraits, le prompt est plus court, mais la bonne page est plus souvent absente.

Test hors sujet : à « Quelle est la capitale du Japon ? », l'assistant répond « Je ne trouve pas cette information dans les documents ».

Résultats détaillés : `evaluation/resultats.csv`. Pour relancer la mesure : `python evaluer.py`.

## Limites

- **Recherche trompée par un mot-clé** : à la question « Un fichier qui contient seulement des adresses d'entreprises est-il concerné par le RGPD ? », la recherche ramène les pages qui parlent de « qui est concerné » (p. 9, 24, 28) au lieu de la page 14 qui contient la réponse.
- **Format des citations** : au début, le modèle recopiait l'exemple de la consigne (« [fichier, p. 16] ») au lieu du nom du fichier. Corrigé en précisant la consigne.
- **Réponses parfois trop larges** : sur une question générale, le modèle peut relier des extraits qui ne répondent qu'en partie à la question. Il faut vérifier avec les extraits affichés.
- **Mesure limitée à la recherche** : le score ne dit pas si la réponse rédigée est juste. C'est la prochaine étape (évaluation des réponses).
- **Données** : l'API utilisée est une offre gratuite en ligne. Uniquement des documents publics ; pour les documents internes d'une PME, il faudrait une offre sans réutilisation des données ou un modèle local.

## Lancer le projet

```
python -m venv .venv
.venv\Scripts\activate          (Windows)   ou   source .venv/bin/activate   (Mac / Linux)
pip install -r requirements.txt
```

Copier `.streamlit/secrets.toml.exemple` en `.streamlit/secrets.toml` et y mettre une clé API Groq (console.groq.com), puis :

```
streamlit run app.py
```

Mettre ses propres PDF dans `docs/` pour interroger d'autres documents.

## Outils

Python, pypdf, sentence-transformers, FAISS, API Groq (modèle `openai/gpt-oss-120b`), Streamlit, pandas, Streamlit Community Cloud
