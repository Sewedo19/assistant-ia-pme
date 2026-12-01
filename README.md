# Assistant documentaire IA pour PME

Dans une PME, les salariés posent souvent les mêmes questions, alors que la réponse se trouve déjà dans un document que personne ne lit.
Cet assistant répond en français aux questions sur ces documents et indique la page où se trouve l'information, pour qu'on puisse vérifier.

Démo en ligne : https://assistant-ia-pme-sewedo.streamlit.app/

![Capture de l'assistant](docs/capture.png)

Pour la démo, j'utilise un document public : le Guide pratique de sensibilisation au RGPD de la CNIL et de Bpifrance (54 pages).

## Comment ça marche

L'assistant utilise le principe du RAG (génération augmentée par la recherche) : le modèle de langage ne répond pas de mémoire, il lit d'abord les passages utiles du document.

1. Le PDF est lu page par page avec pypdf.
2. Chaque page est découpée en morceaux de 900 caractères, avec 150 caractères de chevauchement.
3. Chaque morceau est transformé en vecteur avec sentence-transformers (modèle multilingue paraphrase-multilingual-MiniLM-L12-v2).
4. Les vecteurs sont rangés dans un index FAISS.
5. Pour une question, l'assistant cherche les 4 morceaux les plus proches.
6. Le modèle de langage (gpt-oss-120b via l'API Groq) rédige la réponse uniquement à partir de ces morceaux et cite les pages. S'il ne trouve pas l'information, il le dit.

## Résultats mesurés

J'ai testé la recherche sur 15 questions (fichier evaluation/questions.csv) : pour chaque question, je regarde si la bonne page fait partie des morceaux retrouvés.

- Avec 4 morceaux : la bonne page est retrouvée pour 14 questions sur 15 (93 %).
- Avec 2 morceaux : 12 questions sur 15 (80 %).

J'ai gardé 4 morceaux. Le détail est dans evaluation/resultats.csv, et la mesure se relance avec python evaluer.py.

J'ai aussi testé une question hors sujet (« Quelle est la capitale du Japon ? ») : l'assistant répond qu'il ne trouve pas l'information dans les documents.

## Limites

- Une question sur 15 est ratée : pour « Un fichier qui contient seulement des adresses d'entreprises est-il concerné par le RGPD ? », la recherche ramène les pages qui parlent de « qui est concerné » au lieu de la page 14, qui contient la réponse.
- Au début, le modèle écrivait « [fichier, p. 16] » au lieu du nom du document. J'ai corrigé la consigne.
- Sur une question générale, la réponse peut relier des passages qui ne répondent qu'en partie. Il faut vérifier avec les extraits affichés.
- La mesure porte seulement sur la recherche, pas sur la qualité des réponses rédigées.
- L'API utilisée est une offre gratuite en ligne : je n'y mets que des documents publics. Pour les documents internes d'une entreprise, il faudrait une offre qui ne réutilise pas les données, ou un modèle installé en local.

## Lancer le projet

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Avant de lancer, copier .streamlit/secrets.toml.exemple en .streamlit/secrets.toml et y mettre une clé API Groq.
Pour interroger d'autres documents, il suffit de mettre les PDF dans le dossier docs.

## Outils

Python, pypdf, sentence-transformers, FAISS, API Groq, Streamlit, pandas, Streamlit Community Cloud
