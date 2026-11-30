"""Interface Streamlit de la version express. Lance : streamlit run app.py"""
from pathlib import Path

import streamlit as st

from rag import Index, repondre

DOCS = Path(__file__).parent / "docs"

st.set_page_config(page_title="Assistant documentaire PME", page_icon="📄")
st.title("Assistant documentaire pour PME")
st.caption("Démo sur le guide RGPD CNIL/Bpifrance (document public). Les réponses citent la page.")


@st.cache_resource  # l'index n'est construit qu'une fois, pas à chaque question
def charger_index():
    return Index(DOCS)


with st.spinner("Lecture des documents (la première fois, ça prend une minute)…"):
    index = charger_index()

config = {
    "LLM_BASE_URL": st.secrets["LLM_BASE_URL"],
    "LLM_MODEL": st.secrets["LLM_MODEL"],
    "LLM_API_KEY": st.secrets["LLM_API_KEY"],
}

question = st.text_input("Ta question", placeholder="Qu'est-ce qu'un registre des traitements ?")

if question:
    with st.spinner("Je cherche dans les documents…"):
        reponse, extraits = repondre(index, question, config)
    st.markdown(reponse)
    with st.expander("Voir les extraits utilisés"):
        for e in extraits:
            st.markdown(f"**{e['fichier']}, page {e['page']}** (similarité {e['score']:.2f})")
            st.write(e["texte"])
