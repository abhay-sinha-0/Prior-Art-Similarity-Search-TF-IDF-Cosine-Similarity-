import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Prior Art Similarity Search", layout="centered")
st.title("Prior Art Similarity Search (TF-IDF)")

uploaded = st.file_uploader("Upload patents.csv (columns: patent_id,title,abstract)", type=["csv"])
if uploaded:
    df = pd.read_csv(uploaded).fillna("")
    st.write("Loaded", len(df), "records")
    vectorizer = TfidfVectorizer(stop_words="english", max_df=0.8, min_df=1, ngram_range=(1,2))
    X = vectorizer.fit_transform(df["abstract"].tolist())

    query = st.text_area("Describe your invention/problem statement")
    topk = st.number_input("Top K", 1, 50, 5)
    if st.button("Search") and query.strip():
        qv = vectorizer.transform([query])
        sims = cosine_similarity(qv, X).ravel()
        idx = sims.argsort()[::-1][:topk]
        out = df.iloc[idx].copy()
        out["similarity"] = sims[idx]
        st.dataframe(out[["patent_id","title","similarity","abstract"]])
else:
    st.info("Upload a CSV to begin.")
