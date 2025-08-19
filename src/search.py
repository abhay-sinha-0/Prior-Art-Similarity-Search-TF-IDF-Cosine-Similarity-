import argparse
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def load_data(path):
    df = pd.read_csv(path)
    if not {"patent_id","title","abstract"}.issubset(df.columns):
        raise ValueError("CSV must contain columns: patent_id,title,abstract")
    df = df.fillna("")
    return df

def build_index(texts):
    vectorizer = TfidfVectorizer(stop_words="english", max_df=0.8, min_df=1, ngram_range=(1,2))
    X = vectorizer.fit_transform(texts)
    return vectorizer, X

def search(df, vectorizer, X, query, topk=5):
    qv = vectorizer.transform([query])
    sims = cosine_similarity(qv, X).ravel()
    top_idx = sims.argsort()[::-1][:topk]
    results = df.iloc[top_idx].copy()
    results["similarity"] = sims[top_idx]
    return results

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--query", required=True)
    ap.add_argument("--topk", type=int, default=5)
    args = ap.parse_args()

    df = load_data(args.data)
    vectorizer, X = build_index(df["abstract"].tolist())
    res = search(df, vectorizer, X, args.query, topk=args.topk)
    print(res[["patent_id","title","similarity"]].to_string(index=False))

if __name__ == "__main__":
    main()
