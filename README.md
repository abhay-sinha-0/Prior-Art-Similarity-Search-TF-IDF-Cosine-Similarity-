# Prior Art Similarity Search (TF-IDF, Cosine Similarity)

A simple, transparent baseline for prior-art style search over patent abstracts using TF-IDF + cosine similarity.

## Features
- Ingest a CSV of patents (id, title, abstract).
- Query with a text description of your invention; returns top-N similar patents by cosine similarity.
- Optional Streamlit UI for quick demos.

## Quickstart
1) Install requirements:
```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```
2) Prepare data: keep a CSV at `data/patents.csv` with columns: `patent_id,title,abstract`.
   A small toy dataset is included.
3) Run CLI search:
```bash
python src/search.py --data data/patents.csv --query "system to align widgets on a conveyor with vision" --topk 5
```
4) (Optional) Run Streamlit demo:
```bash
streamlit run app.py
```
