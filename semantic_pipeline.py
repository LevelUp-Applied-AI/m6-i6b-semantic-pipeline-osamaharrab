"""
Module 6 Week B — Integration: NER + Embeddings Semantic Pipeline

Build an end-to-end NLP pipeline that combines named entity recognition
(Week A) with embedding-based semantic search (Week B) on a climate
article corpus.
"""

import numpy as np
import pandas as pd
import spacy


def load_and_preprocess(filepath):
    """Load the climate articles dataset and prepare texts for processing.

    Args:
        filepath: Path to the CSV file (e.g., 'data/climate_articles.csv').

    Returns:
        pandas DataFrame with at least columns: 'text', plus any
        preprocessing columns you add (e.g., cleaned text).
    """
    df = pd.read_csv(filepath)
    if "text" not in df.columns:
        raise ValueError("Input CSV must contain a 'text' column")

    df = df.dropna(subset=["text"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""]

    if "language" in df.columns:
        df = df[df["language"].astype(str).str.lower().str.strip() == "en"]

    return df.reset_index(drop=True)


def run_ner(texts):
    """Run named entity recognition on a list of texts using spaCy.

    Args:
        texts: List of strings to process.

    Returns:
        pandas DataFrame with columns: 'text_index', 'entity_text',
        'entity_label'. Each row is one extracted entity.
    """
    nlp = spacy.load("en_core_web_sm")

    rows = []
    for text_index, doc in enumerate(nlp.pipe([str(text) for text in texts])):
        for ent in doc.ents:
            rows.append({
                "text_index": text_index,
                "entity_text": ent.text.strip(),
                "entity_label": ent.label_,
            })

    entity_df = pd.DataFrame(
        rows,
        columns=["text_index", "entity_text", "entity_label"],
    )
    return entity_df.astype({"text_index": "int64"})


def compute_embeddings(texts, tokenizer, model):
    """Compute DistilBERT embeddings for a list of texts.

    Tokenize each text, pass through the model, and mean-pool the
    last hidden state to produce a single vector per text.

    Args:
        texts: List of strings.
        tokenizer: Hugging Face tokenizer.
        model: Hugging Face model.

    Returns:
        numpy array of shape (n_texts, 768).
    """
    import torch

    if not texts:
        hidden_size = getattr(getattr(model, "config", None), "hidden_size", 768)
        return np.empty((0, hidden_size))

    device = next(model.parameters()).device
    embeddings = []

    for text in texts:
        encoded = tokenizer(
            str(text),
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}

        with torch.no_grad():
            outputs = model(**encoded)

        last_hidden = outputs.last_hidden_state
        attention_mask = encoded["attention_mask"].unsqueeze(-1).float()
        pooled = (
            (last_hidden * attention_mask).sum(dim=1)
            / attention_mask.sum(dim=1).clamp(min=1e-9)
        )
        embeddings.append(pooled.squeeze(0).detach().cpu().numpy())

    return np.vstack(embeddings)


def semantic_search(query, corpus_embeddings, corpus_texts, top_k=5):
    """Find the top-k most similar texts to the query using cosine similarity.

    Args:
        query: numpy array of shape (768,) — the query embedding.
        corpus_embeddings: numpy array of shape (n, 768) — corpus embeddings.
        corpus_texts: List of strings — the original texts.
        top_k: Number of results to return.

    Returns:
        List of (text, similarity_score) tuples, sorted by similarity descending.
    """
    if top_k <= 0 or len(corpus_texts) == 0:
        return []

    query_embedding = np.asarray(query, dtype=float).reshape(-1)
    corpus_embeddings = np.asarray(corpus_embeddings, dtype=float)
    if corpus_embeddings.ndim == 1:
        corpus_embeddings = corpus_embeddings.reshape(1, -1)

    query_norm = np.linalg.norm(query_embedding)
    corpus_norms = np.linalg.norm(corpus_embeddings, axis=1)
    denominator = np.maximum(corpus_norms * query_norm, 1e-12)
    similarities = (corpus_embeddings @ query_embedding) / denominator

    result_count = min(top_k, len(corpus_texts), len(similarities))
    top_indices = np.argsort(similarities)[::-1][:result_count]

    return [
        (corpus_texts[index], float(similarities[index]))
        for index in top_indices
    ]


def enrich_with_entities(search_results, entity_df, corpus_texts):
    """Enrich semantic search results with NER entities.

    For each search result, look up its position in corpus_texts to get the
    text_index, then attach the matching entities from entity_df.

    Args:
        search_results: List of (text, score) tuples from semantic_search.
        entity_df: DataFrame from run_ner with columns:
                   'text_index', 'entity_text', 'entity_label'.
        corpus_texts: List of strings — the original corpus passed to
                      run_ner. Used to map a result text to its text_index.

    Returns:
        List of dictionaries, each with keys:
        'text', 'similarity', 'entities' (list of {'text': ..., 'label': ...}).
    """
    enriched_results = []

    for text, score in search_results:
        try:
            text_index = corpus_texts.index(text)
        except ValueError:
            text_index = None

        if text_index is None or entity_df.empty:
            matching_entities = entity_df.iloc[0:0]
        else:
            matching_entities = entity_df[entity_df["text_index"] == text_index]

        entities = [
            {"text": row["entity_text"], "label": row["entity_label"]}
            for _, row in matching_entities.iterrows()
        ]
        enriched_results.append({
            "text": text,
            "similarity": float(score),
            "entities": entities,
        })

    return enriched_results


def demonstrate_pipeline(corpus_df, entity_df, embeddings, queries,
                         tokenizer, model):
    """Run the full pipeline demonstration on example queries.

    For each query string:
    1. Compute the query embedding (using the injected tokenizer and model)
    2. Perform semantic search against the corpus embeddings
    3. Enrich results with entities

    Args:
        corpus_df: DataFrame from load_and_preprocess.
        entity_df: DataFrame from run_ner.
        embeddings: numpy array of shape (n, 768) from compute_embeddings.
        queries: List of query strings.
        tokenizer: Hugging Face tokenizer (already loaded by the caller).
        model: Hugging Face model in eval mode (already loaded by the caller).

    Returns:
        Dictionary mapping each query string to its enriched results list.
    """
    corpus_texts = corpus_df["text"].tolist()
    results_by_query = {}

    for query in queries:
        query_embedding = compute_embeddings([query], tokenizer, model)[0]
        search_results = semantic_search(query_embedding, embeddings, corpus_texts)
        results_by_query[query] = enrich_with_entities(
            search_results,
            entity_df,
            corpus_texts,
        )

    return results_by_query


if __name__ == "__main__":
    from transformers import AutoTokenizer, AutoModel

    # Load and preprocess
    df = load_and_preprocess("data/climate_articles.csv")
    if df is not None:
        texts = df["text"].tolist()
        print(f"Loaded {len(texts)} texts")

        # NER
        entities = run_ner(texts)
        if entities is not None:
            print(f"Extracted {len(entities)} entities")

        # Embeddings
        tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
        model = AutoModel.from_pretrained("distilbert-base-uncased")
        model.eval()
        embs = compute_embeddings(texts, tokenizer, model)
        if embs is not None:
            print(f"Embedding matrix shape: {embs.shape}")

        # Demo queries
        with open("data/example_queries.txt") as f:
            queries = [line.strip() for line in f if line.strip()]

        if embs is not None and entities is not None:
            results = demonstrate_pipeline(
                df, entities, embs, queries, tokenizer, model
            )
            if results:
                for q, enriched in results.items():
                    print(f"\nQuery: {q}")
                    for rank, r in enumerate(enriched, start=1):
                        preview = r["text"].replace("\n", " ")[:100]
                        print(f"  Result {rank}")
                        print(f"    Score: {r['similarity']:.4f}")
                        print(f"    Text: {preview}...")
                        print(f"    Entities: {r['entities'][:5]}")
