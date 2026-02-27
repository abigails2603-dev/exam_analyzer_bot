from sklearn.feature_extraction.text import TfidfVectorizer
from nltk.tokenize import sent_tokenize
import nltk

nltk.download("punkt", quiet=True)


def analyze_text(full_text: str, top_n_topics: int = 20):
    """Return topics and a short summary from full_text"""
    if not full_text or not full_text.strip():
        return {"topics": [], "summary": []}

    sentences = sent_tokenize(full_text)

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_df=0.85,
        min_df=2
    )

    try:
        X = vectorizer.fit_transform(sentences)
    except Exception:
    
        return {"topics": [], "summary": sentences[:5]}

    scores = X.mean(axis=0).A1
    terms = vectorizer.get_feature_names_out()
    top_idx = scores.argsort()[::-1][:top_n_topics]
    topics = [terms[i] for i in top_idx]

    summary = sentences[:5]
    return {"topics": topics, "summary": summary}
