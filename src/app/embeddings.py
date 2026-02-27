from sentence_transformers import SentenceTransformer
import numpy as np
from app.config import MODEL_NAME


class EmbeddingModel:
    def __init__(self, model_name: str = None):
        name = model_name or MODEL_NAME
        self.model = SentenceTransformer(name)

    def embed_documents(self, texts):
       
        return np.array(self.model.encode(texts, show_progress_bar=False))

    def embed_query(self, text: str):
        return self.model.encode([text], show_progress_bar=False)[0]
