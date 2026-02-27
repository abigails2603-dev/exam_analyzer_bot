import chromadb
from chromadb.config import Settings
from app.embeddings import EmbeddingModel
from app.config import CHROMA_DB_DIR


class ChromaVectorStore:
    def __init__(self, db_path=CHROMA_DB_DIR):
       
        self.client = chromadb.PersistentClient(path=db_path)

       
        self.collection = self.client.get_or_create_collection(
            name="exam_papers",
            embedding_function=None
        )

        
        self.embedder = EmbeddingModel()

    def add_documents(self, ids, texts, metadatas):
        
        embeddings = self.embedder.embed_documents(texts)
        embeddings = [e.tolist() for e in embeddings]  

        self.collection.add(
            ids=ids,
            documents=texts,
            metadatas=metadatas,
            embeddings=embeddings
        )

    def search(self, query, top_k=4):
        
        q_emb = self.embedder.embed_query(query)
        q_emb = q_emb.tolist()  

        result = self.collection.query(
            query_embeddings=[q_emb],
            n_results=top_k
        )
        return result
