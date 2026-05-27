from sentence_transformers import SentenceTransformer
from langchain_core.embeddings import Embeddings
import os

# Directorio raiz del proyecto (un nivel arriba de RAG/)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAG_READY_DIR = os.path.join(BASE_DIR, "RAG", "rag_ready")
CHROMA_PERSIST_DIR = os.path.join(BASE_DIR, "chroma_db")
COLLECTION_NAME = "podcast_chunks"
EMBEDDING_MODEL = "paraphrase-multilingual-mpnet-base-v2"
OLLAMA_MODEL = "llama3.1:8b"
OLLAMA_BASE_URL = "http://localhost:11434"
TOP_K = 5


class LocalEmbeddings(Embeddings):

    def __init__(self, model_name=EMBEDDING_MODEL):
        self.model = SentenceTransformer(model_name, device="cpu")

    def embed_documents(self, texts):
        embeddings = self.model.encode(texts, normalize_embeddings=True)
        return embeddings.tolist()

    def embed_query(self, text):
        embedding = self.model.encode(text, normalize_embeddings=True)
        return embedding.tolist()