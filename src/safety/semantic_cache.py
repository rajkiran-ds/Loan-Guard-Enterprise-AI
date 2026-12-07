import faiss
import numpy as np
import os
import streamlit as st  # <-- THIS IS THE CRUCIAL LINE
from langchain_huggingface import HuggingFaceEmbeddings

class SemanticCache:
    def __init__(self, threshold=0.80):
        model_name = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        print(f"Loading embedder for cache: {model_name}...")
        self.embedder = HuggingFaceEmbeddings(model_name=model_name)
        self.index = faiss.IndexFlatIP(384)
        self.cache_data = []
        self.threshold = threshold

    def get(self, question: str) -> str | None:
        if not self.cache_data:
            return None
        try:
            vec = np.array([self.embedder.embed_query(question)], dtype=np.float32)
            faiss.normalize_L2(vec)
            distances, indices = self.index.search(vec, 1)
            
            if distances[0][0] >= self.threshold:
                return self.cache_data[indices[0][0]][1]
        except Exception as e:
            print(f"Cache Error: {e}")
        return None

    def put(self, question: str, answer: str):
        try:
            vec = np.array([self.embedder.embed_query(question)], dtype=np.float32)
            faiss.normalize_L2(vec)
            self.index.add(vec)
            self.cache_data.append((question, answer))
        except Exception as e:
            print(f"Cache Put Error: {e}")

@st.cache_resource(show_spinner="Loading Semantic Cache...")
def get_semantic_cache():
    return SemanticCache(threshold=0.80)