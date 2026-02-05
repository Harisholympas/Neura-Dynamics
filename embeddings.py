
"Embeddings Module"

import os
import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List
import pickle


class EmbeddingGenerator:
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
       
        print(f"Loading embedding model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        print(f" Model loaded. Dimension: {self.model.get_sentence_embedding_dimension()}")
    
    def embed_text(self, text: str) -> np.ndarray:
        return self.model.encode(text, convert_to_numpy=True)
    
    def embed_batch(self, texts: List[str], show_progress: bool = False) -> np.ndarray:
        return self.model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=show_progress
        )


class VectorDatabase:
    
    def __init__(self, embedding_dim: int = 384):
        
        import faiss
        
        self.embedding_dim = embedding_dim
        self.index = faiss.IndexFlatL2(embedding_dim)  # L2 (Euclidean) distance
        self.documents = []  # Store actual text
        self.metadata = []   # Store metadata
        
    def add_documents(self, embeddings: np.ndarray, documents: List[str], 
                     metadata: List[dict]):
        # Convert to float32 (required by FAISS)
        embeddings = embeddings.astype(np.float32)
        
        # Add to index
        self.index.add(embeddings)
        
        # Store documents and metadata
        self.documents.extend(documents)
        self.metadata.extend(metadata)
        
        print(f" Added {len(documents)} documents to vector store")
        print(f"  Total documents: {len(self.documents)}")
    
    def search(self, query_embedding: np.ndarray, k: int = 3) -> List[dict]:
       
        query_embedding = query_embedding.astype(np.float32).reshape(1, -1)
        
        # Search
        distances, indices = self.index.search(query_embedding, k)
        
        # Build results
        results = []
        for idx, distance in zip(indices[0], distances[0]):
            if idx < len(self.documents):
                results.append({
                    'document': self.documents[idx],
                    'metadata': self.metadata[idx],
                    'distance': float(distance),
                    'similarity': 1 / (1 + distance)  # Convert distance to similarity
                })
        
        return results
    
    def save(self, filepath: str):
        """Save vector database to disk."""
        data = {
            'index': self.index,
            'documents': self.documents,
            'metadata': self.metadata,
            'embedding_dim': self.embedding_dim
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        print(f"✓ Vector database saved to {filepath}")
    
    def load(self, filepath: str):
        """Load vector database from disk."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        self.index = data['index']
        self.documents = data['documents']
        self.metadata = data['metadata']
        self.embedding_dim = data['embedding_dim']
        print(f" Vector database loaded from {filepath}")
        print(f"  Loaded {len(self.documents)} documents")
