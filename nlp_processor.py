# nlp_processor.py

import sys
import os

# Check if sentence-transformers is installed, and if not, suggest installing it
try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    print("Error: sentence-transformers not found.")
    print("Please install it running: pip install sentence-transformers faiss-cpu")
    sys.exit(1)

import faiss
import numpy as np
import pandas as pd
import pickle

# Model Name
MODEL_NAME = 'all-MiniLM-L6-v2'

class NLPProcessor:
    def __init__(self, model_name=MODEL_NAME):
        """
        Initialize the NLP Processor with a Sentence Transformer model.
        """
        print(f"Loading Sentence Transformer model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.documents = []
        self.metadata = []

    def generate_embeddings(self, text_list):
        """
        Generate embeddings for a list of text.
        """
        print(f"Generating embeddings for {len(text_list)} documents...")
        embeddings = self.model.encode(text_list, show_progress_bar=True)
        return embeddings

    def build_index(self, texts, metadata_list=None):
        """
        Build a FAISS index from a list of texts.
        """
        self.documents = texts
        self.metadata = metadata_list if metadata_list else [{}] * len(texts)
        
        embeddings = self.generate_embeddings(texts)
        
        # FAISS index setup (L2 distance)
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings.astype('float32'))
        
        print(f"Index built with {self.index.ntotal} documents.")
        return embeddings

    def search(self, query, top_k=5):
        """
        Search for similar documents given a query string.
        """
        query_vector = self.model.encode([query]).astype('float32')
        distances, indices = self.index.search(query_vector, top_k)
        
        results = []
        for i, idx in enumerate(indices[0]):
            if idx != -1:
                results.append({
                    "text": self.documents[idx],
                    "metadata": self.metadata[idx],
                    "score": float(distances[0][i])
                })
        return results

    def save_index(self, path="vector_store"):
        """
        Save the FAISS index and metadata to disk.
        """
        if not os.path.exists(path):
            os.makedirs(path)
            
        faiss.write_index(self.index, os.path.join(path, "index.faiss"))
        
        with open(os.path.join(path, "metadata.pkl"), "wb") as f:
            pickle.dump({"documents": self.documents, "metadata": self.metadata}, f)
        print(f"Index saved to {path}/")

    def load_index(self, path="vector_store"):
        """
        Load the FAISS index and metadata from disk.
        """
        self.index = faiss.read_index(os.path.join(path, "index.faiss"))
        
        with open(os.path.join(path, "metadata.pkl"), "rb") as f:
            data = pickle.load(f)
            self.documents = data["documents"]
            self.metadata = data["metadata"]
        print(f"Index loaded from {path}/ with {self.index.ntotal} documents.")

if __name__ == "__main__":
    # Test the processor
    sample_texts = [
        "My order hasn't arrived yet.",
        "The product is damaged and I want a refund.",
        "How do I reset my password?",
        "I love the new features in the app!",
        "Can I change my shipping address?"
    ]
    
    processor = NLPProcessor()
    processor.build_index(sample_texts, metadata_list=[{"id": i} for i in range(len(sample_texts))])
    
    query = "shipping issue"
    print(f"\nSearching for: '{query}'")
    results = processor.search(query)
    
    for r in results:
        print(f"- {r['text']} (Score: {r['score']:.4f})")
