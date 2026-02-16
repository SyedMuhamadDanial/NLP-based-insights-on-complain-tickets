# insights_engine.py

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from collections import Counter
import requests
import json
import os

class InsightsEngine:
    def __init__(self, nlp_processor):
        """
        Initialize with an instance of NLPProcessor.
        """
        self.processor = nlp_processor
        self.clusters = {}
        self.cluster_summaries = {}

    def cluster_documents(self, documents, n_clusters=5):
        """
        Cluster documents using K-Means on their embeddings.
        """
        print(f"Clustering {len(documents)} documents into {n_clusters} clusters...")
        embeddings = self.processor.generate_embeddings(documents)
        
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(embeddings)
        
        # Organize documents by cluster
        self.clusters = {i: [] for i in range(n_clusters)}
        for idx, label in enumerate(labels):
            self.clusters[label].append(documents[idx])
            
        return labels

    def generate_cluster_summary(self, cluster_id, method="deepseek"):
        """
        Generate a summary for a specific cluster using an LLM.
        Supported methods: 'deepseek' (via Ollama/API), 'extractive' (simple concatenation).
        """
        docs = self.clusters.get(cluster_id, [])
        if not docs:
            return "No documents in this cluster."

        # Take a sample of documents to fit in context window
        sample_docs = docs[:10] 
        text_content = "\n- ".join(sample_docs)
        
        if method == "deepseek":
            return self._call_deepseek_llm(text_content)
        else:
            return f"Cluster contains issues like: {sample_docs[0]}..."

    def _call_deepseek_llm(self, text_chunk):
        """
        Call DeepSeek LLM (assuming generic OpenAI-compatible local API or Ollama).
        Adjust URL/Parameters based on actual setup.
        """
        # Example: Using local Ollama endpoint
        url = "http://localhost:11434/api/generate"
        
        prompt = f"""
        You are an AI assistant analyzing customer support tickets.
        Analyze the following list of tickets and summarize the key repeating theme in 1-2 sentences.
        Focus on the root cause of the complaints.
        
        Tickets:
        {text_chunk}
        
        Summary:
        """
        
        payload = {
            "model": "deepseek-coder", # or "deepseek-llm"
            "prompt": prompt,
            "stream": False
        }
        
        try:
            response = requests.post(url, json=payload, timeout=10)
            if response.status_code == 200:
                return response.json().get("response", "Error parsing response")
            else:
                return f"Error: Local LLM returned status {response.status_code}. ensure Ollama is running."
        except requests.exceptions.ConnectionError:
            return "Error: Could not connect to local DeepSeek LLM (Ollama). Is it running on port 11434?"
        except Exception as e:
            return f"Error calling LLM: {str(e)}"

    def get_top_keywords(self, cluster_id, top_k=3):
        """
        Simple keyword extraction using frequency analysis.
        """
        docs = self.clusters.get(cluster_id, [])
        video_docs = " ".join(docs).lower().split()
        # Filter basic stop words (very basic list)
        stop_words = set(["i", "the", "and", "to", "a", "of", "in", "is", "it", "my", "for", "with", "me", "this", "but", "on", "that", "have", "not"])
        filtered_words = [w.strip(".,!?") for w in video_docs if w.strip(".,!?") not in stop_words]
        
        counter = Counter(filtered_words)
        return [word for word, count in counter.most_common(top_k)]

if __name__ == "__main__":
    # Test stub
    from nlp_processor import NLPProcessor
    
    proc = NLPProcessor()
    engine = InsightsEngine(proc)
    
    test_docs = [
        "Login failed credentials", "Cannot login to app", "Password reset not working",
        "Shipping delayed", "Where is my package", "Delivery late"
    ]
    
    labels = engine.cluster_documents(test_docs, n_clusters=2)
    print("Cluster Labels:", labels)
    
    for i in range(2):
        print(f"\nCluster {i} Keywords:", engine.get_top_keywords(i))
        print(f"Cluster {i} Summary:", engine.generate_cluster_summary(i))
