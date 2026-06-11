"""
Retrieval pipeline for DocQuery using FAISS.
"""

import faiss
import numpy as np
import pickle
from pathlib import Path
from typing import List, Dict, Any


class FaissRetriever:
    """FAISS-based semantic retrieval for document chunks."""

    def __init__(self, index_path: str, metadata_path: str):
        self.index_path = Path(index_path)
        self.metadata_path = Path(metadata_path)
        self.index = None
        self.metadata = []
        self._load_index()

    def _load_index(self):
        if not self.index_path.exists():
            raise FileNotFoundError(f"FAISS index not found: {self.index_path}")
        if not self.metadata_path.exists():
            raise FileNotFoundError(f"Metadata not found: {self.metadata_path}")

        self.index = faiss.read_index(str(self.index_path))
        with open(self.metadata_path, 'rb') as f:
            self.metadata = pickle.load(f)

    def query(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Dict[str, Any]]:
        query_embedding = query_embedding.astype('float32')
        distances, indices = self.index.search(query_embedding, top_k)
        results = []

        for distance, index in zip(distances[0], indices[0]):
            entry = self.metadata[index]
            results.append({
                'score': float(1 - distance),
                'distance': float(distance),
                'chunk': entry['chunk'],
                'title': entry['title'],
                'source': entry.get('source', ''),
                'chunk_id': entry.get('chunk_id', '')
            })

        return results
