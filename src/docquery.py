"""
DocQuery core pipeline for semantic search and question answering.
"""

from pathlib import Path
from typing import List, Dict, Any
import json
import pickle

from sentence_transformers import SentenceTransformer

from .chunking import chunk_markdown_document
from .retrieval import FaissRetriever
from .llm_provider import LLMProvider


class DocQuery:
    def __init__(self,
                 index_path: str,
                 metadata_path: str,
                 provider: str = 'openai',
                 model_name: str = 'gpt-4.1-mini',
                 embedding_model: str = 'all-MiniLM-L6-v2'):
        self.index_path = Path(index_path)
        self.metadata_path = Path(metadata_path)
        self.embedding_model = SentenceTransformer(embedding_model)
        self.retriever = FaissRetriever(index_path=str(self.index_path), metadata_path=str(self.metadata_path))
        self.llm = LLMProvider(provider=provider, model_name=model_name)

    def query(self, question: str, top_k: int = 5) -> Dict[str, Any]:
        embedding = self._embed_text(question)
        results = self.retriever.query(embedding, top_k=top_k)
        prompt = self._build_prompt(question, results)
        answer = self.llm.generate(prompt)
        return {
            'question': question,
            'answer': answer,
            'retrieved_chunks': results,
        }

    def _embed_text(self, text: str):
        return self.embedding_model.encode([text])

    def _build_prompt(self, question: str, contexts: List[Dict[str, Any]]) -> str:
        context_texts = []
        for item in contexts:
            context_texts.append(f"[Source: {item['source']}] {item['chunk']}")

        context_block = "\n\n".join(context_texts)
        return (
            f"You are a retrieval-augmented generation assistant. Use the following document snippets "
            f"to answer the question accurately and provide concise citations.\n\n"
            f"CONTEXT:\n{context_block}\n\n"
            f"QUESTION:\n{question}\n\n"
            f"Answer clearly and cite the source chunk IDs."
        )

    def ingest_markdown(self, markdown_text: str, source: str, chunk_size: int = 500, overlap: int = 100):
        chunks = chunk_markdown_document(markdown_text, chunk_size=chunk_size, overlap=overlap)
        for chunk in chunks:
            chunk['source'] = source
        return chunks

    def save_metadata(self, metadata: List[Dict[str, Any]], metadata_path: str):
        with open(metadata_path, 'wb') as f:
            pickle.dump(metadata, f)
