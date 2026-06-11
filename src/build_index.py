"""
Build FAISS index for DocQuery documents.
"""

import argparse
import pickle
from pathlib import Path
from typing import List, Dict

import faiss
from sentence_transformers import SentenceTransformer

from .chunking import chunk_markdown_document


def build_index(source_dir: str, index_path: str, metadata_path: str, chunk_size: int, overlap: int, embedding_model: str):
    source_path = Path(source_dir)
    markdown_files = list(source_path.rglob('*.md'))
    chunks = []

    for file_path in markdown_files:
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        file_chunks = chunk_markdown_document(text, chunk_size=chunk_size, overlap=overlap)
        for chunk in file_chunks:
            chunk['source'] = str(file_path)
        chunks.extend(file_chunks)

    embeddings = SentenceTransformer(embedding_model).encode([chunk['chunk'] for chunk in chunks], show_progress_bar=True)
    embeddings = embeddings.astype('float32')
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    Path(index_path).parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, index_path)

    with open(metadata_path, 'wb') as f:
        pickle.dump(chunks, f)

    print(f'Built FAISS index at {index_path} with {len(chunks)} chunks')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Build FAISS index for DocQuery')
    parser.add_argument('--source_dir', type=str, required=True)
    parser.add_argument('--index_path', type=str, default='indices/docquery.faiss')
    parser.add_argument('--metadata_path', type=str, default='indices/metadata.pkl')
    parser.add_argument('--chunk_size', type=int, default=500)
    parser.add_argument('--overlap', type=int, default=100)
    parser.add_argument('--embedding_model', type=str, default='all-MiniLM-L6-v2')
    args = parser.parse_args()

    build_index(
        source_dir=args.source_dir,
        index_path=args.index_path,
        metadata_path=args.metadata_path,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        embedding_model=args.embedding_model,
    )
