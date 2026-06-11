"""
Document chunking utilities for DocQuery.
"""

from typing import List, Dict
import re


def split_markdown_sections(text: str) -> List[Dict[str, str]]:
    """Split Markdown text into hierarchical sections."""
    headings = re.split(r'(^#{1,6} .+$)', text, flags=re.MULTILINE)
    sections = []
    current = {'title': 'root', 'content': ''}

    for token in headings:
        if token.startswith('#'):
            if current['content'].strip():
                sections.append(current)
            current = {'title': token.strip(), 'content': ''}
        else:
            current['content'] += token

    if current['content'].strip():
        sections.append(current)

    return sections


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> List[str]:
    """Split text into overlapping chunks."""
    tokens = text.split()
    chunks = []
    start = 0

    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk = ' '.join(tokens[start:end])
        chunks.append(chunk)
        if end == len(tokens):
            break
        start += chunk_size - overlap

    return chunks


def chunk_markdown_document(text: str, chunk_size: int = 500, overlap: int = 100) -> List[Dict[str, str]]:
    """Chunk a Markdown document with heading-aware metadata."""
    sections = split_markdown_sections(text)
    chunks = []

    for section in sections:
        section_chunks = chunk_text(section['content'], chunk_size=chunk_size, overlap=overlap)
        for idx, chunk in enumerate(section_chunks, start=1):
            chunks.append({
                'title': section['title'],
                'chunk': chunk,
                'chunk_id': f"{section['title']}-{idx}",
            })

    return chunks
