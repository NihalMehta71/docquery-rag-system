"""
Basic unit tests for DocQuery components.
"""

import unittest
from src.chunking import chunk_text, chunk_markdown_document


class TestChunking(unittest.TestCase):
    def test_chunk_text(self):
        text = ' '.join(str(i) for i in range(600))
        chunks = chunk_text(text, chunk_size=100, overlap=20)
        self.assertTrue(len(chunks) > 1)
        self.assertTrue(all(len(chunk.split()) <= 100 for chunk in chunks))

    def test_chunk_markdown_document(self):
        markdown = '# Title\n\nThis is some text.\n\n## Section\n\nMore details here.'
        chunks = chunk_markdown_document(markdown, chunk_size=10, overlap=2)
        self.assertTrue(len(chunks) >= 1)
        self.assertIn('title', chunks[0])
        self.assertIn('chunk', chunks[0])


if __name__ == '__main__':
    unittest.main()
