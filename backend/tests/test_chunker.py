
import unittest

from backend.app.ingestion.chunker import chunk_text


class TestChunker(unittest.TestCase):

    def test_empty_text(self):
        chunks = chunk_text("", "doc-1")
        self.assertEqual(chunks, [])

    def test_single_chunk(self):
        text = "This is a short document."

        chunks = chunk_text(
            text,
            document_id="doc-1",
            chunk_size=100,
            chunk_overlap=10,
        )

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].document_id, "doc-1")
        self.assertEqual(chunks[0].chunk_index, 0)

    def test_multiple_chunks(self):
        text = "A" * 2500

        chunks = chunk_text(
            text,
            document_id="doc-1",
            chunk_size=1000,
            chunk_overlap=150,
        )

        self.assertGreater(len(chunks), 1)

        for chunk in chunks:
            self.assertLessEqual(len(chunk.text), 1000)

        self.assertEqual(
            [chunk.chunk_index for chunk in chunks],
            list(range(len(chunks))),
        )

    def test_invalid_overlap(self):
        with self.assertRaises(ValueError):
            chunk_text(
                "Some text",
                document_id="doc-1",
                chunk_size=100,
                chunk_overlap=100,
            )


if __name__ == "__main__":
    unittest.main()
