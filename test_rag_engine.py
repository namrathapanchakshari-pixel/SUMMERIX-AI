import unittest
from unittest.mock import patch

import rag_engine


class RagEngineTests(unittest.TestCase):
    def test_cosine_similarity(self):
        self.assertAlmostEqual(
            rag_engine.cosine_similarity([1, 0], [1, 0]),
            1.0,
        )
        self.assertAlmostEqual(
            rag_engine.cosine_similarity([1, 0], [0, 1]),
            0.0,
        )

    def test_cosine_similarity_rejects_invalid_vectors(self):
        self.assertEqual(rag_engine.cosine_similarity([], [1]), -1.0)
        self.assertEqual(rag_engine.cosine_similarity([1], [1, 2]), -1.0)
        self.assertEqual(rag_engine.cosine_similarity([0, 0], [1, 1]), -1.0)

    def test_semantic_retrieval_ranks_chunks(self):
        documents = [{
            "chunks": [
                {"text": "unrelated", "embedding": [1, 0, 0]},
                {"text": "best match", "embedding": [1, 1, 0]},
                {"text": "partial match", "embedding": [1, 1, 1]},
            ]
        }]
        with patch.object(rag_engine, "embed_question", return_value=[1, 1, 0]):
            chunks = rag_engine.retrieve_relevant_chunks(
                "find this",
                documents,
                limit=2,
            )

        self.assertEqual([chunk["text"] for chunk in chunks], [
            "best match",
            "partial match",
        ])

    def test_semantic_retrieval_ignores_missing_and_wrong_dimension_embeddings(self):
        documents = [{
            "chunks": [
                {"text": "missing"},
                {"text": "wrong dimension", "embedding": [1, 2]},
                {"text": "valid", "embedding": [1, 1, 0]},
            ]
        }]
        with patch.object(rag_engine, "embed_question", return_value=[1, 1, 1]):
            chunks = rag_engine.retrieve_relevant_chunks(
                "find this",
                documents,
                limit=4,
            )

        self.assertEqual([chunk["text"] for chunk in chunks], ["valid"])

    def test_hybrid_retrieval_includes_keyword_match(self):
        documents = [{
            "chunks": [
                {"text": "Photosynthesis converts light energy", "embedding": [1, 0, 0]},
                {"text": "Mitochondria produce ATP", "embedding": [0, 1, 0]},
            ]
        }]
        with patch.object(rag_engine, "embed_question", return_value=[1, 0, 0]):
            chunks = rag_engine.retrieve_hybrid_chunks(
                "mitochondria ATP",
                documents,
                limit=2,
            )

        self.assertTrue(chunks)
        self.assertIn("Mitochondria", chunks[0]["text"])


if __name__ == "__main__":
    unittest.main()
