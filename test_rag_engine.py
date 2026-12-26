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
        with patch.object(rag_engine, "embed_question", return_value=[1, 0, 0]) as mock_embed:
            chunks = rag_engine.retrieve_hybrid_chunks(
                "mitochondria ATP",
                documents,
                limit=2,
            )

        self.assertTrue(chunks)
        self.assertIn("Mitochondria", chunks[0]["text"])
        self.assertEqual(mock_embed.call_count, 1)

    def test_empty_documents_do_not_call_embed_api(self):
        with patch.object(rag_engine, "embed_question") as mock_embed:
            self.assertEqual(rag_engine.retrieve_relevant_chunks("hello", []), [])
            self.assertEqual(rag_engine.retrieve_hybrid_chunks("hello", []), [])
            mock_embed.assert_not_called()

    def test_unembedded_chunks_still_match_by_keyword(self):
        documents = [{
            "chunks": [
                {"text": "Gradient descent minimizes loss functions"},
            ]
        }]
        with patch.object(rag_engine, "embed_question") as mock_embed:
            chunks = rag_engine.retrieve_hybrid_chunks("gradient descent loss", documents, limit=2)
            mock_embed.assert_not_called()
        self.assertEqual(len(chunks), 1)
        self.assertIn("Gradient descent", chunks[0]["text"])

    def test_auto_mode_skips_rag_for_casual_greeting(self):
        import chatbot_ai

        docs = [{"chunks": [{"source": "notes.pdf", "location": "page 1", "text": "Neural networks"}]}]
        with patch.object(chatbot_ai, "_source_block") as mock_source, \
             patch.object(chatbot_ai, "ask_gemini", return_value="Hey there! How can I help?"):
            answer, sources = chatbot_ai.chat_reply(
                [{"role": "user", "content": "hi"}],
                mode="auto",
                documents=docs,
            )
        mock_source.assert_not_called()
        self.assertEqual(sources, [])
        self.assertIn("Hey there", answer)


    def test_stop_words_do_not_trigger_false_rag_match(self):
        docs = [{
            "chunks": [{
                "source": "AI-10.docx",
                "location": "section, part 1",
                "text": "Explain forward chaining in detail using simple reasoning steps.",
                "embedding": [1, 0, 0],
            }]
        }]
        with patch.object(rag_engine, "embed_question", return_value=[0, 1, 0]):
            chunks = rag_engine.retrieve_hybrid_chunks(
                "explain photosynthesis in kannada in detail",
                docs,
                limit=4,
                minimum_similarity=0.45,
            )
        self.assertEqual(chunks, [])


if __name__ == "__main__":
    unittest.main()
