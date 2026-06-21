import unittest
from src.query import rank_and_format_results, compute_confidence, assemble_context

class TestQuery(unittest.TestCase):
    def test_rank_and_format_results(self):
        results = {
            "documents": [["doc1", "doc2"]],
            "metadatas": [[{"source": "s1", "page": 1}, {"source": "s2", "page": 2}]],
            "distances": [[0.1, 0.5]]
        }
        ranked = rank_and_format_results(results, min_similarity=0.3)
        self.assertEqual(len(ranked), 2)
        self.assertEqual(ranked[0]["similarity"], 0.9)
        self.assertEqual(ranked[1]["similarity"], 0.5)

    def test_compute_confidence(self):
        chunks = [{"similarity": 0.9}, {"similarity": 0.8}, {"similarity": 0.7}]
        confidence = compute_confidence(chunks)
        self.assertEqual(confidence, 0.8)

    def test_assemble_context(self):
        chunks = [
            {"source": "s1", "page": 1, "text": "text1"},
            {"source": "s2", "page": 2, "text": "text2"}
        ]
        context = assemble_context(chunks)
        self.assertIn("text1", context)
        self.assertIn("s1", context)
        self.assertIn("Page 1", context)

if __name__ == "__main__":
    unittest.main()
