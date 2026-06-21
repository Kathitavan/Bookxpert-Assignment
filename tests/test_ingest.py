import unittest
from pathlib import Path
from src.ingest import clean_text, chunk_text_recursive, compute_file_hash

class TestIngest(unittest.TestCase):
    def test_clean_text(self):
        text = "Hello\n\n  World\x00"
        self.assertEqual(clean_text(text), "Hello World")

    def test_chunk_text_recursive(self):
        text = "This is a long text that should be split into smaller pieces if it exceeds the chunk size. " * 20
        chunks = chunk_text_recursive(text, chunk_size=100, chunk_overlap=20)
        self.assertTrue(len(chunks) > 1)
        for chunk in chunks:
            self.assertTrue(len(chunk) <= 100)

    def test_file_hash(self):
        # Create a temp file
        temp_file = Path("tests/temp_test.txt")
        temp_file.write_text("test content")
        hash1 = compute_file_hash(temp_file)
        hash2 = compute_file_hash(temp_file)
        self.assertEqual(hash1, hash2)
        temp_file.unlink()

if __name__ == "__main__":
    unittest.main()
