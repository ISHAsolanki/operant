import json
import unittest
import tempfile
from pathlib import Path
from sidecar.indexer import extract_chunks
from sidecar.agent import parse_agent_response

class TestAgentAndIndexer(unittest.TestCase):
    def test_extract_chunks_python(self):
        """Test that the Tree-sitter chunker extracts function chunks correctly."""
        code = """def my_test_function(a, b):
    # Test comment
    return a + b

class MyClass:
    def method_one(self):
        pass
"""
        with tempfile.NamedTemporaryFile(suffix=".py", delete=False, mode="w", encoding="utf-8") as f:
            f.write(code)
            temp_path = f.name

        try:
            chunks = extract_chunks(temp_path, workspace_root=str(Path(temp_path).parent))
            self.assertEqual(len(chunks), 3)

            # Find function chunk
            func_chunk = next((c for c in chunks if c["name"] == "my_test_function"), None)
            self.assertIsNotNone(func_chunk)
            self.assertEqual(func_chunk["type"], "function_definition")
            self.assertEqual(func_chunk["start_line"], 1)

            # Find class chunk
            class_chunk = next((c for c in chunks if c["name"] == "MyClass"), None)
            self.assertIsNotNone(class_chunk)
            self.assertEqual(class_chunk["type"], "class_definition")

            # Find method chunk
            method_chunk = next((c for c in chunks if c["name"] == "method_one"), None)
            self.assertIsNotNone(method_chunk)
        finally:
            Path(temp_path).unlink()

    def test_parse_agent_response_good_json(self):
        """Test parse_agent_response with a valid JSON response."""
        response_text = """{
            "plan": [
                {
                    "title": "Rename function helper to compute",
                    "type": "edit",
                    "status": "running"
                }
            ],
            "explanation": "Renamed function helper to compute.",
            "edits": [
                {
                    "file": "utils.py",
                    "operation": "replace",
                    "start_line": 10,
                    "end_line": 12,
                    "new_content": "def compute():\\n    pass"
                }
            ],
            "run_command": "npm test"
        }"""
        parsed = parse_agent_response(response_text)
        self.assertEqual(parsed["explanation"], "Renamed function helper to compute.")
        self.assertEqual(len(parsed["edits"]), 1)
        self.assertEqual(parsed["edits"][0]["file"], "utils.py")
        self.assertEqual(parsed["edits"][0]["operation"], "replace")
        self.assertEqual(parsed["run_command"], "npm test")
        self.assertEqual(len(parsed["plan"]), 1)
        self.assertEqual(parsed["plan"][0]["title"], "Rename function helper to compute")
        self.assertEqual(parsed["plan"][0]["status"], "running")

    def test_parse_agent_response_bad_json(self):
        """Test parse_agent_response with invalid non-JSON output."""
        response_text = "I cannot complete this task because there is no utils.py file."
        with self.assertRaises((json.JSONDecodeError, ValueError)):
            parse_agent_response(response_text)

    def test_parse_agent_response_partial_json(self):
        """Test parse_agent_response with partial/incomplete JSON output."""
        response_text = """{
            "explanation": "Incomplete JSON",
            "edits": ["""
        with self.assertRaises((json.JSONDecodeError, ValueError)):
            parse_agent_response(response_text)

if __name__ == "__main__":
    unittest.main()
