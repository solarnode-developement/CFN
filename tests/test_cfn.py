import json
import tempfile
import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cfn import CFN, ConceptGraph


class CFNTests(unittest.TestCase):
    def test_training_reasoning_save_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfn = CFN()
            stats = cfn.train_text("Dog is animal. Dog is pet. Animal has life. Fire causes heat. Heat causes expansion.")
            self.assertGreater(stats["concepts_created"], 0)
            result = cfn.reason("What is dog?")
            self.assertIn("Dog", result.answer)
            self.assertTrue(result.reasoning_chain)
            model = Path(tmp) / "model.cfml"
            cfn.save(str(model))
            loaded = CFN.load(str(model))
            self.assertGreaterEqual(loaded.inspect()["concepts"], cfn.inspect()["concepts"])

    def test_graph_relationship_and_paths(self):
        graph = ConceptGraph()
        graph.add_relationship("A", "B", "GREATER_THAN")
        graph.add_relationship("B", "C", "GREATER_THAN")
        paths = graph.find_paths("A", "C")
        self.assertTrue(paths)

    def test_jsonl_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "data.jsonl"
            dataset.write_text(json.dumps({"instruction": "Define robin", "output": "Robin is bird."}) + "\n", encoding="utf-8")
            cfn = CFN()
            stats = cfn.train_dataset(str(dataset))
            self.assertEqual(stats["records"], 1)
            self.assertIsNotNone(cfn.graph.get_concept("ROBIN"))

    def test_vision_pgm(self):
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "shape.pgm"
            image.write_text("P2\n5 5\n255\n0 0 0 0 0\n0 255 255 255 0\n0 255 0 255 0\n0 255 255 255 0\n0 0 0 0 0\n", encoding="utf-8")
            cfn = CFN()
            result = cfn.analyze_image(str(image))
            self.assertEqual(result["width"], 5)
            self.assertIn("objects", result)


if __name__ == "__main__":
    unittest.main()
