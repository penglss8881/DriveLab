"""The hosted UI must reproduce the submitted Python engine, not a mock model."""
import json
from pathlib import Path
import shutil
import subprocess
import unittest

from engine import generate_dataset, infer

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(shutil.which("node"), "Node.js is optional; needed only for browser parity verification")
class BrowserParityTests(unittest.TestCase):
    def test_probabilities_actions_and_physics_match(self):
        model_path = ROOT / "dist" / "data" / "model.json"
        models = [None]
        if model_path.exists():
            models.append(json.loads(model_path.read_text(encoding="utf-8")))
        scenes = [s for s, _ in generate_dataset(80, 7719, noise=0.2, missing=0.25, conflict=0.3)]
        scenes += [{"speed": 0, "lead_speed": 0, "signal": "red", "pedestrian": True},
                   {"speed": 120, "distance": 2, "road": "ice", "camera_risk": None, "radar_risk": None}]
        script = """
import {infer} from './engine/browser_engine.js';
let text=''; for await (const chunk of process.stdin) text+=chunk;
const data=JSON.parse(text);
console.log(JSON.stringify(data.scenes.map(scene=>infer(scene,data.model))));
"""
        for model in models:
            completed = subprocess.run([shutil.which("node"), "--input-type=module", "-e", script],
                input=json.dumps({"scenes": scenes, "model": model}), text=True,
                encoding="utf-8", capture_output=True, check=True, cwd=ROOT)
            mirrored = json.loads(completed.stdout)
            for i, scene in enumerate(scenes):
                original = infer(scene, model)
                for method in ("rules", "bayes", "ds", "hybrid"):
                    actual = mirrored[i]["methods"][method]
                    expected = original["methods"][method]
                    self.assertEqual(actual["action"], expected["action"], (i, method))
                    for label in ("safe", "caution", "danger"):
                        self.assertAlmostEqual(actual["probabilities"][label], expected["probabilities"][label], places=9, msg=f"{i}/{method}/{label}")
                for feature in ("stopping_distance", "stopping_margin", "closing_speed"):
                    self.assertAlmostEqual(mirrored[i]["features"][feature], original["features"][feature], places=9)


if __name__ == "__main__":
    unittest.main()
