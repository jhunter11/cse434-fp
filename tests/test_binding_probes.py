"""Checks for the N4 binding-probe forms and scoring."""
import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("binding_probes", ROOT / "scripts" / "binding_probes.py")
probes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probes)


def write_form(path, labels):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=probes.FIELDS)
        writer.writeheader()
        for item, values in labels.items():
            writer.writerow({"item_id": item, "image_id": "", "image_path": "", "caption": "", "notes": "",
                             **dict(zip(probes.QUESTIONS, values, strict=True))})


class KappaTests(unittest.TestCase):
    def test_known_value(self):
        self.assertAlmostEqual(probes.cohen_kappa(list("CCWN"), list("CWWN")), (0.75 - 0.3125) / 0.6875)

    def test_perfect_and_degenerate(self):
        self.assertEqual(probes.cohen_kappa(list("CWN"), list("CWN")), 1.0)
        self.assertIsNone(probes.cohen_kappa(list("NN"), list("NN")))
        with self.assertRaises(ValueError):
            probes.cohen_kappa([], [])


class ScoreTests(unittest.TestCase):
    def test_forms_agreement_and_accuracy(self):
        key = {"seed": 1, "systems": ["grid", "box"], "images": ["i1", "i2"],
               "items": {"a1": {"system": "grid", "image_id": "i1"}, "a2": {"system": "box", "image_id": "i1"},
                         "a3": {"system": "grid", "image_id": "i2"}, "a4": {"system": "box", "image_id": "i2"}}}
        rater_a = {"a1": "CCNW", "a2": "CCCN", "a3": "CWNN", "a4": "CCNN"}
        rater_b = {"a1": "CCNW", "a2": "CCWN", "a3": "CWNN", "a4": "CCNN"}
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "key.json").write_text(json.dumps(key), encoding="utf-8")
            write_form(folder / "a.csv", rater_a)
            write_form(folder / "b.csv", rater_b)
            probes.main(["score", "--key", str(folder / "key.json"), "--forms", str(folder / "a.csv"),
                         str(folder / "b.csv"), "--bootstrap", "200", "--output", str(folder / "out.json")])
            result = json.loads((folder / "out.json").read_text(encoding="utf-8"))
        self.assertEqual(result["agreement_before_adjudication"]["spatial"]["raw"], 0.75)
        self.assertEqual(result["agreement_before_adjudication"]["objects"]["raw"], 1.0)
        # Roles: grid is C on i1 and W on i2, so half of its stated roles are correct.
        self.assertEqual(result["per_system"]["grid"]["roles"]["correct_share_of_stated"], 0.5)
        # Spatial for box: the raters disagree on a2, so only a4 (N) remains, and nothing is stated.
        self.assertIsNone(result["per_system"]["box"]["spatial"]["correct_share_of_stated"])

    def test_bad_label_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a.csv"
            write_form(path, {"a1": "CCXN"})
            with self.assertRaises(ValueError):
                probes.read_form(path, {"a1": {}})
            write_form(path, {"a1": "CCCN"})
            with self.assertRaises(ValueError):
                probes.read_form(path, {"a1": {}, "a2": {}})


if __name__ == "__main__":
    unittest.main()
