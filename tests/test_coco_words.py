"""Checks for the CHAIR-style caption-word to COCO-class mapping and the N3 proxy rates."""
import importlib.util
import unittest
from pathlib import Path

from captionbench.coco_words import COCO_CLASSES, PHRASES, WORD_TO_CLASS, WORDS, class_mentions

ROOT = Path(__file__).resolve().parents[1]


def proxy_module():
    spec = importlib.util.spec_from_file_location("hallucination_proxy", ROOT / "scripts" / "hallucination_proxy.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class MappingTests(unittest.TestCase):
    def test_tables_use_only_coco_classes(self):
        self.assertEqual(len(set(COCO_CLASSES)), 80)
        self.assertTrue(set(WORDS) <= set(COCO_CLASSES))
        self.assertTrue({name for name in PHRASES.values() if name} <= set(COCO_CLASSES))
        self.assertEqual(len(WORD_TO_CLASS), sum(len(words) for words in WORDS.values()))

    def test_common_flickr_captions(self):
        cases = {
            "A man rides a dirt bike .": {"person", "motorcycle"},
            "Two dogs play with a ball in the grass": {"dog", "sports ball"},
            "A boy rides his bike on the bike path": {"person", "bicycle"},
            "A woman holding a cell phone": {"person", "cell phone"},
            "a pit bull runs on the beach": {"dog"},
            "a sheep dog herds the sheep": {"dog", "sheep"},
        }
        for text, expected in cases.items():
            self.assertEqual(class_mentions(text), expected, text)

    def test_ambiguous_words_name_nothing(self):
        for text in ("a girl in an orange shirt", "a football player in red", "a skier on a ski slope",
                     "a man on a jet ski", "people stand by the train tracks", "a boy wearing a tie"):
            self.assertNotIn("orange", class_mentions(text))
            self.assertNotIn("sports ball", class_mentions(text))
            self.assertNotIn("skis", class_mentions(text))
            self.assertNotIn("train", class_mentions(text))
            self.assertNotIn("tie", class_mentions(text))
            self.assertNotIn("boat", class_mentions(text))

    def test_words_match_whole_tokens_only(self):
        self.assertEqual(class_mentions("a snowman and a doghouse"), set())
        self.assertEqual(class_mentions("DOGS!"), {"dog"})


class ProxyRateTests(unittest.TestCase):
    def test_chair_rates(self):
        rates = proxy_module().rates
        mentions = [{"dog", "frisbee"}, {"person"}, set()]
        supports = [{"dog"}, {"person"}, {"cat"}]
        result = rates(mentions, supports)
        self.assertAlmostEqual(result["chair_i"], 1 / 3)  # frisbee out of three mentions
        self.assertAlmostEqual(result["chair_s"], 1 / 3)  # one of three captions
        self.assertEqual(rates([set()], [set()]), {"chair_i": None, "chair_s": 0.0})


if __name__ == "__main__":
    unittest.main()
