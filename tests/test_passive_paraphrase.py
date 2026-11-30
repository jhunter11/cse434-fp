"""Checks for the passive-paraphrase rule of scripts/passive_paraphrase.py (stage 4, P5)."""
import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("passive_paraphrase", ROOT / "scripts" / "passive_paraphrase.py")
rule = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rule)


class PassiveRuleTests(unittest.TestCase):
    def converts(self, sentence, expected):
        result = rule.passive(sentence)
        self.assertIsNotNone(result, sentence)
        self.assertEqual(result[1], expected)

    def test_present_tense_verbs(self):
        self.converts("A man chases a dog .", "A dog is chased by a man.")
        self.converts("A woman rides a horse .", "A horse is ridden by a woman.")
        self.converts("A girl hugs a puppy", "A puppy is hugged by a girl")
        self.converts("A man carries a dog .", "A dog is carried by a man.")
        self.converts("A woman kisses a man .", "A man is kissed by a woman.")

    def test_progressive_verbs(self):
        self.converts("The boy is pushing the girl", "The girl is being pushed by the boy")
        self.converts("A woman is petting a cat near a fence .", "A cat is being petted by a woman near a fence.")
        self.converts("A man is riding a gray horse .", "A gray horse is being ridden by a man.")

    def test_case_follows_the_first_word(self):
        self.converts("a man kisses a woman", "a woman is kissed by a man")
        self.converts("The man holds a small cat .", "A small cat is held by the man.")

    def test_in_phrase_on_the_first_noun_stays_with_it(self):
        self.converts("A man in a red hat walks a dog .", "A dog is walked by a man in a red hat.")

    def test_in_phrase_after_the_second_noun_moves_with_it(self):
        self.converts("A woman pushes a man in a cart on a road .", "A man in a cart is pushed by a woman on a road.")
        self.converts("A dog holds a bird in its mouth .", "A bird is held by a dog in its mouth.")

    def test_skips_sentences_outside_the_rule(self):
        for sentence in ("A man and a dog run .",            # no role swap
                         "A man throws a ball to a dog .",    # object is not the second entity
                         "A girl watches a boy swim .",       # a verb follows the second noun
                         "A man jumps over a dog .",          # verb not in the list
                         "His dog bites a man .",             # no article at the start
                         "A dog chasing a cat .",             # no finite verb
                         "A dog is being chased by a man ."):  # already passive
            self.assertIsNone(rule.passive(sentence), sentence)

    def test_participles(self):
        cases = {"chase": "chased", "carry": "carried", "pet": "petted", "bite": "bitten", "push": "pushed",
                 "spray": "sprayed", "lead": "led"}
        for base, expected in cases.items():
            self.assertEqual(rule.participle(base), expected)

    def test_verb_forms(self):
        self.assertEqual(rule.base_of_present("chases"), "chase")
        self.assertEqual(rule.base_of_present("watches"), "watch")
        self.assertEqual(rule.base_of_present("carries"), "carry")
        self.assertIsNone(rule.base_of_present("is"))
        self.assertEqual(rule.base_of_progressive("hugging"), "hug")
        self.assertEqual(rule.base_of_progressive("riding"), "ride")
        self.assertIsNone(rule.base_of_progressive("being"))


if __name__ == "__main__":
    unittest.main()
