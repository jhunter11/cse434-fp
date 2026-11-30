"""Checks for the role-swap rule of scripts/role_swap_check.py."""
import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("role_swap_check", ROOT / "scripts" / "role_swap_check.py")
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


class RoleSwapRuleTests(unittest.TestCase):
    def test_swaps_two_entities_around_a_verb(self):
        self.assertEqual(check.role_swap("A man chases a dog ."), ("A man chases a dog.", "A dog chases a man."))
        self.assertEqual(check.role_swap("The boy is pushing the girl")[1], "The girl is pushing the boy")

    def test_original_and_swap_share_one_token_join(self):
        original, swapped = check.role_swap("A dog , wet , bites a man .") or (None, None)
        self.assertIsNone(original)  # a comma between the entities blocks the swap
        original, swapped = check.role_swap("A woman ' s dog bites a man .") or (None, None)
        self.assertIsNone(original)  # three entity words are not two
        original, swapped = check.role_swap("A girl watches a boy swim .")
        self.assertEqual(original.replace("girl", "X").replace("boy", "girl").replace("X", "boy"), swapped)

    def test_skips_sentences_where_a_swap_keeps_the_meaning(self):
        for sentence in ("A man and a dog run .", "A girl with a dog .", "A black dog chases a brown dog .",
                         "Two men chase a dog .", "A man on a beach with a dog ."):
            self.assertIsNone(check.role_swap(sentence), sentence)

    def test_cluster_bootstrap_keeps_images_together(self):
        values = [1.0, 1.0, 0.0, 0.0]
        low, high = check.cluster_bootstrap(values, ["a", "a", "b", "b"], 400, 1)
        self.assertTrue(0.0 <= low <= 0.5 <= high <= 1.0)
        self.assertEqual(check.cluster_bootstrap([1.0, 1.0], ["a", "b"], 50, 1), [1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
