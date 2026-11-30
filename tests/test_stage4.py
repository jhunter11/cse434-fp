"""Checks for the pure parts of the stage 4 scripts. All sentences and numbers here are invented."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


judge = load("stage4_judge")
expert = load("expert_agreement")
paraphrase = load("paraphrase_check")
scoring = load("stage4_scoring")
fusion_check = load("fusion_check")


def make_table(overrides=None):
    """Nine scores with three test values each. Defaults: F wins every minimum slightly."""
    table = {s: {t: {"value": 0.80, "ci95": [0.7, 0.9]} for t in judge.TESTS} for s in judge.SCORES}
    for test, value in (("own_image", 0.97), ("object_swap", 0.82), ("role_swap", 0.85)):
        table["fusion"][test]["value"] = value
    for (score, test), value in (overrides or {}).items():
        table[score][test]["value"] = value
    return table


class JudgeTests(unittest.TestCase):
    def test_p1_needs_a_strictly_highest_minimum(self):
        mins = judge.minimums(make_table())
        self.assertTrue(judge.p1(mins)["held"])
        tie = judge.minimums(make_table({("clipscore", "own_image"): 0.82, ("clipscore", "object_swap"): 0.82,
                                         ("clipscore", "role_swap"): 0.85}))
        self.assertEqual(tie["clipscore"], tie["fusion"])
        self.assertFalse(judge.p1(tie)["held"])  # a tie at full precision is a miss
        above = judge.minimums(make_table({("cider_d", "role_swap"): 0.90, ("cider_d", "own_image"): 0.99,
                                           ("cider_d", "object_swap"): 0.90}))
        self.assertFalse(judge.p1(above)["held"])

    def test_p1_uses_full_precision(self):
        low = judge.minimums(make_table({("meteor", "own_image"): 0.82 - 1e-12, ("meteor", "object_swap"): 0.9,
                                         ("meteor", "role_swap"): 0.9}))
        self.assertTrue(judge.p1(low)["held"])
        high = judge.minimums(make_table({("meteor", "own_image"): 0.82 + 1e-12, ("meteor", "object_swap"): 0.9,
                                          ("meteor", "role_swap"): 0.9}))
        self.assertFalse(judge.p1(high)["held"])

    def test_p2_limits_include_their_ends(self):
        def fusion_values(own, swap, role):
            return {("fusion", "own_image"): own, ("fusion", "object_swap"): swap, ("fusion", "role_swap"): role}
        self.assertTrue(judge.p2(make_table(fusion_values(0.96, 0.79, 0.80)))["held"])
        self.assertTrue(judge.p2(make_table(fusion_values(0.96, 0.79, 0.92)))["held"])
        self.assertFalse(judge.p2(make_table(fusion_values(0.9599, 0.79, 0.85)))["held"])
        self.assertFalse(judge.p2(make_table(fusion_values(0.97, 0.7899, 0.85)))["held"])
        self.assertFalse(judge.p2(make_table(fusion_values(0.97, 0.80, 0.7999)))["held"])
        self.assertFalse(judge.p2(make_table(fusion_values(0.97, 0.80, 0.9201)))["held"])

    def test_p3_compares_with_the_best_of_the_seven_panel_metrics_only(self):
        table = make_table({("fusion", "role_swap"): 0.85, ("refclipscore", "role_swap"): 0.99,
                            ("bertscore_f1", "role_swap"): 0.88})
        result = judge.p3(table)
        self.assertEqual(result["best_panel_metric"], "bertscore_f1")  # RefCLIPScore is not a panel metric
        self.assertTrue(result["held"])  # 0.88 - 0.85 = 0.03 > 0.02
        self.assertFalse(judge.p3(make_table({("bertscore_f1", "role_swap"): 0.86}))["held"])
        self.assertFalse(judge.p3(make_table({("bertscore_f1", "role_swap"): 0.8699}))["held"])  # under 0.02 is not more

    def test_drop_rules(self):
        mins = judge.minimums(make_table({("refclipscore", "own_image"): 0.9, ("refclipscore", "object_swap"): 0.9,
                                          ("refclipscore", "role_swap"): 0.9}))
        drop = judge.drop_claim(mins)
        self.assertTrue(drop["triggered"])
        self.assertEqual(drop["scores_with_higher_minimum"], ["refclipscore"])
        self.assertFalse(judge.drop_claim(judge.minimums(make_table()))["triggered"])

    def test_judge_combines_the_parts(self):
        expert_json = {"p4": {"held": True, "tau_fusion": 0.5, "tau_clipscore": 0.4, "tau_bertscore_f1": 0.3},
                       "drop_f_general": {"triggered": False}}
        result = judge.judge(make_table(), expert_json)
        self.assertTrue(result["success"]["met"])
        self.assertTrue(result["p4"]["held"])
        self.assertFalse(result["drop_f_as_general_purpose_score"]["triggered"])
        self.assertNotIn("p5", result)

    def test_build_table_reads_the_three_files(self):
        entry = {"value": 0.9, "ci95": [0.8, 1.0]}
        panel = {"summary": {"own_image_preference": {"all decoders": {m: entry for m in judge.PANEL_METRICS}},
                             "object_swap_preference": {"all decoders": {m: entry for m in judge.PANEL_METRICS}}}}
        role = {"summary": {m: {"prefers_original": 0.7, "ci95": [0.6, 0.8]} for m in judge.PANEL_METRICS}}
        fusion = {"summary": {s: {t: {"value": 0.5, "ci95": [0.4, 0.6]} for t in judge.TESTS}
                              for s in ("refclipscore", "fusion", "clipscore", "bertscore_f1")}}
        table = judge.build_table(panel, role, fusion)
        self.assertEqual(set(table), set(judge.SCORES))
        self.assertEqual(table["meteor"]["role_swap"]["value"], 0.7)
        self.assertEqual(table["fusion"]["own_image"]["value"], 0.5)
        self.assertAlmostEqual(judge.cross_check(table, fusion), 0.4)


class ExpertTests(unittest.TestCase):
    def write(self, folder, name, text):
        path = Path(folder) / name
        path.write_text(text, encoding="utf-8")
        return path

    def test_parse_and_split(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.write(folder, "e.txt", "a.jpg\tb.jpg#2\t1\t2\t3\na.jpg\ta.jpg#0\t4\t4\t4\nc.jpg\ta.jpg#1\t1\t1\t2\n")
            rows = expert.parse_expert(path)
            self.assertEqual(rows[0], ("a.jpg", "b.jpg#2", (1, 2, 3)))
            kept, dropped = expert.split_rows(rows)
            self.assertEqual((len(kept), len(dropped)), (2, 1))
            self.assertEqual(dropped[0][1], "a.jpg#0")
            bad = self.write(folder, "bad.txt", "a.jpg\tb.jpg#2\t1\t2\n")
            with self.assertRaises(ValueError):
                expert.parse_expert(bad)
            out_of_range = self.write(folder, "range.txt", "a.jpg\tb.jpg#2\t1\t2\t5\n")
            with self.assertRaises(ValueError):
                expert.parse_expert(out_of_range)

    def test_parse_tokens(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.write(folder, "t.txt", "a.jpg#0\tA invented sentence .\na.jpg#1\tAnother one .\n")
            self.assertEqual(expert.parse_tokens(path)["a.jpg#1"], "Another one .")

    def test_counts_stop_the_run_on_a_mismatch(self):
        expert.check_counts(5822, 158, 5664)
        with self.assertRaises(SystemExit):
            expert.check_counts(5822, 157, 5665)
        with self.assertRaises(SystemExit):
            expert.check_counts(5821, 158, 5663)

    @staticmethod
    def rows(count=30):
        out = []
        for n in range(count):
            rating = 1 + n % 4
            out.append({"image_id": f"img{n % 6}", "ratings": (rating, rating, min(4, rating + 1)),
                        "scores": {"fusion": float(rating) + 0.01 * n, "clipscore": float(rating) - 0.01 * n,
                                   "bertscore_f1": float((n * 7) % 5)}})
        return out

    def test_tau_c_counts_each_rating_as_a_judgment(self):
        rows = self.rows()
        x, y = expert.flatten(rows, "fusion")
        self.assertEqual(len(x), 90)
        self.assertEqual(len(y), 90)
        perfect = [{"image_id": "i", "ratings": (r, r, r), "scores": {"fusion": float(r)}} for r in (1, 2, 3, 4) * 3]
        self.assertAlmostEqual(expert.tau_c(perfect, "fusion"), 1.0, places=6)
        reversed_rows = [{"image_id": "i", "ratings": (r, r, r), "scores": {"fusion": -float(r)}}
                         for r in (1, 2, 3, 4) * 3]
        self.assertAlmostEqual(expert.tau_c(reversed_rows, "fusion"), -1.0, places=6)

    def test_bootstrap_is_reproducible_and_brackets_the_point_value(self):
        rows = self.rows()
        pairs = {"d": ("fusion", "clipscore")}
        first = expert.bootstrap_differences(rows, pairs, 60, 7)
        self.assertEqual(first, expert.bootstrap_differences(rows, pairs, 60, 7))
        low, high = first["d"]
        self.assertLessEqual(low, high)
        point = expert.tau_c(rows, "fusion") - expert.tau_c(rows, "clipscore")
        self.assertLessEqual(low - 0.5, point)
        self.assertGreaterEqual(high + 0.5, point)

    def test_verdicts_use_the_point_values(self):
        p4, drop = expert.verdicts({"fusion": 0.50, "clipscore": 0.49, "bertscore_f1": 0.40})
        self.assertTrue(p4["held"])
        self.assertFalse(drop["triggered"])
        p4, drop = expert.verdicts({"fusion": 0.50, "clipscore": 0.49, "bertscore_f1": 0.50})
        self.assertFalse(p4["held"])  # a tie with BERTScore F1 is not above it
        p4, drop = expert.verdicts({"fusion": 0.30, "clipscore": 0.33, "bertscore_f1": 0.20})
        self.assertFalse(p4["held"])
        self.assertTrue(drop["triggered"])
        _, drop = expert.verdicts({"fusion": 0.312, "clipscore": 0.33, "bertscore_f1": 0.20})
        self.assertFalse(drop["triggered"])  # less than 0.02 below


class ParaphraseTests(unittest.TestCase):
    def test_shares_count_ties_as_half(self):
        scores = {"passive": [0.9, 0.5, 0.2, 0.4], "swap": [0.8, 0.5, 0.3, 0.1], "original": [1.0, 1.0, 1.0, 1.0]}
        images = ["a", "a", "b", "b"]
        result = paraphrase.shares(scores, images, "passive_over_swap", 50, 1)
        self.assertAlmostEqual(result["value"], (1 + 0.5 + 0 + 1) / 4)
        self.assertEqual(result["ties"], 1)
        self.assertEqual(paraphrase.shares(scores, images, "original_over_swap", 50, 1)["value"], 1.0)

    def test_p5_needs_both_parts(self):
        def summary(f, b):
            return {"fusion": {"passive_over_swap": {"value": f}}, "bertscore_f1": {"passive_over_swap": {"value": b}}}
        self.assertTrue(paraphrase.p5_verdict(summary(0.69, 0.59))["held"])
        self.assertFalse(paraphrase.p5_verdict(summary(0.70, 0.59))["held"])
        self.assertFalse(paraphrase.p5_verdict(summary(0.69, 0.60))["held"])
        parts = paraphrase.p5_verdict(summary(0.50, 0.90))["parts"]
        self.assertTrue(parts["fusion"]["holds"])
        self.assertFalse(parts["bertscore_f1"]["holds"])


class ScoringTests(unittest.TestCase):
    def test_win(self):
        self.assertEqual((scoring.win(2, 1), scoring.win(1, 1), scoring.win(0, 1)), (1.0, 0.5, 0.0))

    def test_fuse_adds_the_two_z_scores(self):
        z = {"clipscore": (1.0, 2.0), "bertscore_f1": (0.0, 0.5)}
        self.assertAlmostEqual(scoring.fuse(3.0, 0.25, z), 1.0 + 0.5)

    def test_frozen_statistics_equal_the_protocol(self):
        z = scoring.load_z_stats()
        self.assertEqual(z, scoring.FROZEN_Z)

    def test_another_path_is_read(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "f.json"
            path.write_text(json.dumps({"z_stats": {"clipscore": {"mean": 1, "sd": 2},
                                                    "bertscore_f1": {"mean": 3, "sd": 4}}}), encoding="utf-8")
            self.assertEqual(scoring.load_z_stats(path), {"clipscore": (1, 2), "bertscore_f1": (3, 4)})

    def test_best_single_from_files(self):
        panel = {"summary": {"own_image_preference": {"all decoders": {"a": {"value": 0.9}, "b": {"value": 0.95}}},
                             "object_swap_preference": {"all decoders": {"a": {"value": 0.7}, "b": {"value": 0.6}}}}}
        role = {"summary": {"a": {"prefers_original": 0.8}, "b": {"prefers_original": 0.85}}}
        with tempfile.TemporaryDirectory() as folder:
            p, r = Path(folder) / "p.json", Path(folder) / "r.json"
            p.write_text(json.dumps(panel), encoding="utf-8")
            r.write_text(json.dumps(role), encoding="utf-8")
            self.assertEqual(fusion_check.best_single_from(p, r),
                             {"own_image": 0.95, "object_swap": 0.7, "role_swap": 0.85})


if __name__ == "__main__":
    unittest.main()
