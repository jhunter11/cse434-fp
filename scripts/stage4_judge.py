"""Stage 4 judge: apply the pre-registered predictions and decision rules of ``docs/stage4-sealed.md``.

Inputs are the aggregate files of the sealed run:

* the metric-panel JSON (``metric_panel.py``): the seven panel metrics, own image and object swap;
* the role-swap JSON (``role_swap_check.py``): the seven panel metrics, role swap;
* the fusion JSON (``fusion_check.py``): RefCLIPScore and F on the three tests;
* the Expert JSON (``expert_agreement.py``): P4 and the drop-F-general check;
* optionally the paraphrase JSON (``paraphrase_check.py``): P5.

It writes ``stage4-sealed.json`` and ``stage4-sealed.md`` (aggregates only). Verdicts use full precision.

Example:
    python scripts/stage4_judge.py --panel outputs/stage4/sealed/panel/metric-panel.json \
        --role-swap outputs/stage4/sealed/role/role-swap.json --fusion outputs/stage4/sealed/fusion/fusion.json \
        --expert outputs/stage4/sealed/expert/expert.json
"""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PANEL_METRICS = ("bleu4_sentence", "meteor", "cider_d", "clipscore", "bertscore_f1", "sbert_cosine", "nli_entailment")
SCORES = (*PANEL_METRICS, "refclipscore", "fusion")
TESTS = ("own_image", "object_swap", "role_swap")
P2_LIMITS = {"own_image": 0.96, "object_swap": 0.79, "role_swap": (0.80, 0.92)}
P3_MARGIN = 0.02


def build_table(panel, role, fusion):
    """``{score: {test: {value, ci95}}}``. The seven panel metrics come from the panel and role-swap files,
    RefCLIPScore and F from the fusion file."""
    table = {}
    for metric in PANEL_METRICS:
        own = panel["summary"]["own_image_preference"]["all decoders"][metric]
        swap = panel["summary"]["object_swap_preference"]["all decoders"][metric]
        table[metric] = {"own_image": {"value": own["value"], "ci95": own["ci95"]},
                         "object_swap": {"value": swap["value"], "ci95": swap["ci95"]},
                         "role_swap": {"value": role["summary"][metric]["prefers_original"],
                                       "ci95": role["summary"][metric]["ci95"]}}
    for score in ("refclipscore", "fusion"):
        table[score] = {test: {"value": fusion["summary"][score][test]["value"],
                               "ci95": fusion["summary"][score][test]["ci95"]} for test in TESTS}
    return table


def cross_check(table, fusion):
    """Largest absolute gap between the panel/role-swap values and the fusion values of CLIPScore and BERTScore F1.

    The two runs score the same pairs with two code paths, so a gap shows GPU noise or a pairing error."""
    return max(abs(table[m][t]["value"] - fusion["summary"][m][t]["value"])
               for m in ("clipscore", "bertscore_f1") for t in TESTS)


def minimums(table):
    return {score: min(table[score][test]["value"] for test in TESTS) for score in table}


def p1(mins):
    """F has the strictly highest minimum of the nine scores. A tie at full precision is a miss."""
    others = {s: v for s, v in mins.items() if s != "fusion"}
    best = max(others, key=others.get)
    return {"fusion_minimum": mins["fusion"], "best_other": best, "best_other_minimum": others[best],
            "held": mins["fusion"] > others[best]}


def p2(table):
    f = {test: table["fusion"][test]["value"] for test in TESTS}
    low, high = P2_LIMITS["role_swap"]
    parts = {"own_image": f["own_image"] >= P2_LIMITS["own_image"],
             "object_swap": f["object_swap"] >= P2_LIMITS["object_swap"],
             "role_swap": low <= f["role_swap"] <= high}
    return {"values": f, "limits": P2_LIMITS, "parts": parts, "held": all(parts.values())}


def p3(table):
    """On the role swap, F is more than 0.02 below the best of the seven panel metrics."""
    best = max(PANEL_METRICS, key=lambda m: table[m]["role_swap"]["value"])
    best_value, f = table[best]["role_swap"]["value"], table["fusion"]["role_swap"]["value"]
    return {"fusion": f, "best_panel_metric": best, "best_panel_value": best_value, "gap": best_value - f,
            "margin": P3_MARGIN, "held": best_value - f > P3_MARGIN}


def drop_claim(mins):
    """Drop 'F is our method' when a panel metric or RefCLIPScore has a higher minimum than F."""
    beating = sorted(s for s, v in mins.items() if s != "fusion" and v > mins["fusion"])
    return {"triggered": bool(beating), "scores_with_higher_minimum": beating}


def judge(table, expert, paraphrase=None):
    mins = minimums(table)
    first = p1(mins)
    result = {"minimums": mins, "p1": first, "p2": p2(table), "p3": p3(table),
              "p4": {**expert["p4"]},
              "success": {"rule": "P1 holds", "met": first["held"]},
              "drop_f_as_our_method": drop_claim(mins),
              "drop_f_as_general_purpose_score": {**expert["drop_f_general"]}}
    if paraphrase is not None:
        result["p5"] = {"held": paraphrase["p5"]["held"], "parts": paraphrase["p5"]["parts"]}
    return result


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def markdown(table, result, expert, paraphrase):
    def cell(entry):
        return f"{entry['value']:.3f} [{entry['ci95'][0]:.3f}, {entry['ci95'][1]:.3f}]"

    lines = ["# Stage 4 sealed run: the fused score on the test images", "",
             "Share of pairs in which the score prefers the correct text. Ties count one half. 95% bootstrap "
             "intervals over images. The minimum is the lowest of the three values.", "",
             "| Score | Own image | Object swap | Role swap | Minimum |", "|---|---|---|---|---|"]
    for score in SCORES:
        lines.append(f"| {score} | " + " | ".join(cell(table[score][t]) for t in TESTS)
                     + f" | {result['minimums'][score]:.4f} |")
    lines += ["", "## Verdicts", ""]
    first = result["p1"]
    lines.append(f"- **P1** (F has the strictly highest minimum): {'held' if first['held'] else 'missed'}. "
                 f"F {first['fusion_minimum']:.4f}; best other {first['best_other']} {first['best_other_minimum']:.4f}.")
    two = result["p2"]
    lines.append(f"- **P2** (F: own image at least 0.96, object swap at least 0.79, role swap 0.80 to 0.92): "
                 f"{'held' if two['held'] else 'missed'}. Own {two['values']['own_image']:.3f} "
                 f"({'ok' if two['parts']['own_image'] else 'missed'}), object swap {two['values']['object_swap']:.3f} "
                 f"({'ok' if two['parts']['object_swap'] else 'missed'}), role swap {two['values']['role_swap']:.3f} "
                 f"({'ok' if two['parts']['role_swap'] else 'missed'}).")
    three = result["p3"]
    lines.append(f"- **P3** (role swap: F more than 0.02 below the best panel metric): "
                 f"{'held' if three['held'] else 'missed'}. F {three['fusion']:.3f}; best {three['best_panel_metric']} "
                 f"{three['best_panel_value']:.3f}; gap {three['gap']:+.3f}.")
    four = result["p4"]
    lines.append(f"- **P4** (Expert tau-c of F above CLIPScore and above BERTScore F1): "
                 f"{'held' if four['held'] else 'missed'}. F {four['tau_fusion']:.4f}, CLIPScore "
                 f"{four['tau_clipscore']:.4f}, BERTScore F1 {four['tau_bertscore_f1']:.4f}.")
    if "p5" in result:
        parts = ", ".join(f"{m} {p['value']:.3f} (limit {p['limit']:.2f})" for m, p in result["p5"]["parts"].items())
        lines.append(f"- **P5** (paraphrase control): {'held' if result['p5']['held'] else 'missed'}. {parts}.")
    lines += ["", "## Decision rules", "",
              f"- **Success** (P1 holds): {'met' if result['success']['met'] else 'not met'}.",
              "- **Drop the claim that F is our method** (a panel metric or RefCLIPScore has a higher minimum than F): "
              + (f"triggered by {', '.join(result['drop_f_as_our_method']['scores_with_higher_minimum'])}."
                 if result["drop_f_as_our_method"]["triggered"] else "not triggered."),
              "- **Drop F as a general-purpose score** (Expert tau of F more than 0.02 below CLIPScore): "
              + ("triggered." if result["drop_f_as_general_purpose_score"]["triggered"] else "not triggered."), "",
              "## Flickr8k-Expert", "", "| Score | tau-c |", "|---|---|"]
    lines += [f"| {s} | {expert['tau_c'][s]:.4f} |" for s in SCORES]
    lines += ["", "| Difference | Value | 95% CI |", "|---|---|---|"]
    lines += [f"| {k} | {d['value']:+.4f} | [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}] |"
              for k, d in expert["differences"].items()]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--panel", required=True)
    parser.add_argument("--role-swap", required=True)
    parser.add_argument("--fusion", required=True)
    parser.add_argument("--expert", required=True)
    parser.add_argument("--paraphrase", help="optional paraphrase.json, adds P5 to the report")
    parser.add_argument("--output-dir", default=str(ROOT / "results" / "metric-panel" / "sealed"))
    args = parser.parse_args(argv)

    def load(path):
        return json.loads(Path(path).read_text(encoding="utf-8"))

    panel, role, fusion, expert = (load(p) for p in (args.panel, args.role_swap, args.fusion, args.expert))
    paraphrase = load(args.paraphrase) if args.paraphrase else None
    table = build_table(panel, role, fusion)
    result = judge(table, expert, paraphrase)
    sources = {name: {"path": Path(path).name, "sha256": sha256(path)}
               for name, path in (("panel", args.panel), ("role_swap", args.role_swap), ("fusion", args.fusion),
                                  ("expert", args.expert), *([("paraphrase", args.paraphrase)]
                                                             if args.paraphrase else []))}
    output = {"schema": "captionbench-stage4-sealed/v1", "protocol": "docs/stage4-sealed.md", "table": table,
              **result, "expert": {"tau_c": expert["tau_c"], "differences": expert["differences"],
                                   "kept": expert["kept"], "judgments": expert["judgments"]},
              "panel_vs_fusion_clip_bert_max_abs_gap": cross_check(table, fusion), "sources": sources}
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "stage4-sealed.json").write_text(json.dumps(output, indent=1) + "\n", encoding="utf-8")
    text = markdown(table, result, expert, paraphrase)
    (out / "stage4-sealed.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
