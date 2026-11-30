# Binding probes (N4): rater instructions

Status: forms ready on November 30, 2026. No labels exist yet.
This study is exploratory. It uses development images only. The test images stay sealed.

## Why this study exists

Automatic metrics do not show whether a caption binds words to the right things.
A caption can name the right objects.
It can still give the action, the place, or the color to the wrong object.
The region study (`docs/region-study.md`) asks whether box geometry helps.
Only human labels can answer the binding part of that question.

## What you rate

Each row of your form holds one image and one caption. The form hides which system wrote the caption.
Open the image from the `image_path` column. Read the caption. Then fill four columns with one letter each:

- `C`: the caption states this, and it is correct.
- `W`: the caption states this, and at least one part is wrong.
- `N`: the caption states nothing of this kind.

| Column | Question | Example of W (invented) |
|---|---|---|
| `objects` | Is every object that the caption names in the image? | "A dog catches a frisbee", but no frisbee is visible |
| `roles` | Does each action go with the right actor and object? | "A boy pushes a girl", but she pushes him |
| `spatial` | Is each stated position correct (on, under, behind, next to)? | "A cat under a table", but it is on it |
| `attributes` | Does each color or clothing word go with the right thing? | "A man in red", but a woman wears red |

Rules:

1. Judge only what the caption states. Do not mark W for missing detail. Missing detail is not a binding error.
2. One wrong part makes the whole column W.
3. A vague statement is correct when one fair reading is correct. For example, "people" for two children is correct.
4. If an object does not exist, mark `objects` as W. Mark the other columns only on what remains. For example, "a dog on a frisbee" with no frisbee gives `objects` W and `spatial` W.
5. Write a short note in `notes` for each W, and for each row you find hard.

## Procedure

1. The team makes the forms with `scripts/binding_probes.py make`. Each rater gets a separate copy (`form-a.csv`, `form-b.csv`).
2. Each rater labels every row alone. Do not discuss rows until both forms are complete.
3. Run `scripts/binding_probes.py score` on the two forms. It records the agreement before any discussion: the raw share and the Cohen kappa.
4. The raters then meet and agree on a final label for each row where they differ. Save the result as a third form (`final.csv`).
5. Run `score` again with `--adjudicated final.csv`. Report the agreement from step 3 next to every result.

The first form set (`ratings/binding-01`) has 40 confirmation images, each with four captions:

- arm G, arm BC, and arm BG of the region study (seed 17, greedy decoding).
- released BLIP large, as a reference point.

That gives 160 rows per rater. Plan for about one hour.

## What a result may claim

- For each system, report the share C / (C + W), its image bootstrap interval, and the number of stated items.
- Report the kappa for each column. If the kappa of a column is below 0.4, call that column unreliable and make no claim from it.
- A difference between systems is a claim only if its interval excludes zero. Even then, it is exploratory, because the team has seen these images before.
- These labels test binding on 40 images. They do not measure general caption quality.

## Privacy

The forms, the private key, and the images stay in `ratings/`, which Git ignores.
Do not share a form with the key, and do not post images or captions in public places.
