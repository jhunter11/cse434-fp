# Final presentation slides

These files are the source of the final slide deck, which lives as a Claude Slides artifact.
The owner can share the deck from its Share menu. The deck can export to PowerPoint and PDF.

- `deck.json` lists the slides in order and the outline sections.
- `deck.css` holds the shared look: the palette and type scale.
- `slides/<id>.html` holds one slide each, with speaker notes in the `<aside>` element.

Images in the slides point to uploaded copies of `docs/figures/*.png` (`/_blob/<id>` paths), so they show only inside the artifact.
Every number on the slides comes from `results/` and matches `docs/paper/report.md`. Every result is exploratory.
