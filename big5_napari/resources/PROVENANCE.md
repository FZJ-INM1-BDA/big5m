# Third-party assets

## `ebrains-logo-negative.svg`

- Downloaded 2026-10-25 from
  <https://unpkg.com/@ebrains/svgs@latest/src/img/logo/2025/negative.svg>,
  the file that <https://design.ebrains.eu/ebrains-logo/> offers for dark
  backgrounds.
- Unmodified.

**Licence status, as found rather than as assumed.** The design page carries
an MIT notice in its footer and a 2026 EBRAINS copyright, but does not say
that the notice covers the logo artwork. The npm package `@ebrains/svgs`
(version 0.9.0) declares no `license` field at all. A code licence governs
copyright, not trade marks, so MIT would not by itself grant the right to use
the mark — that is normally a separate trade mark permission.

Included here on the maintainer's decision, he being an EBRAINS developer.
For the public release 0.1.0 (2026-12) the maintainer judged the use
unproblematic, the file being offered for download on the official EBRAINS
design page. No written trade mark permission has been obtained.

Usage guidance from the same page, followed here: keep a clear margin around
the mark at least as tall as the "E" in EBRAINS, and do not alter it.

## `cortex_types_julich3.1.csv`

- Drafted 2026-11-23 by Claude (Anthropic) from general neuroanatomical
  knowledge, not from a systematic literature review. One row per cortical
  area of Julich-Brain 3.1 (hemispheres merged); subcortical structures are
  left out.
- `economo_type` (1–5, von Economo & Koskinas 1925) and `laminar_class`
  (agranular / dysgranular / eulaminate / koniocortex, plus allocortex,
  periallocortex, proisocortex and exclude) come with a `confidence` and a
  one-line `rationale`.
- **Draft status.** It is being reviewed by the institute's anatomists. Their
  entries go into the `review_*` columns, which take precedence when the
  plugin reads the file (`sources.cortex_types`).

## `icon-export.svg`, `icon-zoom-reset.svg`, `icon-layers.svg`

- Drawn 2026-12-12 by Claude (Anthropic) for this plugin: a box with an
  arrow leaving it, for writing a figure out, four corners, for showing
  the whole plot again, and three stacked sheets, for the layer list. Own work, no third-party artwork.
- Strokes in `currentColor`, recoloured by `theme_icon` like the two above.

## `icon-save.svg`, `icon-load.svg`

- Drawn 2026-12-11 by Claude (Anthropic) for this plugin: a floppy disk and
  an opened folder, the conventional marks for saving and opening. Own
  work, no third-party artwork.
- Strokes in `currentColor`; `theme_icon` in `widgets.py` replaces it with
  the napari theme's text colour, so the marks follow a light or dark
  theme.
