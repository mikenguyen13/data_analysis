# Growth experiments: what this book changes

The experiments are defined in `research-methods-mcp/scripts/experiments.json` and
specified per book in `research-methods-mcp/docs/BOOK-EXPERIMENTS.md`. Each change ships
on its experiment's start date, so the dashboard's before-and-after windows line up.

| Exp. | Start | What changed here |
| --- | --- | --- |
| E2 | 2026-11-16 | Already done by `redirects/set_canonical_host.R`: canonical links, `sitemap.xml` and `robots.txt` on `https://mikenguyen13.github.io/data_analysis/`. It now also rewrites the host in `llms.txt`. |
| E3 | 2026-11-16 | `_ai_assistant_box.html` (after_body include): "Use this book with your AI assistant" on the home page and every chapter, endpoint `?src=book-data-analysis`. The preface's AI section uses the same endpoint. |
| E7 | 2026-11-23 | `_cite_box.html` (after_body include) + `tools/page_extras.R`: "Cite this section" (APA, BibTeX) on every chapter. `llms.txt`: how to cite, endpoint `?src=llms-txt`. Definition-first openings on 15 of 30 method chapters (`e7-assign.R`, `e7-assignment.csv`). |
| E9 | 2026-11-23 | `e9-related.csv` + `tools/page_extras.R`: "Related in other books", at most three plain links per chapter, no UTM tags. |
| E10 | 2026-11-23 | `_scholar_meta.html` (in_header include): `citation_title`, `citation_author`, `citation_publication_date`. |
| E11 | 2026-11-23 | `vi.Rmd`: Vietnamese landing page with five chapter summaries. `e11-share-links.md`: tagged links to post. |
| E12 | 2026-11-23 | `README.md` refresh. |

## Build order

```r
bookdown::render_book("index.Rmd", output_format = "bookdown::bs4_book")
source("gen_sitemap_posit.R")   # also runs tools/page_extras.R (E7 cite boxes, E9 links)
system("Rscript redirects/set_canonical_host.R _book https://mikenguyen13.github.io/data_analysis/")
```

`tools/page_extras.R` writes chapter URLs on the Posit host; `set_canonical_host.R`
then moves them, with everything else, to the canonical host. Skipping
`gen_sitemap_posit.R` leaves every page with the book-level citation and no related links.

## E7 assignment

- 30 method chapters, one per method, in 15 pairs matched on topic and on length (prose
  words outside code chunks). One chapter per pair is treated at random with
  `set.seed(20261123)`. The pairs were drawn on the `main` text; this branch starts from
  `lit-review/2026-08-12`, where some chapters grew (instrumental variables 21k to 36k
  words, machine learning for causal inference 8k to 27k). The pairs and the draw are
  kept as they were, matched on topic; the CSV records the lengths on the text this
  branch starts from (commit 9432e4c0e). Unequal lengths within a pair cost precision,
  not validity, since treatment within each pair is random.
- "Opening paragraph" means the first prose paragraph after the chapter heading; a
  callout box before it (the note at the top of Synthetic DiD, the abstract at the top of
  Clustered and Robust Inference) is left alone.
- In a treated chapter the opening paragraph now starts with a sentence that says what the
  method is and when it applies; the rest of the paragraph is kept, with at most the
  first original sentence reworded to avoid repeating the new one. Nothing else changes.
- Because bs4_book builds each page's meta description from its first words, the treated
  pages' search snippets change too. The comparison is treated vs held-out pages, so
  this is part of the treatment, not a confound between arms.
- URLs: as of 2026-11-17 the live site serves the mediation chapter at both
  `mediation.html` (built 2026-07-14) and `sec-mediation.html`, and the sensitivity
  chapter at `sensitivity-analysis-and-robustness-checks.html`; the next build from this
  branch serves it at `sec-sensitivity-robustness.html`. Count the old URLs in the
  pre-period.

## E10 and the PDF

Every page's `citation_pdf_url` names `data_analysis.pdf` at the site root (27 MB on
both hosts as of 2026-11-17, last modified 2026-11-16). The deploy has to render
`bookdown::pdf_book` into `_book/` along with the HTML, especially now that `_book/` is
emptied before each render; `gen_sitemap_posit.R` warns when the PDF is missing.
