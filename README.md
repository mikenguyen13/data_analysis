# A Guide on Data Analysis

[![Read online](https://img.shields.io/badge/read-online-blue?logo=bookstack&logoColor=white)](https://mikenguyen13.github.io/data_analysis/)
[![Springer DOI](https://img.shields.io/badge/Springer-10.1007%2F978--3--032--01858--8-red)](https://doi.org/10.1007/978-3-032-01858-8)
[![MCP server](https://img.shields.io/badge/MCP-use_with_your_AI_assistant-6E56CF)](#use-this-book-with-your-ai-assistant)
[![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc-sa/4.0/)
[![Made with bookdown](https://img.shields.io/badge/Made%20with-bookdown-1f425f.svg)](https://bookdown.org/)
[![R](https://img.shields.io/badge/Built%20with-R-276DC3?logo=r&logoColor=white)](https://www.r-project.org/)

[![GitHub stars](https://img.shields.io/github/stars/mikenguyen13/data_analysis?style=social)](https://github.com/mikenguyen13/data_analysis/stargazers)
[![Last commit](https://img.shields.io/github/last-commit/mikenguyen13/data_analysis)](https://github.com/mikenguyen13/data_analysis/commits/main)
[![Issues](https://img.shields.io/github/issues/mikenguyen13/data_analysis)](https://github.com/mikenguyen13/data_analysis/issues)
[![Contributions welcome](https://img.shields.io/badge/contributions-welcome-brightgreen.svg)](https://github.com/mikenguyen13/data_analysis/issues)

A free online book on data analysis, causal inference, and econometrics in R, written for readers with little to no prior background who want both statistical intuition and practical R skills, and deep enough for theses, research, and applied work. The print edition is published by Springer Cham as a four-volume series; this repository holds the open online edition the volumes are drawn from.

**Read it online**: <https://mikenguyen13.github.io/data_analysis/> · Tóm tắt tiếng Việt: <https://mikenguyen13.github.io/data_analysis/vi.html>

<p align="center">
  <a href="https://mikenguyen13.github.io/data_analysis/sec-difference-in-differences.html"><img src="images/readme-preview.png" alt="The Difference-in-Differences chapter of the online book: table of contents on the left, chapter text in the middle, section links on the right" width="820"/></a>
</p>

## What the book covers

The online edition runs from descriptive statistics through inference, regression, causal inference, and structural econometrics, with a strong emphasis on the methods that define modern empirical practice and runnable R code throughout.

* **Foundations**: descriptive statistics, basic inference, likelihood, hypothesis testing, sampling, survey quality, ANOVA, multivariate methods.
* **Regression**: OLS, GLS, MLE, penalized, robust, partial least squares, nonlinear regression, GLMs, discrete choice and limited dependent variables, Tweedie, mixed models, nonparametric and quantile regression, time series.
* **Modeling workflow**: data types and panel data, variable transformation, imputation, model specification, variable selection, marginal effects, moderation and conditional process analysis, mediation and mechanism designs, decomposition methods, prediction vs. estimation, prediction under distribution shift.
* **Causal inference**: experiments and interference, difference-in-differences with the modern staggered estimators (Goodman-Bacon, Callaway-Sant'Anna, Sun-Abraham, de Chaisemartin-D'Haultfoeuille, Borusyak-Jaravel-Spiess), regression discontinuity (incl. `rdrobust`), interrupted time series, synthetic control, synthetic DiD, changes-in-changes, event studies, instrumental variables (incl. shift-share, examiner designs and proxies), matching, double machine learning and causal forests, uplift modeling, text as data, DAGs, endogeneity, and good and bad controls.
* **Sensitivity and robustness**: specification curves, Oster coefficient stability, Cinelli-Hazlett robustness value (`sensemakr`), Rosenbaum bounds, placebo tests, publication bias, clustered and robust inference.
* **Structural econometrics**: estimation methods, BLP demand, dynamic discrete choice, dynamic games, selection models, production functions, frontier analysis, markups and mergers, demand systems, auctions, and applications in marketing and finance.
* **Workflow and reporting**: EDA, reporting, replication and synthetic data, differential privacy, HPC.

## Use this book with your AI assistant

The book is indexed by the [Research Methods Library](https://research-methods-mcp.vercel.app/), a free Model Context Protocol (MCP) server. Ask questions about this book in Claude, Cursor, VS Code, or ChatGPT, with answers that cite the section; the server also recommends study designs, states their assumptions, and returns runnable R and Python code. No account or API key.

**Endpoint:** `https://research-methods-mcp.vercel.app/mcp?src=book-data-analysis`

[![Add to Cursor](https://cursor.com/deeplink/mcp-install-dark.svg)](https://cursor.com/en/install-mcp?name=research-methods&config=eyJ1cmwiOiJodHRwczovL3Jlc2VhcmNoLW1ldGhvZHMtbWNwLnZlcmNlbC5hcHAvbWNwP3NyYz1ib29rLWRhdGEtYW5hbHlzaXMifQ%3D%3D)
[![Install in VS Code](https://img.shields.io/badge/VS_Code-Install_server-0098FF?logo=visualstudiocode&logoColor=white)](https://insiders.vscode.dev/redirect/mcp/install?name=research-methods&config=%7B%22type%22%3A%22http%22%2C%22url%22%3A%22https%3A%2F%2Fresearch-methods-mcp.vercel.app%2Fmcp%3Fsrc%3Dbook-data-analysis%22%7D)

* **Claude** (web, desktop, mobile): Settings → Connectors → Add custom connector, and paste the endpoint.
* **Claude Code**: `claude mcp add --transport http research-methods https://research-methods-mcp.vercel.app/mcp?src=book-data-analysis`
* **ChatGPT**: enable developer mode, then add a custom MCP connector with the endpoint and no authentication.

## Table of contents

The book is organized into five parts plus an appendix. This section is auto-generated by [`tools/build-toc.R`](tools/build-toc.R) on every push — do not edit by hand.

<!-- toc:start -->

**Part I. Foundations**

1. Prerequisites
2. Descriptive Statistics
3. Basic Statistical Inference

**Part II. Regression**

4. Linear Regression
5. Non-Linear Regression
6. Generalized Linear Models
7. Discrete Choice and Limited Dependent Variables
8. Tweedie Regression
9. Linear Mixed Models
10. Nonlinear and Generalized Linear Mixed Models
11. Nonparametric Regression
12. Quantile Regression and Distributional Methods

**Part III. Ramifications**

13. Data
14. Time Series Analysis
15. Variable Transformation
16. Imputation (Missing Data)
17. Model Specification Tests
18. Variable Selection
19. Hypothesis Testing
20. Marginal Effects
21. Moderation
22. Moderated Mediation and Conditional Process Analysis
23. Mediation
24. Designing for Mechanisms
25. Decomposition Methods
26. Prediction and Estimation
27. Prediction Under Distribution Shift

**Part IV. Causal Inference**

28. Causal Inference

- *A. Experimental Design*

29. Experimental Design
30. Interference and Spillover Effects
31. Adaptive Experiments and Bandits
32. Sampling
33. Survey and Response Quality
34. Analysis of Variance
35. Multivariate Methods

- *B. Quasi-Experimental Design*

36. Quasi-Experimental Methods
37. Regression Discontinuity
38. Temporal Discontinuity Designs
39. Synthetic Difference-in-Differences
40. Difference-in-Differences
41. Changes-in-Changes
42. Synthetic Control
43. Event Studies
44. Instrumental Variables
45. Matching Methods
46. Machine Learning for Causal Inference
47. Uplift Modeling and Heterogeneous Treatment Effects
48. Text as Data and NLP for Causal Inference

- *C. Other Concerns*

49. Endogeneity
50. Biases
51. Directed Acyclic Graphs
52. Controls

**Part V. Miscellaneous**

53. Reporting Your Analysis
54. Exploratory Data Analysis
55. Sensitivity Analysis and Robustness Checks
56. Replication and Synthetic Data
57. Differential Privacy
58. High-Performance Computing
59. Clustered and Robust Inference

**Part VI. Structural Econometrics**

60. Estimation Methods for Structural Models
61. Structural Econometrics and Demand Estimation
62. Dynamic Discrete Choice
63. Dynamic Games
64. Structural Models of Selection and Unobserved Heterogeneity
65. Production Functions and Productivity
66. Frontier and Efficiency Analysis
67. Markups, Market Power, and Mergers
68. Demand Systems
69. Structural Models of Auctions
70. Machine Learning and AI for Structural Estimation
71. Structural Models in Marketing
72. Choice-Based Conjoint and Hierarchical Bayes Choice Models
73. Branding and Brand Equity
74. Structural Models in Finance

**Appendix**

A. Appendix
B. Bookdown cheat sheet

<!-- toc:end -->

## Print edition (Springer Cham, 2025)

The book is published in four volumes by Springer Cham:

| Volume | Title | Identifier |
|---|---|---|
| 1 | *Foundations of Data Analysis* | [DOI 10.1007/978-3-032-01858-8](https://doi.org/10.1007/978-3-032-01858-8) |
| 2 | *Regression Techniques for Data Analysis* | [ISBN 978-3-032-01834-2](https://link.springer.com/book/9783032018342) |
| 3 | *Advanced Modeling and Data Challenges* | [ISBN 978-3-032-01718-5](https://link.springer.com/book/9783032017185) |
| 4 | *Experimental Design* | [ISBN 978-3-032-01838-0](https://link.springer.com/book/9783032018380) |

## How to cite

> Nguyen, M. (2025). *Foundations of Data Analysis* (Vol. 1). Springer Cham. <https://doi.org/10.1007/978-3-032-01858-8>

```bibtex
@book{Nguyen2025Vol1,
  author    = {Nguyen, Mike},
  title     = {Foundations of Data Analysis},
  volume    = {1},
  year      = {2025},
  publisher = {Springer Cham},
  doi       = {10.1007/978-3-032-01858-8}
}
```

Citation entries for Volumes 2 to 4 are listed in the [preface of the online edition](https://mikenguyen13.github.io/data_analysis/#how-to-cite-these-books).

To cite the online edition, or one of its chapters (each chapter page ends with a "Cite this section" box):

> Nguyen, M. (2020). *A guide on data analysis*. <https://mikenguyen13.github.io/data_analysis/>

```bibtex
@book{Nguyen2020Guide,
  author = {Nguyen, Mike},
  title  = {A Guide on Data Analysis},
  year   = {2020},
  url    = {https://mikenguyen13.github.io/data_analysis/}
}
```

## Building locally

The book is built with [bookdown](https://bookdown.org/) and renders to HTML (gitbook), PDF (LuaLaTeX), and EPUB.

```r
install.packages(c("bookdown", "rmarkdown"))
bookdown::render_book(input = "index.Rmd")
```

The PDF route requires a working LaTeX installation with LuaLaTeX. On Windows, [TinyTeX](https://yihui.org/tinytex/) or MiKTeX both work; on macOS, MacTeX; on Linux, TeX Live.

The repo uses [renv](https://rstudio.github.io/renv/) for package version pinning. After cloning, run `renv::restore()` to recreate the package environment used by the book.

## Deploying the online edition

The online edition is the bs4_book HTML in `_book/`. The same files are published to two hosts:

- **GitHub Pages** (`https://mikenguyen13.github.io/data_analysis/`, branch `gh-pages`) is the canonical copy that search engines index.
- **Posit Connect Cloud** (`https://mike-data-analysis.share.connect.posit.cloud/`) keeps serving readers who arrive there, including every old bookdown.org link, which Posit redirects there.

Google indexes almost nothing on `share.connect.posit.cloud`: in Nov 2026, Search Console showed 1 of 161 pages indexed. So every page carries `<link rel="canonical">` pointing at GitHub Pages. After rendering, run both pre-deploy steps from the repo root, then deploy `_book/` to both hosts:

```r
bookdown::render_book("index.Rmd", output_format = "bookdown::bs4_book")
bookdown::render_book("index.Rmd", output_format = "bookdown::pdf_book")  # _book/data_analysis.pdf, named in every page's citation_pdf_url
source("gen_sitemap_posit.R")   # llms.txt, vi.html, chapter cite boxes and related links, redirect stubs -> _book/
system("Rscript redirects/set_canonical_host.R _book https://mikenguyen13.github.io/data_analysis/")
#   canonical links, og:url, JSON-LD, sitemap.xml, robots.txt, .nojekyll
rsconnect::deployApp(appDir = "_book", appId = "019b4ef3-ffbb-c7d8-9465-334d7a28631e",
                     account = "mike", server = "connect.posit.cloud", contentCategory = "site")
```

Then publish the same `_book/` to GitHub Pages as a single-commit orphan `gh-pages` branch. Leave out `_book/rsconnect/`. The `.nojekyll` file must be included, or GitHub Pages drops `libs/` and the `*_files/` folders. A force-push is fine here: `gh-pages` holds only the built site, and nothing else depends on its history.

**Do not skip `gen_sitemap_posit.R`.** Besides the sitemap, it copies the redirect stubs in [`redirects/`](redirects/) into `_book/`. The book moved from bookdown.org to Posit Connect Cloud in May 2026, and many chapter filenames changed. Each stub is a small HTML page (meta refresh, canonical link and `location.replace`) that sends an old bookdown.org filename to its new page or section. Without them, the old URLs that search engines still rank return 404, which is what cut traffic by about three quarters before the stubs went live.

- `redirects/redirect_map.json` is the source of truth: old filename -> `to` (new page, optionally `#section`), plus how it was matched and the old title.
- `redirects/stubs/*.html` are generated from the map and committed. After editing the map, regenerate them with `Rscript redirects/build_redirects.R stubs`.
- A stub never overwrites a page the render produced. If a chapter later reuses an old filename, the real page wins and the pre-deploy step prints a warning. It also warns when a stub points at a page missing from `_book/`.
- Render into an empty `_book/` (delete it first). bookdown does not remove pages from earlier builds, so a chapter that was renamed keeps its old page there; the stub for that filename is then skipped as a "real page", and the stale copy is deployed instead of the redirect. This is how `mediation.html` and the old sensitivity, reporting, EDA, replication and HPC pages stayed live after their chapters moved.
- Stubs are kept out of `sitemap.xml`.

## Repository layout

```
.
├── index.Rmd               # title page and preface
├── 02-50*.Rmd              # numbered chapters
├── _bookdown.yml           # book configuration
├── _output.yml             # output formats (gitbook, PDF, EPUB, bs4_book)
├── preamble.tex            # LaTeX preamble for the PDF build
├── *.bib                   # bibliographies (book.bib, references.bib, packages.bib, references1.bib)
├── images/                 # figures and cover art
├── data/                   # datasets used in examples
├── renv/, renv.lock        # pinned package environment
├── gen_sitemap_posit.R     # pre-deploy step (sitemap, site files, page extras, redirect stubs)
├── redirects/              # old bookdown.org URL -> new page map and generated stubs; canonical host
├── tools/page_extras.R     # per-chapter "Cite this section" and "Related in other books"
├── vi.html                 # Vietnamese landing page (summaries of five chapters)
├── experiments/            # growth experiments: what each one changes, E7 assignment, share links
└── _book/                  # rendered output (git-ignored)
```

Files prefixed with `_` (e.g., `_06.01-...`) are draft fragments not included in the live book.

## Errata

Spotted an error or have a suggestion? Please open an [issue](https://github.com/mikenguyen13/data_analysis/issues) on this repository.

## Author

Mike Nguyen, [mikenguyen.netlify.app](https://mikenguyen.netlify.app), GitHub [@mikenguyen13](https://github.com/mikenguyen13).

## License

The online edition is released under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The print editions of Volumes 1 to 4 published by Springer Cham (2025) are not covered by this license; all rights to the print editions are reserved by the publisher. See [LICENSE](LICENSE) for the full notice.
