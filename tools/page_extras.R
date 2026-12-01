# Per-page additions to the rendered bs4_book, for the growth experiments.
#
#   E7 "Cite this section": _cite_box.html (an after_body include) cites the book on
#      every page. This script rewrites the box on each chapter page so that it
#      cites that chapter, with its title and URL, in APA and BibTeX.
#   E9 "Related in other books": up to three links per chapter from
#      experiments/e9-related.csv, put in the <!--rm-related--> slot of the cite box
#      (or before the previous/next links if the box is absent). Plain URLs, no UTM
#      tags: the dashboard counts referrals between the book sites by host.
#
# Run from the repo root after render_book() and before redirects/set_canonical_host.R
# (gen_sitemap_posit.R calls it):
#   source("tools/page_extras.R"); add_page_extras("_book")
#
# URLs are written on the Posit host, like the rest of the book's source;
# set_canonical_host.R then moves them to the canonical host. Running it twice is
# safe: the cite box is replaced between its markers and the related list is only
# added where the slot or marker is still empty.

add_page_extras <- function(dir = "_book",
                            base = "https://mike-data-analysis.share.connect.posit.cloud/",
                            related_csv = "experiments/e9-related.csv") {
  read_text <- function(p) readChar(p, file.size(p), useBytes = TRUE)
  write_text <- function(x, p) {
    con <- file(p, open = "wb"); on.exit(close(con))
    writeChar(x, con, eos = NULL, useBytes = TRUE)
  }
  html_unescape <- function(s) {
    s <- gsub("&lt;", "<", s, fixed = TRUE); s <- gsub("&gt;", ">", s, fixed = TRUE)
    s <- gsub("&quot;", "\"", s, fixed = TRUE); s <- gsub("&#39;", "'", s, fixed = TRUE)
    gsub("&amp;", "&", s, fixed = TRUE)
  }
  html_escape <- function(s) {
    s <- gsub("&", "&amp;", s, fixed = TRUE); s <- gsub("<", "&lt;", s, fixed = TRUE)
    gsub(">", "&gt;", s, fixed = TRUE)
  }
  bib_escape <- function(s) gsub("([&%$#_])", "\\\\\\1", s)

  # Chapter title from <title>: "Chapter 39 Difference-in-Differences | A Guide on
  # Data Analysis" -> "Difference-in-Differences"; "A Appendix | ..." -> "Appendix".
  page_title <- function(x) {
    t <- regmatches(x, regexpr("<title>[^<]*</title>", x, useBytes = TRUE))
    if (!length(t)) return(NA_character_)
    t <- sub("^<title>(.*)</title>$", "\\1", t)
    t <- sub("\\s*\\|\\s*A Guide on Data Analysis\\s*$", "", t)
    t <- sub("^Chapter [0-9]+ ", "", t)
    t <- sub("^[A-Z] (?=[A-Z])", "", t, perl = TRUE)
    trimws(html_unescape(t))
  }

  cite_block <- function(title, url, key) {
    apa <- paste0("Nguyen, M. (2020). ", html_escape(title),
                  ". In <em>A guide on data analysis</em>. ", url)
    bib <- paste0("@incollection{", key, ",\n",
                  "  author    = {Nguyen, Mike},\n",
                  "  title     = {", html_escape(bib_escape(title)), "},\n",
                  "  booktitle = {A Guide on Data Analysis},\n",
                  "  year      = {2020},\n",
                  "  url       = {", url, "}\n}")
    paste0("<!--rm-cite-start-->\n<details>\n<summary>Cite this section</summary>\n",
           "<p><strong>APA</strong></p>\n<p class=\"rm-cite-apa\">", apa, "</p>\n",
           "<p><strong>BibTeX</strong></p>\n<pre class=\"rm-cite-bibtex\">", bib, "</pre>\n",
           "</details>\n<!--rm-cite-end-->")
  }

  related <- if (file.exists(related_csv)) utils::read.csv(related_csv, stringsAsFactors = FALSE) else
    data.frame(page = character(), url = character(), title = character(), book = character())
  related_block <- function(rows) {
    rows <- utils::head(rows, 3)
    items <- paste0("<li><a href=\"", rows$url, "\">", html_escape(rows$title),
                    "</a> (<em>", html_escape(rows$book), "</em>)</li>", collapse = "\n")
    paste0("<nav class=\"rm-related\" aria-label=\"Related in other books\">\n",
           "<p><strong>Related in other books</strong></p>\n<ul>\n", items, "\n</ul>\n</nav>")
  }

  is_stub <- function(x) grepl('http-equiv="refresh"', x, fixed = TRUE) && nchar(x, type = "bytes") < 4000
  files <- setdiff(list.files(dir, pattern = "[.]html$"), c("404.html", "index.html"))
  n_cite <- n_rel <- 0L
  for (f in files) {
    p <- file.path(dir, f)
    x <- read_text(p)
    if (is_stub(x)) next
    changed <- FALSE
    if (grepl("<!--rm-cite-start-->", x, fixed = TRUE)) {
      title <- page_title(x)
      if (!is.na(title) && nzchar(title)) {
        key <- paste0("Nguyen2020Guide-", sub("[.]html$", "", sub("^sec-", "", f)))
        block <- cite_block(title, paste0(base, f), key)
        block <- gsub("\\", "\\\\", block, fixed = TRUE)  # literal backslashes in the replacement
        x <- sub("(?s)<!--rm-cite-start-->.*?<!--rm-cite-end-->", block, x, perl = TRUE, useBytes = TRUE)
        n_cite <- n_cite + 1L; changed <- TRUE
      }
    }
    rows <- related[related$page == f, , drop = FALSE]
    if (nrow(rows) && !grepl("class=\"rm-related\"", x, fixed = TRUE)) {
      block <- related_block(rows)
      if (grepl("<!--rm-related-->", x, fixed = TRUE)) {
        x <- sub("<!--rm-related-->", block, x, fixed = TRUE, useBytes = TRUE)
      } else {
        x <- sub("<div class=\"chapter-nav\">", paste0(block, "\n<div class=\"chapter-nav\">"),
                 x, fixed = TRUE, useBytes = TRUE)
      }
      n_rel <- n_rel + 1L; changed <- TRUE
    }
    if (changed) write_text(x, p)
  }
  missing <- setdiff(unique(related$page), files)
  if (length(missing)) warning("e9-related.csv names pages not in ", dir, ": ", paste(missing, collapse = ", "))
  cat("page extras:", n_cite, "chapter cite boxes,", n_rel, "related-books lists\n")
  invisible(TRUE)
}
