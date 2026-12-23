# Replication and Synthetic Data {#sec-replication}

::: {.chapter-abstract}
**Abstract.** Replication is the mechanism by which an empirical claim becomes knowledge rather than assertion, yet the data it requires are often proprietary, confidential, or otherwise unavailable. This chapter sets out the replication standard, the requirement that data, code, and methodological detail be complete enough for an independent party to reproduce a study's findings, and examines both where that standard is hard to meet and where a legitimate exception applies. It reviews the repositories that host replication materials and the current state of replication practice across fields, then turns to the software environment underneath the code, showing how a change in R alone moves a seeded bootstrap estimate and comparing what lockfiles (renv), containers (Docker and rocker), and functional package management (Nix through rix) each pin. It then asks how a reader would know that a rerun agrees with the paper, and answers with a set of habits: a manifest of SHA-256 fingerprints that names the whole deposit, frozen thread counts, collation, and time zone, estimates recorded in exact hexadecimal form, a stated list of timestamps stripped before outputs are compared, a measure of how far each estimate moves under a second seed, and keyed fingerprints that let restricted files be verified without being guessed. The second half turns to synthetic data as a route to sharing without disclosure, covering its benefits, the limitation that a synthesizer reproduces only the structure it was told to model, and the practical difference between generating synthetic data with full access to the original and generating it under restricted access. A worked application constructs an original dataset, a restricted version of it, and a synthetic replacement built with synthpop, then compares what each preserves and what each destroys.

**Keywords:** Replication, Reproducibility, Computational environments, Software versioning, Synthetic data, Data sharing, Data confidentiality, Research transparency
:::

The previous chapter exhausted what a single study can say about its own
credibility. Past that point the question belongs to other people, and they need
the materials. This chapter is about supplying them: what a replication package
has to contain, where it should live, and what to do in the common case where
the data underlying a finding cannot lawfully be released.

Access to comprehensive data is pivotal for replication, especially in the realm of social sciences. Yet, data are often inaccessible due to proprietary restrictions, privacy concerns, or logistical constraints, making replication a challenge [@king1995replication]. This chapter explores the nuances of replication, exceptions to its norms, and the significance of synthetic data as a solution.

## The Replication Standard

Replicability in research ensures:

-   Credibility: Reinforces trust in empirical studies by allowing independent verification.
-   Continuity: Enables future research to build upon prior findings, promoting cumulative knowledge.
-   Visibility: Increases readership and citations, benefiting both individual researchers and the broader academic community.

For research to be replicable, adhering to the replication standard is essential. This standard requires researchers to provide all necessary information (data, code, and methodological details) so that third parties can independently reproduce the study's findings. While quantitative research often allows for clearer replication, qualitative studies pose challenges due to their depth, contextual nature, and reliance on subjective interpretation.

### Solutions for Empirical Replication

Several approaches help address replication challenges in empirical research:

1.  **Role of Individual Authors**
    -   Researchers must commit to transparency and provide well-documented data and code.
    -   Repositories such as the **Inter-University Consortium for Political and Social Research (ICPSR)** offer secure, long-term storage for replication datasets.
2.  **Creation of a Replication Data Set**
    -   A dedicated **replication dataset** should include original data, relevant supplementary data, and the exact procedures used for analysis.
    -   Metadata and documentation should be provided to ensure clarity.
3.  **Professional Data Archives**
    -   Organizations like **ICPSR, Dataverse, and Zenodo** facilitate open access to datasets while maintaining proper governance over sensitive information.
    -   These archives help address data accessibility and preservation issues.
4.  **Educational Implications**
    -   Teaching replication strengthens students' understanding of empirical methods and reproducibility.
    -   Many graduate programs now incorporate replication studies into coursework, emphasizing their importance in methodological rigor.

### Free Data Repositories

The choice among the repositories below matters less than the properties they
share, and it is worth being explicit about which properties make a deposit
count as replication material rather than merely a file on the internet. Three
are essential: a persistent identifier, so the citation still resolves after the
author changes institution, a stated licence, so a later reader knows what they
may do with the data, and immutable versioning, so the file cited in the paper
is the file the reader receives. A personal or departmental web page provides
none of the three. Beyond that, the practical split is between the general
repositories, which accept anything and are the right default, and the
subject-specific ones, which impose a metadata standard that makes a dataset
discoverable by people who were not looking for that particular paper.

1.  Zenodo: Hosted by CERN, it provides a place for researchers to deposit datasets. It's not subject-specific, so it caters to various disciplines.

2.  figshare: Allows researchers to upload, share, and cite their datasets.

3.  Dryad: Primarily for datasets associated with published articles in the biological and medical sciences.

4.  OpenICPSR: A public-facing version of the Inter-University Consortium for Political and Social Research (ICPSR) where researchers can deposit data without any cost.

5.  Harvard Dataverse: Hosted by Harvard University, this is an open-source repository software application dedicated to archiving, sharing, and citing research data.

6.  Mendeley Data: A multidisciplinary, free-to-use open access data repository where researchers can upload and share their datasets.

7.  Open Science Framework (OSF): Offers both a platform for conducting research and a place to deposit datasets.

8.  PubMed Central: Specific to life sciences, but it's an open repository for journal articles, preprints, and datasets.

9.  Registry of Research Data Repositories (re3data): While not a repository itself, it provides a global registry of research data repositories from various academic disciplines.

10. SocArXiv: An open archive for the social sciences.

11. EarthArXiv: A preprints archive for earth science.

12. Protein Data Bank (PDB): For 3D structures of large biological molecules.

13. Gene Expression Omnibus (GEO): A public functional genomics data repository.

14. The Language Archive (TLA): Dedicated to data on languages worldwide, especially endangered languages.

15. B2SHARE: A platform for storing and sharing research data sets in various disciplines, especially from European research projects.

### Exceptions to Replication

While the replication standard is fundamental to scientific integrity, certain constraints may prevent full adherence. Some common exceptions include:

1.  **Confidentiality**
    -   Some datasets contain highly sensitive information (e.g., medical records, personal financial data) that cannot be disclosed, even in a fragmented form.
    -   Anonymization techniques and data aggregation can sometimes mitigate these concerns, but privacy regulations (e.g., GDPR, HIPAA) impose strict limitations.
2.  **Proprietary Data**
    -   Datasets owned by corporations, governments, or third-party vendors often have restricted access due to intellectual property concerns.
    -   In many cases, researchers can share **summary statistics, derived variables, or synthetic versions** of the data while respecting proprietary restrictions.
3.  **Rights of First Publication**
    -   Some studies involve data embargoes, where researchers must delay public release until initial publications are completed.
    -   Despite embargoes, the essential data and methodology should eventually be accessible to ensure transparency.

### Replication Landscape

@brodeur2025comparing finds that while AI-assisted teams improve upon AI-led approaches, human-only teams remain the most effective at detecting major errors and ensuring reproducibility in quantitative social science research.

-   Human teams and AI-assisted teams achieved similar reproducibility success rates, both significantly outperforming AI-led teams.

-   Human-only teams were 57 percentage points more successful than AI-led teams (p \< 0.001).

-   Error detection: Human teams identified significantly more major errors than AI-assisted teams (0.7 more errors per team, p = 0.017) and AI-led teams (1.1 more errors per team, p \< 0.001).

-   AI-assisted teams detected 0.4 more errors per team than AI-led teams (p = 0.029) but still fewer than human teams.

-   Robustness checks: Both human and AI-assisted teams were significantly better than AI-led teams in proposing (25 percentage points, p = 0.017) and implementing (33 percentage points, p = 0.005) comprehensive robustness checks.

@huntington2025sources uses a three-stage many-analysts design to examine how researcher decisions influence variation in treatment effect estimates.

-   146 research teams completed the same causal inference task three times under increasingly standardized conditions:

    -   **Stage 1:** Few constraints (free-form analysis).
    -   **Stage 2:** Prescribed research design.
    -   **Stage 3:** Prescribed design plus pre-cleaned data.

-   **Key findings:**

    -   **Stage 1:** High variation in reported effects (IQR = 3.1 percentage points), with outliers.
    -   **Stage 2:** Even greater variation (IQR = 4.0), due to imperfect protocol adherence.
    -   **Stage 3:** Lowest variation (IQR = 2.4), suggesting data cleaning substantially reduces result heterogeneity.

-   **Sample size convergence:**

    -   IQR dropped from 295,187 (Stage 1) to 29,144 (Stage 2), and was effectively zero in Stage 3.

The result that matters is the ordering, and it is not the one the standardization
logic predicts. Prescribing the research design in Stage 2 made the spread of
reported effects *wider* rather than narrower, because teams applied the
prescribed design imperfectly and their deviations pulled in different
directions. Only Stage 3, which handed teams data that had already been
cleaned, reduced dispersion below the free-form baseline. The sample size
figures explain why: at Stage 1 the teams were not even analyzing the same
number of observations, with an interquartile range of nearly 300,000 rows,
and that gap closed to zero only once the cleaning was done centrally. The
results highlight the **critical role of data cleaning** in applied
microeconomics and suggest **new directions for replication research**. The
practical implication for the replication packages discussed above is that
sharing the analysis script is not enough. Two analysts running the same script
on the same raw file can still disagree, because the decisions that moved the
estimate most were made before the script began.

## Computational Environments {#sec-computational-environments}

There is a second reason the same script on the same file can give a different
answer, and it sits below the script rather than before it. An R analysis runs
on R itself, on a few dozen packages, on the system libraries those packages
link against, and on an operating system. Every one of those layers changes
over time, and a replication package that ships data and code but says nothing
about the layers underneath is a package that works on the author's machine in
the month it was deposited. @peng2011reproducible argued that reproducibility,
rerunning the original analysis on the original data, is the minimum standard
for a computational claim when independent replication is not feasible. That
standard turns out to be harder to meet than it sounds.

The best large-scale evidence comes from the Harvard Dataverse, one of the
repositories listed above. @trisovic2022large retrieved more than 2,000
replication datasets containing over 9,000 R files deposited between 2010 and
2020 and executed them in a clean environment. Seventy-four percent of the R
files failed to complete without error. Automatic cleaning of common coding
errors brought the failure rate down only to 56 percent. Those are files that
authors deposited specifically so that someone else could run them.
@hinsen2019dealing calls the underlying phenomenon software collapse: code does
not decay, but the stack it stands on moves, and eventually the code no longer
connects to anything. The longer the gap between deposit and rerun, the more of
the stack has moved.

### What Drifts, and How It Shows Up

The layers fail in different ways, and the difference matters for which tool
fixes which problem.

1.  R itself. Changes to base R are rare and announced, but they do change
    results. R 3.6.0 (2019) replaced the algorithm behind `sample()`, so every
    resampling procedure seeded before that release draws different indices
    after it. R 4.0.0 (2020) changed the default of `stringsAsFactors` from
    `TRUE` to `FALSE`, which silently alters any downstream code that relied
    on factor levels.
2.  Packages. A package update can change a default (a clustering adjustment,
    a convergence tolerance, the reference category), rename or remove a
    function, or fix a bug the original estimate depended on. This is the most
    common source of both outright failures and silent numerical drift.
3.  System libraries. Packages that compile code link against libraries outside
    R: BLAS and LAPACK for linear algebra, GDAL and PROJ for spatial work, a C++
    compiler and its standard library. Swapping the reference BLAS for an
    optimized one can change floating point results in the last digits, and an
    upgraded GDAL can refuse to build an old version of `sf` at all.
4.  The operating system. Mostly relevant through the previous layer, but also
    through locale (sort order of strings), file path conventions, and line
    endings.

The first failure is the most instructive because it produces no error. The
chunk below draws six numbers from the same seed under the sampler R used
before version 3.6.0 and the one it has used since. Current versions of R still
ship the old sampler for exactly this reason.


``` r
# The same seed under the pre-3.6.0 sampler ("Rounding") and the
# current one ("Rejection"). RNGkind() is restored on exit so later
# chunks are unaffected.
draw_under <- function(kind, n = 6) {
  old <- RNGkind()
  on.exit(RNGkind(old[1], old[2], old[3]))
  suppressWarnings(set.seed(2019, sample.kind = kind))
  sample(100, n)
}

rbind(
  "R 3.5.x and earlier" = draw_under("Rounding"),
  "R 3.6.0 and later"   = draw_under("Rejection")
)
#>                     [,1] [,2] [,3] [,4] [,5] [,6]
#> R 3.5.x and earlier   77   71   30   60    5   96
#> R 3.6.0 and later     25   42   69   17   61   76
```

The indices differ, so anything computed from them differs too. The next chunk
carries that through to a quantity a paper would actually report: a
nonparametric bootstrap of the slope in a regression of fuel economy on vehicle
weight, with the seed and the number of replications fixed and only the R
version (through its sampler) allowed to change.


``` r
boot_slope <- function(kind, B = 2000) {
  old <- RNGkind()
  on.exit(RNGkind(old[1], old[2], old[3]))
  suppressWarnings(set.seed(2019, sample.kind = kind))
  slopes <- replicate(B, {
    i <- sample(nrow(mtcars), replace = TRUE)
    coef(lm(mpg ~ wt, data = mtcars[i, ]))[["wt"]]
  })
  c(
    se       = sd(slopes),
    ci_lower = unname(quantile(slopes, 0.025)),
    ci_upper = unname(quantile(slopes, 0.975))
  )
}

boot_by_version <- rbind(
  "R 3.5.x and earlier" = boot_slope("Rounding"),
  "R 3.6.0 and later"   = boot_slope("Rejection")
)
round(boot_by_version, 4)
#>                         se ci_lower ci_upper
#> R 3.5.x and earlier 0.7021  -6.9569  -4.1085
#> R 3.6.0 and later   0.7114  -6.9585  -4.1337
```

The bootstrap standard error moves from
0.702 to
0.711 and the upper end of the
percentile interval from -4.11 to
-4.13. Neither number is wrong;
both are valid draws of a Monte Carlo procedure. The problem is what happens
when a referee, a replicator, or an opposing expert reruns the deposited script
and gets the second row when the paper printed the first. Without a record of
the environment, there is no way to tell a Monte Carlo difference from an error,
and the conversation that follows is about the author's competence rather than
the result. The difference here is small because the statistic is smooth; for a
permutation p-value near a threshold, a cross-validated tuning parameter, or a
random train and test split, the same mechanism can move a reported conclusion.

### Recording the Environment

The floor, which costs nothing and which every replication package should meet,
is a record of what the analysis ran on. It does not let anyone restore the
environment, but it turns a later discrepancy from a mystery into a diagnosis.


``` r
si <- sessionInfo()
attached <- names(si$otherPkgs)
or_unreported <- function(x) if (length(x) && nzchar(x)) basename(x) else "not reported"

manifest <- data.frame(
  component = c("R", "Platform", "Operating system", "BLAS library",
                "LAPACK version", "RNG (generator / normal / sample)",
                if (length(attached)) paste("Package", attached)),
  value = c(si$R.version$version.string, si$platform, si$running,
            or_unreported(si$BLAS), La_version(),
            paste(RNGkind(), collapse = " / "),
            vapply(attached, function(p) as.character(packageVersion(p)), ""))
)
knitr::kable(
  manifest,
  col.names = c("Component", "Value"),
  row.names = FALSE,
  caption = "Environment manifest for the session that rendered this chapter."
)
```



Table: (\#tab:env-manifest)Environment manifest for the session that rendered this chapter.

|Component                         |Value                                    |
|:---------------------------------|:----------------------------------------|
|R                                 |R version 4.4.3 (2025-02-28 ucrt)        |
|Platform                          |x86_64-w64-mingw32/x64                   |
|Operating system                  |Windows 11 x64 (build 26300)             |
|BLAS library                      |not reported                             |
|LAPACK version                    |3.12.0                                   |
|RNG (generator / normal / sample) |Mersenne-Twister / Inversion / Rejection |
|Package scales                    |1.4.0                                    |
|Package data.table                |1.18.6.1                                 |
|Package lubridate                 |1.9.4                                    |
|Package forcats                   |1.0.1                                    |
|Package stringr                   |1.5.2                                    |
|Package purrr                     |1.1.0                                    |
|Package readr                     |2.2.0                                    |
|Package tidyr                     |1.3.1                                    |
|Package tibble                    |3.3.1                                    |
|Package tidyverse                 |2.0.0                                    |
|Package ggplot2                   |4.0.0                                    |
|Package dplyr                     |1.1.4                                    |



In a real project the manifest goes into the replication package as a text file
written by the last line of the master script, for example
`writeLines(capture.output(sessionInfo()), "session_info.txt")`. Note what the
table cannot say: the versions of packages that were installed but loaded only
through `::`, the compiler, the GDAL build, and anything else outside R's own
view of itself.

### Four Ways to Pin an Environment

Pinning means making the environment restorable rather than merely described.
The tools differ mainly in how far down the stack they reach, and therefore in
which of the four drift sources above they close off.

Table: (\#tab:env-tools) What each approach pins. "Partly" means the layer is recorded or fixed at build time but can still drift on rebuild.

| Approach | R packages | R version | System libraries | Native on Windows | Typical failure years later |
|:---|:---|:---|:---|:---|:---|
| renv lockfile | Yes | Recorded, not installed | No | Yes | Old package versions no longer compile against new system libraries |
| Dated package snapshot | Yes, by date | No | No | Yes | Same as renv |
| Container image (Docker, rocker) | Yes | Yes | Partly | Through a Linux virtual machine | Image is lost or the Dockerfile rebuilds to something different |
| Nix through rix | Yes | Yes | Yes | Through WSL2 | A package was never built in the Nix collection |

#### Project Libraries with renv

`renv` [@ushey2025renv] gives each project its own package library and writes a
lockfile, `renv.lock`, recording the exact version and source of every package
the project uses. A collaborator or replicator who clones the project restores
those versions with one call.


``` r
# Once, at the start of the project: create a project library.
renv::init()

# Whenever the set of packages changes: record it.
renv::snapshot()

# On another machine, or years later: reinstall the recorded versions.
renv::restore()
```

The lockfile is plain JSON and belongs in the replication package. An abridged
example:

```json
{
  "R": {
    "Version": "4.4.3",
    "Repositories": [{ "Name": "CRAN", "URL": "https://cloud.r-project.org" }]
  },
  "Packages": {
    "fixest": {
      "Package": "fixest",
      "Version": "0.12.1",
      "Source": "Repository",
      "Repository": "CRAN"
    }
  }
}
```

renv is the right default for day-to-day work because it is light, it works on
every operating system, and it changes nothing about how the analyst writes
code. Its limits follow from the table. It records the R version but does not
install it, and it knows nothing about system libraries. Restoring a five-year-old
lockfile often means compiling five-year-old package sources against today's
compilers and libraries, which is where the restore fails. Dated snapshot
repositories, which serve CRAN as it stood on a given day, have the same
reach and the same limit; they are convenient when the analyst never wrote a
lockfile but knows roughly when the analysis was run.

#### Containers with Docker and rocker

A container image bundles an entire Linux user space: the operating system
libraries, R, and the packages, frozen at build time. @boettiger2015introduction
made the case for Docker in research, and the rocker project
[@boettiger2017introduction] maintains images with a fixed R version. A minimal
Dockerfile for an analysis looks like this:

```dockerfile
FROM rocker/r-ver:4.4.3
RUN install2.r --error --skipinstalled fixest modelsummary data.table
COPY . /project
WORKDIR /project
CMD ["Rscript", "run_all.R"]
```

The point that is most often missed is that the Dockerfile is a recipe, not the
environment. `install2.r` and `apt-get install` fetch whatever is current when
the image is built, so the same Dockerfile built two years apart can produce two
different environments. @nust2020ten collect the rules for writing Dockerfiles
that age well, and the most important is to pin every version explicitly. For
the base image that means its content digest
(`rocker/r-ver:4.4.3@sha256:...`) rather than a tag, which can be moved. The
other habit is to archive the built image itself alongside the code, since the
image, not the recipe, is the thing that was actually run. On shared clusters, where Docker's root daemon is usually not permitted,
the same image runs under Apptainer (formerly Singularity), which is the route
to containers in the high-performance computing setting of the next chapters
(Chapter \@ref(sec-hpc)).

#### Functional Package Management with Nix and rix

Nix takes a different approach to the whole problem. It treats every package
as the output of a pure function of its inputs: the source code, the compiler,
the build script, and every dependency, recursively down to the C library. The
build result is stored under a path that contains a hash of all of those
inputs, so two different builds can never overwrite each other, and pinning a
single revision of the Nix package collection (nixpkgs) fixes the entire
dependency graph at once, including R itself and every system library beneath
it [@dolstra2010nixos]. Guix applies the same model and has been used for the
same purpose on research clusters [@courtes2015reproducible].

Whether this delivers in practice is an empirical question, and it has been
measured. @malka2025does rebuilt 709,816 packages from historical snapshots of
nixpkgs sampled between 2017 and 2023. Over 99 percent could still be rebuilt
from source, and between 69 and 91 percent were bitwise identical to the
original build, with the rate rising over time. Rebuildability is the property a
replicator needs; bitwise identity is the stronger property that lets anyone
check that a published binary came from the stated source.

The barrier to Nix has been its own configuration language. The `rix` package
[@rodrigues2024rix] removes most of it by generating the Nix expression from an
R call. Asking for an environment by date returns R, CRAN packages, and
Bioconductor as they stood on that day:


``` r
library(rix)

rix(
  date         = "2024-12-14",   # valid dates: rix::available_dates()
  r_pkgs       = c("fixest", "modelsummary", "data.table"),
  system_pkgs  = NULL,
  git_pkgs     = NULL,
  ide          = "none",
  project_path = ".",
  overwrite    = TRUE
)
```

This writes a `default.nix` file, which is the environment definition and goes
into the replication package next to the code. The environment is then built
and entered from a terminal:

```bash
nix-build          # build everything default.nix describes
nix-shell --pure   # enter it, with nothing from the host visible
```

`rix::with_nix()` runs a single R function inside such an environment and
returns the result to the current session, which makes it possible to rerun an
old analysis under the R and package versions it was written for and compare
the two answers side by side. For a project that already has an renv lockfile,
`rix::renv2nix()` translates it into a Nix expression, matching the R version
and package versions approximately rather than exactly.

Three caveats keep Nix from being the universal answer. It runs natively on
Linux and macOS but needs WSL2 on Windows, which is why the Nix chunks in this
chapter are shown but not executed. Not every CRAN package builds in the Nix
collection, particularly ones with unusual system dependencies, and fixing one
that does not means learning some of the Nix language after all. And the
environment definition is only as durable as the package collection and binary
caches it points to, though unlike a lost container image, a missing binary can
be rebuilt from source.

### Reconstructing an Environment After the Fact

Everything above assumes the author pinned the environment. A replicator
working with someone else's deposit usually inherits no lockfile, no image, and
at best a date. `rang` [@chan2023rang] handles that case: given a list of
packages and a date, it resolves the versions that were current on that day
and generates a Docker-based description
that rebuilds the environment. Its authors report successful reconstructions
for R code as old as 2001. This is the right first move when a deposited script
fails on a current installation, before concluding that the original analysis
was wrong.

### Choosing

The choice depends on how long the result must survive and how adversarial the
person rerunning it will be.

-   For every project, write the session manifest and keep an renv lockfile
    from the first day. The cost is close to zero and it resolves most
    disputes that arise within a few years.
-   When the result must be reproduced exactly by someone with an incentive to
    find a discrepancy, which describes a journal's reproducibility check, a
    regulatory submission, and above all expert witness work where opposing
    counsel's expert reruns the analysis, pin the whole stack with a container
    image or a Nix expression and archive it with the deposit.
-   When the analysis has to survive a decade, prefer the approach whose
    definition can be rebuilt from source, which today means Nix or Guix, and
    keep a built container image as a second copy.

None of this replaces careful handling of seeds and random number streams in
parallel code, taken up in the high-performance computing chapter; a fully
pinned environment still produces irreproducible
output if workers share a stream. It removes one class of excuse, so that when
a rerun disagrees with the paper, the disagreement says something about the
analysis.

## Verifying a Rerun {#sec-verifying-rerun}

Pinning the environment makes a rerun possible. It does not say whether the
rerun agrees with the paper, or how a reader would know. Agreement has to be
defined before it can be checked: which files were deposited, which settings
were in force, which numbers count as the result, which differences are noise,
and how much of the result was decided by the seed. This section takes those
in turn. Each comes with a habit that costs a few lines of code at deposit and
saves a dispute later.

### Fingerprinting the Deposit

A cryptographic hash is a fingerprint of a file's bytes. SHA-256, the standard
choice, turns any file into 64 hexadecimal characters. Change one character of
the file and the fingerprint changes completely, and no one can usefully
construct two different files that share a fingerprint. That second property
is what makes a hash useful as evidence. Once the fingerprint of a replication
package is printed in a paper or a README, the author cannot later swap in a
corrected file without the swap showing, and a reader can confirm that the
files they downloaded are the files the paper was computed from. This is the
check behind the immutable versioning listed above as an essential property of
a repository, made available to anyone rather than left to the repository.

A deposit has many files, so the practical unit is a manifest: one line per
file, giving its hash and its path, followed by a single hash over the
manifest itself. The single hash names the whole deposit. If it changes, the
manifest says which file changed.


``` r
library(digest)

hash_file <- function(path) digest(path, algo = "sha256", file = TRUE)

# A toy deposit: one data file and one script
deposit <- file.path(tempdir(), "deposit")
dir.create(file.path(deposit, "data"), recursive = TRUE, showWarnings = FALSE)
dir.create(file.path(deposit, "code"), showWarnings = FALSE)
cars <- mtcars
write.csv(cars, file.path(deposit, "data", "cars.csv"))
writeLines(c("d <- read.csv('data/cars.csv')",
             "fit <- lm(mpg ~ wt, data = d)"),
           file.path(deposit, "code", "analysis.R"))

build_manifest <- function(root) {
  files <- list.files(root, recursive = TRUE, all.files = TRUE, no.. = TRUE)
  files <- sort(files, method = "radix")  # byte order, whatever the locale
  data.frame(path = files,
             sha256 = vapply(file.path(root, files), hash_file, character(1)),
             row.names = NULL)
}

# One hash over the manifest, in the same layout sha256sum writes
manifest_hash <- function(m) {
  digest(paste0(m$sha256, "  ", m$path, "\n", collapse = ""),
         algo = "sha256", serialize = FALSE)
}

before <- build_manifest(deposit)
transform(before, sha256 = paste0(substr(sha256, 1, 16), "..."))
#>              path              sha256
#> 1 code/analysis.R e0f17036194a34a7...
#> 2   data/cars.csv 1aab5ee22beaa433...
```

Now suppose one figure in the data is restated after the paper went out, the
kind of quiet correction that is invisible in a file listing.


``` r
cars["Mazda RX4", "mpg"] <- 21.1   # was 21.0
write.csv(cars, file.path(deposit, "data", "cars.csv"))
after <- build_manifest(deposit)

data.frame(
  path    = before$path,
  changed = before$sha256 != after$sha256
)
#>              path changed
#> 1 code/analysis.R   FALSE
#> 2   data/cars.csv    TRUE
c(deposit_before = substr(manifest_hash(before), 1, 16),
  deposit_after  = substr(manifest_hash(after), 1, 16))
#>     deposit_before      deposit_after 
#> "66494ef9aa7112c3" "8c0946a0d4b9e786"
```

The single hash moves, and the manifest points at the one file responsible.
Two details make the manifest itself reproducible. The paths are sorted in
byte order (`method = "radix"`) rather than in the order of the machine's
language settings, for a reason the next subsection makes concrete, and every
line is spelled the same way on every platform: hash, two spaces, path with
forward slashes. That layout is the one the standard command-line tools read,
so in a real project the last lines of the master script write it to a file,


``` r
m <- build_manifest(".")
m <- m[m$path != "MANIFEST.sha256", ]  # a manifest cannot list itself
writeLines(paste0(m$sha256, "  ", m$path), "MANIFEST.sha256")
manifest_hash(m)  # print this in the README and the paper
```

and a reader checks the downloaded package with `sha256sum -c MANIFEST.sha256`
on Linux or `shasum -a 256 -c MANIFEST.sha256` on macOS, or by rebuilding the
manifest in R and comparing. The same manifest, regenerated for each release of
a dataset, is a compact companion to the version diffs of Section
\@ref(sec-data-dictionaries): the diff says what changed in the content, and the
manifest says that something did.

### Freezing the Settings That Move Results

Some settings change results without changing a single line of code or a
single package version. They live in the operating system and the process,
and the session manifest above records only some of them.

The first is the number of threads. Floating-point addition is not
associative, so $(a + b) + c$ and $a + (b + c)$ can differ in the last bits
[@goldberg1991every]. A multithreaded linear algebra library, or a package that
splits a loop across cores, adds a long sum in pieces, one per thread, and then
adds the pieces. Change the number of threads and the pieces change, and so do
the trailing digits of the total [@demmel2015parallel]. The chunk below
simulates that by adding the same hundred thousand numbers in one, two, four,
and eight blocks.


``` r
set.seed(1)
x <- rnorm(1e5) * 10^runif(1e5, -6, 6)  # values spanning 12 orders of magnitude

# Add x in k blocks, as k threads would, then add the block totals
sum_in_blocks <- function(x, k) {
  block <- ceiling(seq_along(x) * k / length(x))
  partial <- vapply(split(x, block), function(b) Reduce(`+`, b), numeric(1))
  Reduce(`+`, partial)
}

threads <- c(1, 2, 4, 8)
totals <- vapply(threads, sum_in_blocks, numeric(1), x = x)
data.frame(
  threads,
  decimal      = sprintf("%.17g", totals),
  exact        = sprintf("%a", totals),
  same_as_one  = totals == totals[1]
)
#>   threads            decimal                 exact same_as_one
#> 1       1  40477148.12883687  0x1.34d0ee107dbap+25        TRUE
#> 2       2 40477148.128835917  0x1.34d0ee107db2p+25       FALSE
#> 3       4 40477148.128835902 0x1.34d0ee107db1ep+25       FALSE
#> 4       8 40477148.128836036  0x1.34d0ee107db3p+25       FALSE
```

The differences sit far below anything a paper would print, and R's own
`sum()` accumulates in extended precision, which hides most of them. They
matter in two places. An iterative estimator that stops when a change falls
below a tolerance can take a different number of steps, and a result that is
compared bit for bit, as the next subsection recommends, will not match. A run
that is meant to be checked exactly is therefore a single-threaded run. The
cost is speed, which is why the setting belongs to the final run that produces
the deposited numbers rather than to exploratory work. The high-performance
computing chapter makes the parallel point for random number streams
(Chapter \@ref(sec-hpc)): a published result must not depend on how many cores
produced it.

The second is collation, the rule that orders text. Under a language locale,
sorting ignores case at first and puts `apple` next to `Apple`. Under the `C`
locale it compares bytes, so every uppercase letter precedes every lowercase
one. This reaches estimates through `factor()`, which orders its levels by the
current collation, and the first level is the reference category of every
regression that uses the factor.


``` r
firms <- c("northwind", "Contoso", "acme")
in_locale <- levels(factor(firms))

old <- Sys.getlocale("LC_COLLATE")
invisible(Sys.setlocale("LC_COLLATE", "C"))
in_c <- levels(factor(firms))
invisible(Sys.setlocale("LC_COLLATE", old))

rbind(session_locale = in_locale, C = in_c)
#>                [,1]      [,2]      [,3]       
#> session_locale "acme"    "Contoso" "northwind"
#> C              "Contoso" "acme"    "northwind"
```



Under the session's locale the reference category is `acme`. Under the C locale it is `Contoso`, and every coefficient on that factor is now measured against a different firm.
Two analysts with the same code and data can therefore report different
coefficients without either being wrong, and the difference disappears the
moment someone sets the reference level explicitly with `relevel()`, which is
the better fix. Fixing the collation for the whole run is the backstop for the
places no one thought to check, such as a `sort()` that picks the first few
names or the row order of an exported table.

The third is the clock. Parsing a date-time without a time zone uses the
machine's time zone, so a timestamp near midnight lands on a different calendar
day in Boston and in Singapore, and a time that falls in the hour skipped by
daylight saving does not exist at all in some zones. Running the analysis in
Coordinated Universal Time (UTC) removes both problems.

Thread counts are read when the linear algebra library loads, which happens
when R starts, so they cannot be set from inside the script. The right place is
a project-level `.Renviron` file, which R reads at startup and which belongs in
the replication package:

```bash
# .Renviron in the project root
TZ=UTC
OMP_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1
MKL_NUM_THREADS=1
MKL_CBWR=COMPATIBLE
```

`MKL_CBWR` asks Intel's library to use the same code path on every processor
rather than the fastest one for the processor it finds. The remaining settings
go at the top of the master script, before any analysis runs:


``` r
invisible(Sys.setlocale("LC_COLLATE", "C"))
data.table::setDTthreads(1)        # packages with their own thread pools
fixest::setFixest_nthreads(1)
```

Pipelines that also call Python need `PYTHONHASHSEED` fixed as well, since
Python otherwise randomizes the order in which it iterates over sets.

### Recording Numbers Exactly

Once the settings are frozen, a rerun on the same environment should reproduce
every estimate to the last bit, and it is worth checking that it does. The
obstacle is the way numbers are usually saved. A table rounded to four decimals
cannot reveal a difference in the tenth, and even a full decimal printout is a
conversion that two programs can perform differently. The exact record is the
hexadecimal spelling of the stored binary value, which is what the `exact`
column above shows. It is written by `sprintf("%a", x)` in R, by
`float.hex()` in Python, and by the `%21x` format in Stata, and it reads back
to the identical number.


``` r
estimates <- c(slope = coef(lm(mpg ~ wt, data = mtcars))[["wt"]],
               total = totals[1])
saved <- data.frame(name = names(estimates), value = sprintf("%a", estimates))
saved
#>    name                 value
#> 1 slope -0x1.560bd27ecfb7cp+2
#> 2 total  0x1.34d0ee107dbap+25

restored <- setNames(as.numeric(saved$value), saved$name)
identical(restored, estimates)
#> [1] TRUE
```

A capture file of this kind, written next to the rounded tables, turns the
question "did the rerun reproduce the paper?" into a comparison with a yes or
no answer. When the rerun is on a different platform, exact agreement is not
the right standard, and `all.equal()` with a stated tolerance takes over. The
exact record still tells the reader which of the two cases they are in.

### Comparing Outputs Without the Noise

Figures and documents carry bytes that change on every run without carrying any
information: the creation date of a PDF, the name and version of the program
that wrote it, timestamps inside `.xlsx` and `.docx` files (which are zip
archives that record when each part was written), and lines in a log that
report elapsed time or memory. A hash comparison of two runs fails on these
alone. The chunk below draws the same plot twice, a second apart.


``` r
draw <- function(path) {
  pdf(path)
  plot(mpg ~ wt, data = mtcars)
  invisible(dev.off())
}
first  <- tempfile(fileext = ".pdf")
second <- tempfile(fileext = ".pdf")
draw(first)
Sys.sleep(1.1)  # long enough for the clock to reach the next second
draw(second)

# Overwrite the digits of each date stamp with zeros, then hash
normalized_hash <- function(path) {
  b <- readBin(path, "raw", file.size(path))
  for (tag in c("/CreationDate (D:", "/ModDate (D:")) {
    for (i in grepRaw(tag, b, fixed = TRUE, all = TRUE)) {
      start <- i + nchar(tag)
      b[start:(start + 13)] <- charToRaw("0")
    }
  }
  digest(b, algo = "sha256", serialize = FALSE)
}

c(bytes_identical      = hash_file(first) == hash_file(second),
  identical_after_norm = normalized_hash(first) == normalized_hash(second))
#>      bytes_identical identical_after_norm 
#>                FALSE                 TRUE
```

The two files differ only in their date stamps, and once those are blanked the
fingerprints agree. The general rule is to write down, before comparing, the
short list of fields that are stripped, and to strip nothing else, so that
normalization cannot hide a real difference. The better rule is to keep the
noise out in the first place. The software world's reproducible-builds effort
settled on an environment variable, `SOURCE_DATE_EPOCH`, that tells a
compliant tool which fixed date to stamp instead of the current one
[@lamb2022reproducible]. Not every tool honors it (R's own `pdf()` device
ignores it), so it complements normalization rather than replacing it. The
same reasoning explains the `header = FALSE` argument to stargazer in the
reporting chapter (Chapter \@ref(sec-reporting)), which removes a build-time
banner that would otherwise make two builds of one manuscript differ.

### How Much Did the Seed Decide?

Fixing the seed makes a randomized procedure repeatable. It does not make the
result independent of the seed, and the two are easy to confuse. A bootstrap
interval, a permutation p-value, a cross-validated tuning parameter, a random
train and test split, and a synthetic dataset are each one draw from a
distribution of possible answers, and the seed picks which one. The variability
of that draw is Monte Carlo error, and @koehler2009assessment argue that it
should be reported like any other source of uncertainty, rather than hidden
behind a fixed seed.

A direct way to report it is to run the whole analysis a second time under a
different seed and measure how far each estimate moves, in units of its
standard error. The function below produces four estimates of the effect of
weight on fuel economy: the least squares slope, which uses no random numbers,
the two ends of a percentile bootstrap interval, the slope estimated on one
random half of the data, as split-sample designs do, and the median of that
slope over many random halves.


``` r
run_analysis <- function(seed, B) {
  set.seed(seed)
  slope <- function(d) coef(lm(mpg ~ wt, data = d))[["wt"]]
  n <- nrow(mtcars)

  boot  <- replicate(B, slope(mtcars[sample(n, replace = TRUE), ]))
  one   <- slope(mtcars[sample(n, n / 2), ])
  many  <- replicate(B / 4, slope(mtcars[sample(n, n / 2), ]))

  data.frame(
    estimate = c("ols_slope", "boot_lower", "boot_upper",
                 "split_slope", "split_median"),
    value    = c(slope(mtcars), quantile(boot, c(0.025, 0.975)),
                 one, median(many)),
    row.names = NULL
  )
}
```

The comparison pairs estimates by name, not by position, and refuses to
proceed if a name repeats, since an ambiguous pair would silently be reported
as no movement at all. An estimate present under only one seed is listed as
unpaired rather than dropped.


``` r
seed_movement <- function(seeds, B, se) {
  a <- run_analysis(seeds[1], B)
  b <- run_analysis(seeds[2], B)
  stopifnot(!anyDuplicated(a$estimate), !anyDuplicated(b$estimate))
  m <- merge(a, b, by = "estimate", all = TRUE, sort = FALSE,
             suffixes = c("_seed1", "_seed2"))
  unpaired <- m$estimate[is.na(m$value_seed1) | is.na(m$value_seed2)]
  if (length(unpaired)) message("Unpaired: ", toString(unpaired))
  setNames(abs(m$value_seed2 - m$value_seed1) / se, m$estimate)
}

se_slope <- sqrt(vcov(lm(mpg ~ wt, data = mtcars))["wt", "wt"])
movement <- cbind(
  B_200  = seed_movement(c(2019, 2020), B = 200,  se = se_slope),
  B_2000 = seed_movement(c(2019, 2020), B = 2000, se = se_slope)
)
round(movement, 3)
#>              B_200 B_2000
#> ols_slope    0.000  0.000
#> boot_lower   0.125  0.061
#> boot_upper   0.518  0.023
#> split_slope  0.632  1.341
#> split_median 0.019  0.030
```



The table reads as a diagnosis. The least squares slope does not move, as it
should not. With 200 replications the upper bootstrap limit moves by
0.52 of a standard error, enough
to matter if the interval sits near zero, and with 2,000 by
0.02. Movement that shrinks as
the number of replications grows is the signal that more replications would
make the seed irrelevant, and the first column says 200 was too few. The single
random split moves by
0.63 standard errors with 200
replications and by
1.34 with 2,000, because it is
one draw however large `B` is. More computation does nothing for it. Only
repeating the split and aggregating does, as the median row shows, which is the
reason repeated sample splitting is standard in double machine learning
(Section \@ref(sec-dml-robustness)). A p-value computed by permutation behaves
like the bootstrap limits, with a Monte Carlo standard error of roughly
$\sqrt{p(1 - p)/B}$, which is worth computing whenever $p$ lands near a
threshold.

Reporting one number per estimate, the movement under a second seed, costs a
second run and answers in advance the question a referee would otherwise ask by
changing the seed and watching what happens. It complements the specification
curve of Section \@ref(sec-specification-curve-analysis), which varies the
analyst's choices, by varying the one choice the analyst did not really make.

### Fingerprints for Restricted Data

The exceptions to replication above include data that cannot be shared. A
deposit of restricted data can still publish the manifest, so that an approved
reader working in the secure facility can confirm that the files there are the
files the paper used. There is a catch. A hash cannot be reversed, but it can be
checked against a guess, and some restricted files are small enough to guess.
The treatment status of twelve named firms has only $2^{12} = 4096$ possible
values, and trying all of them takes a fraction of a second.


``` r
set.seed(7)
secret <- paste(sample(0:1, 12, replace = TRUE), collapse = "")
public_fingerprint <- digest(secret, algo = "sha256", serialize = FALSE)

# Anyone holding the public fingerprint can hash every possible file
candidates <- apply(expand.grid(rep(list(0:1), 12)), 1, paste, collapse = "")
candidate_hashes <- vapply(candidates, digest, character(1),
                           algo = "sha256", serialize = FALSE)
recovered <- candidates[candidate_hashes == public_fingerprint]
identical(unname(recovered), secret)
#> [1] TRUE
```

The published fingerprint has disclosed the file. The remedy is a keyed hash,
HMAC-SHA256 [@bellare1996keying], which mixes a secret key into the hash. The
key is 32 random bytes kept with the restricted data and released only to
approved readers. Without it, a guess cannot be checked, and with it, the
fingerprint verifies exactly as before. Including the file's path in the hashed
message gives every file its own fingerprint, so two restricted files with the
same contents do not reveal that they match.


``` r
# For illustration only. A real key comes from openssl::rand_bytes(32),
# never from a seeded generator.
key <- as.raw(sample(0:255, 32, replace = TRUE))
keyed <- function(path, contents) {
  hmac(key, paste0(path, "\n", contents), "sha256")
}
salted_fingerprint <- keyed("data/treatment.txt", secret)

c(guess_confirmed_without_key = any(candidate_hashes == salted_fingerprint),
  verified_with_key = keyed("data/treatment.txt", secret) == salted_fingerprint)
#> guess_confirmed_without_key           verified_with_key 
#>                       FALSE                        TRUE
```

The public manifest of a restricted deposit then lists keyed fingerprints for
the restricted files and ordinary ones for everything else. The paper can still
print a single hash for the whole deposit, and it still detects any change,
while confirming nothing about what the restricted files contain. When even
that is more than a data owner will allow, the remaining route is to share
something that is not the data at all.

## Synthetic Data

Synthetic data, which models real data while ensuring anonymity, is becoming an essential tool in research. By generating artificial datasets that retain key statistical properties of the original data, researchers can **preserve privacy, enhance data accessibility, and facilitate replication**. However, synthetic data also introduces complexities and should be used with caution.

### Benefits of Synthetic Data

The case for synthetic data rests on a single observation: most of what a
researcher needs from a dataset is its statistical structure, not the
particular people in it. If a generator reproduces that structure faithfully,
the analytical value of the data survives the substitution while the
disclosure risk does not. Three consequences follow, and they matter to
different constituencies.

1.  **Privacy Preservation**
    -   Protects sensitive or proprietary information while enabling research collaboration.
2.  **Data Fairness and Augmentation**
    -   Helps mitigate biases by generating more balanced datasets.
    -   Can supplement real data when sample sizes are limited.
3.  **Acceleration in Research**
    -   Allows for data sharing in environments where access to real data is restricted.
    -   Enables large-scale simulations without legal or ethical constraints.

The first benefit is defensive and the other two are productive, which is why
institutions and researchers tend to arrive at synthetic data from opposite
directions. A data steward adopts it to make a release legally possible at all.
An analyst adopts it because it removes a scheduling constraint: a synthetic
extract can be shared with a collaborator, a referee, or a student today,
rather than after a data use agreement clears. The augmentation case is the
weakest of the three and the most often oversold, because generating more rows
from a fitted model adds no information that was not already in the fit.

### Concerns and Limitations

Against those benefits sit three failure modes, and each one is a case where
the substitution above quietly stops holding.

1.  **Misconceptions About Privacy**
    -   Synthetic data does not guarantee absolute privacy: re-identification risks remain if it is too similar to the real dataset.
2.  **Challenges with Data Outliers**
    -   Rare but important data points may be poorly represented or excluded.
3.  **Risks of Solely Relying on Synthetic Data**
    -   Models trained exclusively on synthetic data may lack generalizability.
    -   Differences between real and synthetic distributions can introduce biases.

Read together, these describe one tension rather than three separate problems.
A generator that reproduces the source distribution closely enough to support
the analysis is, by construction, closer to reproducing individual records, and
a generator tuned away from the source to protect those records is further from
supporting the analysis. Utility and privacy trade against each other along a
single dial, and the honest reporting practice is to say where the dial was set
and to measure both quantities rather than assert one and hope for the other.
The outlier problem is the sharpest instance: the observations most likely to
be smoothed away by a generative model are the extreme ones, and in fraud
detection, credit risk, and clinical safety those are precisely the
observations the analysis exists to find. That is the practical reason
synthetic data works better as a supplement to a confidential analysis than as
a replacement for one, and it motivates the formal privacy guarantees taken up
in Chapter \@ref(sec-differential-privacy).

### Further Insights on Synthetic Data

Synthetic data acts as a bridge between model-centric and data-centric perspectives, making it a vital tool in modern research. An analogy can be drawn to viewing a replica of the Mona Lisa: the essence remains, but the original is securely stored.

For a deeper dive into synthetic data and its applications, refer to [@jordon2022synthetic].

### Generating Synthetic Data

When generating synthetic data, the approach depends on whether researchers have full access to the original dataset or are working under restricted conditions.

#### When You Have Access to the Original Dataset

If researchers can directly use the dataset, various techniques can be employed to generate synthetic data while preserving the statistical properties of the original:

-   **Statistical Approaches**
    -   **Parametric models (e.g., Gaussian Mixture Models)**
        -   Fit statistical distributions to real data and sample synthetic observations.
-   **Machine Learning-Based Methods**
    -   Variational Autoencoders (VAEs): Useful for structured, complex data representations.
    -   Generative Adversarial Networks (GANs): Effective for generating high-dimensional data (e.g., tabular, image, and text data).
    -   CTGAN (Conditional Tabular GAN): Specifically designed for structured, tabular datasets, addressing categorical and imbalanced data challenges.
-   **Differential Privacy Techniques**
    -   Noise Addition: Introduces controlled noise while maintaining the overall statistical structure.

#### When You Have a Restricted Dataset

In cases where **data cannot be exported** due to security, privacy, or proprietary constraints, researchers must rely on alternative strategies to generate synthetic data:

-   **Summarization and Approximation**
    -   Extract summary statistics (e.g., means, variances, correlations) to approximate the dataset's structure.
    -   If permitted, share aggregated or anonymized data instead of raw observations.
-   **Server-Based Computation**
    -   Conduct in-server analyses where raw data remains inaccessible, but synthetic outputs can be generated on the secure system.
-   **Synthetic Data Generation with Preserved Properties**
    -   Use models trained on the secure dataset to produce synthetic data without directly copying real observations.
    -   Ensure that key statistical relationships are maintained, even if individual values differ.

## Application

### Original Dataset

1.  Import libraries


``` r
library(copula)
library(moments)
library(PerformanceAnalytics)  # its skewness() and kurtosis() mask moments
library(ggplot2)
library(dplyr)
```

2.  Simulate a Complex, Nonlinear, Hierarchical Time Series

Suppose we have:

-   $G = 3$ groups (e.g., groups 1, 2, 3)

-   Each group has $N = 50$ units (e.g., individuals or devices)

-   Each unit is measured at $T = 20$ time points

We'll create four continuous variables, `X1` through `X4`, each influenced by:

-   A group-level random effect (different intercept by group)

-   A unit-level random effect (different intercept by unit)

-   Time (with some nonlinear relationships, e.g., sine, polynomial)

-   Nonlinear cross-relationships among X1 to X4

This gives us a total of $3 \times 50 \times 20=3000$ rows in the "original" dataset.


``` r
set.seed(123)  # For reproducibility

G <- 3    # Number of groups
N <- 50   # Units per group
Tt <- 20  # Time points per unit

# Create a data frame structure
df_list <- list()

for(g in 1:G) {
  
  # Group-level random intercept
  group_intercept <- rnorm(1, mean = 0, sd = 1)
  
  for(u in 1:N) {
    
    # Unit-level random intercept
    unit_intercept <- rnorm(1, mean = 0, sd = 0.5)
    
    # Simulate time points
    time_points <- 1:Tt
    
    # Create some base patterns
    X1_base <- group_intercept + unit_intercept + 
               sin(0.2 * time_points) +  # Nonlinear time pattern
               rnorm(Tt, mean = 0, sd = 0.2)
    
    # Introduce different relationships for X2, X3, X4
    # Some polynomial in time, plus dependence on X1
    X2_base <- (X1_base^2) + 0.5 * time_points + rnorm(Tt, 0, 0.3)
    X3_base <- 1 + group_intercept - 0.3 * X1_base + log(time_points+1) + 
               rnorm(Tt, mean = 0, sd = 0.2)
    X4_base <- exp(0.1 * X1_base) + 0.2 * (X2_base) - 0.5 * (X3_base) + 
               rnorm(Tt, mean = 0, sd = 0.5)
    
    df_temp <- data.frame(
      group = g,
      unit  = paste0("G", g, "_U", u),
      time  = time_points,
      X1    = X1_base,
      X2    = X2_base,
      X3    = X3_base,
      X4    = X4_base
    )
    
    df_list[[length(df_list) + 1]] <- df_temp
  }
}

df_original <- do.call(rbind, df_list)
row.names(df_original) <- NULL

# Inspect the first rows
head(df_original)
#>   group  unit time           X1        X2        X3         X4
#> 1     1 G1_U1    1 -0.165153398 0.2194743 0.9291383  0.3963423
#> 2     1 G1_U1    2 -0.272044371 0.8553408 2.0535411 -0.3918278
#> 3     1 G1_U1    3 -0.085064371 1.3197242 2.0929304 -0.3268864
#> 4     1 G1_U1    4  0.384804697 1.6420667 1.7088991  0.6649585
#> 5     1 G1_U1    5  0.258089835 2.8179465 2.0732799  0.7771992
#> 6     1 G1_U1    6  0.003462448 3.0460239 2.2910647  0.4905209
```

3.  Explore the Original Dataset

Let's do some **descriptive statistics** and look at the **correlations** among X1 to X4.\
Because we have repeated measures (time series) nested in units and groups, these correlations are "pooled" across all rows. This is a simplification, but it will let us demonstrate how to do a copula-based synthetic approach.

Figure \@ref(fig:synth-corr-original) is the reference against which the
synthetic replacement will be judged.


``` r
# Descriptive stats (overall)
summary(df_original[, c("X1", "X2", "X3", "X4")])
#>        X1                X2                 X3         
#>  Min.   :-4.8316   Min.   :-0.02119   Min.   :-0.7811  
#>  1st Qu.:-1.8272   1st Qu.: 4.47120   1st Qu.: 1.5865  
#>  Median :-0.3883   Median : 7.08316   Median : 2.4366  
#>  Mean   :-0.6520   Mean   : 7.76411   Mean   : 2.3832  
#>  3rd Qu.: 0.4869   3rd Qu.: 9.65271   3rd Qu.: 3.3120  
#>  Max.   : 2.5247   Max.   :33.30223   Max.   : 4.9642  
#>        X4         
#>  Min.   :-1.2191  
#>  1st Qu.: 0.5339  
#>  Median : 1.1073  
#>  Mean   : 1.3118  
#>  3rd Qu.: 1.8859  
#>  Max.   : 6.8820

# Skewness & Kurtosis
apply(df_original[, c("X1", "X2", "X3", "X4")], 2, skewness)
#>         X1         X2         X3         X4 
#> -0.3515255  1.3614289 -0.3142704  0.9435834
apply(df_original[, c("X1", "X2", "X3", "X4")], 2, kurtosis)
#>         X1         X2         X3         X4 
#> -0.7689287  2.6280956 -0.6086295  1.1138128

# Correlation matrix
(cor_mat <- cor(df_original[, c("X1", "X2", "X3", "X4")]))
#>            X1         X2         X3         X4
#> X1  1.0000000 -0.6865655  0.3948406 -0.7035793
#> X2 -0.6865655  1.0000000  0.1301602  0.7532715
#> X3  0.3948406  0.1301602  1.0000000 -0.3660620
#> X4 -0.7035793  0.7532715 -0.3660620  1.0000000

# Scatter plot matrix: histogram and density on the diagonal with the name
# above it, grey points with a black lowess trend below, correlations above
panel_hist <- function(x, ...) {
    usr <- par("usr")
    on.exit(par(usr = usr))
    h <- hist(x, breaks = "FD", plot = FALSE)
    d <- density(x)
    par(usr = c(usr[1:2], 0, 1.7 * max(h$density, d$y)))
    rect(head(h$breaks, -1), 0, h$breaks[-1], h$density,
         col = "grey85", border = "grey50")
    lines(d, lwd = 1.5)
}
panel_trend <- function(x, y, ...) {
    points(x, y, pch = 19, cex = 0.3, col = "grey70")
    lines(lowess(x, y), lwd = 2.5)
}
panel_cor <- function(x, y, ...) {
    usr <- par("usr")
    on.exit(par(usr = usr))
    par(usr = c(0, 1, 0, 1))
    r <- cor(x, y)
    text(0.5, 0.5, formatC(r, format = "f", digits = 2),
         cex = 1 + 1.5 * abs(r))
}
pairs_chart <- function(df) {
    pairs(df, gap = 0, diag.panel = panel_hist,
          lower.panel = panel_trend, upper.panel = panel_cor,
          label.pos = 0.87, cex.labels = 1.4, font.labels = 2)
}

pairs_chart(df_original[, c("X1", "X2", "X3", "X4")])
```

<div class="figure" style="text-align: center">
<img src="43-rep_synthetic_data_files/figure-html/synth-corr-original-1.png" alt="Scatter plot matrix of X1 to X4 with histograms on the diagonal, grey points and black trend lines below, and correlations above. X2 and X4 are right skewed. Correlations are minus 0.69 for X1 and X2, 0.39 for X1 and X3, minus 0.70 for X1 and X4, 0.13 for X2 and X3, 0.75 for X2 and X4, and minus 0.37 for X3 and X4. The X1 and X2 relationship is visibly curved." width="90%" />
<p class="caption">(\#fig:synth-corr-original)Pairwise scatter plots, histograms, and correlations for X1 to X4 in the original data.</p>
</div>

4.  Convert to Pseudo-Observations for Copula Fitting

Copulas need variables in $[0,1]$ space, so we use the **empirical CDF** ("probability integral transform") on each variable.

> **Important**: We have discrete variables like `group`, or ID-like columns such as `unit`. For the synthetic generation of group/unit/time, we have multiple strategies:
>
> 1.  **Model them as random**: e.g., re-sample `group`, `unit`, `time` from the original distribution.
>
> 2.  **Treat them as continuous** in a copula (not recommended for true IDs).
>
> 3.  **Do a hierarchical approach**: fit a separate copula for each group or each time slice (advanced).

For simplicity, we'll:

1.  Re-sample `group` and `time` from their original distributions (like "bootstrapping").

2.  Use a multivariate copula only for `X1` to `X4`.


``` r
# Extract the numeric columns we want to transform
original_data <- df_original[, c("X1","X2","X3","X4")]

# Convert each to uniform [0,1] by empirical CDF
u_data <- pobs(as.matrix(original_data))

# Check ranges (should be between 0 and 1)
apply(u_data, 2, range)
#>                X1           X2           X3           X4
#> [1,] 0.0003332223 0.0003332223 0.0003332223 0.0003332223
#> [2,] 0.9996667777 0.9996667777 0.9996667777 0.9996667777
```

5.  Fit a Copula Model

We'll fit a **Gaussian copula** (you could try **t-copula** or **vine copulas** for heavier tails or more complex dependencies). We use maximum likelihood estimation:


``` r
# Define an unstructured Gaussian copula
gaussCop <- normalCopula(dim = ncol(u_data), dispstr = "un")

# Fit to the pseudo-observations
fit_gauss <- fitCopula(gaussCop, data = u_data, method = "ml")

summary(fit_gauss)
#> Call: fitCopula(gaussCop, data = u_data, method = "ml")
#> Fit based on "maximum likelihood" and 3000 4-dimensional observations.
#> Normal copula, dim. d = 4 
#>       Estimate Std. Error
#> rho.1  -0.5746      0.010
#> rho.2   0.3024      0.014
#> rho.3  -0.5762      0.010
#> rho.4   0.2188      0.013
#> rho.5   0.6477      0.008
#> rho.6  -0.3562      0.012
#> The maximized loglikelihood is 2885 
#> Optimization converged
#> Number of loglikelihood evaluations:
#> function gradient 
#>       68       14
```

Check the estimated correlation matrix within the copula. This should reflect the dependency among X1 to X4 (though not time, group, or unit).

6.  Generate Synthetic Data

-   Synthetic X1 to X4
    1.  **Sample** from the fitted copula to get synthetic $[0,1]$ values.
    2.  **Invert** them via the original empirical distributions (quantiles).


``` r
n_synth <- nrow(df_original)  # same size as original

# Sample from the copula
u_synth <- rCopula(n_synth, fit_gauss@copula)

# Convert from [0,1] -> real scale by matching original distribution
synth_X <- data.frame(
    X1_synth = quantile(original_data$X1, probs = u_synth[, 1],
                        type = 8),
    X2_synth = quantile(original_data$X2, probs = u_synth[, 2],
                        type = 8),
    X3_synth = quantile(original_data$X3, probs = u_synth[, 3],
                        type = 8),
    X4_synth = quantile(original_data$X4, probs = u_synth[, 4],
                        type = 8)
)

head(synth_X)
#>                X1_synth X2_synth  X3_synth   X4_synth
#> 68.93791982%  0.2965446 3.488621 2.0876565  0.9336342
#> 40.75838264% -0.8903883 5.341148 3.4134562  0.4857101
#> 80.51755107%  0.6841892 2.536933 0.5329199  1.3494999
#> 29.87601496% -1.5123574 8.127288 0.4861639  3.2120501
#> 68.75449744%  0.2855353 3.219903 2.1439338 -0.3848253
#> 35.73763642% -1.1651872 5.717179 2.7372298  0.6252287
```

-   Synthetic Group, Unit, and Time

A simple approach is to:

-   **Re-sample "group"** with the same probabilities as the original distribution.

-   **Re-sample "unit"** within each group or treat it as purely random labels (depending on your needs).

-   **Re-sample "time"** from the original distribution or replicate the same time points.

Below, we do a simplistic approach: for each row, pick a random row from the original data to copy `group`, `unit`, and `time`. This preserves the real distribution of group/time pairs and the frequency of each unit. (But it does **not** preserve the original time-series ordering or autoregressive structure!)


``` r
indices <-
    sample(seq_len(nrow(df_original)),
           size = n_synth,
           replace = TRUE)
synth_meta <- df_original[indices, c("group", "unit", "time")]

# Combine the meta-info with the synthetic X's
df_synth <- cbind(synth_meta, synth_X)

head(df_synth)
#>      group   unit time   X1_synth X2_synth  X3_synth   X4_synth
#> 1029     2  G2_U2    9  0.2965446 3.488621 2.0876565  0.9336342
#> 2279     3 G3_U14   19 -0.8903883 5.341148 3.4134562  0.4857101
#> 1885     2 G2_U45    5  0.6841892 2.536933 0.5329199  1.3494999
#> 2251     3 G3_U13   11 -1.5123574 8.127288 0.4861639  3.2120501
#> 1160     2  G2_U8   20  0.2855353 3.219903 2.1439338 -0.3848253
#> 2222     3 G3_U12    2 -1.1651872 5.717179 2.7372298  0.6252287
```

If you **need** to preserve the exact time-ordering or real "per-unit" correlation across time, you'd need a more advanced approach (e.g., separate copula by unit or a hierarchical time-series model).

7.  Validate the Synthetic Data

-   Compare Descriptive Statistics


``` r
# Original
orig_means  <- colMeans(df_original[, c("X1", "X2", "X3", "X4")])
orig_sds    <- apply(df_original[, c("X1", "X2", "X3", "X4")], 2, sd)
orig_skew   <-
    apply(df_original[, c("X1", "X2", "X3", "X4")], 2, skewness)
orig_kurt   <-
    apply(df_original[, c("X1", "X2", "X3", "X4")], 2, kurtosis)

# Synthetic
synth_means <-
    colMeans(df_synth[, c("X1_synth", "X2_synth", "X3_synth", "X4_synth")])
synth_sds   <-
    apply(df_synth[, c("X1_synth", "X2_synth", "X3_synth", "X4_synth")], 2, sd)
synth_skew  <-
    apply(df_synth[, c("X1_synth", "X2_synth", "X3_synth", "X4_synth")], 2, skewness)
synth_kurt  <-
    apply(df_synth[, c("X1_synth", "X2_synth", "X3_synth", "X4_synth")], 2, kurtosis)

cat(
    "### Means ###\nOriginal:",
    round(orig_means, 3),
    "\nSynthetic:",
    round(synth_means, 3),
    "\n\n"
)
#> ### Means ###
#> Original: -0.652 7.764 2.383 1.312 
#> Synthetic: -0.642 7.741 2.372 1.287

cat(
    "### SDs ###\nOriginal:",
    round(orig_sds, 3),
    "\nSynthetic:",
    round(synth_sds, 3),
    "\n\n"
)
#> ### SDs ###
#> Original: 1.448 4.937 1.16 1.102 
#> Synthetic: 1.449 5.046 1.159 1.102

cat(
    "### Skewness ###\nOriginal:",
    round(orig_skew, 3),
    "\nSynthetic:",
    round(synth_skew, 3),
    "\n\n"
)
#> ### Skewness ###
#> Original: -0.352 1.361 -0.314 0.944 
#> Synthetic: -0.349 1.353 -0.317 1.017

cat(
    "### Kurtosis ###\nOriginal:",
    round(orig_kurt, 3),
    "\nSynthetic:",
    round(synth_kurt, 3),
    "\n\n"
)
#> ### Kurtosis ###
#> Original: -0.769 2.628 -0.609 1.114 
#> Synthetic: -0.744 2.465 -0.619 1.381
```

-   Compare Correlation Matrices


``` r
cat("Original correlation:\n")
#> Original correlation:
round(cor(df_original[, c("X1", "X2", "X3", "X4")]), 3)
#>        X1     X2     X3     X4
#> X1  1.000 -0.687  0.395 -0.704
#> X2 -0.687  1.000  0.130  0.753
#> X3  0.395  0.130  1.000 -0.366
#> X4 -0.704  0.753 -0.366  1.000

cat("\nSynthetic correlation:\n")
#> 
#> Synthetic correlation:
round(cor(df_synth[, c("X1_synth", "X2_synth", "X3_synth", "X4_synth")]), 3)
#>          X1_synth X2_synth X3_synth X4_synth
#> X1_synth    1.000   -0.562    0.288   -0.565
#> X2_synth   -0.562    1.000    0.195    0.636
#> X3_synth    0.288    0.195    1.000   -0.346
#> X4_synth   -0.565    0.636   -0.346    1.000
```

-   Visual Comparison of Distributions

Figure \@ref(fig:repsynth-orig-vs-synth-hist) overlays per-variable histograms for the four original and synthetic columns to provide a visual sanity check that the marginal shapes match.


``` r
op <- par(mfrow = c(2, 2), oma = c(2, 0, 0, 0))
vars <- c("X1", "X2", "X3", "X4")
for (i in seq_along(vars)) {
    hist(
        df_original[[vars[i]]],
        probability = TRUE,
        breaks = 30,
        main = vars[i],
        xlab = paste("Value of", vars[i]),
        col = "grey75",
        border = "grey30"
    )
    hist(
        df_synth[[paste0(vars[i], "_synth")]],
        probability = TRUE,
        breaks = 30,
        col = "black",
        border = "black",
        density = 18,
        angle = 45,
        add = TRUE
    )
}
# One shared legend in the outer bottom margin, clear of the bars
par(fig = c(0, 1, 0, 1), oma = c(0, 0, 0, 0), mar = c(0, 0, 0, 0),
    new = TRUE)
plot.new()
legend("bottom", legend = c("Original", "Synthetic"),
       fill = c("grey75", "black"), density = c(NA, 18),
       angle = c(0, 45), horiz = TRUE, bty = "n")
```

<div class="figure" style="text-align: center">
<img src="43-rep_synthetic_data_files/figure-html/repsynth-orig-vs-synth-hist-1.png" alt="Four density histograms, one each for X1 to X4, with the original data as solid grey bars and the synthetic data as hatched bars drawn on top. In every panel the two histograms nearly coincide, including the left skew of X1 and X3 and the long right tail of X2 and X4." width="90%" />
<p class="caption">(\#fig:repsynth-orig-vs-synth-hist)Per-variable overlaid histograms of the four original (solid fill) and synthetic (hatched) variables, used as a visual sanity check on marginal fidelity.</p>
</div>

``` r
par(op)

```

-   Correlation Plot for Synthetic Data

Figure \@ref(fig:synth-corr-synthetic) is the counterpart of Figure
\@ref(fig:synth-corr-original) for the synthetic file, and the comparison is
less flattering than the marginal check. The histograms on the diagonal match,
because each synthetic column is read off the empirical quantiles of the
original. The dependence does not match as well. Most correlations are weaker,
with X2 and X4 falling from 0.75 to 0.64 and X1 and X2 from minus 0.69 to minus
0.56, and the curved relationship between X1 and X2 becomes a straight decline.
A Gaussian copula stores all dependence in one correlation matrix on the normal
score scale, so it keeps the direction and rough strength of each monotone
association and discards the rest, including curvature and the clustering that
the group and unit effects create. Matching marginals is therefore no evidence
that the joint structure survived, and this is the comparison that shows it.


``` r
# Same names as the original, so the two figures read side by side
synth_plot <- df_synth[, c("X1_synth", "X2_synth", "X3_synth", "X4_synth")]
names(synth_plot) <- c("X1", "X2", "X3", "X4")
pairs_chart(synth_plot)
```

<div class="figure" style="text-align: center">
<img src="43-rep_synthetic_data_files/figure-html/synth-corr-synthetic-1.png" alt="Scatter plot matrix of the synthetic X1 to X4 with histograms on the diagonal, grey points and black trend lines below, and correlations above. The histograms keep the original shapes. Correlations are minus 0.56, 0.29, minus 0.56, 0.20, 0.64 and minus 0.35, mostly weaker than in the original, and the curved X1 and X2 relationship becomes a roughly straight decline." width="90%" />
<p class="caption">(\#fig:synth-corr-synthetic)Pairwise scatter plots, histograms, and correlations for the synthetic X1 to X4. The marginal shapes carry over, but most correlations are weaker than in the original and the curved X1 and X2 relationship becomes straight, because a Gaussian copula represents only monotone dependence.</p>
</div>

-   Indistinguishability: If the synthetic summary statistics (means, variances, skewness, kurtosis) and correlation structure match closely, the synthetic data is often "indistinguishable" from the original for many analytical purposes.

-   Hierarchical / Time-Series: True hierarchical time-series replication (i.e., preserving each unit's time autocorrelation and group structure) may require more advanced methods, such as:

    -   **Hierarchical copulas** or **vine copulas** over time slices.

    -   **Mixed-effects / random-effects** modeling (e.g., for group and unit) plus a copula for residuals.

    -   **Deep generative approaches** (e.g., TimeGAN) for strong temporal dynamics, currently more common in Python.

-   Categorical Variables: For strictly categorical variables (e.g., group, unit ID), you can:

    -   Fit separate copulas within each group.

    -   Convert categories to numeric in a naive way (not recommended for actual IDs) or use specialized **discrete copulas**.

-   Privacy Considerations: Even if data is synthetic, do check that it doesn't inadvertently leak private information (e.g., via memorizing outliers). Techniques like **differential privacy** or **post-hoc checks** might be required.

The four points describe a widening gap between what a Gaussian copula
guarantees and what a replication actually needs. The copula reproduces the
marginal distributions exactly and the monotone part of the dependence
approximately, and the first point holds only to that extent. Figure
\@ref(fig:synth-corr-synthetic) already shows the limit, since the linear
correlations shrink and the curvature is gone, so an analysis that turns on
either will not give the same answer on the synthetic file. The next two points
mark where the guarantee stops altogether. A copula fitted across all rows has
no representation of within-unit autocorrelation or of group structure, so a
panel model estimated on the synthetic data will recover roughly the
contemporaneous correlations and the wrong dynamics.
Categorical identifiers are outside the model altogether, because a rank
transform of an arbitrary label encodes an ordering that does not exist.

The last point is the one that survives all three of the others. Fidelity and
disclosure risk move together, so the closer a generator comes to satisfying
points one through three, the more of the original it has memorised, and the
more seriously the privacy check has to be taken. A useful discipline is to
decide in advance which statistics the synthetic file is meant to preserve,
state that in the replication package, and verify only those. It is more honest
than claiming indistinguishability in general, and it tells a reader precisely
which of their analyses the file can support.

### Restricted Dataset

1.  **Generate the "Original" Complex Dataset**

We'll simulate a hierarchical time-series with:

-   $G = 3$ groups

-   $N = 50$ units per group

-   $T = 20$ time points per unit

-   Nonlinear relationships between `X1`, `X2`, `X3`, `X4`.


``` r
# Step 1: Generate "df_original" (what the partner owns internally)
set.seed(123)  # For reproducibility

G <- 3    # Number of groups
N <- 50   # Units per group
Tt <- 20  # Time points per unit

df_list <- list()

for(g in 1:G) {
  
  # Group-level random intercept
  group_intercept <- rnorm(1, mean = 0, sd = 1)
  
  for(u in 1:N) {
    
    # Unit-level random intercept
    unit_intercept <- rnorm(1, mean = 0, sd = 0.5)
    
    # Simulate time points
    time_points <- 1:Tt
    
    # Create some base patterns (X1)
    X1_base <- group_intercept + unit_intercept + 
               sin(0.2 * time_points) +  # Nonlinear time pattern
               rnorm(Tt, mean = 0, sd = 0.2)
    
    # X2 depends on polynomial in time, plus dependence on X1
    X2_base <- (X1_base^2) + 0.5 * time_points + rnorm(Tt, 0, 0.3)
    
    # X3 depends on group intercept, negative correlation with X1, and log(time)
    X3_base <- 1 + group_intercept - 0.3 * X1_base + log(time_points + 1) + 
               rnorm(Tt, mean = 0, sd = 0.2)
    
    # X4 depends on X1, X2, X3 in a more complex, nonlinear form
    X4_base <- exp(0.1 * X1_base) + 0.2 * X2_base - 0.5 * X3_base + 
               rnorm(Tt, mean = 0, sd = 0.5)
    
    df_temp <- data.frame(
      group = g,
      unit  = paste0("G", g, "_U", u),
      time  = time_points,
      X1    = X1_base,
      X2    = X2_base,
      X3    = X3_base,
      X4    = X4_base
    )
    
    df_list[[length(df_list) + 1]] <- df_temp
  }
}

df_original <- do.call(rbind, df_list)
row.names(df_original) <- NULL

# Inspect the first rows (just for illustration)
head(df_original)
#>   group  unit time           X1        X2        X3         X4
#> 1     1 G1_U1    1 -0.165153398 0.2194743 0.9291383  0.3963423
#> 2     1 G1_U1    2 -0.272044371 0.8553408 2.0535411 -0.3918278
#> 3     1 G1_U1    3 -0.085064371 1.3197242 2.0929304 -0.3268864
#> 4     1 G1_U1    4  0.384804697 1.6420667 1.7088991  0.6649585
#> 5     1 G1_U1    5  0.258089835 2.8179465 2.0732799  0.7771992
#> 6     1 G1_U1    6  0.003462448 3.0460239 2.2910647  0.4905209
```

At this point, imagine `df_original` lives *only* on the partner's server and cannot be exported in its raw form.

2.  **Manually Collect Summary Statistics (Inside Secure Server)**

Within the secure environment, you would run commands to get:

-   Means, standard deviations for each variable

-   Correlation matrix

-   Group distribution info (how many groups, units, etc.)

-   Any other relevant stats (min, max, skewness, kurtosis, etc.) you might use

Below, we'll do that *directly* in code, but in reality you would just write these numbers down or save them in a doc, not export the raw data.


``` r
# Step 2: Summaries from "df_original" (pretend we can't take the actual df out)
library(dplyr)

# For demonstration, we'll compute them here:
stats_summary <- df_original %>%
  summarise(
    mean_X1 = mean(X1),
    mean_X2 = mean(X2),
    mean_X3 = mean(X3),
    mean_X4 = mean(X4),
    
    sd_X1 = sd(X1),
    sd_X2 = sd(X2),
    sd_X3 = sd(X3),
    sd_X4 = sd(X4)
  )

# Extract the correlation matrix among (X1, X2, X3, X4)
cor_matrix <- cor(df_original[, c("X1","X2","X3","X4")])

# Also note the group info
unique_groups <- unique(df_original$group)
group_sizes   <- table(df_original$group)
N_groups      <- length(unique_groups)
unit_example  <- length(unique(df_original$unit[df_original$group == 1]))
time_points   <- length(unique(df_original$time[df_original$group == 1 & df_original$unit == "G1_U1"]))

# Print them out as if we wrote them down
stats_summary
#>     mean_X1  mean_X2  mean_X3  mean_X4    sd_X1    sd_X2    sd_X3
#> 1 -0.651988 7.764111 2.383214 1.311789 1.448297 4.937284 1.160375
#>      sd_X4
#> 1 1.102264
cor_matrix
#>            X1         X2         X3         X4
#> X1  1.0000000 -0.6865655  0.3948406 -0.7035793
#> X2 -0.6865655  1.0000000  0.1301602  0.7532715
#> X3  0.3948406  0.1301602  1.0000000 -0.3660620
#> X4 -0.7035793  0.7532715 -0.3660620  1.0000000
group_sizes
#> 
#>    1    2    3 
#> 1000 1000 1000
N_groups
#> [1] 3
unit_example
#> [1] 50
time_points
#> [1] 20
```

**Example Output** (numbers will vary):

-   Means, SDs of each variable

-   4×4 correlation matrix

-   `group_sizes`: each group has 50×20 = 1000 rows

-   `N_groups`: 3

**Simulating What We "Take Out"**

Pretend these are the **only** data you're allowed to copy into your local machine:


``` r
# (Pretend these are typed or copy-pasted from the secure environment)

# Means and SDs:
means <- c(stats_summary$mean_X1, stats_summary$mean_X2, 
           stats_summary$mean_X3, stats_summary$mean_X4)
sds   <- c(stats_summary$sd_X1,   stats_summary$sd_X2,   
           stats_summary$sd_X3,   stats_summary$sd_X4)

# Correlation matrix:
R <- cor_matrix

# Hierarchical structure info:
G_outside   <- N_groups  # 3
N_outside   <- unit_example  # 50
Tt_outside  <- time_points   # 20

```

4.  **Reconstruct Covariance Matrix and Distribution (Outside)**

Outside, you now have:

-   A mean vector for `(X1, X2, X3, X4)`

-   Standard deviations for each

-   A correlation matrix $R$

-   Basic knowledge: 3 groups, 50 units each, 20 time points each (or however the real data is structured)

Build the covariance $\Sigma$ from the correlation matrix and SDs:


``` r
# Step 3: Covariance matrix = diag(SDs) %*% R %*% diag(SDs)
Sigma <- diag(sds) %*% R %*% diag(sds)
Sigma
#>            [,1]       [,2]       [,3]       [,4]
#> [1,]  2.0975651 -4.9093928  0.6635565 -1.1231984
#> [2,] -4.9093928 24.3767734  0.7457009  4.0994482
#> [3,]  0.6635565  0.7457009  1.3464702 -0.4682079
#> [4,] -1.1231984  4.0994482 -0.4682079  1.2149866
```

4.  **Generate a Synthetic Dataset Matching Those Stats**

We'll replicate the same **hierarchical shape**: 3 groups, 50 units, 20 time points. But we'll fill in `(X1, X2, X3, X4)` by sampling from **multivariate normal** with `(means, Sigma)`.

> In practice, you might want to add back random intercepts for groups or time trends if your manual stats include that. However, if all you have are overall means, SDs, and a correlation matrix, the simplest approach is to assume a single global distribution for X1 to X4.


``` r
library(MASS)

set.seed(999)  # Synthetic data seed (different from original)

df_synth <- data.frame()

for(g in 1:G_outside) {
  for(u in 1:N_outside) {
    for(t in 1:Tt_outside) {
      # Draw one sample from the 4D normal
      X_vector <- mvrnorm(n = 1, mu = means, Sigma = Sigma)
      
      df_temp <- data.frame(
        group = g,
        unit  = paste0("G", g, "_U", u),
        time  = t,
        X1    = X_vector[1],
        X2    = X_vector[2],
        X3    = X_vector[3],
        X4    = X_vector[4]
      )
      df_synth <- rbind(df_synth, df_temp)
    }
  }
}

# Check the first rows of the synthetic dataset
head(df_synth)
#>   group  unit time          X1        X2       X3        X4
#> 1     1 G1_U1    1  0.55555434  9.484499 3.729036 1.3156911
#> 2     1 G1_U1    2 -1.33012636  9.275848 3.202148 0.1467821
#> 3     1 G1_U1    3 -0.02332833 12.858857 3.425945 2.1621458
#> 4     1 G1_U1    4  0.84430687  3.253564 1.536901 0.5493251
#> 5     1 G1_U1    5  0.04440973  7.617650 1.552945 1.0185252
#> 6     1 G1_U1    6 -2.70087059 13.626038 1.959473 2.6224373
```

At this point, `df_synth` is a dataset that has the same shape (3 groups × 50 units × 20 time points = 3000 rows) and is drawn from the same approximate distribution (matching the partner's means, SDs, correlation matrix).

Alternatively, if the goal is to capture even skewness and kurtosis, it's a bit more complex.


``` r
# Load required libraries
library(MASS)   # For multivariate normal correlation structure
library(sn)     # For skewed normal distribution

# Step 1: Define Structure
num_groups <- 10   # Number of groups
num_timepoints <- 50  # Time series length per group
total_samples <- num_groups * num_timepoints  # Total data points

# Define statistical properties for each group
set.seed(123)  # For reproducibility

group_means <- rnorm(num_groups, mean=50, sd=10)  # Each group has a different mean
group_variances <- runif(num_groups, 50, 150)  # Random variance per group
group_skewness <- runif(num_groups, -1, 2)  # Skewness for each group
# group_kurtosis <- runif(num_groups, 3, 6)  # Excess kurtosis for each group

# Define AR(3) autocorrelation coefficients
phi <- c(0.5, 0.3, 0.2)  # AR(3) coefficients (must sum to < 1 for stationarity)
p <- length(phi)  # Order of the AR process

# Define correlation matrix for groups (cross-sectional correlation)
group_corr_matrix <- matrix(0.5, nrow=num_groups, ncol=num_groups)  # Moderate correlation
diag(group_corr_matrix) <- 1  # Set diagonal to 1 for perfect self-correlation

# Cholesky decomposition for group-level correlation
chol_decomp <- chol(group_corr_matrix)

# Step 2: Generate Hierarchical Time Series Data
data_list <- list()

for (g in 1:num_groups) {
    # Generate base time series (AR(p) process)
    ts_data <- numeric(num_timepoints)
    
    # Initialize first 'p' values randomly
    ts_data[1:p] <- rnorm(p, mean=group_means[g], sd=sqrt(group_variances[g]))  
    
    for (t in (p+1):num_timepoints) {
        # AR(p) process with multiple past values
        ts_data[t] <- sum(phi * ts_data[(t-p):(t-1)]) + 
            rnorm(1, mean=0, sd=sqrt(group_variances[g] * (1 - sum(phi^2))))
    }
    
    # Add skewness using skewed normal distribution
    ts_data <- rsn(num_timepoints, xi=mean(ts_data), omega=sd(ts_data), alpha=group_skewness[g])
    
    # Store data in list
    data_list[[g]] <- data.frame(
        Group = g,
        Time = 1:num_timepoints,
        Value = ts_data
    )
}

# Combine all group data into a single DataFrame
df <- do.call(rbind, data_list)

# Step 3: Apply Cross-Group Correlation
# Reshape the dataset for correlation application
wide_df <- reshape(df, idvar="Time", timevar="Group", direction="wide")

# Apply correlation across groups at each time step
for (t in 1:num_timepoints) {
    wide_df[t, -1] <- as.numeric(as.matrix(wide_df[t, -1]) %*% chol_decomp)
}

# Convert back to long format correctly
long_df <- reshape(wide_df, 
                   varying=colnames(wide_df)[-1],  # Select all group columns
                   v.names="Value", 
                   idvar="Time", 
                   timevar="Group", 
                   times=1:num_groups, 
                   direction="long")

# Ensure no unexpected columns
long_df <- long_df[, c("Time", "Group", "Value")]

# Display first few rows
head(long_df)
```

5.  **Evaluate & Compare**

In reality, you might do this comparison inside the partner's environment to confirm your synthetic data is a close match. For demonstration, we'll just compare directly here.


``` r
# Step 5: Evaluate

# A) Check Means & SDs
synth_means <- colMeans(df_synth[, c("X1","X2","X3","X4")])
synth_sds   <- apply(df_synth[, c("X1","X2","X3","X4")], 2, sd)

cat("Original (Collected) Means:\n", round(means, 3), "\n")
#> Original (Collected) Means:
#>  -0.652 7.764 2.383 1.312
cat("Synthetic Means:\n", round(synth_means, 3), "\n\n")
#> Synthetic Means:
#>  -0.627 7.882 2.441 1.315

cat("Original (Collected) SDs:\n", round(sds, 3), "\n")
#> Original (Collected) SDs:
#>  1.448 4.937 1.16 1.102
cat("Synthetic SDs:\n", round(synth_sds, 3), "\n\n")
#> Synthetic SDs:
#>  1.467 4.939 1.159 1.103

# B) Check Correlation
synth_cor <- cor(df_synth[, c("X1","X2","X3","X4")])
cat("Original (Collected) Correlation Matrix:\n")
#> Original (Collected) Correlation Matrix:
print(round(R, 3))
#>        X1     X2     X3     X4
#> X1  1.000 -0.687  0.395 -0.704
#> X2 -0.687  1.000  0.130  0.753
#> X3  0.395  0.130  1.000 -0.366
#> X4 -0.704  0.753 -0.366  1.000
cat("\nSynthetic Correlation Matrix:\n")
#> 
#> Synthetic Correlation Matrix:
print(round(synth_cor, 3))
#>        X1     X2     X3     X4
#> X1  1.000 -0.693  0.402 -0.704
#> X2 -0.693  1.000  0.114  0.756
#> X3  0.402  0.114  1.000 -0.376
#> X4 -0.704  0.756 -0.376  1.000
```

You should see that the synthetic dataset's means, SDs, and correlation matrix are **very close** to the manually collected values from `df_original`. Those three sets of numbers are all the generator was given, and Figure \@ref(fig:repsynth-marginal-hists) shows what it could not know. A multivariate normal is symmetric, so every synthetic marginal is bell shaped. The right skew of the collected X2 and X4 disappears, and about 5 percent of the synthetic X2 values are negative, down to about minus 8, although the collected X2 is essentially never below zero. Matching the first two moments is not matching the distribution, and a variable that is skewed or bounded needs a transformation or a skewed generator such as the skew normal sketch above. Figure \@ref(fig:repsynth-pairwise-chart) checks the joint structure the marginals cannot show.


``` r
# Histograms of each synthetic variable
par(mfrow = c(2, 2))
for (v in c("X1", "X2", "X3", "X4")) {
    hist(df_synth[[v]], breaks = 30, col = "lightblue",
         main = v, xlab = paste("Synthetic", v))
}
```

<div class="figure" style="text-align: center">
<img src="43-rep_synthetic_data_files/figure-html/repsynth-marginal-hists-1.png" alt="Four frequency histograms of the synthetic X1, X2, X3 and X4. All four are roughly symmetric and bell shaped, centred near minus 0.5, 8, 2.5 and 1.5, and X2 reaches down to about minus 8." width="90%" />
<p class="caption">(\#fig:repsynth-marginal-hists)Marginal distributions of the four synthetic variables drawn from a multivariate normal with the collected means, standard deviations and correlations. Every panel is symmetric, so the right skew of the collected X2 and X4 is lost, and synthetic X2 takes negative values that the collected X2 essentially never does.</p>
</div>


``` r
# Pairwise scatter plots, with the helper defined for the copula example
pairs_chart(df_synth[, c("X1", "X2", "X3", "X4")])
```

<div class="figure" style="text-align: center">
<img src="43-rep_synthetic_data_files/figure-html/repsynth-pairwise-chart-1.png" alt="Scatter plot matrix of the synthetic X1 to X4 with bell shaped histograms on the diagonal, grey points and straight black trend lines below, and correlations above. The correlations are minus 0.69, 0.40, minus 0.70, 0.11, 0.76 and minus 0.38, close to those of the original data, while every scatter is an elliptical cloud with no curvature." width="90%" />
<p class="caption">(\#fig:repsynth-pairwise-chart)Pairwise scatterplots, marginal histograms, and correlations for the synthetic data. Matching marginals are not enough on their own, so this is the panel that shows whether the dependence structure survived as well.</p>
</div>

### Synthpop

The easiest way to create synthetic data is to use the `synthpop` package.


``` r
library(synthpop)
library(tidyverse)
library(performance)

# library(effectsize)
# library(see)
# library(patchwork)
# library(knitr)
# library(kableExtra)

head(iris)
#>   Sepal.Length Sepal.Width Petal.Length Petal.Width Species
#> 1          5.1         3.5          1.4         0.2  setosa
#> 2          4.9         3.0          1.4         0.2  setosa
#> 3          4.7         3.2          1.3         0.2  setosa
#> 4          4.6         3.1          1.5         0.2  setosa
#> 5          5.0         3.6          1.4         0.2  setosa
#> 6          5.4         3.9          1.7         0.4  setosa

synthpop::codebook.syn(iris)
#> $tab
#>       variable   class nmiss perctmiss ndistinct
#> 1 Sepal.Length numeric     0         0        35
#> 2  Sepal.Width numeric     0         0        23
#> 3 Petal.Length numeric     0         0        43
#> 4  Petal.Width numeric     0         0        22
#> 5      Species  factor     0         0         3
#>                             details
#> 1                  Range: 4.3 - 7.9
#> 2                    Range: 2 - 4.4
#> 3                    Range: 1 - 6.9
#> 4                  Range: 0.1 - 2.5
#> 5 'setosa' 'versicolor' 'virginica'
#> 
#> $labs
#> NULL

syn_df <- syn(iris, seed = 3)
#> 
#> Synthesis
#> -----------
#>  Sepal.Length Sepal.Width Petal.Length Petal.Width Species

# check for replicated uniques
replicated.uniques(syn_df, iris)
#> Uniques and replicated uniques for  1  synthesised data set(s)
#> 
#>  from keys:  Sepal.Length Sepal.Width Petal.Length Petal.Width Species 
#> 
#>                               Number from total     %
#> Original                         148        150 98.67
#> Synthetic                        137        150 91.33
#> Synthetic uniques in original     17        150 11.33
#> Replicated uniques                17        150 11.33
#> To view possible exclusions from synthesised data set(s) check components
#>   synU.rm (suggested for low-fidelity synthesis) or  repU.rm (for high fidelity)

# remove replicated uniques and adds a FAKE_DATA label 
# (in case a person can see his or own data in 
# the replicated data by chance)

syn_df_sdc <- sdc(syn_df, iris, 
                  label = "FAKE_DATA",
                  rm.replicated.uniques = T)
#> no. of replicated uniques removed: 17
```

Figures \@ref(fig:synth-pairs-original) and \@ref(fig:synth-pairs-synthetic)
put the two files side by side across every pair of variables, which is a
stricter test than comparing marginals one at a time.


``` r
# Plain correlations without significance stars, and slanted tick labels
# so the species names do not run together
pairs_upper <- list(continuous = GGally::wrap("cor", stars = FALSE))
pairs_theme <- theme(axis.text.x = element_text(angle = 35, hjust = 1))
iris |>
    GGally::ggpairs(upper = pairs_upper) + pairs_theme
```

<div class="figure" style="text-align: center">
<img src="43-rep_synthetic_data_files/figure-html/synth-pairs-original-1.png" alt="Scatter plot matrix of the iris variables Sepal.Length, Sepal.Width, Petal.Length, Petal.Width and Species, with density curves on the diagonal, correlations above, box plots by species on the right, and histograms by species along the bottom. Petal.Length and Petal.Width are bimodal and correlate 0.963. Setosa separates clearly on the petal measures. The three species counts are equal." width="90%" />
<p class="caption">(\#fig:synth-pairs-original)Pairwise relationships in the original iris data. Setosa separates cleanly from the other two species on the petal measures, and petal length and width are very strongly correlated.</p>
</div>


``` r
syn_df$syn |>
    GGally::ggpairs(upper = pairs_upper) + pairs_theme
```

<div class="figure" style="text-align: center">
<img src="43-rep_synthetic_data_files/figure-html/synth-pairs-synthetic-1.png" alt="Scatter plot matrix of the synthetic iris file laid out like the original, with density curves, correlations, box plots and histograms by species. The bimodal petal distributions, the setosa separation and the correlations, such as 0.967 for Petal.Length and Petal.Width, are close to the original. The species counts are no longer equal, with more setosa and fewer versicolor." width="90%" />
<p class="caption">(\#fig:synth-pairs-synthetic)The same pairwise view of the synthetic file produced by synthpop, for comparison with the original.</p>
</div>


``` r
lm_ori <- lm(Sepal.Length ~ Sepal.Width + Petal.Length , data = iris)
# performance::check_model(lm_ori)
summary(lm_ori)
#> 
#> Call:
#> lm(formula = Sepal.Length ~ Sepal.Width + Petal.Length, data = iris)
#> 
#> Residuals:
#>      Min       1Q   Median       3Q      Max 
#> -0.96159 -0.23489  0.00077  0.21453  0.78557 
#> 
#> Coefficients:
#>              Estimate Std. Error t value Pr(>|t|)    
#> (Intercept)   2.24914    0.24797    9.07 7.04e-16 ***
#> Sepal.Width   0.59552    0.06933    8.59 1.16e-14 ***
#> Petal.Length  0.47192    0.01712   27.57  < 2e-16 ***
#> ---
#> Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
#> 
#> Residual standard error: 0.3333 on 147 degrees of freedom
#> Multiple R-squared:  0.8402,	Adjusted R-squared:  0.838 
#> F-statistic: 386.4 on 2 and 147 DF,  p-value: < 2.2e-16

lm_syn <- lm(Sepal.Length ~ Sepal.Width + Petal.Length , data = syn_df$syn)
# performance::check_model(lm_syn)
summary(lm_syn)
#> 
#> Call:
#> lm(formula = Sepal.Length ~ Sepal.Width + Petal.Length, data = syn_df$syn)
#> 
#> Residuals:
#>      Min       1Q   Median       3Q      Max 
#> -0.79165 -0.22790 -0.01448  0.15893  1.13360 
#> 
#> Coefficients:
#>              Estimate Std. Error t value Pr(>|t|)    
#> (Intercept)   2.96449    0.24538  12.081  < 2e-16 ***
#> Sepal.Width   0.39214    0.06816   5.754  4.9e-08 ***
#> Petal.Length  0.45267    0.01743  25.974  < 2e-16 ***
#> ---
#> Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
#> 
#> Residual standard error: 0.3658 on 147 degrees of freedom
#> Multiple R-squared:  0.8246,	Adjusted R-squared:  0.8222 
#> F-statistic: 345.6 on 2 and 147 DF,  p-value: < 2.2e-16
```

Open data can be assessed for its utility in two distinct ways:

1.  General Utility: This refers to the broad resemblances within the dataset, allowing for preliminary data exploration.

2.  Specific Utility: This focuses on the comparability of models derived from synthetic and original datasets, emphasizing analytical reproducibility.

For General utility


``` r
compare(syn_df, iris)
```

Specific utility compares the analysis a user would actually run, here a regression of Sepal.Length on Sepal.Width and Petal.Length. Figure \@ref(fig:synth-zvalues-compare) sets the z value of each coefficient from the synthetic fit beside the z value from the original data, so a reader can see whether the synthetic file leads to the same conclusion.


``` r
# just like regular lm, but for synthetic data
lm_syn <- lm.synds(Sepal.Length ~ Sepal.Width + Petal.Length , data = syn_df)
compare(lm_syn, iris)
#> 
#> Call used to fit models to the data:
#> lm.synds(formula = Sepal.Length ~ Sepal.Width + Petal.Length, 
#>     data = syn_df)
#> 
#> Differences between results based on synthetic and observed data:
#>              Synthetic  Observed        Diff Std. coef diff CI overlap
#> (Intercept)  2.9644900 2.2491402  0.71534988       2.884829  0.2640608
#> Sepal.Width  0.3921429 0.5955247 -0.20338187      -2.933611  0.2516161
#> Petal.Length 0.4526695 0.4719200 -0.01925058      -1.124602  0.7131064
#> 
#> Measures for one synthesis and 3 coefficients
#> Mean confidence interval overlap:  0.4095944
#> Mean absolute std. coef diff:  2.314347
#> 
#> Mahalanobis distance ratio for lack-of-fit (target 1.0): 3.08
#> Lack-of-fit test: 9.23442; p-value 0.0263 for test that synthesis model is
#> compatible with a chi-squared test with 3 degrees of freedom.
#> 
#> Confidence interval plot:
```

<div class="figure" style="text-align: center">
<img src="43-rep_synthetic_data_files/figure-html/synth-zvalues-compare-1.png" alt="Dot plot of z values with interval bars for the coefficients Sepal.Width and Petal.Length in a regression of Sepal.Length, comparing the synthetic fit (triangles) with the observed fit (circles), against a dashed reference line at zero. Both fits give large positive z values. For Petal.Length they are near 27 and overlap, and for Sepal.Width the synthetic value is lower, about 6 against 9." width="90%" />
<p class="caption">(\#fig:synth-zvalues-compare)Z values with interval bars for the Sepal.Width and Petal.Length coefficients in a regression of Sepal.Length, fitted to the synthpop file and to the observed iris data. Both coefficients keep their sign and remain clearly significant, but the synthetic Sepal.Width effect is weaker and its interval overlaps the observed one only partly.</p>
</div>

``` r

# summary(lm_syn)
```

You basically want your lack-of-fit test to be non-significant.

## Looking Ahead

Synthetic data answers the sharing problem by substituting a file that behaves
like the original. That is a practical answer rather than a guaranteed one, and
the guarantee is exactly what is missing: nothing in the construction bounds how
much a determined reader could learn about a real record. The next chapter takes
up the formal treatment of that question, which gives up on sanitizing the
dataset and makes a promise about the algorithm instead.
