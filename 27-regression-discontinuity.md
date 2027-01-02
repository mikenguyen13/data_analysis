# Regression Discontinuity {#sec-regression-discontinuity}

::: {.chapter-abstract}
**Abstract.** When treatment depends on whether a score crosses a known cutoff, units just above and just below the cutoff can be compared almost as if they had been randomly assigned. This chapter develops the regression discontinuity design from that idea. It covers sharp and fuzzy designs, identification under continuity and under local randomization, and estimation by parametric and local polynomial regression, with attention to bandwidth choice and to mistaking curvature for a jump. Specification checks include covariate balance, tests for manipulation of the score, placebo cutoffs and bounds that remain valid when some units manipulate. Extensions cover the regression kink design, multiple cutoffs and multiple scores, geographic boundaries and border pairs, free discontinuity regression, in which the location of the jumps is unknown, and settings with several doses of treatment. Simulations and applications in marketing, education and occupational licensing show the design at work in R. The chapter closes with guidance on external validity and on when the design succeeds or fails.

**Keywords:** Regression discontinuity, Local polynomial regression, Bandwidth selection, Manipulation testing, Regression kink design, Border discontinuity
:::

Causal inference often requires creativity when randomized experiments are impractical, unethical, or too costly. In such situations, researchers turn to quasi-experimental designs that mimic the structure of randomized experiments under certain assumptions. One of the most compelling and rigorous among these is the **Regression Discontinuity (RD) design**, a method that turns a seemingly arbitrary policy rule into an opportunity for causal estimation.

Imagine a policy in which financial aid is awarded only to students whose family income falls below a certain threshold, or a marketing campaign targeted solely at customers with a credit score above a specified value. These cutoffs create a situation where treatment assignment hinges on a single continuous variable (e.g., income or credit score) crossing a fixed boundary. This boundary, or **cutoff**, introduces a discrete change in treatment probability based on a smooth, underlying score. That is the central insight behind RD: when individuals just above and just below the threshold are otherwise similar, comparing their outcomes offers a window into [local average treatment effects](#sec-local-average-treatment-effects).

The RD design exploits this structure by focusing on the "edge" (the region near the cutoff) where treatment assignment changes abruptly. While units far from the threshold may differ systematically, those close to it are assumed to be comparable, as if randomly assigned to treatment or control. This gives RD a compelling advantage: under relatively mild assumptions, it can deliver **credible causal estimates**, particularly in situations where [randomized controlled trials](#sec-experimental-design) (RCTs) are infeasible.

Originally introduced by @thistlethwaite1960 in their evaluation of merit-based scholarships and their impact on academic outcomes, RD has since evolved into a widely used econometric tool across fields such as education, healthcare, marketing, political science, and finance. Its theoretical foundation was significantly refined and extended in modern work by @imbens2008regression and @lee2010regression, who formalized its assumptions and estimation strategies.

RD designs come in two primary flavors:

-   [**Sharp RD**](#sec-sharp-regression-discontinuity-design), where the treatment assignment is perfectly determined by whether the running variable exceeds the cutoff.

-   [**Fuzzy RD**](#sec-fuzzy-regression-discontinuity-design), where the probability of treatment changes discontinuously at the cutoff but is not deterministically assigned.

In either case, the defining characteristic is the **discontinuity in the treatment assignment rule** based on a continuous score, often referred to as the **running variable**, **forcing variable**, or **assignment variable**.

Regression Discontinuity offers a powerful yet intuitive approach to causal inference, particularly when treatment assignment rules are rigid and known. In the sections that follow, we will develop the formal framework of RD designs, examine the key assumptions that underlie their validity, and apply the method to real-world business and policy problems.

------------------------------------------------------------------------

## Conceptual Framework

To truly appreciate the logic of RD designs, one must think like an experimentalist, but with observational data. RD transforms a deterministic rule (e.g., a policy cutoff) into an opportunity for **quasi-random assignment**. It is, in essence, a **localized experiment** conducted at the threshold of a continuous running variable.

At the heart of the RD framework is a deceptively simple idea: individuals just above and just below the cutoff are virtually identical in all respects, except for the treatment status induced by their position relative to the threshold. This intuition enables RD designs to estimate causal effects **with high internal validity**, even in the absence of random assignment.

RD's strength lies in its focus on a **narrow window** around the cutoff, often called the **bandwidth**, where the [assumption of exchangeability](#sec-conditional-ignorability-assumption) is most plausible. Within this narrow range, the assignment mechanism approximates a randomized experiment.

-   [Internal Validity](#sec-internal-validity): Extremely strong near the cutoff. The closer the observations are to the threshold, the more credible the assumption that they are otherwise comparable.
-   [External Validity](#sec-external-validity): More limited. Estimates are local to the cutoff and may not generalize to units far from the threshold. This tradeoff between precision and generalizability is a defining characteristic of RD.

One of the most compelling validations of RD comes from empirical comparisons with randomized controlled trials (RCTs). Evidence from studies such as @chaplin2018internal and @gleason2018rd suggests that RD and RCTs often yield **remarkably similar treatment effect estimates**, underscoring RD's credibility when its assumptions are met. While RD is not a substitute for randomization, it can come surprisingly close in practice.

RD is not an island; it shares conceptual and methodological links with several other causal inference frameworks. Understanding these connections helps clarify when RD is appropriate and how it complements alternative approaches.

-   [Randomized Experiment](#sec-the-gold-standard-randomized-controlled-trials): RD can be seen as a **local randomization design** (treatment is "as-if" randomly assigned near the cutoff).
-   [Instrumental Variables](#sec-instrumental-variables): RD can be framed as a special case of a structural IV model [@angrist1999using], where the running variable induces exogenous variation in treatment at the threshold.
-   [Matching Methods](#sec-matching-methods): RD resembles a highly targeted form of matching (matching units just above and below a single threshold) [@heckman1999economics].
-   [Interrupted Time Series](#sec-interrupted-time-series) (ITS): RD outperforms ITS when the running variable is finely measured and continuous. However, in settings with highly discrete or temporally aggregated data (e.g., quarterly revenues or annual crime rates), ITS may be more suitable. Still, when the data are dense or effectively continuous, RD offers a more precise and defensible design.

------------------------------------------------------------------------

## Types of Regression Discontinuity Designs

RD is not a one-size-fits-all approach. While the classic setup involves a binary treatment determined by a threshold-crossing rule, numerous extensions and variants exist, each tailored to different research contexts. Understanding these variations is essential for choosing the appropriate design and interpreting results correctly.

The starting point for organizing these variants is the assignment rule itself. Sharp designs treat the cutoff as deterministic; fuzzy designs allow imperfect compliance; kink designs shift attention from a jump in the level of treatment to a change in its slope; and time-based designs reinterpret the running variable as a calendar date. The four canonical types below trace this progression from the simplest sharp rule to settings where the threshold is temporal rather than scalar. As the rule weakens, the burden on assumptions grows: sharp RD demands only continuity of potential outcomes, while fuzzy and time-based variants layer on instrument relevance, monotonicity, and (in RDiT) careful trend modeling.

1.  [Sharp RD](#sec-sharp-regression-discontinuity-design): The simplest and most intuitive form of RD:
    -   Definition: Treatment assignment jumps **deterministically** from 0 to 1 at the cutoff.
    -   Implication: Individuals below the threshold are never treated; those above always are.
    -   Identification: The treatment effect is identified as the jump in the outcome at the cutoff.
    -   Example: A scholarship awarded strictly to students with test scores ≥ 85.
2.  [Fuzzy RD](#sec-fuzzy-regression-discontinuity-design): A generalization of the sharp design:
    -   Definition: The probability of treatment increases **discontinuously** at the cutoff, but does not jump from 0 to 1.
    -   Implication: Some individuals below the cutoff may receive the treatment, and some above may not.
    -   Identification: Requires instrumental variable methods to estimate the [local average treatment effects](#sec-local-average-treatment-effects) (LATE) for compliers.
    -   Example: A healthcare subsidy that is more likely, but not guaranteed, to be received by patients below a certain income level.
3.  [Kink RD](#sec-regression-kink-design): A subtler variant based on a change in slope:
    -   Definition: The **first derivative** (slope) of the treatment assignment rule changes at the cutoff, rather than its level.
    -   Identification: The treatment effect is identified as the change in the slope of the outcome divided by the change in the slope of the treatment.
    -   Example: Tax incentives where the marginal benefit changes at a threshold income level.
    -   References: See theoretical foundations in [@card2015inference] and empirical applications in [@bockerman2018kink; @nielsen2010estimating].
4.  [Regression Discontinuity in Time (RDiT)](#sec-regression-discontinuity-in-time): A special case of [Interrupted Time Series](#sec-interrupted-time-series):
    -   Definition: The running variable is **time**, and the cutoff corresponds to a policy implementation date or event.
    -   Application: Evaluates the immediate impact of an intervention that begins at a known point in time.
    -   Caveat: Since time trends are often confounded by other events, careful modeling of pre- and post-trends is essential.

> **Note**: RDiT is often less reliable than traditional RD due to potential violations of the continuity assumption, especially when time is measured in coarse intervals (e.g., quarterly or yearly).

------------------------------------------------------------------------

Beyond these canonical types, applied work has pushed RD into settings the original framework did not anticipate: policies with subgroup-specific thresholds, treatments determined jointly by several scores, geographic boundaries, treatments whose effects unfold over time, and dose-response settings where intensity rather than indicator status varies with the running variable. The list that follows surveys these extensions in the order they are most often encountered. Each extension preserves the core RD logic of comparing units near a discontinuity, but each also introduces design choices (pooling across thresholds, defining a boundary in two-dimensional score space, modeling lags) that the analyst must justify explicitly. Treat the entries below as a menu of options to consult once the basic sharp-or-fuzzy decision has been made.

-   [Multiple Cutoffs](#sec-multi-cutoff-regression-discontinuity-design):
    -   Use case: Different treatment thresholds apply to different subgroups (e.g., age groups, regions).
    -   Challenge: Requires careful pooling and stratification to maintain comparability.
-   [Multiple Scores](#sec-multi-score-regression-discontinuity-design) (Multiple Running Variables):
    -   Use case: Treatment depends on more than one score (e.g., income and age).
    -   Approach: Involves multivariate threshold rules or interaction effects.
-   [Geographic RD and border-pair designs](#sec-geographic-border-designs):
    -   Definition: The cutoff is defined in space, such as administrative borders or policy boundaries.
    -   Example: A tax policy that applies only to businesses within a specific jurisdiction, or television advertising that changes at the edge of a media market.
-   Dynamic Treatments:
    -   Definition: Treatment effects may **evolve over time** after the initial intervention.
    -   Consideration: Requires longitudinal data and appropriate modeling of lagged effects.
-   [Continuous Treatment Intensity (Dose-Response RD)](#sec-dose-response-rd):
    -   Definition: Instead of a binary treatment, units receive varying degrees of treatment intensity based on the running variable, and the object of interest is the dose-response curve rather than a single contrast at the cutoff.
    -   Example: Advertising exposure that increases progressively with customer engagement scores; a means-tested transfer whose amount scales with how far below the eligibility threshold a household lies.

------------------------------------------------------------------------

### Assumptions for RD Validity {#sec-assumptions-for-rd-validity}

Whichever variant the analyst adopts, RD identification rests on a small set of conditions that together rationalize the local-randomization interpretation. The four assumptions below are best read as a single coherent story: assignment must depend only on the running variable, the conditional expectation of potential outcomes must not jump at the cutoff for reasons unrelated to treatment, the threshold itself must be exogenous to the unit, and other determinants of the outcome must be smooth across the boundary. When any of these conditions fails, the discontinuity at the cutoff conflates the treatment effect with whatever else is changing there, and credible inference collapses.

1.  **Independent Assignment:** The treatment is assigned solely based on the running variable.

2.  **Continuity of Conditional Expectations:** The expected potential outcomes, with and without treatment, are continuous at the cutoff:

    $$
     E[Y(0)|X=x] \text{ and } E[Y(1)|X=x] \text{ are continuous at } x = c.
     $$

3.  **Exogeneity of the Cutoff:** The cutoff should not be manipulable. No confounding interventions at the cutoff.

4.  **No Discontinuity in Confounding Variables:** Other covariates should be smooth at the threshold. A common test is to check for jumps in covariates unrelated to treatment.

See Table \@ref(tab:rd-threat-validity) for examples of possible violations.

| **Issue**                             | **Description**                                                                                                 | **Solution**                                                                                |
|----------------|-------------------------------|-------------------------|
| Violation of Continuity in Covariates | If other variables besides treatment exhibit a discontinuity at the cutoff, the estimated effect may be biased. | Conduct balance tests on pre-treatment covariates.                                          |
| Multiple Discontinuities              | When multiple threshold effects exist, identification becomes more challenging.                                 | Use robustness checks with alternative model specifications.                                |
| Manipulation of the Running Variable  | Subjects may manipulate $X_i$ to qualify for treatment (e.g., strategic behavior in test scores).               | Implement McCrary's density test to check for discontinuities in the distribution of $X_i$. |

Table: (\#tab:rd-threat-validity) Threats to RD validity.

------------------------------------------------------------------------

## Model Estimation Strategies

Under the regression discontinuity framework, researchers can choose between **parametric** and [nonparametric](#sec-nonparametric-regression) models. The choice depends on assumptions about functional form, data availability, and the trade-off between flexibility and interpretability.

### Parametric Models: Polynomial Regression

Parametric models, such as linear regression, assume a specific functional form for the relationship between the dependent variable and predictors. One way to relax the strict linearity assumption is by incorporating **polynomial functions** of the forcing variable [@lee2010regression]. The choice of polynomial degree should be determined based on data characteristics.

However, using high-order polynomials comes with challenges. @gelman2019high highlight three key issues associated with global high-degree polynomials:

1.  Imprecise Estimates Due to Noise: Higher-degree polynomials can overfit, capturing noise instead of meaningful patterns.
2.  Sensitivity to Polynomial Degree: Estimates can vary significantly depending on the chosen degree, making the model less stable.
3.  Inadequate Confidence Interval Coverage: Confidence intervals tend to be misleading when using high-degree polynomials, leading to incorrect inference.

For these reasons, researchers are often advised to avoid global high-order polynomials and instead rely on alternative approaches (i.e., [nonparametric](#sec-nonparametric-regression) version).

#### Parametric Model Specifications

To make these ideas concrete, consider the simplest sharp RD model:

$$
Y = \alpha + \rho D_x + \gamma X + \epsilon
$$

where $Y$ is the outcome, $X$ is the running variable, $D_x$ is the treatment dummy, and $\rho$ is the treatment effect at the cutoff.

**(nonlinear trend only)** A quadratic term absorbs smooth curvature in the running variable:

$$
Y = \alpha + \rho D_x + \gamma_1 X + \gamma_2 X^2 + \epsilon
$$

Higher-degree polynomial terms can be added, but sensitivity analysis across polynomial orders is always warranted to ensure results are not driven by functional form.

**(slope change at the cutoff only)** To allow the slope of the running variable to differ on each side of the cutoff, interact $D_x$ with the running variable centered at the cutoff $X_0$:

$$
Y = \alpha + \rho D_x + \gamma (X - X_0) + \delta (X - X_0) D_x + \epsilon
$$

Centering at $X_0$ ensures that $\rho$ retains its interpretation as the average treatment effect at the cutoff. Away from the cutoff, the treatment effect is $\rho + \delta(X - X_0)$, though external validity in that region is questionable.

**(nonlinear trend and slope change)** The most flexible parametric specification accommodates both curvature and slope changes:

$$
\begin{aligned}
Y &= \alpha + \rho D_x + \gamma_1 (X - X_0) + \gamma_2 (X - X_0)^2 \\
  &+ \delta_1 (X - X_0) D_x + \delta_2 (X - X_0)^2 D_x + \epsilon
\end{aligned}
$$

where the treatment effect away from the cutoff is $\rho + \delta_1(X - X_0) + \delta_2(X - X_0)^2$. Again, external validity away from the cutoff is tenuous, and the degree of nonlinearity to model is always a judgment call requiring sensitivity analysis.

### Nonparametric Models: Local Regression

[Nonparametric models](#sec-nonparametric-regression), such as local polynomial regression, offer greater flexibility by avoiding strong assumptions about functional form. Instead of fitting a single equation to the entire dataset, these methods estimate relationships **locally**, often using linear or quadratic polynomials within a neighborhood of each data point.

-   Uses weighted observations near the cutoff.
-   More flexible than global polynomial regression.

Local regression methods, such as local linear regression, address the shortcomings of high-order global polynomials by:

-   **Reducing overfitting**, as they adapt to local patterns without excessive complexity.
-   **Providing stable estimates**, since results are less sensitive to arbitrary choices of polynomial degree.
-   **Improving inference**, ensuring more reliable confidence intervals.

By balancing flexibility and robustness, local regression techniques are often preferred over global polynomial models in applied research.

Local regression estimators weight observations according to their distance from the cutoff using a **kernel function**. The choice of kernel affects how rapidly the influence of an observation falls off with distance. Common kernels used in RD analysis are:

1.  **Uniform Kernel**: All observations within the bandwidth receive equal weight. Simple but does not down-weight units far from the cutoff.
2.  **Triangular Kernel**: Weight decreases linearly with distance from the cutoff. Often preferred in RD because it assigns maximum weight to observations closest to the threshold.
3.  **Epanechnikov Kernel**: A parabolic (quadratic) weighting function that minimizes the mean integrated squared error among kernel estimators and is thus theoretically optimal.
4.  **Quartic (Biweight) Kernel**: A higher-degree parabolic kernel that provides a smoother taper than Epanechnikov.
5.  **Triweight Kernel**: A cubic weighting function yielding even smoother estimates at the cost of slightly more boundary sensitivity.
6.  **Gaussian Kernel**: Uses the normal distribution for weighting, so every observation receives positive (though rapidly diminishing) weight. Provides smooth estimates but is unbounded in support.

In practice, the triangular kernel is the default choice in modern RD software (e.g., `rdrobust`) because it is boundary-optimal for local linear regression. The choice among the others rarely changes results substantially; sensitivity across kernels is nonetheless a standard robustness check.

**Best Practice:** Use multiple model specifications to check for consistency in results.

### Distinguishing Nonlinearity from a Discontinuity {#sec-rd-nonlinearity-vs-discontinuity}

The central inferential risk in an RD design is mistaking a smooth nonlinear trend for a causal jump. A regression that imposes a linear fit on either side of the cutoff can report a discontinuity when the true relationship curves, even when nothing actually happens at the threshold. Figure \@ref(fig:rd-nonlinearity-vs-discontinuity) contrasts three cases. The first two show genuine discontinuities, one with a linear trend and one with a nonlinear trend, where a real jump separates the two sides. The third shows a single smooth cubic relationship with no jump at all, yet a naive linear fit on each side (the dashed segments) manufactures an apparent gap purely from the curvature.


``` r
library(ggplot2)
library(dplyr)

set.seed(123)

make_rd_case <- function(case_number) {
    n <- 1000
    x <- runif(n, -1, 1)
    if (case_number == 1) {
        y <- ifelse(x < 0, 2 * x + 3, 2 * x + 5) + rnorm(n, sd = 0.5)
        label <- "Case 1: Linear trend,\ntrue jump"
        fit <- "lm"
    } else if (case_number == 2) {
        y <- ifelse(x < 0, 2 * x^2 + 3, 2 * x^2 + 5) + rnorm(n, sd = 0.5)
        label <- "Case 2: Nonlinear trend,\ntrue jump"
        fit <- "loess"
    } else {
        y <- 2 * x^3 + rnorm(n, sd = 0.5)
        label <- "Case 3: Smooth cubic,\nno jump"
        fit <- "spurious"
    }
    tibble(x = x, y = y, case = label, fit = fit)
}

rd_cases <- bind_rows(lapply(1:3, make_rd_case))

ggplot(rd_cases, aes(x, y)) +
    geom_point(alpha = 0.3, size = 0.6) +
    # honest fit on each side for the two true-jump cases
    geom_smooth(
        data = filter(rd_cases, fit != "spurious"),
        aes(group = interaction(case, x >= 0), method = NULL),
        method = "loess", se = FALSE, color = "#1b9e77", formula = y ~ x
    ) +
    # spurious piecewise-linear fit that fakes a jump from curvature
    geom_smooth(
        data = filter(rd_cases, fit == "spurious"),
        aes(group = x >= 0),
        method = "lm", se = FALSE, linetype = "dashed",
        color = "#d95f02", formula = y ~ x
    ) +
    geom_vline(xintercept = 0, linetype = "dashed", color = "grey40") +
    facet_wrap(~case, scales = "free_y") +
    labs(x = "Running variable", y = "Outcome") +
    causalverse::ama_theme() +
    theme(strip.text = element_text(size = 9))
```

<div class="figure" style="text-align: center">
<img src="27-regression-discontinuity_files/figure-html/rd-nonlinearity-vs-discontinuity-1.png" alt="Three side-by-side scatter plots of a simulated outcome against a running variable from minus 1 to 1, each with a dashed vertical line at the cutoff of zero. In case 1, two rising lines are separated by an upward jump of about 2 at the cutoff. In case 2, a falling curve on the left and a rising curve on the right are separated by a similar jump. In case 3 the points follow one smooth S-shaped curve through the cutoff, and straight dashed lines fitted on each side create a false drop of about 0.7." width="90%" />
<p class="caption">(\#fig:rd-nonlinearity-vs-discontinuity)Three running-variable scenarios. Cases 1 and 2 are true discontinuities at the cutoff; case 3 is a smooth cubic trend with no jump, where a piecewise-linear fit (dashed) spuriously suggests one.</p>
</div>

Two habits guard against this mistake. The first is to model the nonlinearity directly, fitting a polynomial or local regression flexible enough to absorb the curvature, while recognizing that the chosen degree is a judgment call that should be subjected to sensitivity analysis [@gelman2019high]. The second is to narrow the window to observations near the cutoff, where any smooth function is approximately linear, so that a local linear fit is unlikely to confuse curvature with a jump. The two strategies reinforce each other: a result that survives both a flexible global fit and a tight local one is far more credible than one that depends on a particular functional form.

------------------------------------------------------------------------

## Formal Definition

Having sketched the intuition, we now pin down the notation that will carry through the rest of the chapter. The objects to keep in mind are simple: a continuous score that determines treatment, a fixed threshold, and the resulting indicator for whether a unit is treated.

Let $X_i$ be the running variable, $c$ the cutoff, and $D_i$ the treatment indicator:

$$ D_i = 1_{X_i \geq c} $$

or equivalently,

$$ D_i =  \begin{cases} 1, & X_i \geq c \\ 0, & X_i < c \end{cases} $$

where:

-   $D_i$: Treatment assignment

-   $X_i$: Running variable (continuous)

-   $c$: Cutoff value

### Identification Assumptions

#### Continuity-Based Identification

RD estimates the [Local Average Treatment Effect](#sec-local-average-treatment-effects) at the cutoff:

$$ \begin{aligned} \alpha_{SRDD} &= E[Y_{1i} - Y_{0i} | X_i = c] \\ &= E[Y_{1i}|X_i = c] - E[Y_{0i}|X_i = c] \\ &= \lim_{x \to c^+} E[Y_{1i}|X_i = x] - \lim_{x \to c^-} E[Y_{0i}|X_i = x] \end{aligned} $$

This relies on the assumption that, in the absence of treatment, the conditional expectation of potential outcomes is **continuous** at the threshold $c$.

#### Local Randomization-Based Identification

Alternatively, identification can be achieved using local randomization within a small bandwidth $W$ (i.e., a neighborhood around the cutoff). The [Local Average Treatment Effect](#sec-local-average-treatment-effects) in this case is:

$$ \begin{aligned} \alpha_{LR} &= E[Y_{1i} - Y_{0i}|X_i \in W] \\ &= E[Y_i | X_i \in W, D_i = 1] - E[Y_i | X_i \in W, D_i = 0] \end{aligned} $$

The estimator is the difference between the sample means of the treated and the untreated units inside $W$.

Since RD estimates are local, they may not generalize to the entire population. However, for many applications, [internal validity](#sec-internal-validity) is of primary concern (rather than [external validity](#sec-external-validity)).

------------------------------------------------------------------------

## Estimation and Inference

### Local Randomization-Based Approach

The local randomization approach additionally assumes that within the chosen window $W = [c - w, c + w]$, treatment assignment is **as good as random**. This requires:

1.  The joint probability distribution of running variable values inside $W$ to be known.
2.  Potential outcomes to be independent of the running variable within $W$.

This is a stronger assumption than [continuity-based identification](#sec-continuity-based-approach), as it requires that regression functions are not only continuous at $c$ but also unaffected by $X_i$ within $W$.

Since researchers can **choose** the window $W$ (where random assignment plausibly holds), the sample size can often be small.

The selection of $W$ can be based on:

1.  **Pre-treatment covariate balance:** Ensure covariates are similar across the threshold.
2.  **Independent tests:** Check for independence between the outcome and the running variable.
3.  **Domain knowledge:** Use theoretical or empirical justification for the window choice.

For inference, researchers can use:

-   **(Fisher) randomization inference**
-   **(Neyman) design-based methods**

------------------------------------------------------------------------

### Continuity-Based Approach {#sec-continuity-based-approach}

Also known as the local polynomial regression method, this approach estimates treatment effects by fitting a polynomial model locally around the cutoff. Global polynomial regression is not recommended due to issues such as:

-   **Lack of robustness**
-   **Overfitting**
-   **Runge's phenomenon** (oscillatory behavior at boundaries)

#### Steps for Local Polynomial Estimation

1.  Choose the polynomial order and weighting scheme
2.  Select an optimal bandwidth (minimizing MSE or coverage error)
3.  Estimate the parameter of interest
4.  Perform robust bias-corrected inference

This method ensures that estimation remains local, capturing the treatment effect precisely at the cutoff.

------------------------------------------------------------------------

## Specification Checks

An RD design lives or dies by whether the assumptions actually hold in the data, so a credible application is expected to run a battery of specification checks. The most consequential is the manipulation/sorting check: if units can move themselves across the threshold, the design simply collapses, and no amount of bandwidth tuning will save it. Balance checks come next, because a discontinuity in baseline covariates indicates that something other than the policy jumps at the cutoff. The remaining checks, placebo tests at fake cutoffs, robustness to bandwidth choice, and partial-identification bounds when manipulation cannot be ruled out, are best read as confirmatory evidence rather than gatekeepers.

1.  [Balance Checks](#sec-balance-checks)
2.  [Sorting, Bunching, and Manipulation](#sec-sorting-bunching-and-manipulation)
3.  [Placebo Tests]
4.  [Sensitivity to Bandwidth Choice]
5.  [Manipulation-Robust Regression Discontinuity Bounds]

------------------------------------------------------------------------

### Balance Checks {#sec-balance-checks}

Also known as **checking for discontinuities in average covariates**, this test examines whether covariates that should not be affected by treatment exhibit a discontinuity at the cutoff.

-   Null Hypothesis ($H_0$): The average effect of treatment on the covariates, which serve as pseudo-outcomes because treatment should not influence them, is zero.
-   If rejected, this raises serious doubts about the RD design, necessitating a strong justification.

------------------------------------------------------------------------

### Sorting, Bunching, and Manipulation {#sec-sorting-bunching-and-manipulation}

This test, also known as **checking for discontinuities in the distribution of the forcing variable**, detects whether subjects manipulate the running variable to sort into or out of treatment.

If individuals can manipulate the running variable, especially when the cutoff is known in advance, this can lead to bunching behavior (i.e., clustering just above or below the cutoff).

-   If treatment is desirable, individuals will try to sort into treatment, leading to a gap just below the cutoff.
-   If treatment is undesirable, individuals will try to avoid it, leading to a gap just above the cutoff.

Under RD, we assume that there is no manipulation in the running variable. However, bunching behavior, where firms or individuals strategically manipulate their position, violates this assumption.

-   To address this issue, the bunching approach estimates the counterfactual distribution, what the density of individuals would have been in the absence of manipulation.

-   The fraction of individuals who engaged in manipulation is then calculated by comparing the observed distribution to this counterfactual distribution.

-   In a standard RD framework, this step is unnecessary because it assumes that the observed distribution and the counterfactual (manipulation-free) distribution are the same, implying no manipulation.

#### McCrary Sorting Test {#sec-mccrary-sorting-test}

A widely used formal test is the McCrary density test [@mccrary2008manipulation], later refined by @cattaneo2020simple.

-   Null Hypothesis ($H_0$): The density of the running variable is continuous at the cutoff.
-   Alternative Hypothesis ($H_a$): A discontinuity (jump) in the density function at the cutoff, suggesting manipulation.
-   Interpretation:
    -   A significant discontinuity suggests manipulation, violating RD assumptions.
    -   A failure to reject $H_0$ does not necessarily confirm validity, as some forms of manipulation may remain undetected.
    -   If manipulation runs in both directions and the flows offset each other, this test can fail to detect it.

#### Guidelines for Assessing Manipulation

-   @zhang2003estimation and @lee2009training develop bounds for samples affected by selection after treatment. @gerard2020bounds apply related bounding arguments to RD designs with a manipulated running variable.
-   Knowing your **research design inside out** is crucial to anticipating possible manipulation attempts.
-   Manipulation is often **one-sided**, meaning subjects shift only in one direction relative to the cutoff. In rare cases, two-sided manipulation may occur but often cancels out.
-   We could also observe partial manipulation in reality (e.g., when subjects can only imperfectly manipulate). As long as the score keeps a random component that subjects cannot control, its density remains continuous at the cutoff and identification holds [@lee2010regression]. In contrast, precise control of the score leads to serious identification issues. Fuzzy RD is not a remedy in that case, because it deals with imperfect take-up of treatment and not with sorting on the score. Bounds that allow for manipulation are the better response (see [Manipulation-Robust Regression Discontinuity Bounds]).

#### Bunching Methodology

-   Bunching occurs when individuals self-select into specific values of the running variable (e.g., policy thresholds). See @kleven2016bunching for a review.
-   The method helps estimate the counterfactual distribution (what the density would have been without manipulation).
-   The fraction of individuals who manipulated can be estimated by comparing observed densities to the counterfactual.

If the running variable and outcome are **simultaneously determined**, a modified RD estimator can be used for consistent estimation [@bajari2011regression]:

1.  One-sided manipulation: Individuals shift only in **one direction** relative to the cutoff (similar to the monotonicity assumption in instrumental variables).
2.  Bounded manipulation (regularity assumption): The density of individuals far from the threshold remains unaffected [@blomquist2021bunching; @bertanha2021better].

#### Steps for Bunching Analysis

1.  Identify the window where bunching occurs (based on @bosch2020data). Perform robustness checks by varying the manipulation window.
2.  Estimate the manipulation-free counterfactual distribution.
3.  Standard errors for inference can be calculated (following @chetty2011adjustment), where the residuals of the counterfactual regression are resampled with replacement to generate new counts of individuals within bins. When the data cover the full population, these standard errors reflect misspecification of the counterfactual distribution rather than sampling error.

If the bunching test fails to detect manipulation, we proceed to the [Placebo Tests].

------------------------------------------------------------------------

#### McCrary Density Test (Discontinuity in Forcing Variable)


``` r
library(rdd)

set.seed(1)
```

Figure \@ref(fig:rd-local-polynomial-reg-wo-dis) shows the estimated density of simulated data without discontinuity. The function `DCdensity()` returns the p-value of the test, here 0.26, so the small gap between the two curves is within sampling noise.


``` r
# Simulated data without discontinuity
set.seed(1)
x <- runif(1000, -1, 1)
DCdensity(x, 0)  # No discontinuity
```

<div class="figure" style="text-align: center">
<img src="27-regression-discontinuity_files/figure-html/rd-local-polynomial-reg-wo-dis-1.png" alt="Dots show binned estimates of the density of a running variable from minus 1 to 1. A solid curve with dashed confidence bands is fitted on each side of zero. The left curve ends near 0.60 and the right curve starts near 0.47, and the two confidence bands overlap at zero." width="90%" />
<p class="caption">(\#fig:rd-local-polynomial-reg-wo-dis)McCrary density estimate for a running variable with no discontinuity at the cutoff.</p>
</div>

```
#> [1] 0.261095
```

Figure \@ref(fig:rd-local-polynomial-reg-w-dis) shows the estimated density of simulated data with a discontinuity. Here the p-value is 0.004.


``` r
# Simulated data with discontinuity
set.seed(2)
x <- runif(1000, -1, 1)
x <- x + 2 * (runif(1000, -1, 1) > 0 & x < 0)
DCdensity(x, 0)  # Discontinuity detected
```

<div class="figure" style="text-align: center">
<img src="27-regression-discontinuity_files/figure-html/rd-local-polynomial-reg-w-dis-1.png" alt="Dots show binned estimates of the density of a running variable. A solid curve with dashed confidence bands is fitted on each side of zero. The density is about 0.27 just left of zero and jumps to about 0.51 just right of zero, and the two confidence bands do not overlap there." width="90%" />
<p class="caption">(\#fig:rd-local-polynomial-reg-w-dis)McCrary density estimate for a running variable with a discontinuity at the cutoff.</p>
</div>

```
#> [1] 0.004311685
```

#### Cattaneo Density Test (Improved Version)


``` r
library(rddensity)

# Simulated continuous density
set.seed(1)
x   <- rnorm(100, mean = -0.5)
rdd <- rddensity(X = x, vce = "jackknife")
summary(rdd)
#> 
#> Manipulation testing using local polynomial density estimation.
#> 
#> Number of obs =       100
#> Model =               unrestricted
#> Kernel =              triangular
#> BW method =           estimated
#> VCE method =          jackknife
#> 
#> c = 0                 Left of c           Right of c          
#> Number of obs         66                  34                  
#> Eff. Number of obs    38                  25                  
#> Order est. (p)        2                   2                   
#> Order bias (q)        3                   3                   
#> BW est. (h)           0.922               0.713               
#> 
#> Method                T                   P > |T|             
#> Robust                0.6715              0.5019              
#> 
#> 
#> P-values of binomial tests (H0: p=0.5).
#> 
#> Window Length              <c     >=c    P>|T|
#> 0.563     + 0.563          26      20    0.4614
#> 0.603     + 0.580          27      20    0.3817
#> 0.643     + 0.596          30      20    0.2026
#> 0.683     + 0.613          32      21    0.1690
#> 0.722     + 0.630          32      22    0.2203
#> 0.762     + 0.646          33      22    0.1770
#> 0.802     + 0.663          33      23    0.2288
#> 0.842     + 0.680          35      24    0.1925
#> 0.882     + 0.696          36      24    0.1550
#> 0.922     + 0.713          38      25    0.1299

# Plot requires customization (refer to package documentation)
# rdplotdensity(rdd, x, 
#               xlabel = "Running Variable",
#               ylabel = "Density")
```

### Placebo Tests

Placebo tests, also known as **falsification checks**, assess whether discontinuities appear at points other than the treatment cutoff. This helps verify that observed effects are causal rather than artifacts of the method or data.

-   There should be no jumps in the outcome at values other than the cutoff ($X_i < c$ or $X_i \geq c$).
-   The test involves shifting the cutoff along the running variable while using the same bandwidth to check for discontinuities in the conditional mean of the outcome.
-   This approach is similar to [balance checks](#sec-balance-checks) in experimental design, ensuring no pre-existing differences. Remember, we can only test on observables, not unobservables.

Under a valid RD design, [matching methods](#sec-matching-methods) are unnecessary. Just as with [randomized experiments](#sec-the-gold-standard-randomized-controlled-trials), balance should naturally occur across the threshold. If adjustments are required, it suggests the **RD assumptions may be invalid**.

#### Applications of Placebo Tests

1.  **Testing No Discontinuity in Predetermined Covariates:** Covariates that should not be affected by treatment should not exhibit a jump at the cutoff.
2.  **Testing Other Discontinuities:** Checking for discontinuities at other arbitrary points along the running variable.
3.  **Using Placebo Outcomes:** If an outcome variable that should not be affected by treatment shows a significant discontinuity, this raises concerns about RD validity.
4.  **Assessing Sensitivity to Covariates:** RD estimates should not be highly sensitive to the inclusion or exclusion of covariates.

#### Mathematical Specification

The balance of observable characteristics on both sides of the threshold can be tested using:

$$
Z_i = \alpha_0 + \alpha_1 f(X_i) + I(X_i \geq c) \alpha_2 + [f(X_i) \times I(X_i \geq c)]\alpha_3 + u_i
$$

where:

-   $X_i$ = running variable

-   $Z_i$ = predetermined characteristics (e.g., age, education, etc.)

-   $\alpha_2$ should be zero if $Z_i$ is unaffected by treatment and $f$ is centered so that $f(c) = 0$.

If multiple covariates $Z_i$ are tested simultaneously, simulating their **joint distribution** avoids false positives due to multiple comparisons. If the covariates are **independent**, a simple correction such as Bonferroni or Šidák is enough, but such independence is unlikely in practice.

------------------------------------------------------------------------

### Sensitivity to Bandwidth Choice

The choice of bandwidth is crucial in RD estimation. Different bandwidth selection methods exist:

1.  **Ad-hoc or Substantively Driven:** Based on theoretical or empirical reasoning.
2.  **Data-Driven Selection (Cross-Validation):** Optimizes bandwidth to minimize prediction error.
3.  **Conservative Approach:** Uses robust optimal bandwidth selection methods (e.g., [@calonico2020optimal]).

The objective is to **minimize mean squared error (MSE)** between estimated and actual treatment effects.

### Assessing Sensitivity

-   Results should be **consistent** across reasonable bandwidth choices.
-   The optimal bandwidth for estimating treatment effects may **differ** from the optimal bandwidth for testing covariates but should be fairly close.


``` r
# rdd is no longer on CRAN. Install the last version from the archive:
# remotes::install_version("rdd", version = "0.57")
library(rdd)

# Simulate some data
set.seed(123)
n <- 100  # Sample size

# Running variable centered around 0
running_var <- runif(n, -1, 1)  

# Treatment assigned at cutpoint 0
treatment   <- ifelse(running_var >= 0, 1, 0)  

# Outcome variable
outcome_var <- 2 * running_var + treatment * 1.5 + rnorm(n)  

# Compute the optimal Imbens-Kalyanaraman bandwidth
bandwidth <-
    IKbandwidth(running_var,
                outcome_var,
                cutpoint = 0,
                kernel = "triangular")

# Print the bandwidth
print(bandwidth)
#> [1] 0.4374142
```

------------------------------------------------------------------------

#### Modern Bandwidth Selection and Robust Inference with `rdrobust`

The `rdd` package was last updated in 2016 and was removed from CRAN in July 2025, so it now has to be installed from the CRAN archive. The de facto modern standard for both bandwidth selection and point estimation in sharp and fuzzy RD designs is the `rdrobust` package [@calonico2014robust; @calonico2020optimal], which implements:

- **MSE- and CER-optimal bandwidth selectors** for sharp, fuzzy, and kink RD designs (`rdbwselect()`).
- **Bias-corrected point estimates** with **robust confidence intervals** that explicitly account for the bias introduced by the optimal bandwidth (`rdrobust()`).

The `rdd` example above is retained for backward reference and pedagogical continuity; for new applied work, the workflow below is preferred.


``` r
# install.packages("rdrobust")
library(rdrobust)

# Use the same simulated data: outcome_var, running_var, cutpoint = 0
# Step 1: CCT (Calonico-Cattaneo-Titiunik) optimal bandwidth selection
bw_cct <- rdbwselect(
    y         = outcome_var,
    x         = running_var,
    c         = 0,
    bwselect  = "mserd",   # MSE-optimal common bandwidth
    kernel    = "triangular"
)
summary(bw_cct)

# Step 2: Bias-corrected point estimate with robust CIs
rd_fit <- rdrobust(
    y      = outcome_var,
    x      = running_var,
    c      = 0,
    kernel = "triangular"
)
summary(rd_fit)
```

The `summary(rd_fit)` output reports the conventional point estimate together with the **robust** bias-corrected test statistic and confidence interval, which are the recommended objects for inference. The conventional, bias-corrected, and robust versions are all stored in `rd_fit$coef` and `rd_fit$ci`. For an alternative design with two-sided MSE-optimal bandwidths or the coverage-error-rate (CER) optimal selector, change `bwselect` to `"msetwo"` or `"cerrd"`. For fuzzy designs, supply the treatment indicator via the `fuzzy` argument.

> **Practical note**: `rdrobust` is the de facto modern standard; the `rdd` package is retained here for backward reference, but new work should rely on `rdrobust` for both bandwidth selection and inference.

------------------------------------------------------------------------

### Manipulation-Robust Regression Discontinuity Bounds

Regression Discontinuity designs rely on the assumption that the running variable $X_i$ is not manipulable by agents in the study. However, @mccrary2008manipulation showed that a discontinuity in the density of $X_i$ at the cutoff may indicate manipulation, potentially invalidating RD estimates. The common approach to handling detected manipulation is:

-   If no manipulation is detected, proceed with RD analysis.
-   If manipulation is detected, use the "doughnut-hole" method (i.e., excluding near-cutoff observations), but this contradicts the RD principles (Table \@ref(tab:rd-doughnut-hole)).

However, strict adherence to this rule can lead to two problems:

1.  False Negatives: A small sample size might fail to detect manipulation, leading to biased estimates if manipulation still affects the running variable.
2.  Loss of Informative Data: Even when manipulation is detected, the data may still contain valuable information for causal inference.

To address these challenges, @gerard2020bounds introduce a framework that accounts for manipulated observations rather than discarding them. This approach:

-   Identifies the extent of manipulation.
-   Computes worst-case bounds on treatment effects.
-   Provides a systematic way to incorporate manipulated observations while maintaining the credibility of RD analysis.

If manipulation is believed to be unlikely, an alternative approach is to conduct sensitivity analysis by:

-   Testing how different hypothetical values of $\tau$, which in this section denotes the share of always-assigned units just above the cutoff (defined below), affect the bounds.

-   Comparing results across various $\tau$ assumptions to assess robustness.

------------------------------------------------------------------------

Consider independent observations $(X_i, Y_i, D_i)$:

-   $X_i$: Running variable.
-   $Y_i$: Outcome variable.
-   $D_i$: Treatment indicator ($D_i = 1$ if unit $i$ receives treatment, and $D_i = 0$ otherwise).

A **sharp RD design** satisfies $D_i = I(X_i \geq c)$, while a **fuzzy RD design** allows probabilistic treatment assignment.

The population consists of two types of units:

1.  **Potentially-Assigned Units** ($M_i = 0$): These units follow the standard RD framework. They have potential outcomes $Y_i(d)$ and potential treatment states $D_i(x)$.
2.  **Always-Assigned Units** ($M_i = 1$): These units always appear on one side of the cutoff, normalized here to be the right side. No restriction is placed on their potential outcomes.

If no always-assigned units exist ($M_i = 1$ for no units), the standard RD model holds.

------------------------------------------------------------------------

#### Key Assumptions

The manipulation-robust framework replaces the standard RD assumption of no sorting with a weaker condition that explicitly tolerates one-sided manipulation. Rather than insisting that the density of the running variable be continuous at the cutoff, it permits a discontinuity but restricts its source: only "always-assigned" units may bunch on one side of the threshold, and the smooth subpopulation continues to satisfy the usual continuity requirements. The conditions below formalize this split. They are stronger than they first appear, since identification of bounds rests jointly on local independence among the smooth units, smoothness of their marginal density, and a one-sided restriction on where the manipulators can land.

1.  Local Independence and Continuity: 
    -   Treatment probability jumps at $c$ among potentially-assigned units: $$
        P(D = 1|X = c^+, M = 0) > P(D = 1|X = c^-, M = 0).
        $$
    -   No defiers: $P(D^+ \geq D^- | X = c, M = 0) = 1$.
    -   Potential outcomes and treatment states are continuous at $c$.
    -   The distribution function of the running variable among potentially-assigned units, $F_{X|M=0}(x)$, is differentiable at $c$ with a positive derivative.
2.  **Smoothness of the Running Variable among Potentially-Assigned Units**:
    -   The derivative of $F_{X|M=0}(x)$ is continuous at $c$.
3.  **Restrictions on Always-Assigned Units**:
    -   Always-assigned units satisfy $P(X \geq c|M = 1) = 1$.
    -   The distribution function of the running variable among always-assigned units, $F_{X|M=1}(x)$, is right-differentiable at $c$.
    -   This one-sided manipulation assumption allows identification of the proportion of always-assigned units.

Always-assigned units contaminate the comparison at the cutoff in both designs. In a sharp design they are all treated. In a fuzzy design they may be treated or untreated.

#### Estimating Treatment Effects

For potentially-assigned units, the **causal effect of interest** is:

$$
\Gamma = E[Y(1) - Y(0) | X = c, D^+ > D^-, M = 0].
$$

This parameter represents the [local average treatment effect](#sec-local-average-treatment-effects) for potentially-assigned compliers, i.e., those whose treatment status is affected by their running variable crossing the cutoff.

#### Bounding Treatment Effects

When point identification fails, the manipulation-robust strategy retreats to sharp bounds: rather than recovering a single causal estimate, the analyst constructs the tightest possible interval consistent with the data and the relaxed assumptions. The two steps below trace this logic. The first quantifies how much manipulation is present by reading it off the density discontinuity, and the second uses worst-case reasoning over the unobserved mixture of always-assigned and potentially-assigned units to deliver a defensible range for the treatment effect.

1.  **Estimating the Proportion of Always-Assigned Units**:
    -   This is done by measuring the discontinuity in the density of $X$ at $c$.
    -   The larger the discontinuity, the greater the fraction of always-assigned units.
2.  **Computing Worst-Case Bounds on Treatment Effects**:
    -   If manipulation exists, treatment effects must be inferred using extreme-case scenarios.
    -   For [sharp RD designs](#sec-sharp-regression-discontinuity-design), bounds are estimated by trimming extreme outcomes near the cutoff.
    -   For [fuzzy RD designs](#sec-fuzzy-regression-discontinuity-design), additional adjustments are required to account for the presence of always-assigned units.

Extensions of this approach use covariates and economic behavior assumptions to refine bounds further.

| **Manipulation-Robust RD**                        | **Doughnut-Hole RD**                         |
|--------------------------------------|----------------------------------|
| Uses actual observed data at the cutoff.          | Excludes observations near the cutoff.       |
| Provides bounds on the causal effect.             | Relies on extrapolation from other regions.  |
| Accounts for manipulation explicitly.             | Assumes a hypothetical counterfactual world. |
| Less sensitive to assumptions about manipulation. | Requires strong assumptions about bias.      |

Table: (\#tab:rd-doughnut-hole) Comparison between manipulation-robust and doughnut-hole RD designs.

#### Identification Challenges

A central challenge in manipulation-robust RD designs is the inability to directly distinguish **always-assigned** from **potentially-assigned** units. As a result, the [LATE](#sec-local-average-treatment-effects) $\Gamma$ is not point identified. Instead, we establish sharp bounds on $\Gamma$.

These bounds leverage the stochastic dominance of potential outcome cumulative distribution functions over observed distributions. This allows us to infer treatment effects without making strong parametric assumptions.

To formalize the population structure, we define five types of units:

-   **Potentially-Assigned Units**:
    -   $C_0$ (Compliers): Receive treatment if and only if $X \geq c$.
    -   $A_0$ (Always-Takers): Always receive treatment, regardless of $X$.
    -   $N_0$ (Never-Takers): Never receive treatment, regardless of $X$.
-   **Always-Assigned Units**:
    -   $T_1$ (Treated Always-Assigned Units): Always appear above the cutoff and receive treatment.
    -   $U_1$ (Untreated Always-Assigned Units): Always appear above the cutoff but do not receive treatment.

The measure $\tau$, representing the proportion of always-assigned units near the cutoff, is point-identified using the discontinuity in the density of the running variable $f_X$ at $c$.

##### Identification in Sharp RD

In a sharp RD design:

-   Units to the left of the cutoff are potentially-assigned units.
-   The observed distribution of untreated outcomes, $Y(0)$, among these units corresponds to the outcomes of potentially-assigned compliers ($C_0$) at the cutoff.
-   To estimate sharp bounds on $\Gamma$, we need to assess the distribution of treated outcomes ($Y(1)$) for compliers.

However, information on treated outcomes ($Y(1)$) at the cutoff is only available from the treated subpopulation, which includes:

-   Potentially-assigned compliers ($C_0$)

-   Always-assigned treated units ($T_1$)

Since $\tau$ is point-identified, we can construct sharp bounds on $\Gamma$ by adjusting for the presence of $T_1$.

##### Identification in Fuzzy RD

In fuzzy RD, treatment assignment is not deterministic.

<!-- The subpopulations observed in each treatment-status group at the cutoff are: -->

<!-- | **Subpopulation** | **Unit Types Present** | -->

<!-- |-------------------|------------------------| -->

<!-- | $X = c^+, D = 1$  | $C_0, A_0, T_1$        | -->

<!-- | $X = c^-, D = 1$  | $A_0$                  | -->

<!-- | $X= c^+, D = 0$   | $N_0, U_1$             | -->

<!-- | $X = c^-, D = 0$  | $C_0, N_0$             | -->

<!-- *Source: Table on page 848 of @gerard2020bounds* -->

<!-- Key Takeaways: -->

-   **Unit Types and Combinations**: There are five distinct unit types and four combinations of treatment assignments and decisions relevant to the analysis. These distinctions are important because they affect how potential outcomes are analyzed and bounded.
-   **Outcome Distributions**: The analysis involves estimating the distribution of potential outcomes (both treated and untreated) among potentially-assigned compliers at the cutoff.

#### Three-Step Process for Bounding Treatment Effects

The method to obtain sharp bounds on $\Gamma$ follows three steps:

1.  Bounding Potential Outcomes Under Treatment:
    -   Use observed treated outcomes to estimate the upper and lower bounds on $F_{Y(1)}(y | X = c, D^+ > D^-, M = 0)$.
2.  Bounding Potential Outcomes Under Non-Treatment:
    -   Use observed untreated outcomes to estimate the upper and lower bounds on $F_{Y(0)}(y | X = c, D^+ > D^-, M = 0)$.
3.  Deriving Bounds on $\Gamma$:
    -   Using the bounds from Steps 1 and 2, compute sharp upper and lower bounds on the [local average treatment effect](#sec-local-average-treatment-effects).

##### Extreme Value Consideration

-   The bounds account for worst-case scenarios by considering extreme assumptions about the distribution of potential outcomes.
-   These bounds are sharp (i.e., they cannot be tightened further without additional assumptions) but remain empirically relevant.

#### Extensions

1.  **Quantile Treatment Effects (QTEs)**

An alternative to average treatment effects is the quantile treatment effect (QTE), which focuses on different percentiles of the outcome distribution. Advantages of QTE bounds include:

-   Less Sensitivity to Extreme Values: Unlike ATE bounds, QTE bounds are less affected by outliers in the outcome distribution.
-   More Informative for Policy Analysis: Helps determine whether effects are concentrated in certain segments of the population.

QTE vs. ATE Under Manipulation:

-   **ATE inference is highly sensitive** to manipulation, with confidence intervals widening significantly as assumed manipulation increases.
-   **QTE inference remains meaningful** even under substantial manipulation.

2.  **Discrete Outcome Extensions**: The framework applies not only to continuous outcomes but also to **discrete** outcome variables.
3.  **Role of Behavioral Assumptions**

-   Making behavioral assumptions about high treatment likelihood among always-assigned units can refine the bounds.
-   For example, assuming that most always-assigned units are treated allows for narrower bounds on treatment effects.

4.  **Incorporation of Covariates**

-   Including pre-treatment covariates can refine treatment effect bounds.
-   Covariates help:
    -   Distinguish between potentially-assigned and always-assigned units.
    -   Improve inference on treatment effect heterogeneity.
    -   Guide policy targeting by identifying unit types based on observed characteristics.


``` r
devtools::install_github("francoisgerard/rdbounds/R")
```

The example below uses simulated data from a fuzzy design in which the true effect on potentially-assigned units is 2. It uses only five bootstrap draws to keep the run time short, and the draws run in parallel, where `set.seed()` does not control them. The printed confidence intervals are therefore illustrative and change from run to run. An application needs several hundred draws. Entries shown as `NA` belong to options that this example does not use, such as covariates.


``` r
library(formattable)
library(data.table)
library(rdbounds)
set.seed(123)
df <- rdbounds_sampledata(1000, covs = FALSE)
#> [1] "True tau: 0.117999815082062"
#> [1] "True treatment effect on potentially-assigned: 2"
#> [1] "True treatment effect on right side of cutoff: 2.35399944524618"
head(df)
#>            x         y treatment
#> 1 -1.2532616  2.684827         0
#> 2 -0.5146925  5.845219         0
#> 3  3.4853777  6.166070         0
#> 4  0.1576616  3.227139         0
#> 5  0.2890962  7.031685         1
#> 6  3.8350019 10.238570         1
```


``` r
set.seed(123)
rdbounds_est <-
    rdbounds(
        y = df$y,
        x = df$x,
        # covs = as.factor(df$cov),
        treatment = df$treatment,
        c = 0,
        discrete_x = FALSE,
        discrete_y = FALSE,
        bwsx = c(.2, .5),
        bwy = 1,
        
        # for median effect use 
        # type = "qte", 
        # percentiles = .5, 
        
        kernel = "epanechnikov",
        orders = 1,
        evaluation_ys = seq(from = 0, to = 15, by = 1),
        refinement_A = TRUE,
        refinement_B = TRUE,
        right_effects = TRUE,
        yextremes = c(0, 15),
        num_bootstraps = 5
    )

```


``` r
# rdbounds uses formattable::area(), which other packages can mask
area <- formattable::area
rdbounds_summary(rdbounds_est, title_prefix = "Sample Data Results")
#> [1] "Time taken: 0.5 minutes"
#> [1] "Sample size: 1000"
#> [1] "Local Average Treatment Effect:"
#> $tau_hat
#> [1] 0.3804665
#> 
#> $tau_hat_CI
#> [1] 0.1443491 0.9910360
#> 
#> $takeup_increase
#> [1] 0.6106973
#> 
#> $takeup_increase_CI
#> [1] 0.3150460 0.9063485
#> 
#> $TE_SRD_naive
#> [1] 1.589962
#> 
#> $TE_SRD_naive_CI
#> [1] 0.7262145 2.4537105
#> 
#> $TE_SRD_bounds
#> [1] 0.7165801 2.3454868
#> 
#> $TE_SRD_CI
#> [1] -0.2025979  4.6587285
#> 
#> $TE_SRD_covs_bounds
#> [1] NA NA
#> 
#> $TE_SRD_covs_CI
#> [1] NA NA
#> 
#> $TE_FRD_naive
#> [1] 2.583271
#> 
#> $TE_FRD_naive_CI
#> [1] 1.084847 4.081695
#> 
#> $TE_FRD_bounds
#> [1] 1.273896 3.684860
#> 
#> $TE_FRD_CI
#> [1] -0.09898013  6.58126447
#> 
#> $TE_FRD_bounds_refinementA
#> [1] 1.273896 3.684860
#> 
#> $TE_FRD_refinementA_CI
#> [1] -0.09898013  6.58126447
#> 
#> $TE_FRD_bounds_refinementB
#> [1] 1.420594 3.677963
#> 
#> $TE_FRD_refinementB_CI
#> [1] -0.2356451  6.0486695
#> 
#> $TE_FRD_covs_bounds
#> [1] NA NA
#> 
#> $TE_FRD_covs_CI
#> [1] NA NA
#> 
#> $TE_SRD_CIs_manipulation
#> [1] NA NA
#> 
#> $TE_FRD_CIs_manipulation
#> [1] NA NA
#> 
#> $TE_SRD_right_bounds
#> [1] -2.056178  3.650820
#> 
#> $TE_SRD_right_CI
#> [1] -7.133303  6.845912
#> 
#> $TE_FRD_right_bounds
#> [1] -2.900703  5.272370
#> 
#> $TE_FRD_right_CI
#> [1] -8.558032  9.458201
```


``` r
set.seed(123)
rdbounds_est_tau <-
    rdbounds(
        y = df$y,
        x = df$x,
        # covs = as.factor(df$cov),
        treatment = df$treatment,
        c = 0,
        discrete_x = FALSE,
        discrete_y = FALSE,
        bwsx = c(.2, .5),
        bwy = 1,
        kernel = "epanechnikov",
        orders = 1,
        evaluation_ys = seq(from = 0, to = 15, by = 1),
        refinement_A = TRUE,
        refinement_B = TRUE,
        right_effects = TRUE,
        potential_taus = c(.025, .05, .1, .2),
        yextremes = c(0, 15),
        num_bootstraps = 5
    )
```

Figure \@ref(fig:rd-ate-share-always-assigned) shows the bounds on the treatment effect across different shares of always-assigned units. Because the data come from a fuzzy design, we plot the fuzzy RD version. The sharp version, which is the default of the function, would bound the effect of crossing the cutoff and not the effect of treatment. The vertical line marks the estimated share of always-assigned units, 0.38, and the point at zero is the naive estimate that ignores manipulation. The bounds widen as the assumed share grows, and they contain the true effect of 2 at shares of 0.1 and 0.2.


``` r
causalverse::plot_rd_aa_share(rdbounds_est_tau, rd_type = "FRD")  # For FRD
```

<div class="figure" style="text-align: center">
<img src="27-regression-discontinuity_files/figure-html/rd-ate-share-always-assigned-1.png" alt="Line chart of treatment effect bounds against the assumed share of always assigned units. Two solid lines with dots show the lower and upper bounds, which widen from about 2.2 and 2.5 at a share of 0.025 to about 1.7 and 3.1 at a share of 0.2. Dotted lines show confidence intervals. A dashed red line marks zero, a single dot at share zero marks the naive estimate near 2.6, and a vertical line marks the estimated share near 0.38." width="90%" />
<p class="caption">(\#fig:rd-ate-share-always-assigned)Bounds on the fuzzy RD treatment effect by assumed share of always-assigned units.</p>
</div>

``` r
# causalverse::plot_rd_aa_share(rdbounds_est_tau)  # For SRD (default)
```

## Fuzzy Regression Discontinuity Design {#sec-fuzzy-regression-discontinuity-design}

A Fuzzy Regression Discontinuity Design occurs when the assignment rule at the cutoff does not perfectly determine treatment status but instead causes a discontinuity in the probability of treatment. Unlike a Sharp RD Design, where crossing the threshold fully determines treatment, in a fuzzy RD, some individuals on both sides of the threshold may or may not receive the treatment.

If treatment is not strictly assigned at the cutoff, the usual RD estimator (which assumes deterministic assignment) **is not valid**. Instead, we use the cutoff as an **instrumental variable** to estimate the treatment effect for **compliers** (i.e., individuals whose treatment status depends on whether they cross the threshold).

Define an indicator variable $Z_i$ (i.e., instrument for treatment assignment) that captures whether an individual is above or below the cutoff:

$$
Z_i =
\begin{cases}
1 & \text{if } X_i \geq c \\
0 & \text{if } X_i < c
\end{cases}
$$

This variable $Z_i$ serves as an instrument for the treatment variable $D_i$ because:

-   It strongly correlates with treatment ($D_i$).

-   Conditional on the running variable near the cutoff, it is as good as random, and it affects the outcome only through its effect on treatment.

### Compliance Types

Once treatment assignment is allowed to deviate from the cutoff rule, the population splits into behaviorally distinct groups defined by how each unit's treatment status would change as it crossed the threshold. This taxonomy, borrowed from the [instrumental-variables](#sec-instrumental-variables) literature, is what makes fuzzy RD an IV estimator rather than a pure regression-based one. The four types below partition the population by their counterfactual response to the cutoff, and only one of them, the compliers, is actually identified by the discontinuity. The estimator says nothing about always-takers or never-takers because their treatment status does not move with the instrument, and defiers are ruled out by the monotonicity assumption.

1.  Compliers ($C_0$): Individuals who receive treatment if and only if $X_i \geq c$.
2.  Always-Takers ($A_0$): Individuals who always receive treatment, regardless of whether $X_i \geq c$.
3.  Never-Takers ($N_0$): Individuals who never receive treatment, even if $X_i \geq c$.
4.  Defiers (violating monotonicity, assumed to be zero): Individuals who receive treatment if $X_i < c$ but not if $X_i \geq c$.

The **Fuzzy RD estimator** identifies the treatment effect **only for compliers**, because their treatment status depends on $Z_i$.

### Estimating the Local Average Treatment Effect

We estimate the [LATE](#sec-local-average-treatment-effects) using a **ratio of discontinuities**:

$$
\text{LATE} = \frac{\lim\limits_{x \downarrow c}E[Y|X = x] - \lim\limits_{x \uparrow c}E[Y|X = x]}{\lim\limits_{x \downarrow c } E[D |X = x] - \lim\limits_{x \uparrow c}E[D |X=x]}
$$

Intuitively, this formula represents:

$$
\text{LATE} = \frac{\text{Discontinuity in } E[Y|X]}{\text{Discontinuity in } E[D|X]}
$$

where:

-   The numerator captures the jump in the expected outcome at the cutoff.

-   The denominator captures the jump in the probability of treatment at the cutoff.

This ratio is valid under several key assumptions, each of which mirrors a condition familiar from IV identification but is now imposed locally at the cutoff. Continuity rules out other determinants of the outcome jumping at the threshold; monotonicity rules out defiers and so guarantees that the LATE has a coherent interpretation; and first-stage relevance ensures the denominator of the ratio is bounded away from zero so the estimator is well-defined. Together, these conditions are what convert the descriptive jumps in the numerator and denominator into a causal quantity for the complier subpopulation.

1.  **Continuity in potential outcomes:** $E[Y(d)|X]$ is continuous at $X = c$ for both $d \in \{0,1\}$.
2.  **Monotonicity:** There are no defiers ($P(D^+ \geq D^- | X = c) = 1$).
3.  **First-stage relevance:** There is a discontinuity in $P(D = 1 | X)$ at $X = c$.

If these conditions hold, the fuzzy RD estimator gives a valid estimate of the causal effect of treatment for compliers.

### Equivalent Representation Using Expectations

We can also define [LATE](#sec-local-average-treatment-effects) in terms of **conditional expectations of treatment and outcome**:

$$
\lim_{\epsilon \downarrow 0} \frac{E[Y | Z = 1, |X - c| < \epsilon] - E[Y | Z = 0, |X - c| < \epsilon]}{E[D | Z = 1, |X - c| < \epsilon] - E[D | Z = 0, |X - c| < \epsilon]}
$$

where $Z$ is the instrument (indicator for being above the cutoff). This approach highlights the IV nature of fuzzy RD.

### Estimation Strategies

There are two ways to estimate the [LATE](#sec-local-average-treatment-effects) in practice. They give the same estimate when they use the same bandwidth and kernel weights, and when both stages in Approach 2 include $(X_i - c)$ and $Z_i (X_i - c)$:

#### Approach 1: Two-Step Estimation

1.  **Estimate Sharp RD for the Outcome** $Y$:
    -   Regress $Y$ on $X$ using a local linear regression on either side of $c$.
    -   Estimate the discontinuity in $E[Y|X]$ at $c$.
2.  **Estimate Sharp RD for the Treatment** $D$:
    -   Regress $D$ on $X$ using a local linear regression on either side of $c$.
    -   Estimate the discontinuity in $E[D|X]$ at $c$.
3.  **Compute the Ratio**:
    -   Divide the estimated discontinuity in $E[Y|X]$ by the estimated discontinuity in $E[D|X]$.

Mathematically:

$$
\widehat{\text{LATE}} = \frac{\widehat{E[Y \mid X = c^+]} - \widehat{E[Y \mid X = c^-]}}{\widehat{E[D \mid X = c^+]} - \widehat{E[D \mid X = c^-]}}
$$

#### Approach 2: Instrumental Variables Regression

-   Subset the data to observations close to $c$.

-   Use $Z_i$ (above/below cutoff indicator) as an instrument for $D_i$ in a two-stage least squares regression:

    1.  **First-stage regression (predicting treatment using the cutoff indicator):**

        $$
        D_i = \alpha + \beta Z_i + \gamma_1 (X_i - c) + \gamma_2 Z_i (X_i - c) + \epsilon_i
        $$

        -   This captures the effect of the cutoff on treatment assignment.

    2.  **Second-stage regression (estimating treatment effect using predicted** $D_i$):

        $$
        Y_i = \delta + \tau \widehat{D}_i + \lambda_1 (X_i - c) + \lambda_2 Z_i (X_i - c) + \nu_i
        $$

        -   The coefficient $\tau$ gives the [LATE estimate](#sec-local-average-treatment-effects).

### Practical Considerations

-   **Bandwidth Selection**: Only observations near the cutoff should be used. Methods like **cross-validation** or the optimal bandwidth selectors of @calonico2020optimal can help.
-   **Polynomial Order**: A local linear model is typically preferred, but higher-order polynomials may be used cautiously.
-   **Robust Inference**: Standard errors should be computed using heteroskedasticity-robust and clustered standard errors if necessary.
-   **Strong first-stage** (e.g., $F$-stat $\ge$ 16); no exclusion restriction violations; same model for both outcome and treatment take-up.

### Steps for Fuzzy RD

A complete fuzzy RD analysis proceeds through three connected stages: visual diagnosis, two-stage estimation, and a battery of robustness checks. Treating these as a sequence rather than a checklist matters, because each stage informs the next. The visual stage builds intuition about whether a discontinuity exists in the outcome and whether the cutoff actually shifts the probability of treatment, the estimation stage formalizes that intuition through two-stage least squares, and the robustness stage stress-tests the resulting estimate against the most common threats to RD validity. Skipping the visualization stage in particular tends to mask cases where the first stage is too weak for IV inference to be credible.

#### Visualization

1.  Graph the Outcome Variable:
    -   Compute the average outcome within bins of the running variable $X_i$.
    -   Choose bins large enough to display smooth trends but small enough to reveal discontinuities at the cutoff.
    -   Overlay a smoothed regression line on either side of the cutoff to visualize any jumps.
2.  Graph the Probability of Treatment:
    -   Compute the average treatment probability within the same bins.
    -   Plot $E[D|X]$ to check for a discontinuity at $X = c$, confirming the first-stage relevance of the instrument.

#### Estimation of Treatment Effect

Use Two-Stage Least Squares to estimate the [Local Average Treatment Effect](#sec-local-average-treatment-effects):

1.  First Stage (Predict Treatment Using Cutoff Indicator $Z_i$): $$
    D_i = \alpha + \beta Z_i + \gamma_1 (X_i - c) + \gamma_2 Z_i (X_i - c) + \epsilon_i
    $$
    -   This regression captures how treatment probability changes at the cutoff.
    -   The coefficient $\beta$ measures the **jump in treatment probability** at $X = c$.
2.  Second Stage (Estimate Outcome Using Predicted Treatment): $$
    Y_i = \delta + \tau \widehat{D}_i + \lambda_1 (X_i - c) + \lambda_2 Z_i (X_i - c) + \nu_i
    $$
    -   The coefficient $\tau$ gives the [LATE](#sec-local-average-treatment-effects), which estimates the treatment effect for compliers.

#### Robustness Checks

The robustness battery serves a different purpose from the point estimation above: it probes whether the assumptions underlying that estimate are credible in the data at hand. Each check below targets a specific failure mode. Covariate jumps speak to the no-confounding-discontinuity assumption, the McCrary density test addresses manipulation of the running variable (see \@ref(sec-mccrary-sorting-test)), placebo cutoffs guard against spurious patterns that look like discontinuities, and bandwidth sensitivity exposes overreliance on a particular window. A fuzzy RD estimate that survives all of these checks is far more defensible than one that simply emerges from a single specification.

1.  Assess Possible Jumps in Other Covariates:
    -   Check whether other pre-determined covariates (e.g., age, income) exhibit discontinuities at the cutoff.
    -   If covariates jump, this may indicate endogenous sorting or omitted variable bias.
2.  Hypothesis Testing for Bunching (McCrary Test):
    -   Test for manipulation of the running variable by examining whether the density of $X_i$ changes discontinuously at $c$.
    -   A significant density jump suggests sorting behavior, which could invalidate RD assumptions.
3.  Placebo Tests:
    -   Repeat the analysis at fake cutoffs (values of $X$ where no intervention occurs).
    -   If a treatment effect appears at a placebo cutoff, this suggests a spurious RD effect.
4.  Varying Bandwidth Sensitivity:
    -   Re-run the analysis using different bandwidths around the cutoff.
    -   Check whether estimates remain stable as the window narrows or expands.

------------------------------------------------------------------------

## Sharp Regression Discontinuity Design {#sec-sharp-regression-discontinuity-design}

A Sharp Regression Discontinuity Design occurs when treatment assignment follows a strict rule at a known cutoff. That is, units receive treatment **if and only if** their running variable $X_i$ crosses a threshold $c$:

$$
D_i =
\begin{cases}
1 & \text{if } X_i \geq c \\
0 & \text{if } X_i < c
\end{cases}
$$

Unlike [Fuzzy RD](#sec-fuzzy-regression-discontinuity-design), where treatment probability changes discontinuously but is not deterministic, [Sharp RD](#sec-sharp-regression-discontinuity-design) ensures perfect compliance with the cutoff rule.

The key idea is that **units just below and just above the cutoff are nearly identical in expectation**, except for their treatment status. This mimics [randomized experiments](#sec-the-gold-standard-randomized-controlled-trials) in a local neighborhood around $X = c$.

### Assumptions for Identification

For a valid Sharp RD design, we assume:

1.  **Continuity of the Conditional Expectation of Potential Outcomes**
    -   The expected outcome given $X$ is **smooth at** $c$ in the absence of treatment: $$
        \lim_{x \uparrow c} E[Y(0) | X = x] = \lim_{x \downarrow c} E[Y(0) | X = x].
        $$
    -   The same condition must hold for $E[Y(1) | X = x]$, so that the jump is the effect at $X = c$.
    -   This ensures that any observed discontinuity in $E[Y | X]$ at $X = c$ is due to treatment, not pre-existing differences.
2.  **No Manipulation of the Running Variable**
    -   Agents cannot perfectly sort themselves around the cutoff (e.g., students manipulating test scores to qualify for a scholarship).
    -   This is typically checked using the McCrary density test to detect discontinuities in the density of $X$ at $c$.
3.  **Local Randomization** (an alternative, stronger assumption)
    -   Within a small window around the cutoff, individuals are **as good as randomly assigned** to treatment or control. Continuity alone is enough for the effect at the cutoff.

If the first two conditions hold, the Sharp RD estimator is consistent for the causal effect of treatment at the cutoff.

### Estimating the Local Average Treatment Effect

The treatment effect at the cutoff is given by:

$$
\tau = \lim_{x \downarrow c}E[Y | X = x] - \lim_{x \uparrow c} E[Y | X = x].
$$

This represents the jump in the expected outcome at the cutoff.

### Estimation Methods

1.  Local Linear Regression

A common approach is to estimate separate linear regressions on **each side of the cutoff**:

For observations **below** the cutoff $(X < c)$:

$$
Y_i = \alpha + \beta (X_i - c) + \epsilon_i.
$$

For observations **above** the cutoff $(X \geq c)$:

$$
Y_i = \gamma + \delta (X_i - c) + \nu_i.
$$

The **treatment effect at** $X = c$ is the difference between the two intercepts, $\tau = \gamma - \alpha$. Equivalently, it is the coefficient on $D_i$ in a single regression of $Y_i$ on $D_i$, $(X_i - c)$, and $D_i (X_i - c)$.

In practice, we estimate:

$$
\hat{\tau} = \hat{E}[Y | X = c^+] - \hat{E}[Y | X = c^-].
$$

This can be implemented using Weighted Least Squares with observations near the cutoff receiving higher weights.

2.  **Global Polynomial Regression**

An alternative approach is to use a polynomial regression:

$$
Y_i = \alpha + \sum_{k=1}^{K} \beta_k (X_i - c)^k + \tau D_i + \epsilon_i.
$$

where:

-   Higher-order terms $(X_i - c)^k$ capture nonlinear relationships.

-   Typical choices for $K$ are 2 or 3, but higher orders may lead to overfitting.

3.  **Nonparametric Local Regression**

Instead of assuming a linear or polynomial relationship, a local regression (kernel-based) method estimates:

$$
\hat{E}[Y | X = x] = \frac{\sum_{i=1}^{n} K_h (X_i - x) Y_i}{\sum_{i=1}^{n} K_h (X_i - x)}.
$$

where $K_h$ is a kernel function (e.g., Epanechnikov), and $h$ is the bandwidth. The average is computed separately on each side of the cutoff. Because a local average has a large bias at a boundary point, a local linear fit is preferred there.

-   A smaller $h$ captures local variation but increases variance.
-   A larger $h$ smooths noise but risks bias.

### Steps for Sharp RD

#### Visualization

-   Graph the outcome variable: 
    -   Compute binned averages of $Y_i$ over intervals of $X$.
    -   Choose bin sizes that balance smoothness and clarity.
    -   Overlay a smoothed regression line on each side of $c$.
-   Graph the running variable's density: 
    -   Use histograms to check for manipulation.
    -   Conduct a McCrary density test to detect discontinuities.

#### Estimation of the Treatment Effect

-   Run local linear regression separately on both sides of the cutoff.
-   Use [nonparametric methods](#sec-nonparametric-regression) (e.g., kernel regression) for robustness.
-   Estimate treatment effect using: $$
    \hat{\tau} = \hat{E}[Y | X = c^+] - \hat{E}[Y | X = c^-].
    $$

#### Robustness Checks

1.  Check for Jumps in Other Covariates

-   If any pre-determined covariate jumps at the cutoff, it suggests sorting or omitted variable bias.

-   Run RD regressions for each covariate:

    $$
    W_i = \alpha + \beta (X_i - c) + \gamma D_i + \epsilon_i.
    $$

-   A significant $\gamma$ suggests a violation of continuity assumptions.

2.  McCrary Density Test (Checking for Manipulation)

-   Run the McCrary test to examine whether the density of $X_i$ exhibits a discontinuity at $c$.
-   A significant jump indicates sorting behavior, which can invalidate the RD design.

3.  Placebo Tests

-   Perform fake cutoff tests by estimating RD effects at arbitrary points $c^*$.
-   If significant effects appear at non-cutoff points, the RD design may be picking up spurious trends.

4.  Varying Bandwidth

-   Re-run RD analysis using different bandwidths $h$.
-   If results change dramatically, treatment effects may be highly sensitive to bandwidth choice.
-   Use data-driven bandwidth selection methods (e.g., @imbens2012optimal).

------------------------------------------------------------------------

## Regression Kink Design {#sec-regression-kink-design}

The Regression Kink Design (RKD) extends the logic of RD by exploiting **changes in the slope** of the treatment intensity function at a known threshold rather than a discontinuous jump in treatment assignment.

Instead of an RD jump in treatment probability at $X = c$, the treatment function $b(X)$ exhibits a **kink** at the cutoff:

-   In [Sharp RKD](#sec-identification-in-sharp-regression-kink-design), the kink is deterministic, meaning the treatment function $b(X)$ changes its slope exactly at $X = c$.
-   In [Fuzzy RKD](#sec-identification-in-fuzzy-regression-kink-design), treatment assignment remains probabilistic, requiring an **instrumental variable approach** similar to Fuzzy RD.

Example: Unemployment Benefits

Consider an unemployment insurance program where benefits increase at a diminishing rate as prior earnings increase. The function governing benefits, $b(X)$, exhibits a kink at a threshold $X = c$. The RKD framework allows us to estimate the marginal causal effect of additional benefits on employment duration.

### Identification in Sharp Regression Kink Design {#sec-identification-in-sharp-regression-kink-design}

In a Sharp RKD, the treatment intensity function $b(X)$ exhibits a known change in slope at $X = c$, formally:

$$
D_i = b(X_i), \quad \text{where } b(X) \text{ has a kink at } X = c.
$$

The key identification assumption is that the potential outcome function $E[Y(d) | X]$ is smooth in $X$, with a slope that does not change at $c$. Thus, any observed change in the slope of $E[Y | X]$ at $X = c$ can be attributed to the change in $b(X)$.

The causal effect of interest is:

$$
\alpha_{KRD} = \frac{\lim\limits_{x \downarrow c} \frac{d}{dx}E[Y |X = x]- \lim\limits_{x \uparrow c} \frac{d}{dx}E[Y |X = x]}{\lim\limits_{x \downarrow c} \frac{d}{dx}b(x) - \lim\limits_{x \uparrow c} \frac{d}{dx}b(x)}.
$$

where:

-   $b(X)$ is a known function determining treatment intensity.

-   The numerator captures the discontinuous change in the slope of the expected outcome at $X = c$.

-   The denominator captures the change in the slope of the treatment function at $X = c$.

If $b(X)$ is known and deterministic, the denominator is non-random, allowing for precise estimation of $\alpha_{KRD}$.

#### Assumptions for Identification

1.  **Continuity of Potential Outcomes**
    -   The expected potential outcomes $E[Y(d)|X]$ are continuously differentiable in $X$ at $c$ (no jumps and no kinks).
2.  **No Manipulation of the Running Variable**
    -   The density of $X$ is continuously differentiable at $X = c$, so neither its level nor its slope changes there. A kink in the density suggests that agents sort in response to the kink in the policy.
3.  **First-Stage Validity**
    -   The slope of $b(X)$ must change at $X = c$ (i.e., the kink must exist).

If these assumptions hold, $\alpha_{KRD}$ represents the marginal causal effect of treatment intensity on the outcome.

### Identification in Fuzzy Regression Kink Design {#sec-identification-in-fuzzy-regression-kink-design}

In Fuzzy RKD, the treatment function $D_i$ does not directly follow a deterministic function $b(X)$ but its conditional mean exhibits a kink:

$$
E[D | X] \text{ has a kink at } X = c.
$$

The treatment intensity function is unknown, requiring an instrumental variable (IV) strategy, analogous to Fuzzy RD.

The causal effect is given by:

$$
\alpha_{KRD} = \frac{\lim\limits_{x \downarrow c} \frac{d}{dx}E[Y |X = x]- \lim\limits_{x \uparrow c} \frac{d}{dx}E[Y |X = x]}{\lim\limits_{x \downarrow c} \frac{d}{dx}E[D |X = x]- \lim\limits_{x \uparrow c} \frac{d}{dx}E[D |X = x]}.
$$

where:

-   The numerator measures the kink in the expected outcome.

-   The denominator measures the kink in the expected treatment intensity.

-   The ratio provides a local instrumental variable estimate of the causal effect for compliers.

#### Identification Assumptions

In addition to the Sharp RKD assumptions, Fuzzy RKD requires:

1.  **Monotonicity**
    -   No individuals decrease their treatment intensity while others increase at the kink (analogous to Fuzzy RD monotonicity).
2.  **Relevance of the Kink**
    -   There must be a statistically significant slope change in $E[D | X]$ at $X = c$.

If these assumptions hold, the Fuzzy RKD estimator identifies a local treatment effect.

### Estimation of RKD Effects

RKD estimation involves three main steps:

#### Step 1: Estimating the Kink in the Outcome Function

Estimate the left- and right-hand derivatives of $E[Y | X]$:

$$
\begin{aligned}
\left.\frac{d}{dx}E[Y | X = x]\right|_{c^+} &= \lim_{h \downarrow 0} \frac{E[Y | X = c + h] - E[Y | X = c]}{h}, \\
\left.\frac{d}{dx}E[Y | X = x]\right|_{c^-} &= \lim_{h \downarrow 0} \frac{E[Y | X = c] - E[Y | X = c - h]}{h}.
\end{aligned}
$$

The kink is the difference between the two derivatives. They can be estimated using:

-   Local linear regression on either side of the kink.

-   Higher-order polynomial regression for improved flexibility.

#### Step 2: Estimating the Kink in the Treatment Function

For [Sharp RKD](#sec-identification-in-sharp-regression-kink-design), the kink in $b(X)$ is known.

For [Fuzzy RKD](#sec-identification-in-fuzzy-regression-kink-design), estimate the kink in $E[D | X]$:

$$
\begin{aligned}
\left.\frac{d}{dx}E[D | X = x]\right|_{c^+} &= \lim_{h \downarrow 0} \frac{E[D | X = c + h] - E[D | X = c]}{h}, \\
\left.\frac{d}{dx}E[D | X = x]\right|_{c^-} &= \lim_{h \downarrow 0} \frac{E[D | X = c] - E[D | X = c - h]}{h}.
\end{aligned}
$$

Use local regression or piecewise polynomials to estimate the two slopes and take their difference.

#### Step 3: Compute RKD Estimator

For [Sharp RKD](#sec-identification-in-sharp-regression-kink-design):

$$
\hat{\alpha}_{KRD} = \frac{\hat{\tau}_Y}{\tau_b},
$$

where:

-   $\hat{\tau}_Y$ is the estimated kink in $E[Y | X]$.

-   $\tau_b$ is the known slope change in $b(X)$.

For [Fuzzy RKD](#sec-identification-in-fuzzy-regression-kink-design):

$$
\hat{\alpha}_{KRD} = \frac{\hat{\tau}_Y}{\hat{\tau}_D}.
$$

where:

-   $\hat{\tau}_D$ is the estimated kink in $E[D | X]$.

### Robustness Checks

1.  **Assess Covariate Smoothness**
    -   Verify that pre-determined covariates (e.g., age, education) do not exhibit kinks at $X = c$.
2.  **Check for Manipulation of the Running Variable**
    -   Perform a McCrary test for a jump in the density of $X$ at $X = c$, and also test for a change in the slope of the density.
3.  **Placebo Kinks**
    -   Test for spurious kinks at other arbitrary values of $X$.
4.  **Bandwidth Sensitivity**
    -   Estimate RKD effects with varying bandwidths to check for consistency.

------------------------------------------------------------------------

## Multi-Cutoff Regression Discontinuity Design {#sec-multi-cutoff-regression-discontinuity-design}

The Multi-Cutoff Regression Discontinuity Design extends the standard RD framework by allowing for **multiple cutoff points** across different groups or geographic regions. Instead of a single threshold $c$, different subgroups are assigned different cutoffs $C_i$. This framework allows for a **heterogeneous treatment effect** function:

$$
\tau (x,c)= E[Y_{1i} - Y_{0i}|X_i = x, C_i = c].
$$

### Motivation for Multi-Cutoff RD

-   **Policy Variation**: Policies often implement different cutoffs across regions or institutions (e.g., different states setting different minimum test scores for scholarship eligibility).
-   **Generalizability**: Allows estimation of treatment effects across multiple populations instead of relying on a single threshold.
-   **Improved Precision**: Leveraging multiple thresholds can enhance statistical power compared to a single-cutoff RD.

The multi-cutoff RD framework provides several advantages:

1.  **Estimation of Local Heterogeneous Effects**
    -   Unlike standard RD, which estimates a single treatment effect, multi-cutoff RD allows heterogeneity in effects across groups.
2.  **Improved Precision**
    -   More observations across different thresholds can increase statistical power.
3.  **Policy Implications**
    -   Useful in settings where policy thresholds vary (e.g., different states setting different income eligibility limits for welfare programs).

### Identification

Under the potential outcomes framework, each unit $i$ has:

-   A running variable $X_i$.

-   A cutoff specific to their group $C_i$.

-   A binary treatment indicator:

$$
D_i = I(X_i \geq C_i).
$$

The observed outcome is:

$$
Y_i = D_i Y_{1i} + (1 - D_i) Y_{0i}.
$$

The treatment effect is the expected difference in potential outcomes:

$$
\tau(x, c) = E[Y_{1i} - Y_{0i} | X_i = x, C_i = c].
$$

### Key Assumptions

To ensure causal identification, we extend the standard RD assumptions:

1.  **Continuity of Potential Outcomes**
    -   The expected potential outcomes $E[Y(0)|X]$ and $E[Y(1)|X]$ are smooth functions of $X$ at each cutoff $C_i$.
    -   Formally: $$
        \lim_{x \uparrow C_i} E[Y(0)|X=x, C_i=c] = \lim_{x \downarrow C_i} E[Y(0)|X=x, C_i=c].
        $$
2.  **No Manipulation of the Running Variable**
    -   The density of $X_i$ must be continuous at each $C_i$, ensuring that individuals cannot selectively sort above or below their assigned cutoff.
3.  **Local Randomization** (an alternative, stronger assumption)
    -   Within a small window around each cutoff, units are **as-good-as-randomly assigned** to treatment or control.
4.  **Independence Across Cutoffs**
    -   The cutoff assignment rule should be exogenous and not correlated with unobserved determinants of $Y$.

If these assumptions hold, each cutoff provides a valid local treatment effect estimate.

### Estimation Approaches

#### Pooling Cutoffs with Fixed Effects

A straightforward way to estimate multi-cutoff RD is to include **cutoff fixed effects**:

$$
Y_i = \alpha_{C_i} + \beta (X_i - C_i) + \tau D_i + \epsilon_i.
$$

where:

-   $\tau$ captures a **weighted average of the cutoff-specific effects**, with more weight on cutoffs that have more observations nearby [@cattaneo2016interpreting].

-   $\alpha_{C_i}$ is a **cutoff fixed effect** that accounts for different intercepts across groups.

#### Separate RD Estimation for Each Cutoff

Instead of pooling, we can estimate **separate RD effects for each** $C_i$:

$$
\tau_c = \lim_{x \downarrow C_i}E[Y|X = x, C_i = c] - \lim_{x \uparrow C_i} E[Y|X = x, C_i = c].
$$

This approach allows for **heterogeneous treatment effects**.

#### Interaction Model for Heterogeneous Effects

To estimate how treatment effects vary with $C_i$, we interact $D_i$ with $C_i$:

$$
Y_i = \alpha_{C_i} + \beta (X_i - C_i) + \tau D_i + \lambda D_i C_i + \epsilon_i.
$$

where:

-   $\lambda$ captures how the treatment effect varies with the cutoff.

-   A significant $\lambda$ implies that $\tau(x, c)$ is not constant across cutoffs.

#### Nonparametric Local Estimation

A fully flexible approach estimates $\tau(c, c)$, the effect at $x = c$ for units that face cutoff $c$, separately at each cutoff using kernel-based methods:

$$
\hat{\tau}(c) = \frac{\sum_{i: C_i = c} K_h (X_i - c) D_i Y_i}{\sum_{i: C_i = c} K_h (X_i - c) D_i} - \frac{\sum_{i: C_i = c} K_h (X_i - c) (1 - D_i) Y_i}{\sum_{i: C_i = c} K_h (X_i - c) (1 - D_i)}.
$$

where:

-   $K_h(\cdot)$ is a kernel function (e.g., Epanechnikov).

-   $h$ is the bandwidth, chosen via cross-validation.

### Robustness Checks

1.  **Covariate Balance at Each Cutoff**

-   Test whether pre-treatment covariates show jumps at each $C_i$.

-   Run placebo RD regressions on covariates:

    $$
    W_i = \alpha + \beta (X_i - C_i) + \gamma D_i + \epsilon_i.
    $$

-   A significant $\gamma$ suggests that RD assumptions are violated.

2.  **McCrary Density Test**

-   Perform a McCrary test separately at each cutoff to check for manipulation:

    $$
    f(x \mid C_i = c) \text{ should be continuous at } x = c.
    $$

-   If discontinuities exist, individuals may be sorting around cutoffs.

3.  **Placebo Cutoffs**

-   Implement fake cutoffs and re-estimate $\tau(x, c)$.
-   If significant effects appear, the RD estimates may be biased.

4.  **Varying Bandwidths**

-   Re-estimate treatment effects using different bandwidths.
-   If $\hat{\tau}(x,c)$ changes drastically, it suggests sensitivity to bandwidth choice.

------------------------------------------------------------------------

## Multi-Score Regression Discontinuity Design {#sec-multi-score-regression-discontinuity-design}

The **Multi-Score Regression Discontinuity Design** extends the **standard single-score RD** and [the multi-cutoff RD](#sec-multi-cutoff-regression-discontinuity-design) by introducing multiple running variables that simultaneously determine treatment eligibility. Instead of relying on a single threshold for assignment, treatment now depends on a **combination of multiple continuous scores** crossing predetermined cutoffs.

Multi-score RD is relevant when policy eligibility is based on multiple criteria, such as:

-   Education: Honors program admission based on both math and English scores.

-   Healthcare: Medical trial eligibility based on both BMI and blood pressure levels.

-   Taxation: Tax incentives based on income level and household size.

### General Framework

Each individual $i$ has:

-   Two running variables, $X_{1i}$ and $X_{2i}$.

-   Two predetermined cutoffs, $C_1$ and $C_2$.

-   A binary treatment indicator $D_i$, assigned based on whether the individual's scores exceed both thresholds.

The treatment effect is defined as:

$$
\tau (x_1, x_2) = E[Y_{1i} - Y_{0i} | X_{1i} = x_1, X_{2i} = x_2].
$$

This represents the [local average treatment effect](#sec-local-average-treatment-effects) in a two-dimensional RD setting.

### Identification

Under the potential outcomes framework, for each individual $i$, we define:

-   $Y_{1i}$: Potential outcome under treatment.

-   $Y_{0i}$: Potential outcome under control.

-   $D_i$: Treatment assignment rule.

The observed outcome is:

$$
Y_i = D_i Y_{1i} + (1 - D_i) Y_{0i}.
$$

The treatment assignment mechanism follows:

$$
D_i =
\begin{cases}
1 & \text{if } X_{1i} \geq C_1 \text{ and } X_{2i} \geq C_2, \\
0 & \text{otherwise}.
\end{cases}
$$

### Key Assumptions

To ensure valid causal inference, the multi-score RD framework extends the standard RD assumptions:

1.  **Continuity of Potential Outcomes in Both Running Variables**
    -   The expected potential outcomes $E[Y(0) | X_1, X_2]$ and $E[Y(1) | X_1, X_2]$ are smooth in both $X_1$ and $X_2$.
    -   Formally: $$
        \begin{aligned}
\lim_{(x_1, x_2) \to (C_1, C_2)^-} E[Y(0) | X_1 = x_1, X_2 = x_2] = \\
\lim_{(x_1, x_2) \to (C_1, C_2)^+} E[Y(0) | X_1 = x_1, X_2 = x_2].
\end{aligned}
        $$
    -   Ensures that any observed discontinuity in $E[Y | X_1, X_2]$ is attributable to treatment.
2.  **No Manipulation of Running Variables**
    -   The density of $(X_1, X_2)$ must be continuous at $(C_1, C_2)$.
    -   No agents should be able to precisely manipulate their scores to cross the threshold.
3.  **Local Randomization** (an alternative, stronger assumption)
    -   Within a small window around $(C_1, C_2)$, units are **as good as randomly assigned** to treatment or control.
4.  **No Interaction Effects in Running Variables** (optional)
    -   In some models, we assume that the effect of crossing $C_1$ does not depend on $C_2$ and vice versa.

These conditions are written for the corner $(C_1, C_2)$, but treatment changes along a whole boundary. If the first two hold at every point of that boundary, $\tau(x_1, x_2)$ is identified for each $(x_1, x_2)$ with $x_1 = C_1$ and $x_2 \geq C_2$, or with $x_1 \geq C_1$ and $x_2 = C_2$. The effect at each such point is the discontinuity in $E[Y | X_1, X_2]$ across the boundary, and the corner is one of these points.


### Estimation Approaches

#### Local Linear Regression in Two Dimensions

The simplest approach is to estimate separate regressions for **treated and untreated units** near the corner $(C_1, C_2)$:

For untreated observations near the corner, including those above only one of the two thresholds:

$$
Y_i = \alpha + \beta_1 (X_{1i} - C_1) + \beta_2 (X_{2i} - C_2) + \epsilon_i.
$$

For treated observations, which are above both thresholds:

$$
Y_i = \gamma + \delta_1 (X_{1i} - C_1) + \delta_2 (X_{2i} - C_2) + \nu_i.
$$

The treatment effect at the corner is the difference between the two intercepts, $\tau = \gamma - \alpha$, and it is estimated as:

$$
\hat{\tau} = \hat{E}[Y | X_1 = C_1^+, X_2 = C_2^+] - \hat{E}[Y | X_1 = C_1^-, X_2 = C_2^-].
$$

This approach assumes **local linearity**, but higher-order polynomials can be used:

$$
Y_i = \alpha + \sum_{k=1}^{K} \beta_k (X_{1i} - C_1)^k + \sum_{k=1}^{K} \gamma_k (X_{2i} - C_2)^k + \tau D_i + \epsilon_i.
$$

#### Kernel-Weighted Estimation

A more flexible approach estimates $\tau(x_1, x_2)$ using nonparametric local regression:

$$
\begin{aligned}
\hat{\tau}(x_1, x_2) ={}& \frac{\sum_{i=1}^{n} K_h (X_{1i} - x_1) K_h (X_{2i} - x_2) D_i Y_i}{\sum_{i=1}^{n} K_h (X_{1i} - x_1) K_h (X_{2i} - x_2) D_i} \\
&- \frac{\sum_{i=1}^{n} K_h (X_{1i} - x_1) K_h (X_{2i} - x_2) (1 - D_i) Y_i}{\sum_{i=1}^{n} K_h (X_{1i} - x_1) K_h (X_{2i} - x_2) (1 - D_i)}.
\end{aligned}
$$

where:

-   $K_h(\cdot)$ is a kernel function (e.g., Epanechnikov).

-   $h$ is the bandwidth, selected via cross-validation.

#### Interaction Model for Heterogeneous Effects

To assess **interaction effects between running variables**, estimate:

$$
Y_i = \alpha + \beta_1 (X_{1i} - C_1) + \beta_2 (X_{2i} - C_2) + \tau D_i + \lambda D_i (X_{1i} - C_1)(X_{2i} - C_2) + \epsilon_i.
$$

-   $\lambda$ captures whether the treatment effect depends on both $X_1$ and $X_2$.

### Robustness Checks

1.  **Covariate Balance in Both Dimensions**
    -   Test whether pre-treatment covariates jump at $(C_1, C_2)$.
2.  **McCrary Density Test in Two Dimensions**
    -   Verify that density of $(X_1, X_2)$ is smooth at $(C_1, C_2)$.
3.  **Placebo Cutoffs**
    -   Implement fake cutoffs and re-estimate $\tau(x_1, x_2)$.
4.  **Varying Bandwidths**
    -   Re-estimate using different bandwidths for robustness.

## Geographic Boundaries and Border-Pair Designs {#sec-geographic-border-designs}

Many treatments change at a line on a map. A school attendance zone, a state minimum wage, a tax jurisdiction, a colonial labor draft, and the reach of a television market all switch abruptly at a boundary while the people, land, and economy on the two sides change gradually. Two research designs exploit this, and they rest on different assumptions.

The first is the boundary RD. Each unit's running variable is its signed distance to the boundary, and the estimand is the jump in the outcome at distance zero. @black1999better compares house prices on the two sides of elementary school attendance boundaries within the same neighborhood, and @dell2010persistent estimates the long-run effect of the Peruvian mining *mita* from households just inside and just outside its historical catchment. @keele2015geographic show that a boundary is really a [multi-score RD](#sec-multi-score-regression-discontinuity-design) with latitude and longitude as the two scores. Collapsing them to a single distance throws away where along the boundary a unit sits, so the cleaner estimand is a set of boundary-point effects, each comparing units close to the same point on the line.

The second is the border-pair design. Adjacent units on opposite sides are grouped into pairs, and pair-by-period fixed effects absorb every shock the two sides share. @holmes1998effect uses state borders to study right-to-work laws and manufacturing. @dube2010minimum compare all contiguous county pairs that straddle a state border to estimate minimum wage effects. @shapiro2018positive moves the idea to advertising, using the borders of Nielsen Designated Market Areas (DMAs), the geographic units in which local television time is sold. This design needs no running variable and no bandwidth, and it accommodates a continuous treatment intensity (dollars of minimum wage, thousands of ads) rather than a binary switch. What it gives up is the local argument at a point. The border band has width, so the design is only as good as the continuity of confounders across that band.

### Identification in a Border-Pair Design

Let $b$ index borders, $m$ the market on one side, and $t$ time. A border-unit $(b, m)$ collects the units on side $m$ of border $b$. With treatment intensity $A_{mt}$ set at the market level, the estimating equation is

$$
Y_{bmt} = \alpha_{bt} + \tau A_{mt} + X_{bmt}'\beta + \varepsilon_{bmt},
$$

where $\alpha_{bt}$ is a border-by-period fixed effect. Because $\alpha_{bt}$ is common to both sides, $\tau$ is identified only from the difference between the two sides of the same border in the same period. The identifying assumption is

$$
E\left[\varepsilon_{bmt} - \varepsilon_{bm't} \mid A_{mt} - A_{m't}, X\right] = 0,
$$

that is, the side that receives more treatment would not have had systematically different outcomes without it. Market-level choices are allowed to be endogenous to conditions in the market as a whole. What is ruled out is that the cross-border gap in treatment tracks a cross-border gap in the outcome's other determinants.

Four threats recur.

1.  Compound treatment. A boundary rarely carries only one policy. State borders carry tax codes, court systems, and bankruptcy exemptions, and DMA borders carry every industry's local advertising, not only the industry of interest. @keele2015geographic call this the compound treatment problem. The remedies are to restrict to boundaries that carry only the treatment (DMA borders inside a single state) or to control directly for the bundled treatments.
2.  Sorting. If households or firms choose their side of the line in response to the treatment, the sides stop being comparable. Sorting is less plausible when the treatment is something people rarely know about when they move, such as which media market a county belongs to, and more plausible for school zones or tax rates.
3.  Spillovers. Commuting, shopping, and broadcast signals cross boundaries. Spillovers bias $\tau$ toward zero because the less treated side is partly treated.
4.  Band width. Even with no sorting and no spillovers, a border-unit is a band, not a line. If confounders have a steep spatial gradient, the side that sits closer to a high-confounder core differs from its neighbor, and pair fixed effects remove only part of the bias. Balance tests on predetermined local variables are the diagnostic.

Inference needs care because the treatment varies at the market-by-period level while the sample is organized by border. One market contributes to every border it touches, and a county touching two other markets appears in two border-units. Clustering only by border treats these duplicated observations and shared market shocks as independent. @dube2010minimum cluster two ways, by state and by border segment. The analog for media markets is to cluster by border and by market.

### Worked Example: Bankruptcy Lawyer Advertising at DMA Borders

@lee2026bankruptcy asks whether television advertising by bankruptcy law firms helps or harms financially distressed households. The question has real policy stakes. Bankruptcy lawyers are paid per case regardless of outcome, legal advertising was banned in the United States until 1977, and professional rules still restrict solicitation, all on the theory that lawyers induce filings that do not serve the client. Against that, a long literature documents that most households who would gain from bankruptcy do not file, which suggests the opposite problem.

The data merge Kantar records of every local television ad aired in the top 101 DMAs (2013 to 2019) with the FRBNY Consumer Credit Panel/Equifax, a 5 percent random sample of U.S. credit files, and with Federal Judicial Center records of every bankruptcy case. Local television is about 89 percent of bankruptcy law firms' advertising spending, so the DMA is the relevant unit of treatment.

The paper first shows why a naive comparison fails. Ads and filings share the same seasonality, and in the first months of COVID-19 law firms raised advertising to record levels in anticipation of a wave of distress that forbearance policy then prevented. Ad budgets respond to expected demand. The design answer follows @shapiro2018positive. Ad budgets are set for the DMA as a whole, which in practice means for its central city, while DMA border counties sit on the outskirts far from any city. On each side of a border the residents see their own DMA's ads, and federal rules prevent cable and satellite operators from carrying broadcast signals across DMA lines. The 732 border counties form 131 border pairs.

The evidence is built in layers that each answer a specific objection.

1.  Maps. DMA-level filing rates track DMA advertising closely, which is the endogeneity. Restricting to border counties, the filing rates on the two sides of each border become similar even though the advertising on the two sides still differs sharply.
2.  Balance. Across eight quantiles of advertising, border counties show smooth filing rates, Chapter 7 shares, discharge rates, unemployment, income, house price growth, and household debt to income, and these covariates do not predict which side of a border gets more ads.
3.  The baseline estimate. With border-by-year fixed effects and county controls, 1,000 additional ads per year raise the filing rate by 0.007 percentage points, about 2.9 percent of the mean.
4.  Bundled treatments. Ads by other industries also jump at DMA borders. Adding doctors, investment managers, mortgage lenders, personal injury lawyers, paycheck services, retirement planners, and auto lenders as controls leaves the bankruptcy ad coefficient unchanged, and none of the other industries matters.
5.  Bundled law. Restricting to DMA borders inside a single state removes differences in exemptions and courts. The estimate is unchanged.
6.  Dynamics. Only the current year's ads matter, consistent with ads working on households already close to filing.
7.  Magnitude. Scaled up to an average DMA, the estimate implies about \$240 of fee revenue per ad against about \$100 of airtime cost, which is a plausible margin for a profit-maximizing advertiser. A causal estimate that implied firms were losing money on every ad, or earning a thousand-fold return, would be a warning.

The paper then turns to household outcomes. Because filers are rare, it builds the population at risk from credit records: a linear probability model of filing on credit score, delinquency, tradelines, and their lags, with households in the top 0.25 percent of predicted risk who do not file serving as the comparison for filers. More advertising is associated with a higher chance of a prime credit score four years later, less delinquency, more credit, and more auto loans.

Two features of this second stage are worth reading closely, because they show how a design can weaken as a paper moves from its first result to its later ones. First, the household regressions use county and year fixed effects rather than border-by-year fixed effects, so they are identified from changes in a DMA's advertising over time within a county, not from the cross-border contrast that justified the filing result. The simulation below shows how much that can matter. Second, the paper reports an IV estimate that uses ad exposure as an instrument for filing, while stating plainly that the exclusion restriction is doubtful because ads can change behavior without a filing. The IV estimate for the binary prime-score outcome is 1.74, which no valid instrument can produce. Section \@ref(sec-late-range-check) works through what that number reveals. The paper also profiles the filers that ads bring in, using only data on filers, and that idea is developed in Section \@ref(sec-complier-profiling).

Finally, the paper tests the alternative story directly. If ads worked by persuasion or encouraged strategic default, the extra filers would include more frivolous cases and higher debt relative to income. Ad-induced filers are instead more likely to be first-time filers, more likely to be represented and discharged, have lower debt to income, and are no more likely to be dismissed for abuse. Text from 58,335 client reviews adds a mechanism check: phrases that admit under-information or stigma ("did not know", "ashamed") are common, and they load positively on the review rating.

### Simulation: When Border Pairs Remove the Bias and When They Do Not

The proprietary credit and advertising data cannot be shared, so the simulation reproduces the structure of the design. A grid of counties is tiled into 25 media markets, each the set of counties nearest a city center, so every border is an equidistant line between two cities. Household distress has a regional part, a smooth spatial field with a slow cycle, and an urban part, a shock to each city's economy that fades within a few counties of downtown. Law firms budget ads from distress measured at the city center, so ads are endogenous at the market level. A second industry's ads respond to the same city conditions but have no effect on filings. The true effect of 1,000 ads on the filing rate is 0.007, the value in @lee2026bankruptcy.


``` r
library(data.table)
library(fixest)
library(ggplot2)

# Counties on a G x G grid, tiled into k x k media markets. Each market is the
# set of counties nearest a jittered city center, so borders are equidistant
# lines between cities. Border-units are the counties of market m that touch
# market m', one unit per side of each border.
make_geography <- function(G = 60, k = 5) {
  cty <- CJ(gx = 1:G, gy = 1:G)
  cty[, county := .I]
  sp <- G / k
  ctr <- CJ(i = 1:k, j = 1:k)
  ctr[, `:=`(cx = (i - 0.5) * sp + runif(.N, -1.5, 1.5),
             cy = (j - 0.5) * sp + runif(.N, -1.5, 1.5),
             dma = .I)]
  d2 <- outer(cty$gx, ctr$cx, "-")^2 + outer(cty$gy, ctr$cy, "-")^2
  cty[, dma := max.col(-d2)]
  nb <- rbind(
    cty[, .(county, gx = gx + 1, gy)], cty[, .(county, gx = gx - 1, gy)],
    cty[, .(county, gx, gy = gy + 1)], cty[, .(county, gx, gy = gy - 1)]
  )
  nb <- merge(nb, cty[, .(gx, gy, nb_dma = dma)], by = c("gx", "gy"))
  nb <- merge(nb[, .(county, nb_dma)], cty[, .(county, dma)], by = "county")
  units <- unique(nb[dma != nb_dma, .(county, dma, nb_dma)])
  units[, border := paste(pmin(dma, nb_dma), pmax(dma, nb_dma), sep = "-")]
  list(cty = cty, ctr = ctr, units = units[, .(county, dma, border)])
}

# Distress = regional field (static bumps of spatial scale `width` plus a
# traveling cycle of wavelength `wave`) + an urban shock that decays with
# distance from the city center on scale `core`. Ads load on distress measured
# at the city center. `court` is a market-year shock to filings that is
# unrelated to ads; it matters only for inference.
simulate_panel <- function(geo, years = 2013:2019, tau = 0.007,
                           width = 20, wave = 80, core = 1.5) {
  cty <- copy(geo$cty); ctr <- copy(geo$ctr)
  G <- max(cty$gx)
  bumps <- data.table(bx = runif(12, 0, G), by = runif(12, 0, G), h = rnorm(12))
  field <- function(x, y) {
    rowSums(sapply(seq_len(nrow(bumps)), function(b)
      bumps$h[b] / sqrt(nrow(bumps)) * 2 *
        exp(-((x - bumps$bx[b])^2 + (y - bumps$by[b])^2) / (2 * width^2))))
  }
  theta <- runif(1, 0, pi)
  cycle <- function(x, y, t) {
    sin(2 * pi * (x * cos(theta) + y * sin(theta)) / wave + 0.9 * (t - 2013))
  }
  cty[, static := field(gx, gy)]
  ctr[, `:=`(static = field(cx, cy), city_level = rnorm(.N))]
  dma_yr <- CJ(dma = ctr$dma, year = years)[ctr, on = "dma"]
  dma_yr[, city_shock := city_level + rnorm(.N, 0, 0.7)]
  dma_yr[, city_distress := static + cycle(cx, cy, year) + city_shock]
  dma_yr[, `:=`(
    ads       = pmax(0, 1.6 + 1.2 * city_distress + rnorm(.N)),  # thousands
    other_ads = pmax(0, 2.0 + 1.0 * city_distress + rnorm(.N)),  # no effect
    court     = rnorm(.N, 0, 0.012)
  )]
  pan <- CJ(county = cty$county, year = years)[cty, on = "county"]
  pan <- dma_yr[, .(dma, year, cx, cy, city_shock, ads, other_ads, court)][
    pan, on = c("dma", "year")]
  pan[, distress := static + cycle(gx, gy, year) +
        city_shock * exp(-((gx - cx)^2 + (gy - cy)^2) / (2 * core^2))]
  pan[, `:=`(
    filing = 0.24 + tau * ads + 0.03 * distress + court + rnorm(.N, 0, 0.01),
    unemp  = 5 + 0.8 * distress + rnorm(.N, 0, 0.3)  # observed proxy for distress
  )]
  pan[, c("cx", "cy", "city_shock") := NULL]
  pan[]
}

# One row per side of each border per year, averaging that side's border counties.
border_units <- function(pan, units) {
  bu <- merge(units, pan[, .(county, year, filing, unemp, ads, other_ads)],
              by = "county", allow.cartesian = TRUE)
  bu[, .(filing = mean(filing), unemp = mean(unemp),
         ads = ads[1], other_ads = other_ads[1]),
     by = .(border, dma, year)]
}

set.seed(2026)
geo <- make_geography()
pan <- simulate_panel(geo)
bu  <- border_units(pan, geo$units)
c(counties = nrow(geo$cty), border_counties = uniqueN(geo$units$county),
  borders = uniqueN(geo$units$border), border_units = uniqueN(bu[, .(border, dma)]))
#>        counties border_counties         borders    border_units 
#>            3600             883              52             104
```

Figure \@ref(fig:rd-border-sim-map) reproduces the logic of Lee's spatial evidence. Advertising is set market by market, and across markets it lines up with filing rates. Inside the border corridors, filing rates on the two sides of each line are much closer than the advertising gap between the two markets would suggest.


``` r
library(patchwork)
m13 <- pan[year == 2013]
m13[, is_border := county %in% geo$units$county]

# Border segments between rook neighbors in different markets
rt <- merge(m13[, .(gx, gy, dma)], m13[, .(gx = gx - 1, gy, dma_r = dma)], by = c("gx", "gy"))
up <- merge(m13[, .(gx, gy, dma)], m13[, .(gx, gy = gy - 1, dma_u = dma)], by = c("gx", "gy"))
segs <- rbind(
  rt[dma != dma_r, .(x = gx + 0.5, xend = gx + 0.5, y = gy - 0.5, yend = gy + 0.5)],
  up[dma != dma_u, .(x = gx - 0.5, xend = gx + 0.5, y = gy + 0.5, yend = gy + 0.5)]
)
base_map <- function(fill_var, title, legend) {
  ggplot(m13, aes(gx, gy)) +
    geom_tile(aes(fill = .data[[fill_var]])) +
    geom_segment(data = segs, aes(x = x, y = y, xend = xend, yend = yend),
                 inherit.aes = FALSE, linewidth = 0.4) +
    scale_fill_viridis_c(name = legend, na.value = "grey95", option = "magma",
                         direction = -1) +
    coord_equal(expand = FALSE) +
    labs(title = title, x = NULL, y = NULL) +
    theme_minimal(base_size = 11) +
    theme(axis.text = element_blank(), panel.grid = element_blank())
}
m13[, filing_border := fifelse(is_border, filing, NA_real_)]
base_map("ads", "Ads by market", "Ads (000s)") +
  base_map("filing_border", "Filing rate, border counties", "Filings\nper 100")
```

<div class="figure" style="text-align: center">
<img src="27-regression-discontinuity_files/figure-html/rd-border-sim-map-1.png" alt="Two square maps of a 60 by 60 county grid divided into 25 irregular media markets by black border lines. The left map shades each market by its ad volume. The right map shades only the counties along the borders by filing rate, and the shading changes little across most border lines." width="90%" />
<p class="caption">(\#fig:rd-border-sim-map)Simulated media markets in 2013. Left: bankruptcy lawyer ads by market (thousands per year). Right: filing rate per 100 residents in border counties only, with interior counties left blank. Black lines are market borders.</p>
</div>

Table \@ref(tab:rd-border-sim-onedraw) estimates the ad effect three ways on this one draw. The market comparison uses every county with year fixed effects, which is the correlation Lee shows to be confounded. The border-county panel restricts to border counties and uses county and year fixed effects, which is the structure of Lee's household-level regressions. The border-pair estimator uses border-units with border-by-year fixed effects, which is Lee's filing regression.


``` r
bc <- pan[county %in% geo$units$county]
fits <- list(
  `Market comparison (year FE)`        = feols(filing ~ ads | year, pan, cluster = ~dma),
  `Border counties (county + year FE)` = feols(filing ~ ads | county + year, bc, cluster = ~dma),
  `Border pairs (border x year FE)`    = feols(filing ~ ads | border^year, bu, cluster = ~border + dma)
)
placebo_alone <- feols(filing ~ other_ads | border^year, bu, cluster = ~border + dma)
placebo_joint <- feols(filing ~ ads + other_ads | border^year, bu, cluster = ~border + dma)
balance_mkt   <- feols(unemp ~ ads | year, pan, cluster = ~dma)
balance_pair  <- feols(unemp ~ ads | border^year, bu, cluster = ~border + dma)

tab <- data.table(
  Estimator = c(names(fits), "Other-industry ads alone, border pairs",
                "Other-industry ads, jointly with bankruptcy ads",
                "Balance: unemployment on ads, market comparison",
                "Balance: unemployment on ads, border pairs"),
  Estimate  = c(sapply(fits, function(f) coef(f)[["ads"]]),
                coef(placebo_alone)[["other_ads"]], coef(placebo_joint)[["other_ads"]],
                coef(balance_mkt)[["ads"]], coef(balance_pair)[["ads"]]),
  SE        = c(sapply(fits, function(f) se(f)[["ads"]]),
                se(placebo_alone)[["other_ads"]], se(placebo_joint)[["other_ads"]],
                se(balance_mkt)[["ads"]], se(balance_pair)[["ads"]])
)
knitr::kable(tab, digits = 4, caption = "One simulated draw. The true effect of 1,000 ads on the filing rate is 0.007 and the true effect of other-industry ads is zero. Standard errors are clustered by market, or by border and market for border-unit regressions.", label = "rd-border-sim-onedraw")
```



Table: (\#tab:rd-border-sim-onedraw)One simulated draw. The true effect of 1,000 ads on the filing rate is 0.007 and the true effect of other-industry ads is zero. Standard errors are clustered by market, or by border and market for border-unit regressions.

|Estimator                                       | Estimate|     SE|
|:-----------------------------------------------|--------:|------:|
|Market comparison (year FE)                     |   0.0168| 0.0009|
|Border counties (county + year FE)              |   0.0138| 0.0009|
|Border pairs (border x year FE)                 |   0.0082| 0.0004|
|Other-industry ads alone, border pairs          |   0.0046| 0.0009|
|Other-industry ads, jointly with bankruptcy ads |  -0.0014| 0.0006|
|Balance: unemployment on ads, market comparison |   0.2378| 0.0242|
|Balance: unemployment on ads, border pairs      |   0.0079| 0.0042|



``` r

se_pair <- c(border = se(summary(fits[[3]], cluster = ~border))[["ads"]],
             border_and_market = se(fits[[3]])[["ads"]])
round(se_pair, 5)
#>            border border_and_market 
#>           0.00033           0.00036
```


``` r
estimate_all <- function(pan, units) {
  bc <- pan[county %in% units$county]
  bu <- border_units(pan, units)
  c(market      = coef(feols(filing ~ ads | year, pan))[["ads"]],
    border_cty  = coef(feols(filing ~ ads | county + year, bc))[["ads"]],
    border_pair = coef(feols(filing ~ ads | border^year, bu))[["ads"]],
    placebo_alone = coef(feols(filing ~ other_ads | border^year, bu))[["other_ads"]],
    placebo_joint = coef(feols(filing ~ ads + other_ads | border^year, bu))[["other_ads"]],
    balance_pair  = coef(feols(unemp ~ ads | border^year, bu))[["ads"]])
}

set.seed(27)
mc <- t(replicate(60, {
  g <- make_geography(); estimate_all(simulate_panel(g), g$units)
}))
mc_tab <- data.table(
  Estimator = c("Market comparison", "Border counties, county + year FE",
                "Border pairs, border x year FE",
                "Placebo ads alone (truth 0)", "Placebo ads jointly (truth 0)"),
  Mean = colMeans(mc)[1:5], SD = apply(mc, 2, sd)[1:5]
)
knitr::kable(mc_tab, digits = 4, caption = "Sixty simulated geographies. The true ad effect is 0.007.", label = "rd-border-sim-mc")
```



Table: (\#tab:rd-border-sim-mc)Sixty simulated geographies. The true ad effect is 0.007.

|Estimator                         |   Mean|     SD|
|:---------------------------------|------:|------:|
|Market comparison                 | 0.0169| 0.0031|
|Border counties, county + year FE | 0.0151| 0.0016|
|Border pairs, border x year FE    | 0.0072| 0.0008|
|Placebo ads alone (truth 0)       | 0.0047| 0.0011|
|Placebo ads jointly (truth 0)     | 0.0002| 0.0011|



``` r

# Steeper regional confounding: shrink the spatial scale of the regional field
sweep <- rbindlist(lapply(c(5, 10, 20), function(w) {
  r <- t(replicate(30, {
    g <- make_geography(); estimate_all(simulate_panel(g, width = w, wave = 4 * w), g$units)
  }))
  data.table(`Regional field scale (counties)` = w,
             `Border-pair estimate` = mean(r[, "border_pair"]),
             `Balance coefficient (unemployment on ads)` = mean(r[, "balance_pair"]))
}))
knitr::kable(sweep, digits = 4, caption = "Border-pair estimate and border balance as the regional confounder becomes steeper. The true effect is 0.007.", label = "rd-border-sim-sweep")
```



Table: (\#tab:rd-border-sim-sweep)Border-pair estimate and border balance as the regional confounder becomes steeper. The true effect is 0.007.

| Regional field scale (counties)| Border-pair estimate| Balance coefficient (unemployment on ads)|
|-------------------------------:|--------------------:|-----------------------------------------:|
|                               5|               0.0078|                                    0.0204|
|                              10|               0.0075|                                    0.0102|
|                              20|               0.0073|                                    0.0054|



Four lessons come out of the simulation.

1.  The market comparison overstates the effect by a factor of about 2.4, because ad budgets follow city distress and city distress spills into the counties around it.
2.  Restricting to border counties is not enough. With county and year fixed effects, the border-county panel averages 0.0151, still about 2.2 times the truth, because the regional cycle moves a market's city and its outskirts together over time and county fixed effects remove only the level. This is the structure of the household-level regressions in @lee2026bankruptcy, so their identification is weaker than that of the paper's filing result. Border-by-year fixed effects average 0.0072.
3.  A placebo treatment that co-moves with the real one inherits its effect. Other-industry ads respond to the same city conditions, so on their own they appear to raise filings (0.0047 on average) even inside border pairs. Entered jointly with bankruptcy ads, as in the final column of Lee's placebo table, their coefficient averages 0.0002 across simulations. In the single draw of Table \@ref(tab:rd-border-sim-onedraw) it is $-0.0014$ with a standard error of 0.0006, a reminder that one placebo estimate can reject by chance or because its standard error is too small. A placebo that shows nothing when entered alone is the stronger evidence, and a placebo that shows something alone must be entered jointly before it is read as a failure.
4.  Pair fixed effects do not remove confounding with a steep spatial gradient. As the regional field shrinks to a scale of a few counties, the border band no longer looks the same on both sides, the border-pair estimate drifts up, and the balance coefficient of an observed distress proxy on ads rises with it. Balance on predetermined local variables is the diagnostic that would catch this, which is why Lee reports it.

On inference, this draw's border-pair standard error is 0.00033 when clustered by border only and 0.00036 when clustered by border and market. Both are well below the standard deviation of 0.0008 across simulated geographies in Table \@ref(tab:rd-border-sim-mc). That standard deviation also reflects where the markets are placed and what the regional field looks like, which neither clustering choice captures. The market-year shock to filings hits every border that market touches, so border-only clustering understates the uncertainty. The gap is modest here because that shock is a small part of the variation in filings, and it grows as the share of outcome variation common to a market grows. With 25 markets two-way clustering is itself approximate, which is one reason real applications need many markets.

### Practical Checklist for Border Designs

1.  Name what else changes at the boundary and either restrict to boundaries without it or control for it.
2.  Show the spatial picture: outcomes against treatment in all units, then in border units only.
3.  Report balance on predetermined local variables across the boundary and across treatment intensity.
4.  Use boundary-by-period fixed effects in every regression that claims the border identification, not only the first one.
5.  Enter placebo treatments jointly with the real one when they are correlated with it.
6.  Cluster at the level the treatment varies, and account for units that appear in several pairs.
7.  Translate the estimate into an economic magnitude the treated party would recognize, such as revenue per ad or jobs per dollar of minimum wage, and check that it is believable.

## Free Discontinuity Regression {#sec-free-discontinuity-regression}

Classical regression discontinuity, including [Multi-Cutoff RD](#sec-multi-cutoff-regression-discontinuity-design) and [Multi-Score RD](#sec-multi-score-regression-discontinuity-design), requires the analyst to specify the discontinuity locations in advance. The cutoff $c$ in [Sharp RD](#sec-sharp-regression-discontinuity-design), the cutoff vector $\{C_1, C_2, \ldots\}$ in Multi-Cutoff RD, and the boundary $\{x : (x_1 = C_1, x_2 \geq C_2) \text{ or } (x_1 \geq C_1, x_2 = C_2)\}$ in Multi-Score RD are all treated as known. The identification step exploits a discontinuity at a predetermined location.

In some applications the analyst does not know where the jumps in the conditional expectation surface occur, or how many there are. The treatment may be triggered by a rule that is not transparent, the policy region may have an irregular boundary in covariate space, or the data may be a spatial map on which abrupt changes are visible but not pre-specified. For these settings, @gunsilius2023free develop Free Discontinuity Regression (FDR), a nonparametric estimator that simultaneously smooths the regression surface, segments it into disjoint pieces, and recovers the locations and sizes of jumps without prior knowledge of the discontinuity set.

### Setup and Estimand

Let $Y_i$ be a scalar outcome observed at a vector of covariates $X_i \in \mathbb{R}^d$ for $i = 1, \ldots, n$. The conditional expectation $m(x) = \mathbb{E}[Y_i \mid X_i = x]$ is assumed to be piecewise smooth: $m$ is smooth on each of an unknown number of disjoint regions $\Omega_1, \ldots, \Omega_K \subset \mathbb{R}^d$ and jumps across the unknown $(d-1)$-dimensional boundaries that separate them, collected into a jump set $S = \bigcup_k \partial \Omega_k$. The estimand consists of three objects, all unknown: the regions $\{\Omega_k\}$ with their boundaries, the smooth pieces $\{m_k\}$ that describe the regression surface inside each region, and the jump sizes $\jmath(x) = m(x^+) - m(x^-)$ across each point of the boundary, where $x^+$ and $x^-$ denote limits from the two sides.

FDR estimates these jointly by minimizing a Mumford-Shah-type functional adapted to regression:

\begin{equation}
\begin{aligned}
(\hat m, \hat S) \;=\; \arg\min_{m, S} \;\;& \sum_{i=1}^n (Y_i - m(X_i))^2 \\
&+\; \alpha \int_{\mathbb{R}^d \setminus S} \|\nabla m(x)\|^2 \, dx \;+\; \beta \, \mathcal{H}^{d-1}(S),
\end{aligned}
(\#eq:fdr-mumford-shah)
\end{equation}

where $\mathcal{H}^{d-1}(S)$ is the $(d-1)$-dimensional Hausdorff measure of $S$ (arc length when $d=2$, surface area when $d=3$), $\alpha > 0$ penalizes wiggliness within each region, and $\beta > 0$ penalizes the total size of the jump set. The three terms balance data fidelity, within-region smoothness, and parsimony of the segmentation.

### Identification Assumptions

Consistent recovery of $(m, S)$ requires conditions on the design, the regression function, the sampling process, and the penalties. The list below summarizes those of @gunsilius2023free in words.

1.  *Design*. The support $\mathcal{X} \subset \mathbb{R}^d$ of $X_i$ is compact, and the density of $X_i$ is bounded away from zero and infinity on it.
2.  *Piecewise smoothness*. The function $m$ is bounded and is a special function of bounded variation, which means that it varies only through a gradient and through jumps. The integral of $\|\nabla m\|^2$ and the size $\mathcal{H}^{d-1}(S)$ of the jump set are finite. The number of regions need not be known.
3.  *Regularity around the jump set*. The function $m$ is Lipschitz on any set that lies at a positive distance from $S$, and $S$ has no isolated points in the sense that every neighborhood of a jump point contains a part of $S$ with positive $\mathcal{H}^{d-1}$-measure.
4.  *Sampling*. The errors $\varepsilon_i = Y_i - m(X_i)$ have $\mathbb{E}[\varepsilon_i \mid X_i] = 0$. Independent and identically distributed data are covered, and the most recent version of the paper extends the result to correlated errors under mixing and moment conditions.
5.  *Grid*. The estimator is computed on a grid that becomes finer as $n$ grows, but slowly enough that the number of observations per cell also grows.
6.  *Penalties*. The paper normalizes the weight on the gradient term to one and puts a weight on the data-fit term instead. The true jump set is recovered when this weight grows without bound while the jump penalty stays fixed. In the notation of (\@ref(eq:fdr-mumford-shah)), both penalties become small relative to the data-fit term. In finite samples both hyperparameters are chosen by minimizing Stein's unbiased risk estimate (SURE).

Under conditions of this kind, @gunsilius2023free show that the estimated function converges to its population counterpart, and that the population solution recovers both the location of the jump set, in the Hausdorff distance, and the sizes of the jumps. They do not derive a limiting normal distribution for the estimated jump sizes, which is why inference relies on resampling, as described below.

### Estimation in Practice

Direct minimization of (\@ref(eq:fdr-mumford-shah)) is intractable because $S$ is a free geometric object. @gunsilius2023free solve a convex relaxation that lifts the problem to one higher dimension, and they compute it with a primal-dual algorithm. Two other standard approximations are easier to describe.

*Ambrosio-Tortorelli relaxation*. Replace the jump set $S$ with a continuous edge field $v : \mathcal{X} \to [0, 1]$ that approaches $0$ near jumps and $1$ in smooth regions. The relaxed functional is

$$
\begin{aligned}
&\sum_{i=1}^n (Y_i - m(X_i))^2 \;+\; \alpha \int_{\mathcal{X}} v(x)^2 \, \|\nabla m(x)\|^2 \, dx \\
&\quad +\; \beta \int_{\mathcal{X}} \left( \epsilon \|\nabla v(x)\|^2 + \tfrac{1}{4\epsilon} (1 - v(x))^2 \right) dx.
\end{aligned}
$$

@ambrosio1992approximation prove $\Gamma$-convergence to (\@ref(eq:fdr-mumford-shah)) as $\epsilon \to 0$. In code one fixes a small $\epsilon$ and alternates two convex sub-problems: solve for $m$ with $v$ fixed (a weighted ridge regression), then solve for $v$ with $m$ fixed (a quadratic problem in $v$).

*Graph-cut discretization*. Discretize $\mathcal{X}$ on a regular grid of nodes connected by edges. Replace $\int \|\nabla m\|^2$ with $\sum_{(i,j) \in E} w_{ij} (m_i - m_j)^2$ and $\mathcal{H}^{d-1}(S)$ with the total weight of cut edges where $m$ jumps. The resulting problem is a graph-cut problem that admits convex relaxation and is solved with ADMM or alternating-direction proximal splitting. Computational cost scales as $O(n \cdot |\text{grid}| \cdot \text{iterations})$; in $d = 2$ on a $200 \times 200$ grid this is a matter of minutes.

A 1D analog of the FDR objective is the *fused lasso* (also called 1D total-variation denoising), which replaces $\mathcal{H}^{d-1}(S)$ with the $\ell_1$ norm of consecutive differences. The fused lasso is fully convex, has well-developed solvers in the `genlasso` package, and produces the same qualitative output that FDR produces in higher dimensions: a piecewise-constant fit whose jump locations are recovered from the data. The $\ell_1$ penalty differs from the FDR penalty in one respect: it depends on the size of the jumps and not only on their number, so it shrinks the estimated jumps. The following demonstration uses the 1D problem to make the FDR pipeline concrete.


``` r
suppressPackageStartupMessages({
  library(genlasso)   # CRAN: fused lasso / trend filtering
  library(ggplot2)
})

set.seed(20240515)

# Stylized 1D data with three unknown jumps and a noisy signal in between.
# True jump locations: x = -1.0, 0.3, 1.4. Jump sizes: +2, -3, +1.5.
n <- 500
x <- sort(runif(n, -2, 2))
true_m <- function(x) {
  m <- 0.0 + 0.4 * x
  m <- m + 2.0 * (x > -1.0)
  m <- m - 3.0 * (x >  0.3)
  m <- m + 1.5 * (x >  1.4)
  m
}
m_x <- true_m(x)
y   <- m_x + rnorm(n, sd = 0.4)

# Fused lasso (the 1D analog of the FDR objective):
#   min_m  sum (y - m)^2 + beta * sum |m_{i+1} - m_i|.
# genlasso::fusedlasso1d returns the full solution path over beta.
fit  <- fusedlasso1d(y)
# Pick beta by 5-fold cross-validation.
cv   <- cv.trendfilter(fit, k = 5)
#> Fold 1 ... Fold 2 ... Fold 3 ... Fold 4 ... Fold 5 ...
m_hat <- coef(fit, lambda = cv$lambda.1se)$beta[, 1]

# Recover the jump set: locations where consecutive m_hat differ
# by more than a noise-driven threshold. The threshold is calibrated
# at twice the residual SD divided by sqrt of the local window size.
resid_sd  <- sd(y - m_hat)
threshold <- 2 * resid_sd / sqrt(5)
diffs     <- diff(m_hat)
raw_idx   <- which(abs(diffs) > threshold)

# Merge runs of adjacent indices into a single jump.
# This avoids splitting one true jump across consecutive grid points.
if (length(raw_idx) > 0) {
  group_id  <- cumsum(c(1, diff(raw_idx) > 1))
  merged <- tapply(raw_idx, group_id, function(idx) {
    i_lo <- min(idx); i_hi <- max(idx)
    list(loc  = mean(x[i_lo:(i_hi + 1)]),
         size = sum(diffs[idx]))
  })
  jump_locs  <- sapply(merged, `[[`, "loc")
  jump_sizes <- sapply(merged, `[[`, "size")
} else {
  jump_locs <- numeric(0); jump_sizes <- numeric(0)
}

data.frame(jump_location = round(jump_locs, 3),
           jump_size     = round(jump_sizes, 2))
#>   jump_location jump_size
#> 1        -0.997      1.94
#> 2         0.293     -2.20
#> 3         1.396      1.46
```

The recovered jump locations cluster near the three true locations ($-1.0, 0.3, 1.4$), and two of the recovered jump sizes are close to the truth (1.94 against 2, and 1.46 against 1.5). The middle one is $-2.20$ against a true $-3$. The $\ell_1$ penalty shrinks jumps toward zero, and it does so most where a high segment meets a low one, because it pulls the first down and the second up. When the sizes matter, the pieces should be refitted without the penalty once the locations have been selected. Figure \@ref(fig:fdr-1d-plot) is the graphical check on the segmentation.


``` r
plot_df <- data.frame(x = x, y = y, m_true = m_x, m_hat = m_hat)

ggplot(plot_df, aes(x = x)) +
  geom_point(aes(y = y), alpha = 0.3, size = 0.7) +
  geom_line(aes(y = m_true), linetype = 2, color = "red") +
  geom_line(aes(y = m_hat), linewidth = 0.9) +
  geom_vline(xintercept = jump_locs, linetype = 3, color = "blue") +
  labs(x = "X", y = "Y",
       title = "Free Discontinuity Regression (1D analog via fused lasso)",
       subtitle = "Dashed red: true m(x). Solid black: estimated m(x). Dotted blue: recovered jumps.") +
  theme_minimal()
```

<div class="figure" style="text-align: center">
<img src="27-regression-discontinuity_files/figure-html/fdr-1d-plot-1.png" alt="Scatter plot of Y against X from minus 2 to 2 with a step-like fitted line. The estimate is near minus 0.6 until X reaches minus 1, jumps to about 1.8, falls to about minus 0.5 at X of 0.3, and jumps to about 1.1 at X of 1.4. Dotted vertical lines mark these three jumps. The dashed true function slopes gently upward within each segment, while the estimate stays nearly flat." width="90%" />
<p class="caption">(\#fig:fdr-1d-plot)One-dimensional free discontinuity regression by fused lasso. The estimated regression function (solid) tracks the truth (dashed), and the recovered jump locations (dotted) sit near the three true breaks, none of which was supplied to the estimator.</p>
</div>

In two dimensions the same logic applies with a 2D grid and a solver built for that case. The estimated jump set $\hat S$ is then a curve (in $d=2$) or a surface (in $d=3$) rather than a finite list of points. @gunsilius2023free apply FDR in two dimensions to an internet shutdown in the Indian state of Rajasthan in September 2021. The covariates are latitude and longitude, the outcomes are measures of mobile-device signal and of economic activity built from device location data, and the estimated boundary $\hat S$ traces the spatial extent of the shutdown without being given as an input. They estimate that economic activity fell by 25 to 35 percent along the estimated boundary.

### Inference

Two inferential objects are typically reported. The first is a confidence set for the jump set $\hat S$, expressed as a tube of radius $r$ in the Hausdorff distance such that $\mathbb{P}(d_H(\hat S, S) \le r) \ge 1 - \alpha_\text{level}$. The second is a confidence interval for the jump size $\jmath(x_0)$ at a fixed point $x_0$ on the recovered boundary.

@gunsilius2023free construct confidence bands by subsampling, with a convergence rate that is itself estimated from subsamples of different sizes. They choose subsampling over the bootstrap because the estimator is not smooth, so the usual results that justify the bootstrap need not hold. They also describe a cheaper alternative based on split conformal prediction. A practical caution: subsampling is computationally expensive, because each subsample requires a full FDR refit.

For the 1D fused-lasso analog used above, post-selection inference can be done with the methods of @hyun2018exact, who extend the approach of @tibshirani2016exact to the generalized lasso path. They give exact conditional tests and confidence intervals for contrasts such as the change in mean at a selected breakpoint, under Gaussian errors.

### Robustness Checks {#sec-fdr-robustness-checks}

A credible FDR analysis reports four diagnostics.

1.  *Sensitivity to $\alpha$ and $\beta$*. Refit on a grid of penalties and tabulate $\hat S$, the number of recovered regions, and the jump sizes at a few salient locations. Stable conclusions across a one-decade window in each penalty indicate that the segmentation is data-driven rather than penalty-driven.
2.  *Subsample stability*. Refit on bootstrap subsamples of size $0.8n$ and overlay the recovered jump sets. Boundary segments that appear in most subsamples are reliable; segments that appear in only a few are spurious low-amplitude features.
3.  *Comparison with known boundaries*. If institutional knowledge suggests candidate boundaries (administrative borders, eligibility thresholds, policy regions), overlay $\hat S$ on those. Partial alignment is a credibility marker; complete misalignment is a warning that FDR is fitting noise.
4.  *Classical RD where applicable*. On any boundary segment that aligns with a known cutoff, also run a [sharp](#sec-sharp-regression-discontinuity-design) or [fuzzy RD](#sec-fuzzy-regression-discontinuity-design) and compare the local jump estimate. Order-of-magnitude agreement supports both analyses; large divergence flags that the FDR surface is over- or under-smoothed locally.

### When FDR Is the Right Tool

FDR is most useful when the location of the discontinuity is itself the object of interest, or when the assignment mechanism is opaque enough that no specific cutoff can be defended a priori. Typical applications include:

-   Spatial regression where abrupt changes in an outcome (nighttime light, prices, internet penetration) trace the boundary of an administrative region, policy zone, or shock that the analyst cannot fully observe.
-   Multidimensional eligibility rules where the analyst sees the running covariates but not the underlying rule.
-   Image-segmentation-style problems applied to economic data, including remote-sensing outcomes and digital trace data.

When a credible cutoff is known, classical [Sharp](#sec-sharp-regression-discontinuity-design) or [Fuzzy RD](#sec-fuzzy-regression-discontinuity-design) is preferred: it imposes fewer assumptions on the global shape of $m$ and yields sharper inference at the known boundary. When the cutoff is ambiguous or has to be discovered, FDR offers a principled alternative that respects the discontinuity structure while letting the data locate it. In practice the two are complements: the recovered $\hat S$ from FDR can suggest candidate boundaries that are then re-examined with classical RD on the appropriate subsample.

### Implementation Notes

A reference implementation of FDR accompanies @gunsilius2023free as a research codebase rather than a CRAN or PyPI package. For routine 1D work, the fused-lasso analog via `genlasso` is fully convex, fast, and well-supported. For 2D applications, the image-processing literature provides Mumford-Shah solvers (e.g. the Chambolle-Pock primal-dual algorithm) that translate directly to FDR with minor modifications.

Practical pointers for a credible FDR analysis:

1.  Center and scale all coordinates of $X$ before fitting. The penalty $\beta \mathcal{H}^{d-1}(S)$ is scale-dependent and unscaled coordinates produce unstable boundaries.
2.  Choose $\alpha$ and $\beta$ by a data-driven criterion such as SURE, and report how the segmentation changes around the selected values.
3.  Report both the segmentation and the jump-size estimates. The segmentation alone is descriptive; the jump-size estimates with valid confidence intervals are the inferentially interpretable output.
4.  Visualize $\hat S$ alongside institutional knowledge. A credible FDR analysis usually shows partial alignment with known boundaries plus additional features that the data identify but the analyst did not pre-specify.
5.  Pair FDR with [Robustness Checks](#sec-fdr-robustness-checks) above before any substantive claim about jump locations.

## Evaluation of a Regression Discontinuity Design

After estimating an RD model, it is crucial to evaluate whether the assumptions hold and whether the results are robust to different specifications. The key aspects of RD evaluation include:

1.  **Graphical and formal evidence** for a discontinuity in treatment and outcome variables.
2.  **Validation of RD assumptions**, including:
    -   The absence of discontinuities in pre-treatment covariates.
    -   No manipulation of the assignment variable.
3.  **Robustness checks** for functional form and bandwidth choice.
4.  **External validity**: assessing whether results generalize beyond the cutoff.

A well-implemented RD should demonstrate a clear treatment effect at the cutoff while ensuring that no other discontinuous changes confound the effect.

### Graphical and Formal Evidence

#### Visual Inspection of the RD Effect

A fundamental step in RD analysis is to plot the outcome variable against the running variable:

-   Compute binned averages of $Y_i$ for small intervals of $X_i$.
-   Overlay a smoothed polynomial regression separately for $X < c$ and $X \geq c$.
-   A visible jump at $X = c$ provides initial evidence of a treatment effect.

Additionally, plotting treatment probability $P(D = 1 | X)$ ensures that assignment follows the expected RD rule.

#### No Discontinuity in Pre-Treatment Covariates

To rule out omitted variable bias, we check whether other covariates (age, education, prior test scores, etc.) exhibit jumps at the cutoff.

For each covariate $W_i$, estimate:

$$
W_i = \alpha + f(X_i) \beta + \tau D_i + \epsilon_i.
$$

-   If $\tau$ is statistically significant, it suggests a violation of RD assumptions.
-   Covariate jumps imply that factors other than treatment may be driving the observed outcome change.

#### Manipulation Test (McCrary Density Test)

A critical assumption in RD is that units cannot precisely manipulate their values of $X_i$. If individuals can selectively sort around $c$ (e.g., students altering test scores to qualify for a scholarship), RD estimates become invalid.

To test for manipulation, we estimate the density function $f$ of $X$ on each side of $c$ and test whether the log difference at the cutoff is zero:

$$
\theta = \ln \lim_{x \downarrow c} f(x) - \ln \lim_{x \uparrow c} f(x).
$$

An estimate of $\theta$ that differs significantly from zero suggests sorting behavior, which violates RD assumptions.

### Functional Form of the Running Variable

#### General RD Model

The most flexible RD specification includes:

-   A functional form $f(X_i)$ to account for trends.

-   An indicator for treatment $D_i$.

-   An interaction term $D_i f(X_i)$ allowing for different slopes on each side.

$$
Y_i = \alpha_0 + f(X_i) \alpha_1 + I(X_i \geq c) \alpha_2 + f(X_i) I(X_i \geq c) \alpha_3 + u_i.
$$

where:

-   $\alpha_2$ captures the treatment effect at $X = c$, provided that $f(c) = 0$, for example when $f$ is a function of $X_i - c$. Otherwise the jump at the cutoff is $\alpha_2 + f(c) \alpha_3$.

-   $\alpha_3$ tests for differences in slopes across the threshold.

#### Simple Case: Linear RD

If $f(X_i)$ is a linear function, we estimate:

$$
Y_i = \beta_0 + \beta_1 X_i + I(X_i \geq c) \beta_2 + \epsilon_i.
$$

Figure \@ref(fig:rd-simple-constant-slope) shows how to visualize the coefficients.

<div class="figure" style="text-align: center">
<img src="images/rd1.PNG" alt="Diagram of an outcome Y against a running variable X with a vertical line at the cutoff c. A straight line with slope beta 1 starts at intercept beta 0 and rises to the cutoff. It then jumps up by beta 2 and continues with the same slope beta 1." width="90%" />
<p class="caption">(\#fig:rd-simple-constant-slope)Regression discontinuity design with constant slope.</p>
</div>

The coefficient $\beta_2$ is the causal effect of treatment on $Y$ at the cutoff.

In practice, researchers usually allow the slope to differ on the two sides:

$$ Y_i = \alpha_0 + \alpha_1 X_i + \alpha_2 I(X_i \ge c) + \alpha_3 (X_i - c) I(X_i \ge c) + u_i $$

The interaction uses $X_i - c$, so $\alpha_2$ is the jump at the cutoff.

Figure \@ref(fig:rd-simple-dynamic-slope) shows how to visualize the coefficients when the slope changes at the cutoff.

<div class="figure" style="text-align: center">
<img src="images/rd2.PNG" alt="Diagram of an outcome Y against a running variable X with a vertical line at the cutoff c. A straight line with slope alpha 1 starts at intercept alpha 0 and rises to the cutoff. It then jumps up by alpha 2 and continues with the steeper slope alpha 1 plus alpha 3." width="90%" />
<p class="caption">(\#fig:rd-simple-dynamic-slope)Regression discontinuity design with dynamic slope.</p>
</div>

The slope is $\alpha_1$ below the cutoff and $\alpha_1 + \alpha_3$ above it. If $\alpha_3 = 0$, the model reduces to the simple case.

#### Higher-Order Polynomials

A more flexible specification allows for nonlinear relationships:

$$
Y_i = \beta_0 + \beta_1 X_i + \beta_2 X_i^2 + \beta_3 X_i^3 + \tau D_i + \epsilon_i.
$$

-   Higher-order polynomials reduce bias but increase variance.
-   Overfitting is a risk, especially with limited data near $c$.

#### Nonparametric Estimation

When polynomial models are too restrictive, we use nonparametric local linear regression:

$$
(\hat{a}, \hat{b}) = \arg\min_{a, b} \sum_{i: X_i \geq c} K_h(X_i - c) \left[ Y_i - a - b (X_i - c) \right]^2, \qquad \hat{E}[Y | X = c^+] = \hat{a}.
$$

The left side is estimated in the same way with the observations below $c$, and $\hat{\tau}$ is the difference between the two intercepts. Here:

-   $K_h(\cdot)$ is a kernel function (e.g., Epanechnikov).

-   $h$ is the bandwidth, chosen to optimize bias-variance tradeoff.

### Bandwidth Selection

#### Tradeoff Between Bias and Efficiency

Choosing an appropriate bandwidth $h$ is crucial:

-   Narrow $h$ (close to $c$): Lower bias, but high variance.

-   Wider $h$: More efficient estimates but potential bias.

#### Optimal Bandwidth Selection

Several methods exist for selecting $h$:

1.  **Cross-validation**: Minimizing mean squared error (MSE).
2.  @imbens2012optimal bandwidth selection:
    -   Balances bias-variance tradeoff.
    -   Often reported in RD studies.
3.  @calonico2014robust and @calonico2020optimal robust bandwidth selection and inference:
    -   Focuses on valid inference, not just point estimation.

#### Bandwidth Sensitivity Analysis

A standard robustness check is estimating $\tau$ for different $h$ values:

-   If results change drastically, estimates may be sensitive to bandwidth choice.
-   If estimates remain stable, findings are more credible.

### Addressing Potential Confounders

#### Multiple Running Variables

If multiple forcing variables influence treatment (e.g., both math and English scores for honors eligibility), failing to account for them may introduce confounding.

A solution is to extend RD to a [multi-score framework](#sec-multi-score-regression-discontinuity-design):

$$
Y_i = \alpha_0 + f(X_{1i}, X_{2i}) \alpha_1 + I(X_{1i} \geq c_1, X_{2i} \geq c_2) \alpha_2 + \epsilon_i.
$$

-   Controls for both scores simultaneously.
-   Allows for interactions between assignment variables.

#### Bundling of Institutions

In cases where policies change at institutional levels (e.g., different states implementing varying minimum wages), treatment effects may reflect **institutional bundling** rather than individual cutoff effects.

One solution is to include **institution fixed effects**:

$$
Y_i = \alpha + f(X_i) \beta + \tau D_i + \gamma C_j + \epsilon_i.
$$

where $C_j$ is a categorical variable for institution $j$.

### External Validity in RD

While RD provides strong internal validity, its generalizability is often limited:

1.  **Local Nature of RD Estimates**
    -   RD estimates apply only at the cutoff.
    -   Effects may not extrapolate to other values of $X$.
2.  **Heterogeneous Treatment Effects**
    -   If $\tau$ varies across subgroups, RD estimates may not generalize.
3.  **Spillover Effects**
    -   If treatment effects extend beyond the threshold (e.g., peer effects), RD assumptions may be violated.

------------------------------------------------------------------------

## Applications of RD Designs

Regression Discontinuity (RD) designs have widespread applications in empirical research across economics, political science, marketing, and public policy. These applications leverage threshold-based decision rules to identify causal effects in real-world settings where randomized experiments are infeasible.

Key applications include:

-   **Marketing**: Estimating the causal effects of promotions and advertising intensity.

-   **Education**: Evaluating the impact of financial aid or merit scholarships.

-   **Healthcare**: Assessing the effect of medical interventions assigned based on eligibility thresholds.

-   **Labor Economics**: Studying unemployment benefits and wage policies.

### Applications in Marketing

RD has been widely applied in marketing research to estimate causal effects of pricing, advertising, and product positioning.

1.  **Position Effects in Advertising**

@narayanan2015position use an RD approach to estimate the causal impact of advertisement placement in search engines. Ad positions are set by an auction score, so the position changes discontinuously when the difference in scores between two adjacent advertisers crosses zero.

Key insights:

-   Position effects are much smaller than naive comparisons suggest, and they exist only at some positions.

-   The effects are stronger for smaller advertisers and for consumers with little prior experience with the keyword for that advertiser.

2.  **Identifying Causal Marketing Mix Effects**

@hartmann2011identifying present a nonparametric RD estimation approach to identify causal effects of targeted marketing. Firms often target promotions with cutoffs on a customer score, so comparing customers just above and just below such a cutoff isolates the causal effect of the promotion. The two applications are:

-   Casino e-mail promotions targeted on ranges of expected customer profitability

-   Direct mail targeted to zip codes on cutoffs of expected response

In both cases, the design reveals negative effects of the campaigns that other approaches would have missed.

<!--# Application in Finance: "Balancing External vs. Internal Validity: An Application of Causal Forest in Finance"  -->

### R Packages for RD Estimation

Table \@ref(tab:rd-packages-in-r) lists what each package is for. The first five belong to the [rdpackages](https://rdpackages.github.io/) project and are designed to work together. For most applications `rdrobust` and `rddensity` are enough.

Table: (\#tab:rd-packages-in-r) Choosing an R package for RD analysis.

| Task | Package | What to know before using it |
|:-----------------------|:-------------|:------------------------------------------|
| Estimate the effect at the cutoff and plot it | `rdrobust` | Local polynomial fits with robust bias-corrected intervals [@calonico2014robust]. Selects bandwidths that minimize mean squared error or coverage error [@calonico2020optimal]. |
| Test for manipulation of the running variable | `rddensity` | Compares the density on the two sides of the cutoff without binning the data first. |
| Treat a narrow window as a randomized experiment | `rdlocrand` | Selects the window and gives randomization-based p-values. |
| Handle several cutoffs or several scores | `rdmulti` | Relies on `rdrobust` for each cutoff and can pool the estimates. |
| Plan the sample size | `rdpower` | Reports power, sample size, and the minimum detectable effect. |
| Run placebo and sensitivity checks in one place | `rddtools` | Includes tests for covariate balance and the McCrary test. Its intervals are not bias-corrected by default. |
| Replicate older studies | `rdd` | Local linear fits with the bandwidth of @imbens2012optimal and the McCrary test. Removed from CRAN in July 2025, so it has to be installed from the CRAN archive. |

@thoemmes2017analysis compare `rdd`, `rdrobust`, and `rddtools` in more detail.

The main strengths of `rdrobust` are as follows.

-   Implements local polynomial regression, providing bias correction and robust standard errors.
-   Uses state-of-the-art bandwidth selection methods.
-   Produces automatic RD plots for visualization.

### Example of Regression Discontinuity in Education

We illustrate a Sharp RD using a simulated example of college GPA and future career success.

Setup:

-   Students qualify for a prestigious internship if their GPA ≥ 3.5.

-   The outcome variable is future career success (e.g., salary).

-   RD estimates the causal impact of the internship program on earnings.

$$
Y_i = \beta_0 + \beta_1 D_i + \beta_2 X_i + u_i
$$

$$
D_i = 
\begin{cases}
1, & X_i \ge c \\
0, & X_i < c
\end{cases}
$$

Here $X_i$ is GPA, $D_i$ is the internship, and $c = 3.5$.

We simulate 100 observations, where GPA is the forcing variable and career success depends on GPA and the treatment effect. The true effect is 10.


``` r
# Set seed for reproducibility
set.seed(42)

n = 100

# Simulate GPA scores (0-4 scale)
GPA <- runif(n, 0, 4)

# Generate future success with treatment effect at GPA >= 3.5
future_success <- 10 + 2 * GPA + 10 * (GPA >= 3.5) + rnorm(n)

# Load RD package
library(rddtools)

# Format data for RD analysis
data <- rdd_data(future_success, GPA, cutpoint = 3.5)
```

Figure \@ref(fig:rd-plot-gpa-future-success) shows the scatter plot of GPA and Future Success.


``` r
# Plot RD scatterplot
par(col.sub = "transparent")  # hide the default subtitle
plot(data, col = "red", cex = 0.5, xlab = "GPA", ylab = "Future Success")
```

<div class="figure" style="text-align: center">
<img src="27-regression-discontinuity_files/figure-html/rd-plot-gpa-future-success-1.png" alt="Scatter plot of future success on the vertical axis against GPA on the horizontal axis. Red dots show average outcomes in GPA bins. A vertical dashed line at GPA = 3.5 marks a potential threshold. The data trend appears to rise steadily, with a sharp increase in future success for GPAs just above the cutoff." width="90%" />
<p class="caption">(\#fig:rd-plot-gpa-future-success)Binned scatter plot of GPA and future success with threshold at 3.5.</p>
</div>

We first estimate the Sharp RD treatment effect with a global linear regression that uses all observations and one common slope. A local estimate follows below.


``` r
# Estimate the sharp RDD model
rdd_mod <- rdd_reg_lm(rdd_object = data, slope = "same")

# Display results
summary(rdd_mod)
#> 
#> Call:
#> lm(formula = y ~ ., data = dat_step1, weights = weights)
#> 
#> Residuals:
#>      Min       1Q   Median       3Q      Max 
#> -3.08072 -0.54182  0.05352  0.54135  2.51267 
#> 
#> Coefficients:
#>             Estimate Std. Error t value Pr(>|t|)    
#> (Intercept) 17.21703    0.20060   85.83   <2e-16 ***
#> D            9.79856    0.31716   30.89   <2e-16 ***
#> x            2.14839    0.09914   21.67   <2e-16 ***
#> ---
#> Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
#> 
#> Residual standard error: 0.9284 on 97 degrees of freedom
#> Multiple R-squared:  0.9746,	Adjusted R-squared:  0.9741 
#> F-statistic:  1863 on 2 and 97 DF,  p-value: < 2.2e-16
```

Figure \@ref(fig:rd-binned-rd-plot-gpa-future-success) plots binned averages with a linear fit on each side of the cutoff:


``` r
# Plot binned averages with a linear fit on each side
gpa_plot <- rdrobust::rdplot(
    y = future_success,
    x = GPA,
    c = 3.5,
    p = 1,
    x.label = "GPA",
    y.label = "Future Success",
    title = ""
)
```

<div class="figure" style="text-align: center">
<img src="27-regression-discontinuity_files/figure-html/rd-binned-rd-plot-gpa-future-success-1.png" alt="Scatter plot of binned averages of future success against GPA from 0 to 4, with a vertical line at the cutoff of 3.5. A fitted line rises from about 10 at a GPA of 0 to about 17 just below the cutoff. It jumps to about 26.5 at the cutoff and reaches about 28 at a GPA near 4." width="90%" />
<p class="caption">(\#fig:rd-binned-rd-plot-gpa-future-success)Regression discontinuity plot of GPA and future success with binned averages and a linear fit on each side of the cutoff.</p>
</div>

We compare the global fit, 9.80, with a local estimate at the data-driven bandwidth and with a quadratic specification. The local estimate, 12.84, is far noisier because only 19 observations fall inside the bandwidth, but its robust confidence interval, from 7.68 to 19.65, contains the true effect of 10. The quadratic specification gives 9.14.

##### Varying the Bandwidth

The next call lets `rdrobust` choose the bandwidth from the data and reports the estimate with a robust confidence interval.


``` r
# Using rdrobust for robust estimation
library(rdrobust)

# Estimate RD with optimal bandwidth
rd_out <- rdrobust(y = future_success, x = GPA, c = 3.5)
summary(rd_out)
#> Sharp RD estimates using local polynomial regression.
#> 
#> Number of Obs.                  100
#> BW type                       mserd
#> Kernel                   Triangular
#> VCE method                       NN
#> 
#> Number of Obs.                   83           17
#> Eff. Number of Obs.               7           12
#> Order est. (p)                    1            1
#> Order bias  (q)                   2            2
#> BW est. (h)                   0.361        0.361
#> BW bias (b)                   0.670        0.670
#> rho (h/b)                     0.540        0.540
#> Unique Obs.                      83           17
#> 
#> =====================================================================
#>                    Point    Robust Inference
#>                 Estimate         z     P>|z|      [ 95% C.I. ]       
#> ---------------------------------------------------------------------
#>      RD Effect    12.836     4.473     0.000     [7.677 , 19.653]    
#> =====================================================================
```

##### Density Test for Manipulation

The density of GPA should be smooth at the cutoff if students cannot sort around it.


``` r
library(rddensity)

# Check for discontinuities in GPA distribution
summary(rddensity(GPA, c = 3.5))
#> 
#> Manipulation testing using local polynomial density estimation.
#> 
#> Number of obs =       100
#> Model =               unrestricted
#> Kernel =              triangular
#> BW method =           estimated
#> VCE method =          jackknife
#> 
#> c = 3.5               Left of c           Right of c          
#> Number of obs         83                  17                  
#> Eff. Number of obs    23                  17                  
#> Order est. (p)        2                   2                   
#> Order bias (q)        3                   3                   
#> BW est. (h)           0.872               0.872               
#> 
#> Method                T                   P > |T|             
#> Robust                -0.2377             0.8121
#> 
#> P-values of binomial tests (H0: p=0.5).
#> 
#> Window Length / 2          <c     >=c    P>|T|
#> 0.791                      20      17    0.7428
#> 0.800                      21      17    0.6271
#> 0.809                      21      17    0.6271
#> 0.818                      21      17    0.6271
#> 0.827                      21      17    0.6271
#> 0.836                      22      17    0.5224
#> 0.845                      22      17    0.5224
#> 0.854                      22      17    0.5224
#> 0.863                      22      17    0.5224
#> 0.872                      23      17    0.4296
```

The test does not reject continuity of the density at the cutoff ($T = -0.24$, $p = 0.81$).

##### Polynomial Functional Forms

We compare linear and quadratic specifications:


``` r
# Estimate RD with a quadratic polynomial
rdd_mod_quad <- rdd_reg_lm(rdd_object = data, slope = "separate", order = 2)
summary(rdd_mod_quad)
#> 
#> Call:
#> lm(formula = y ~ ., data = dat_step1, weights = weights)
#> 
#> Residuals:
#>      Min       1Q   Median       3Q      Max 
#> -3.06894 -0.52799  0.01642  0.55260  2.45318 
#> 
#> Coefficients:
#>             Estimate Std. Error t value Pr(>|t|)    
#> (Intercept) 17.30296    0.32241  53.667  < 2e-16 ***
#> D            9.14439    1.13752   8.039 2.65e-12 ***
#> x            2.29753    0.41955   5.476 3.61e-07 ***
#> `x^2`        0.04253    0.11228   0.379    0.706    
#> x_right      2.51976    9.23566   0.273    0.786    
#> `x^2_right` -1.61694   17.10035  -0.095    0.925    
#> ---
#> Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
#> 
#> Residual standard error: 0.9376 on 94 degrees of freedom
#> Multiple R-squared:  0.9749,	Adjusted R-squared:  0.9736 
#> F-statistic:   731 on 5 and 94 DF,  p-value: < 2.2e-16
```

### Example of Occupational Licensing and Market Efficiency

Occupational licensing is a form of labor market regulation that requires workers to obtain licenses or certifications before being allowed to work in specific professions. The debate around occupational licensing revolves around two competing effects:

1.  **Efficiency-enhancing effect**:
    -   Licensing ensures that workers meet minimum quality standards, reducing information asymmetries between firms and consumers.
    -   Higher-quality service providers are selected into the labor market.
2.  **Barrier-to-entry effect**:
    -   Licensing requirements impose costs on potential entrants, reducing labor supply.
    -   This creates frictions in the market, potentially leading to inefficiencies.

@bowblis2021occupational investigate this tradeoff using a [Fuzzy RD](#sec-fuzzy-regression-discontinuity-design) based on a threshold rule:

-   Nursing homes with more than 120 beds are required to employ a full-time qualified social worker.

-   The study examines whether this policy improves quality of care or merely restricts labor market competition.

------------------------------------------------------------------------

#### OLS Estimation: Naïve Approach and Its Bias

A simple ordinary least squares regression can be used to estimate the effect of licensed workers on quality of service:

$$
Y_i = \alpha_0 + X_i \alpha_1 + LW_i \alpha_2 + \epsilon_i
$$

where:

-   $Y_i$ = Quality of service at facility $i$.

-   $LW_i$ = Proportion of licensed workers at facility $i$.

-   $X_i$ = Facility characteristics (e.g., size, staffing levels).

#### Potential Bias in $\alpha_2$

1.  Mitigation-Based Bias:
    -   Facilities with poor quality outcomes may hire more licensed workers in response to bad performance.
    -   This induces a negative correlation between $LW_i$ and $Y_i$, biasing $\alpha_2$ downward.
2.  Preference-Based Bias:
    -   Higher-quality facilities may have greater incentives to hire certified workers.
    -   This induces a positive correlation between $LW_i$ and $Y_i$, biasing $\alpha_2$ upward.

#### Fuzzy RD Framework

The OLS model is endogenous, so we implement a [Fuzzy RD Design](#sec-fuzzy-regression-discontinuity-design) that exploits a discontinuity in licensing requirements at 120 beds.

$$
\begin{aligned}Y_{ist} = \beta_0 &+ \beta_1 \mathbb{1}(\text{Bed}_{ist} \geq 121) + \beta_2 f(\text{Size}_{ist}) \\&+ \beta_3 f(\text{Size}_{ist}) \times \mathbb{1}(\text{Bed}_{ist} \geq 121) \\&+ X_{it}'\delta + \gamma_s + \theta_t + \epsilon_{ist}\end{aligned}
$$

where:

-   $I(Bed \geq 121)$ = Indicator for being subject to the requirement (having more than 120 beds).

-   $f(Size_{ist})$ = Flexible functional form of facility size.

-   $X_{it}$ = Other control variables.

-   $\gamma_s$ = State fixed effects (accounts for state-level regulations).

-   $\theta_t$ = Time fixed effects (accounts for temporal shocks).

-   $\beta_1$ = Intent-to-treat (ITT) effect.

This model estimates discontinuities in quality outcomes at the 120-bed threshold.

------------------------------------------------------------------------

#### Why This RD is Fuzzy

Unlike a [Sharp RD](#sec-sharp-regression-discontinuity-design), treatment is not fully determined at the cutoff:

-   Some facilities with 120 or fewer beds voluntarily hire licensed workers.

-   Some facilities with more than 120 beds may not comply fully.

Thus, the RD framework must be modified:

1.  Fixed-Effect Considerations:
    -   If states sort differently near the threshold, state fixed effects ($\gamma_s$) may be needed.
    -   However, if sorting is non-random, the RD assumption fails.

<!-- -->

2.  Panel Data Implications:
    -   Unit fixed effects are not needed for identification in RD, because the comparison at the cutoff already balances unit characteristics [@lee2010regression].
    -   RD typically excludes pre-treatment periods, whereas fixed-effects require before-and-after comparisons.
3.  Variation in Facility Size:
    -   Nursing homes rarely change bed capacity, so including facility fixed effects removes variation necessary for RD estimation.

------------------------------------------------------------------------

#### Instrumental Variable Approach

To correct for endogeneity, we use a two-stage least squares IV approach, where the indicator for crossing the 120-bed threshold serves as an instrument for treatment intensity. The running variable itself is a control.

##### Stage 1: First-Stage Regression

Estimate how the staffing of licensed workers changes at the 120-bed threshold:

$$
\begin{aligned}\text{QSW}_{ist} = \alpha_0 &+ \alpha_1 \mathbb{1}(\text{Bed}_{ist} \geq 121) + \alpha_2 f(\text{Size}_{ist}) \\&+ \alpha_3 f(\text{Size}_{ist}) \times \mathbb{1}(\text{Bed}_{ist} \geq 121) \\&+ X_{it}'\delta + \gamma_s + \theta_t + \epsilon_{ist}\end{aligned}
$$

where:

-   $QSW_{ist}$ = Observed proportion of licensed workers (qualified social workers) at facility $i$ in state $s$ at time $t$.

##### Stage 2: Second-Stage Regression

Estimate the causal effect of hiring licensed workers on quality of service:

$$
\begin{aligned}Y_{ist} = \gamma_0 &+ \gamma_1 \widehat{\text{QSW}}_{ist} + \delta_2 f(\text{Size}_{ist}) \\&+ \delta_3 f(\text{Size}_{ist}) \times \mathbb{1}(\text{Bed}_{ist} \geq 121) \\&+ X_{it}'\lambda + \eta_s + \tau_t + u_{ist}\end{aligned}
$$

where:

-   $\widehat{\text{QSW}}_{ist}$ = Instrumented proportion of licensed workers.

-   $\gamma_1$ = Causal effect of certified staffing on quality outcomes.

##### Key Observations

-   At the cutoff, the ITT effect is the product of the first stage and the [local average treatment effect](#sec-local-average-treatment-effects), $\beta_1 = \alpha_1 \gamma_1$.
-   The ITT effect ($\beta_1$) is therefore weaker than $\gamma_1$ whenever $|\alpha_1| < 1$, and the closer the first-stage jump $\alpha_1$ is to one, the closer the two are.

------------------------------------------------------------------------

#### Empirical Challenges

1.  **Bunching at Round Numbers**:
    -   Density plots typically show facilities clustering at every 5-bed increment.
    -   If facilities manipulate their size to avoid the rule, we expect excess mass at 120 beds and missing mass just above it.
2.  **Clustering Standard Errors**:
    -   With a limited number of mass points (facilities at specific sizes), clustering by the running variable is common. @kolesar2018inference show that it does not protect against misspecification of the regression function and that the resulting confidence intervals can cover poorly. They recommend honest confidence intervals instead.
    -   Facilities are observed repeatedly, so standard errors should also allow for dependence within a facility.
3.  **Noncompliance and Selection Bias**:
    -   Fuzzy RD requires that we do not drop non-compliers (as it would introduce selection bias).
    -   However, we can drop manipulators if there is clear evidence of behavioral bias (e.g., preference for round numbers).

<!-- ### Replicating [@carpenter2009effect] -->

<!-- A well-known RD study by [@carpenter2009effect] investigates the causal effect of legal drinking age on mortality rates. -->

<!-- Replication available at: [Philipp Leppert](https://rpubs.com/phle/r_tutorial_regression_discontinuity_design). -->

<!-- Data available at: [OpenICPSR](https://www.openicpsr.org/openicpsr/project/113550/version/V1/view?flag=follow&pageSize=100&sortOrder=(?title)&sortAsc=true). -->

<!-- ### Additional RD Applications -->

<!-- For a comprehensive empirical RD application, see @thoemmes2017analysis, where: -->

<!-- -   Multiple RD packages (`rdd`, `rdrobust`, `rddtools`) are tested. -->

<!-- -   Robustness checks are performed across bandwidth selection and polynomial orders. -->

------------------------------------------------------------------------

## Dose-Response and Multivalued-Treatment RD {#sec-dose-response-rd}

The canonical [sharp RD design](#sec-sharp-regression-discontinuity-design) compares treated and untreated units at the cutoff. In many policy settings the cutoff does not switch treatment from off to on but rather changes the *intensity* of an ongoing treatment. A means-tested transfer whose amount scales with how far below the eligibility threshold a household lies, a graduated tax credit whose rate steps up at successive income brackets, a graduate-fellowship offer whose stipend depends on a continuous score above a qualifying mark: all are settings in which the substantive question is the shape of a dose-response, not the average effect of treated vs. untreated. This section develops the RD machinery for those settings.

The framework subsumes two related but distinct designs. In the **dose-response RD**, the treatment intensity $D$ is a deterministic continuous function of the running variable $X$ on one or both sides of the cutoff, and the estimand of interest is the marginal effect of intensity at the cutoff. In the **multivalued-treatment RD**, the running variable determines which of several discrete treatment levels a unit receives, and the estimand is the set of dose-specific level effects. Both are instances of the same broader idea: when the cutoff is not a binary switch, the RD estimand becomes a function rather than a scalar, and the analyst's job is to recover that function rather than collapse it.

### Identifying Strategies

Two identification results are especially useful here. @dong2015identifying study how a treatment effect changes with the threshold, and @caetano2023regression study several treatment levels at one threshold. They answer different questions and rest on different assumptions.

@dong2015identifying consider a binary treatment and ask how its effect would change if the threshold moved slightly, using data from a single threshold that never moves. They show that the derivative of the treatment effect with respect to the running variable at the cutoff, the treatment effect derivative (TED), is nonparametrically identified. In a sharp design it is the change at the cutoff in the slope of $E[Y \mid X]$. Under a local policy invariance assumption, which says that a small move of the threshold does not by itself change the effect for units at a given score, the TED equals the marginal threshold treatment effect. The estimand is informative for policy questions in which the analyst wants to know "how much would the program effect change if we relaxed the eligibility rule," a counterfactual that the classical sharp-RD estimand cannot answer.

@caetano2023regression study a multivalued treatment at a single cutoff. One cutoff gives one jump in the outcome, which cannot identify several treatment effects by itself. The paper uses covariates to solve this. If the first-stage discontinuities vary across covariate values while the local average treatment effects do not vary along some of those covariates, the marginal effect of each treatment level is identified. The estimator is a two-stage least squares regression in which covariates supply the additional first-stage variation. With a binary treatment the problem disappears, and the ratio of the jump in the outcome to the jump in the treatment is the usual fuzzy RD estimand.

The @cattaneo2016interpreting and @cattaneo2021extrapolating multi-cutoff machinery, developed in Section \@ref(sec-multi-cutoff-regression-discontinuity-design), is the third leg of the design space. When the dose is discrete and the policy rule is implemented through several cutoffs (one per dose step), the jump at each cutoff identifies the effect of that step for units at that cutoff. Chaining the steps into one dose-response curve requires a non-trivial assumption: the effect of a given step must not depend on the running variable, which fails if the units at different cutoffs are systematically different. Pooling the jumps into one number averages different steps and does not deliver a curve.

### Estimands

In the dose-response setting with continuous treatment intensity, the natural estimand is the **marginal dose-response at the cutoff**:

$$
\theta(c) = \left. \frac{\partial}{\partial d} \mathbb{E}[Y(d) \mid X = c] \right|_{d = d(c)},
$$

where $d(x)$ is the deterministic dose function of the running variable. The estimand captures how the average outcome would change if every unit at the cutoff received a marginally higher dose. When $d(x)$ is a known function with a kink at $c$, it is identified by the ratio of slope changes in Section \@ref(sec-regression-kink-design). When the dose instead jumps at the cutoff, RD identifies the average effect of that discrete change in dose, and the classical sharp-RD estimand is the case of a jump from zero to one.

In the multivalued-treatment setting, the natural estimand is the set of **dose-specific level effects**:

$$
\tau(d) = \mathbb{E}[Y(d) - Y(0) \mid X = c, D = d],
$$

evaluated for each dose level $d$ in the support of the treatment. Reported together, these form a dose-response curve analogous to the one delivered by the [continuous-treatment matching analysis](#sec-gps-continuous) or the [continuous-treatment DiD](#sec-continuous-did), with the substantive difference that the RD version conditions on the running variable being at the cutoff and therefore has a strictly local interpretation.

### Estimation in Practice

We work through the estimation in two passes. The first pass implements the multi-cutoff dose-response by hand using only base R, so that the per-cutoff local-linear logic is visible. The second pass shows the corresponding call to the published `rdmulti` package, which relies on `rdrobust`.

##### Demonstration: dose-specific local-linear RD from scratch


``` r
suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
})

set.seed(20240515)

# Two cutoffs (0 and 10) define three dose levels.
# Dose 0 for X < 0, dose 1 for X in [0, 10), dose 2 for X >= 10.
# True dose-response is concave: tau(1) = 0.6, tau(2) = 0.9.
n <- 5000
X <- runif(n, -20, 30)
D <- as.integer(X >= 0) + as.integer(X >= 10)
Y <- 0.05 * X + 0.6 * (D == 1) + 0.9 * (D == 2) + rnorm(n, sd = 0.5)
dat <- data.frame(X, Y, D)

# Estimate the level jump at each cutoff by a local-linear regression
# inside a fixed bandwidth. We use a 5-unit bandwidth on each side and
# a triangular kernel weight, matching the rdrobust default kernel.
local_linear_jump <- function(data, cutoff, h = 5) {
  d <- data %>%
    filter(X >= cutoff - h, X <= cutoff + h) %>%
    mutate(
      side   = as.integer(X >= cutoff),
      Xc     = X - cutoff,
      kweight = pmax(1 - abs(Xc) / h, 0)   # triangular kernel
    )
  fit <- lm(Y ~ side + Xc + side:Xc, data = d, weights = kweight)
  est <- coef(fit)["side"]
  se  <- sqrt(diag(vcov(fit)))["side"]
  c(est = unname(est), se = unname(se),
    ci_lo = unname(est) - 1.96 * unname(se),
    ci_hi = unname(est) + 1.96 * unname(se))
}

jump_at_0  <- local_linear_jump(dat, cutoff = 0)
jump_at_10 <- local_linear_jump(dat, cutoff = 10)

rd_table <- data.frame(
  cutoff   = c(0, 10),
  est      = c(jump_at_0["est"], jump_at_10["est"]),
  se       = c(jump_at_0["se"],  jump_at_10["se"]),
  ci_lo    = c(jump_at_0["ci_lo"], jump_at_10["ci_lo"]),
  ci_hi    = c(jump_at_0["ci_hi"], jump_at_10["ci_hi"]),
  true_jump = c(0.6, 0.3)   # tau(1) - tau(0) = 0.6, tau(2) - tau(1) = 0.3
)
rd_table
#>   cutoff       est         se     ci_lo     ci_hi true_jump
#> 1      0 0.6263511 0.05600880 0.5165738 0.7361283       0.6
#> 2     10 0.3113949 0.05404179 0.2054730 0.4173168       0.3
```

The table reports the estimated jump at each cutoff. The jump at $X = 0$ identifies the marginal effect of moving from dose 0 to dose 1; the jump at $X = 10$ identifies the marginal effect of moving from dose 1 to dose 2. Comparing the `est` column to `true_jump` checks the estimator against the simulated truth; the recovered dose-response is concave (the marginal effect at the higher cutoff is smaller), which mirrors the diminishing-returns pattern built into the simulation.

The dose-specific level effects can be plotted directly:


``` r
ggplot(rd_table, aes(x = factor(cutoff), y = est)) +
  geom_pointrange(aes(ymin = ci_lo, ymax = ci_hi)) +
  geom_hline(yintercept = 0, linetype = "dotted") +
  labs(x = "Cutoff (and dose transition)",
       y = "Local marginal effect at the cutoff",
       title = "Dose-response by cutoff, from-scratch local-linear RD",
       subtitle = "Cutoff 0 = dose 1 vs 0; cutoff 10 = dose 2 vs 1") +
  theme_minimal()
```

<div class="figure" style="text-align: center">
<img src="27-regression-discontinuity_files/figure-html/rd-multi-plot-1.png" alt="Two point estimates with vertical confidence intervals. At cutoff 0 the effect is about 0.63, with an interval from 0.52 to 0.74. At cutoff 10 it is about 0.31, with an interval from 0.21 to 0.42. Both intervals lie above zero and they do not overlap." width="90%" />
<p class="caption">(\#fig:rd-multi-plot)Multi-cutoff RD: estimated jumps at each cutoff. The first cutoff identifies the marginal effect of dose 1 over dose 0; the second cutoff identifies the marginal effect of dose 2 over dose 1. The dose-response is concave (diminishing marginal returns), which the per-cutoff estimates recover.</p>
</div>

Figure \@ref(fig:rd-multi-plot) shows two point estimates with their 95% confidence intervals. A reviewer reads off (a) whether each per-cutoff effect is statistically distinguishable from zero, (b) whether the dose-response is monotone, and (c) whether the spacing of the estimates is consistent with linearity (it is not, in this simulation, because the effects are concave). The same plot scaled up to many cutoffs is the discrete-dose analogue of the continuous-DiD dose-response figure in Section \@ref(sec-continuous-did).

##### Production: `rdmulti` and `rdrobust`

For production work the published `rdmulti` package by Cattaneo, Titiunik, and Vazquez-Bare implements both cutoff-specific and pooled estimators, with robust bias-corrected inference via the underlying `rdrobust` engine [@calonico2014robust]. The function depends on the design. When different units face different cutoffs, `rdmc()` takes the outcome, the running variable, and a variable that records the cutoff of each unit. When every unit faces all the cutoffs, as here, the cutoffs are cumulative and `rdms()` takes the vector of cutoffs. Both functions handle bandwidth selection, kernel weighting, and inference.


``` r
# install.packages(c("rdmulti", "rdrobust"))
# CRAN, Cattaneo-Titiunik-Vazquez-Bare
library(rdmulti)
library(rdrobust)

# Cumulative cutoffs: every unit faces both cutoffs, so use rdms().
# Each row of rangemat gives the range of X used for one cutoff, so that
# neither comparison reaches across the other cutoff.
res_each <- rdms(
  Y        = Y,
  X        = X,
  C        = c(0, 10),
  rangemat = rbind(c(-Inf, 10), c(0, Inf))
)
# rdms() prints its results table when it is called.
```

The call prints a table with one row per cutoff, reporting the cutoff-specific RD coefficient, the robust p-value, the robust bias-corrected 95% confidence interval, the MSE-optimal bandwidth on each side, and the number of observations inside it. The two jumps are the steps of the dose-response. The right way to read it is the same as for the from-scratch table above: scan for cutoffs where the effect is statistically distinguishable from zero, look for the dose-response shape, and compare the bandwidth used at each cutoff (large differences in bandwidth can reflect differences in curvature, noise, or the density of the running variable near each cutoff).

With non-cumulative cutoffs, `rdmc()` also reports two summary rows: a weighted average of the cutoff-specific effects and a pooled estimate from one fit on the normalized score. Neither gives each cutoff the same weight. Cutoffs with more observations nearby count for more. A pooled number is a useful summary when the cutoff-specific effects identify the same underlying parameter. When they do not, the separate estimates should be reported. A simple check is to drop one cutoff at a time and pool again: a pooled estimate that moves a lot is evidence that the effects differ across cutoffs. With several cutoffs it is also possible to extrapolate effects away from a cutoff, under a common-trends type of assumption [@cattaneo2021extrapolating].

To learn how the effect would change if the threshold moved slightly, the @dong2015identifying estimator can be implemented with one call at the existing cutoff that estimates the jump in the first derivative, `rdrobust(y, x, c = c0, deriv = 1, p = 2)`. In a sharp design this jump is the treatment effect derivative. A fuzzy design also needs the change in the slope of the treatment probability.

For the multivalued-treatment case under the @caetano2023regression framework, the estimator is a two-stage least squares regression on observations near the cutoff, so standard IV software such as `fixest` can be used, including its standard errors and tests.

### Diagnostics

The diagnostics from the [Assumptions for RD Validity](#sec-assumptions-for-rd-validity) section all carry over and gain an additional requirement: continuity must hold for the conditional expectation of the potential outcome at *each dose level*, not only on average across doses. This cannot be checked directly, because each dose is observed on only one side of the cutoff when the score determines the dose. The indirect checks are the usual ones, applied at every cutoff: smoothness of predetermined covariates and of the density of the running variable. In the design of @caetano2023regression, the first-stage discontinuities should also be shown to vary across covariate values, and the overidentification test should be reported when it is available.

The @mccrary2008manipulation density test should be re-run with attention to the dose distribution: a continuous-dose function $d(x)$ in which units near the cutoff systematically misreport their running variable to qualify for a more generous dose breaks the design in the same way that manipulation breaks classical sharp RD, only the symptom is asymmetric piling at specific dose-eligibility thresholds rather than at a single binary cutoff.

------------------------------------------------------------------------

## When RD Works and When It Fails

Among the quasi-experimental designs covered in this book, RD stands out for how little it asks of the analyst. Given a sharp, institutionally enforced cutoff on a continuous running variable, local randomization comes essentially for free, and a reviewer can evaluate the design with very little prior familiarity with the setting. The transparency is part of the appeal.

The flip side is that RD is easy to misapply in ways that are hard to detect once the analysis is written up. The design rewards care in three places in particular: the running variable, the cutoff, and the neighborhood around it.

The running variable must be genuinely continuous and measured on both sides of the cutoff with similar density. A pileup of observations just below or just above $c$ is the classic sign that subjects are manipulating their scores to sort themselves onto one side, through grade inflation to clear a scholarship threshold, income shading to qualify for a benefit, or strategic timing around a program start date. When manipulation is present, the continuity assumption does not hold, and any RD estimate is contaminated by selection. A density test [@mccrary2008manipulation; @cattaneo2020simple] is the first diagnostic; a placebo analysis on pre-determined covariates is the second.

The cutoff must be institutional, not analyst-chosen. If the threshold was picked after looking at the outcome, the design collapses into specification search.

The neighborhood, the bandwidth $h$, is where most disputes live. A very narrow window gives precise local identification but noisy estimates. A wider window pulls in heterogeneity from units far from the cutoff. Report multiple bandwidths (the data-driven optimum plus narrower and wider windows), multiple polynomial orders, and the @calonico2014robust bias-corrected standard errors. A coefficient that is stable across these choices is much more credible than one that flips sign when the window widens.

Two further warnings. First, the RD estimand is a LATE *at* the cutoff. Extrapolating to units far from $c$ requires either additional assumptions (constant treatment effect) or parametric specifications that reintroduce exactly the modeling dependence RD was designed to avoid. Second, Fuzzy RD inherits every weak-instrument pathology from the [Instrumental Variables chapter](#sec-instrumental-variables): if the jump in treatment probability at the cutoff is small, the ratio estimator becomes unstable no matter how precise the reduced form looks.

When RD fits the application, it is often the most credible design available. When the cutoff is blurry, manipulable, or weakly predictive of treatment, reach instead for a design that makes its assumptions work harder, [DiD](#sec-difference-in-differences) if panel structure is available, [matching](#sec-matching-methods) if covariate richness is the main asset.
