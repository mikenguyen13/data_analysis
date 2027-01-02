# Hypothesis Testing

Hypothesis testing is one of the cornerstones of statistical inference, used widely across disciplines such as economics, finance, psychology, and more. Researchers employ hypothesis testing to draw conclusions about population parameters based on sample data. Central to this process is the concept of the *p-value*, which helps quantify how unlikely the observed data (or more extreme data) would be if the null hypothesis were true.

However, as data collection has become easier and cheaper, especially in the age of big data, there is a growing awareness that *large sample sizes* (large $n$) can inflate the likelihood of finding statistically significant but practically negligible effects. Moreover, this can lead to "p-value hacking," where researchers run numerous tests or adopt flexible analytical approaches until they find a (sometimes minuscule) effect that achieves a conventional significance level (often $p < .05$).

## Multiple Comparisons and the False Discovery Rate {#sec-multiple-comparisons}

A single hypothesis test is calibrated so that, when the null is true, the chance of a false rejection equals the chosen significance level $\alpha$. The trouble begins once we test many hypotheses at once, which is the norm in modern empirical work: a regression with dozens of coefficients, a genomics study scanning thousands of genes, an A/B testing platform evaluating hundreds of metrics, or a heterogeneous-treatment-effect analysis cutting the data by many subgroups. Each test carries its own probability of a false positive, and these probabilities accumulate.

The arithmetic is unforgiving. If we perform $m$ independent tests, each at level $\alpha = 0.05$, and every null is in fact true, the probability that at least one test rejects by chance is $1 - (1 - 0.05)^m$. For $m = 10$ this is already about $0.40$, and for $m = 100$ it is greater than $0.99$. In other words, run enough tests and you are essentially guaranteed to "discover" something that is not there. Reporting only the comparisons that crossed $p < 0.05$, without acknowledging how many were attempted, is one of the most common ways that an honest analysis nonetheless misleads. The remedy is to adjust the decision rule so that some error rate is controlled across the entire family of tests rather than one comparison at a time.

Two broad targets for control have emerged, and the right choice depends on the cost of a false positive in the application at hand.

### Family-Wise Error Rate Control

The **family-wise error rate** (FWER) is the probability of making even one false rejection among all the tests in the family. Controlling the FWER at level $\alpha$ guarantees that the chance of any false discovery whatsoever is at most $\alpha$. This is the appropriate standard when a single false positive is costly or embarrassing, for example when a regulator must decide whether a drug has any genuine effect, or when one spurious finding would undermine the credibility of a confirmatory study.

The simplest procedure is the **Bonferroni** correction: with $m$ tests, compare each p-value to $\alpha / m$ rather than $\alpha$. Equivalently, multiply each p-value by $m$ and compare to $\alpha$. A union bound shows this controls the FWER at $\alpha$ for any dependence structure among the tests. Its simplicity is also its weakness. Bonferroni is conservative, and when $m$ is large the per-test threshold becomes so small that genuine effects are routinely missed, sacrificing power. One practical detail matters for reporting: because the multiplied value is capped at one, a large family of tests produces a block of adjusted p-values equal to exactly one, and those are artifacts of the cap rather than measurements of anything. Section \@ref(sec-p-value-equals-one) treats the boundary case and its consequences in detail.

Holm's step-down procedure [@holm1979simple] dominates Bonferroni: it controls the FWER under the same assumption-free conditions but rejects at least as many hypotheses, often more. The procedure orders the p-values from smallest to largest, $p_{(1)} \le p_{(2)} \le \dots \le p_{(m)}$. It compares $p_{(1)}$ to $\alpha / m$, then $p_{(2)}$ to $\alpha / (m-1)$, and in general $p_{(i)}$ to $\alpha / (m - i + 1)$, stopping at the first index where the comparison fails and retaining all remaining hypotheses. Because the smallest p-value faces the same stringent threshold as Bonferroni but later ones face progressively looser thresholds, Holm is uniformly more powerful while giving up nothing in error control. There is rarely a reason to prefer plain Bonferroni over Holm.

### False Discovery Rate Control

Requiring that the probability of *any* false positive be small is often stricter than the science demands. In a screening study with thousands of tests, an analyst may be perfectly willing to tolerate a handful of false discoveries as long as they are a small fraction of the discoveries actually reported. This is the motivation for the **false discovery rate** (FDR), introduced by @benjamini1995controlling, defined as the expected proportion of false rejections among all rejections (taken to be zero when nothing is rejected). Controlling the FDR at level $q$ guarantees that, on average, no more than a fraction $q$ of the findings you announce are false. Because this is a weaker requirement than FWER control, FDR procedures reject more hypotheses and recover far more true effects, which is why they have become the default in genomics, neuroimaging, and large-scale experimentation.

The foundational method is the **Benjamini-Hochberg** (BH) procedure [@benjamini1995controlling]. Order the p-values $p_{(1)} \le \dots \le p_{(m)}$, find the largest index $k$ for which $p_{(k)} \le \frac{k}{m} q$, and reject all hypotheses with p-values at or below $p_{(k)}$. The step-up threshold $\frac{k}{m} q$ is far more permissive than the Bonferroni or Holm thresholds, which is the source of BH's greater power. BH provably controls the FDR when the test statistics are independent, and also under the broader condition of positive regression dependence on the subset of true nulls (PRDS), a form of positive correlation that holds, for instance, among one-sided tests with positively correlated normal statistics.

When the assumptions are too weak for BH and the dependence among tests is unknown or possibly negative, the **Benjamini-Yekutieli** (BY) procedure [@benjamini2001control] applies. It uses the same step-up logic but deflates the threshold by the factor $c(m) = \sum_{i=1}^{m} 1/i$, the $m$-th harmonic number, comparing $p_{(k)}$ to $\frac{k}{m \, c(m)} q$. This guarantees FDR control under *arbitrary* dependence, at the cost of being noticeably more conservative, since $c(m)$ grows like $\ln m$. BY is the safe choice when nothing can be assumed about the correlation structure and the consequences of exceeding the nominal FDR are serious.

In the common situation where many of the null hypotheses are in fact false, BH leaves power on the table because it implicitly assumes that all $m$ nulls are true when it sets the threshold. Adaptive procedures first estimate the number of true nulls, $m_0$, and then apply the BH rule using $\widehat{m}_0$ in place of $m$, which loosens the threshold. The **Benjamini-Krieger-Yekutieli** (BKY) two-stage linear step-up procedure [@benjamini2006adaptive] does exactly this: a first BH pass estimates the proportion of true nulls from the number of rejections, and a second pass uses that estimate to gain power. BKY makes the same independence or PRDS assumptions as BH but is uniformly more powerful, so it is an attractive default whenever those assumptions are tenable and a non-trivial share of effects is expected to be real.

These three FDR methods form an **assumption ladder**. BKY assumes independence or PRDS and adaptively estimates the fraction of true nulls, giving the most power; use it when those assumptions hold and you expect many genuine effects. BH assumes the same independence or PRDS conditions without the adaptive step, and is the well-understood standard that most readers and reviewers expect. BY makes no assumption about dependence at all and is therefore the most conservative; reserve it for settings where the correlation among tests is unknown or could be negative. Moving down the ladder buys robustness and pays for it in power.

### q-Values

A **q-value** attaches an FDR interpretation to each individual test, in the same way that a p-value attaches a per-test error rate. The q-value of a given finding is, loosely, the smallest FDR at which that finding would be declared a discovery, so it is the FDR analogue of the p-value [@storey2003positive]. Reporting q-values lets a reader choose their own tolerance for false discoveries after the fact rather than committing to a single threshold, and it is the standard output of FDR analysis in genomics software. Like any estimate, a q-value is itself subject to sampling variability and can understate the true FDR in finite samples, so it should be read as an estimate rather than a guarantee.

### Choosing Between FWER and FDR

The two frameworks answer different questions. FWER control bounds the probability of making any false discovery at all and is the right standard when even one false positive is unacceptable, as in confirmatory or regulatory settings. FDR control bounds the expected share of false discoveries among those reported and is the right standard for exploratory, high-throughput work where a few false leads are an acceptable price for detecting many real effects. In short, if you must guarantee essentially no false positives, control the FWER with Holm; if you can tolerate a controlled fraction of false positives in exchange for substantially more discoveries, control the FDR with BH, BKY, or BY according to what you are willing to assume.

A related but distinct concern is selective reporting across the published literature, where the issue is not the number of tests within one study but the bias introduced when only significant results survive to publication. Corrections for that form of distortion, including selection models and meta-analytic adjustments, are treated separately in Section \@ref(sec-publication-bias-phacking).

### When the Goal Is to Select Units {#sec-compound-decisions}

Some problems with many estimates are not about rejecting nulls. A manager choosing which stores to expand, or an agency choosing which neighborhoods to recommend, wants the units with the largest true effects. Empirical Bayes methods handle this by treating the true effects as draws from a common distribution, estimating that distribution, and shrinking each noisy estimate toward it. The resulting ranking inherits uncertainty from the estimated distribution, and that uncertainty usually goes unreported. In a preprint, @petrouzeniou2026uncertainty shows that covering the conditional means of all units at once is equivalent to a multiple testing problem, which gives a way to say which units can be selected with confidence. In an application to high-mobility neighborhoods the method gives sharper inference than existing alternatives. The practical message is to report which selections are secure along with the ranking itself.

### Demonstration in R

The function `p.adjust()` in base R implements all of these corrections except BKY, returning adjusted p-values that can be compared directly to the desired level. The simulation below generates $m = 1000$ tests, of which the first 100 correspond to genuine effects and the remaining 900 are true nulls, then applies the Bonferroni, Holm, BH, and BY adjustments and tabulates how many discoveries each method makes together with how many of those discoveries are false.


``` r
set.seed(2026)

m       <- 1000   # total number of tests
m_true  <- 100    # number of genuine effects (non-null)
alpha   <- 0.05   # target level (FWER for Bonferroni/Holm, FDR for BH/BY)

# Simulate one z-statistic per test. True nulls have mean 0; genuine
# effects are shifted by mu so that they tend to produce small p-values.
mu      <- 3
is_null <- c(rep(FALSE, m_true), rep(TRUE, m - m_true))
z       <- rnorm(m, mean = ifelse(is_null, 0, mu))

# Two-sided p-values from the standard normal.
p <- 2 * pnorm(-abs(z))

methods <- c("bonferroni", "holm", "BH", "BY")

results <- lapply(methods, function(meth) {
  p_adj      <- p.adjust(p, method = meth)
  discovered <- p_adj <= alpha
  data.frame(
    method      = meth,
    discoveries = sum(discovered),
    true_pos    = sum(discovered & !is_null),
    false_pos   = sum(discovered &  is_null),
    realized_fdr = ifelse(sum(discovered) > 0,
                          sum(discovered & is_null) / sum(discovered),
                          0)
  )
})

summary_table <- do.call(rbind, results)
summary_table
#>       method discoveries true_pos false_pos realized_fdr
#> 1 bonferroni          14       14         0   0.00000000
#> 2       holm          14       14         0   0.00000000
#> 3         BH          47       44         3   0.06382979
#> 4         BY          15       15         0   0.00000000
```

The pattern is the one the theory predicts. Bonferroni and Holm make the fewest discoveries and almost never admit a false positive, since they bound the probability of *any* false rejection; Holm finds at least as many true effects as Bonferroni. The BH procedure makes substantially more discoveries by allowing a controlled fraction of them to be false, with a realized false-discovery proportion that stays near the target $0.05$. BY is the most conservative of the FDR methods, recovering fewer true effects in exchange for validity under arbitrary dependence. The exact counts will shift with the seed and the effect size `mu`, but the ordering of the methods, and the trade-off between power and the strength of the error guarantee, is stable.

### Holm-Adjusted p-Values {#sec-holm-adjusted-p-values}

The step-down description of Holm's procedure tells you which hypotheses to reject at one chosen level $\alpha$. In a paper you usually want a number per hypothesis instead, one a reader can compare to any level they like. That number is the Holm-adjusted p-value. With the raw p-values sorted as $p_{(1)} \le \dots \le p_{(m)}$, the adjusted p-value of the $i$-th smallest is

$$
\tilde p_{(i)} \;=\; \max_{j \le i} \; \min\bigl\{1,\; (m - j + 1)\, p_{(j)}\bigr\}.
$$

Two pieces do the work. The multiplier $m - j + 1$ is the inverse of the step-down threshold $\alpha/(m - j + 1)$, so $\tilde p_{(i)} \le \alpha$ holds exactly when the step-down procedure rejects hypothesis $(i)$. The running maximum keeps the adjusted values in the same order as the raw ones. Without it, a hypothesis could get a smaller adjusted p-value than one the procedure had to reject first, which would contradict the stopping rule. Reporting $\tilde p_{(i)}$ and rejecting whenever $\tilde p_{(i)} \le \alpha$ therefore controls the FWER at $\alpha$ under any dependence, with no extra assumptions beyond those of the raw tests.

No add-on package is needed. Base R's `p.adjust(p, method = "holm")` computes exactly this quantity, and the short check below rebuilds it from the formula on four p-values.


``` r
p <- c(a = 0.001, b = 0.012, c = 0.030, d = 0.200)
m <- length(p)

# Step-down thresholds alpha / (m - j + 1) for the sorted p-values
o <- order(p)
data.frame(
  hypothesis = names(p)[o],
  p_sorted   = unname(p[o]),
  threshold  = 0.05 / (m - seq_len(m) + 1)
)
#>   hypothesis p_sorted  threshold
#> 1          a    0.001 0.01250000
#> 2          b    0.012 0.01666667
#> 3          c    0.030 0.02500000
#> 4          d    0.200 0.05000000

# Adjusted p-values from the formula, returned in the original order
holm_by_hand    <- numeric(m)
holm_by_hand[o] <- cummax(pmin(1, (m - seq_len(m) + 1) * p[o]))

cbind(raw = p, by_hand = holm_by_hand, p.adjust = p.adjust(p, "holm"))
#>     raw by_hand p.adjust
#> a 0.001   0.004    0.004
#> b 0.012   0.036    0.036
#> c 0.030   0.060    0.060
#> d 0.200   0.200    0.200
```

The step-down view and the adjusted p-values agree. Hypotheses `a` and `b` pass their thresholds of $0.0125$ and $0.0167$, `c` fails its threshold of $0.025$, and the procedure stops there. Correspondingly, `a` and `b` are the only adjusted p-values at or below $0.05$. Note that `c` has a raw p-value of $0.030$ and would be "significant" on its own, but not once the family is taken into account.

#### Holm Across Several Outcomes of One Treatment

The setting where Holm-adjusted p-values appear most often in applied work is a single treatment evaluated on several outcomes. A field experiment on a price promotion might report effects on spending, store visits, basket size, returns, and satisfaction. Each regression yields a p-value for the treatment coefficient, and the five p-values form the family. The family has to be fixed before the results are seen, ideally in a pre-analysis plan. Dropping the outcomes that came out null after the fact shrinks $m$ and defeats the correction.

The simulation below has a genuine effect on the first two outcomes and none on the other three. A multi-outcome call to `fixest::feols()` fits all five regressions at once with heteroskedasticity-robust standard errors.


``` r
library(fixest)

set.seed(2026)
n <- 400
promo <- data.frame(treat = rbinom(n, 1, 0.5))
promo$spend        <- 0.30 * promo$treat + rnorm(n)
promo$visits       <- 0.25 * promo$treat + rnorm(n)
promo$basket_size  <- rnorm(n)
promo$returns      <- rnorm(n)
promo$satisfaction <- rnorm(n)

fits <- feols(
  c(spend, visits, basket_size, returns, satisfaction) ~ treat,
  data = promo, vcov = "hetero"
)

# One raw p-value per outcome for the treatment coefficient
p_raw <- sapply(as.list(fits), function(f) pvalue(f)["treat"])
names(p_raw) <- c("spend", "visits", "basket_size", "returns", "satisfaction")

round(cbind(raw = p_raw, holm = p.adjust(p_raw, "holm")), 4)
#>                 raw   holm
#> spend        0.0001 0.0005
#> visits       0.0004 0.0015
#> basket_size  0.9030 1.0000
#> returns      0.4458 1.0000
#> satisfaction 0.4668 1.0000
```

The `causalverse` package wraps these steps in `adjust_pvalues()`. It accepts a vector of p-values, a list of fitted models, or a `fixest_multi` object like `fits`, pulls the named coefficient from each model, and returns the estimate, the standard error, the raw p-value, and one adjusted p-value and rejection flag per requested method. Holm is the default, and any method in `p.adjust.methods` can be added for comparison.


``` r
causalverse::adjust_pvalues(fits, term = "treat", method = c("holm", "BH")) |>
  causalverse::nice_tab(digit_decimal = 4)
```

When you report the results, give the raw and the Holm-adjusted p-value side by side, state the size of the family and how it was chosen, and base claims of significance on the adjusted column. Holm makes no use of the correlation among the five tests. The outcomes here come from the same customers, and outcomes like spending and basket size are typically correlated in real data, so a resampling procedure such as Romano-Wolf [@romano2005stepwise] can reject more hypotheses at the same FWER. It is demonstrated with `wildrwolf` in Section \@ref(sec-multiple-testing-corrections). Holm remains the natural default when the tests come from different data or when a bootstrap is impractical.

> **This chapter is fully available in the published Springer volumes.**\
> The online preview is limited per publisher guidelines.

To access the complete content, purchase the book on Springer:

| Vol. | Title                                     | Link                                       |
|---------------|---------------------------|--------------------|
| 1    | *Foundations of Data Analysis*            | [Buy on Springer](https://tidd.ly/4oL3N2X) |
| 2    | *Regression Techniques for Data Analysis* | [Buy on Springer](https://tidd.ly/47PJ7kB) |
| 3    | *Advanced Modeling and Data Challenges*   | [Buy on Springer](https://tidd.ly/3JrB3xm) |
| 4    | *Experimental Design*                     | [Buy on Springer](https://tidd.ly/4oFridQ) |
