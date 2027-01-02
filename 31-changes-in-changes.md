# Changes-in-Changes {#sec-changes-in-changes}

::: {.chapter-abstract}
**Abstract.** Two policies can move the average outcome by the same amount and still affect very different people. This chapter presents changes-in-changes, which extends difference-in-differences from the mean to the entire distribution and estimates quantile treatment effects on the treated. It explains the structural logic behind identification, which rests on an outcome that is monotone in an unobserved characteristic whose distribution within each group is stable over time. It then shows how the counterfactual distribution is constructed. Applications in R estimate quantile effects for staggered panel data and for the LaLonde job-training samples, and compare estimators that rely on randomization, conditional independence, distributional difference-in-differences and partial identification. The chapter shows how quantile effects aggregate to an average effect, relates the method to other quantile approaches, and contrasts it in detail with quantile difference-in-differences. It closes with inference, diagnostics and practical guidance.

**Keywords:** Changes-in-changes, Quantile treatment effects, Distributional effects, Partial identification, Counterfactual distribution, Panel data
:::

The Changes-in-Changes (CiC) estimator, introduced by @athey2006identification, is the natural extension of [Difference-in-Differences](#sec-difference-in-differences) when the question of interest is no longer "what was the average effect of the treatment?" but "how did the treatment shift the *distribution* of outcomes?" Where standard DiD estimates the [Average Treatment Effect on the Treated](#sec-notation-quasi-experimental) (ATT), CiC estimates the Quantile Treatment Effect on the Treated (QTT) at each quantile $\theta$ of the outcome distribution. Two policies that move the same average can have radically different distributional effects; CiC is the estimator that lets you see the difference.

The motivation is most easily appreciated by counter-example. Imagine two job-training programs that each leave the average earnings of participants unchanged. The first program raises the earnings of low-wage workers and lowers the earnings of high-wage workers. The second leaves workers below the median unaffected and widens the gap above it, raising earnings at the very top by as much in total as it lowers them in the upper middle. To a welfare analyst these are completely different policies, yet a regression of earnings on a treatment indicator returns the same number for both. Quantile-based methods like CiC restore the distributional structure that the conditional mean throws away, so that policy decisions which hinge on *who* gains and *who* loses can be made on the relevant evidence.

The same point applies wherever the policy or theoretical question concerns distributional shape rather than average level. Income-support programs are evaluated for their effects at the bottom of the distribution; technology shocks are studied for their effects on inequality, not just average productivity; marketing interventions in heavy-tailed settings (a small number of high-spending customers driving most revenue) often have effects that concentrate at one end of the distribution and not in the middle. In all of these settings, methods that assume a uniform treatment effect, including standard linear regression and conventional DiD, can be silent on the very feature of the data that the analyst cares most about. Quantile treatment effects make the distributional heterogeneity visible, and under the right conditions, which differ from those of mean-based methods, they can also be aggregated to recover the average treatment effect.

The remainder of the chapter develops CiC and its companions in detail. We begin with the underlying definitions and the assumptions that license a quantile-level interpretation, then walk through the estimator itself, contrast it with Quantile DiD (QDiD) and standard DiD, and close with applied examples and practical guidance.

::: {.rmdnote}
Reading guide and reference papers. The original development of CiC is @athey2006identification, which derives the estimator and its identifying assumptions for repeated cross-sections and panel data. @frolich2013unconditional estimate unconditional quantile treatment effects with an instrument, and their paper is the natural companion when the underlying treatment is endogenous (see also the [Instrumental Variables](#sec-instrumental-variables) chapter). @callaway2019quantile identify the QTT from a distributional version of parallel trends with three periods of panel data. @huber2022direct use changes-in-changes assumptions for causal mediation, separating direct from indirect effects. A complementary set of code examples in Stata is maintained at <https://sites.google.com/site/blaisemelly/home/computer-programs/cic_stata>.
:::

------------------------------------------------------------------------

## Key Concepts

CiC reorganizes the basic DiD logic around three concepts. Each is straightforward in isolation, but the combination is what allows the estimator to recover quantile-level counterfactuals from observational data.

The first is the Quantile Treatment Effect on the Treated (QTT), the difference between the $\theta$-quantile of the treated group's potential-outcome distribution under treatment and the $\theta$-quantile of the same group's potential-outcome distribution under no treatment. Where the ATT collapses the entire distributional comparison into a single number, the QTT preserves it as a function of $\theta \in (0,1)$. The reader gets a curve, not a point estimate, and the curve answers the question "by how much did the treatment shift the $\theta$-th percentile of the outcome distribution among the treated?"

The second is a stable distribution of unobservables. CiC treats the untreated outcome as an increasing function of a single unobserved characteristic, and it assumes that the distribution of that characteristic within each group does not change between periods. Individuals may move up or down. A worker at the 70th percentile of earnings before the policy need not be at the 70th percentile afterward, but each group must have the same mix of workers in both periods. This is a strong assumption, often defensible in short panels with relatively stable populations and harder to defend in long panels in which the composition of the groups changes. It is the price of admission to quantile-level identification, and it should be argued in context rather than asserted from a template. A separate condition, rank preservation across treatment states, is needed only to read the QTT as the effect on particular individuals.

The third is the counterfactual distribution of the treated group's untreated outcomes in the post-period. This is the central object the estimator must construct, and it is where CiC differs sharply from DiD. Where DiD constructs a counterfactual *mean* by adding the control group's pre-to-post change to the treated group's pre-period mean, CiC constructs a counterfactual entire *distribution* by mapping treated-group pre-period outcomes through the control group's distributional shift. The mapping is what gives CiC its scale-invariance and what distinguishes it from QDiD.

------------------------------------------------------------------------

## Identification: The Structural Logic Behind CiC

CiC is more than a clever rearrangement of CDFs. It is grounded in a structural model of how outcomes are produced, and the identification result follows from properties of that model. Working through the structural setup once makes the rest of the chapter much easier to read.

The starting point is to write the untreated potential outcome as a function of an unobserved scalar $U_{it}$ (interpretable as ability, latent demand, productivity, willingness-to-pay, or any other one-dimensional summary of unobservables) and a time-specific *production function* $h_t(\cdot)$:

$$
Y_{it}(0) \;=\; h_t(U_{it}),
$$

where $h_t$ is strictly increasing in $U_{it}$ for every $t$ and is the same function for both groups. The strict monotonicity is what licenses thinking of $U_{it}$ as a rank in the outcome distribution: in any given period, a unit with a higher $U_{it}$ has a higher untreated outcome, by construction. The characteristic carries a time subscript because it may change for an individual from one period to the next, which is why the method also works with repeated cross-sections.

Two assumptions complete the setup. First, the distribution of $U_{it}$ is constant over time within each group, so any pre-to-post change in the outcome distribution within the control group is attributable entirely to a change in the production function $h_t$, not to the population of units. Second, the support of $U_{it}$ in the treated group must be contained in the support of $U_{it}$ in the control group, so that for every value of $U$ that shows up among the treated, there are control units with the same $U$ in both periods. This is the support-containment assumption, and it is the structural counterpart of the [overlap](#sec-overlap-positivity-assumption) condition we encountered in the foundations chapter.

Under these assumptions, the counterfactual untreated CDF for the treated group in the post-period can be expressed as a composition of three observed CDFs, exactly the formula that the estimator will use. The intuition is direct: a treated unit with pre-period outcome $y$ has unobserved $U = h_{0}^{-1}(y)$. A control unit with the same pre-period outcome $y$ has the same $U$, because $h_0$ is common to both groups and strictly increasing. That outcome has rank $F_{Y,00}(y)$ among the controls, and since the control group's $U$-distribution is stable, the control outcome at the same rank in the post-period equals $h_1(U)$. This is exactly the counterfactual untreated outcome that corresponds to $U$, and because the treated group's $U$-distribution is stable too, applying the same step to every treated pre-period outcome gives the post-period distribution that the treated group would have had without treatment. Composing the three CDFs in the right order delivers the entire counterfactual distribution.

The structural reading clarifies a few things at once. Ranks matter because the production function is monotone: within a group and period, a unit's rank in the untreated outcome distribution is its rank in the distribution of $U$. Individual ranks may change between periods, as long as the distribution of $U$ in each group does not. Scale invariance of the counterfactual distribution to monotone outcome transformations follows because applying $g$ to $Y$ leaves the underlying $U$ untouched and just composes with $h_t$. Failure modes become visible: if $h_t$ is not monotone in $U$ (because two distinct $U$ values can produce the same outcome through different channels), if the $U$-distribution shifts over time within either group (because of compositional change), or if the support-containment assumption fails (because the treated group has $U$-values that simply do not appear among the controls), CiC is no longer point-identified, and the analyst must fall back on bounds or alternative estimators.

The structural model is also what distinguishes CiC from QDiD at the level of identification. QDiD imposes a distributional parallel-trends condition that has no structural interpretation in terms of unobserved heterogeneity; it is purely a statement about the evolution of marginal CDFs. CiC instead builds the parallel-trends-like behavior into the population of units (a stable $U$-distribution) and lets the time-variation operate entirely through the production function $h_t$. The two assumptions are non-nested: each can hold while the other fails. That is why reporting both estimates and discussing their concordance or divergence is more informative than committing to one.

------------------------------------------------------------------------

## Estimating QTT with CiC

The estimation logic mirrors that of [DiD](#sec-difference-in-differences) but with one essential twist: instead of differencing means, CiC differences entire *distributions*. The recipe takes each treated unit's pre-treatment outcome, finds its rank in the control pre-period distribution, and reads off the control post-period outcome at that same rank. Doing this for the whole treated group constructs the counterfactual treated post-period distribution. The treatment effect at any quantile $\theta$ is then read off as the difference between the observed treated post-period quantile and this constructed counterfactual quantile.

The setup uses the four distributions of a $2 \times 2$ DiD design:

1.  $F_{Y(0),00}$: CDF of $Y(0)$ for control units in period $0$.
2.  $F_{Y(0),10}$: CDF of $Y(0)$ for treatment units in period $0$.
3.  $F_{Y(0),01}$: CDF of $Y(0)$ for control units in period $1$.
4.  $F_{Y(1),11}$: CDF of $Y(1)$ for treatment units in period $1$.

The first three are CDFs of the *untreated* potential outcome and are observed directly because the units in question were untreated at the time. The fourth is the CDF of the *treated* potential outcome, also observed directly. The challenge is that we never observe $F_{Y(0),11}$, the counterfactual untreated CDF for the treated group in the post-period, and the entire estimator is built around constructing a credible estimate of it.

The Quantile Treatment Effect on the Treated (QTT) at quantile $\theta$ is the difference between the observed and counterfactual quantiles:

$$
\Delta_\theta^{QTT} \;=\; F_{Y(1),11}^{-1}(\theta) \;-\; F_{Y(0),11}^{-1}(\theta).
$$

The first term is observed; the second is the object the estimator must construct. CiC builds the counterfactual CDF by composing three observed CDFs in a way that the structural model above justifies:

$$
\hat{F}_{Y(0),11}(y) \;=\; F_{Y,10}(F_{Y,00}^{-1}(F_{Y,01}(y))).
$$

The intuition is a three-step ladder. Start with an untreated post-period value $y$ and find its rank in the *control post-period* distribution, $F_{Y,01}(y)$. Because the control group's distribution of $U$ is stable, the same rank in the *control pre-period* distribution gives the pre-period outcome that corresponds to the same $U$, $F_{Y,00}^{-1}(F_{Y,01}(y))$. Finally, ask what share of the *treated* group had a pre-period outcome at or below that value, $F_{Y,10}(F_{Y,00}^{-1}(F_{Y,01}(y)))$. Because the treated group's distribution of $U$ is stable as well, this is also the share that would have been at or below $y$ in the post-period without treatment. The resulting CDF is the counterfactual we wanted, and it inherits its scale-invariance directly from the construction, which uses only ranks and matched outcome values.

Inverting the composition gives the counterfactual quantile function, which takes the treated pre-period quantile and maps it through the change in the control group:

$$
\hat{F}_{Y(0),11}^{-1}(\theta) \;=\; F_{Y,01}^{-1}(F_{Y,00}(F_{Y,10}^{-1}(\theta))).
$$

The estimator of the QTT at quantile $\theta$ is then the difference between the observed treated quantile and this constructed counterfactual:

$$
\hat{\Delta}_\theta^{\text{CiC}} \;=\; F_{Y(1),11}^{-1}(\theta) \;-\; \hat{F}_{Y(0),11}^{-1}(\theta).
$$

There is an equivalent and sometimes more intuitive way to write this. The CiC effect at quantile $\theta$ is the difference between (i) the treated group's pre-to-post change at quantile $\theta$ and (ii) the control group's pre-to-post change at the *matched* quantile $\theta'$, where $\theta'$ is the rank in the control pre-period distribution of the value the treated group attained at quantile $\theta$ in the pre-period:

$$
\Delta_\theta^{\text{CiC}} \;=\; \Delta_{\theta,1}^{\text{QTT}} \;-\; \Delta_{\theta',0}^{\text{QTC}}.
$$

Here $\Delta_{\theta,1}^{\text{QTT}}$ is the change over time at quantile $\theta$ in the treated group ($D=1$) and $\Delta_{\theta',0}^{\text{QTC}}$ is the change over time at quantile $\theta'$ in the control group ($D=0$). The matched quantile $\theta'$ is chosen so that the *value* at quantile $\theta'$ in the control pre-period equals the value at quantile $\theta$ in the treated pre-period. The expression makes plain that CiC is a "differences-in-changes-along-distributions" estimator: at each quantile of interest, we subtract the change that the matched quantile of the comparison group experienced.

------------------------------------------------------------------------

A Worked Marketing Example

Suppose a company rolls out a new online retention strategy and wants to understand its effect on customer retention rates across the customer base, not just on average. The CiC framing of this question proceeds in three steps.

The QTT interpretation is the most direct payoff. Rather than producing a single "average effect on retention", CiC produces a curve of estimated effects across the retention distribution: an estimate at the 10th percentile (the customers least likely to renew), at the 50th (the median customer), and at the 90th (the most loyal customers). A retention strategy that lifts the lower tail without affecting the upper tail (because high-retention customers were already going to renew) tells a substantively different story than one with a uniform effect, even when the two have the same average impact.

The stability assumption is what makes the curve credible. We assume that, in the absence of the new strategy, the distribution of the underlying propensity to stay would have been the same in the post-period as in the pre-period within each group. Individual customers may become more or less loyal, but the mix of customers in each group must not change. This is plausible when the customer base is relatively stable over the period of analysis and when retention propensity is driven by persistent characteristics. In a setting with rapid acquisition of new customers or heavy churn, the assumption is harder to defend and the QTT estimates should be interpreted with corresponding caution.

The counterfactual-distribution construction is the empirical machinery that delivers the result. We use the control group's pre-to-post distributional shift to estimate how the *treated* group's retention distribution would have evolved without the new strategy, then compare this counterfactual to what the treated group actually exhibited under the new strategy. The quantile-by-quantile difference is the QTT at each percentile of interest.

------------------------------------------------------------------------

## Application

This section walks through the two main R packages for CiC-style estimation. The `ecic` package extends the estimator of @athey2006identification to multiple cohorts and time periods and is the natural choice when treatment is staggered across cohorts. The `qte` package supports a broader menu of quantile-based estimators, including QTE, QTET, panel QTET under the distributional DiD assumption, partial-identification bounds, and direct CiC. We work through both because the right choice depends on the structure of the data and the assumption the analyst is willing to defend.

### Estimation with the `ecic` Package

The `ecic` package implements an event-study version of CiC for staggered-adoption panel data. The interface mirrors the modern DiD packages: the user supplies the dependent variable, a group (cohort) indicator, a time indicator, a unit identifier, and a bootstrap specification, and the package returns QTT estimates by percentile, or by percentile and event time when `es = TRUE`. The example below uses the package's bundled data, which are simulated, so the size of the effects has no economic meaning.

Figure \@ref(fig:cic-ecic-qtt) plots the estimates.


``` r
set.seed(123)
library(ecic)
data(dat, package = "ecic")
mod =
  ecic(
    yvar  = lemp,         # dependent variable
    gvar  = first.treat,  # group indicator
    tvar  = year,         # time indicator
    ivar  = countyreal,   # unit ID
    dat   = dat,          # dataset
    boot  = "weighted",   # bootstrap procedure ("no", "normal", or "weighted")
    nReps = 3             # number of bootstrap runs
    )
mod_res <- summary(mod)
mod_res
#>   perc    coefs          se
#> 1  0.1 1.206140 0.021351711
#> 2  0.2 1.316599 0.009225026
#> 3  0.3 1.449963 0.001859468
#> 4  0.4 1.583415 0.015296156
#> 5  0.5 1.739932 0.011240454
#> 6  0.6 1.915558 0.013060348
#> 7  0.7 2.114966 0.014482208
#> 8  0.8 2.363105 0.005173865
#> 9  0.9 2.779202 0.020831180

ecic_plot(mod_res)
```

<div class="figure" style="text-align: center">
<img src="31-changes-in-changes_files/figure-html/cic-ecic-qtt-1.png" alt="Line chart of the quantile treatment effect at percentiles 0.1 to 0.9. The estimate rises steadily from about 1.2 at the 10th percentile to about 2.8 at the 90th. The confidence band is narrow, but it rests on only three bootstrap replications." width="90%" />
<p class="caption">(\#fig:cic-ecic-qtt)Changes-in-changes estimates of the quantile treatment effect on simulated log employment, with a bootstrap confidence band.</p>
</div>

The `boot = "weighted"` argument resamples observations with weights based on the size of their period-cohort cell, while `boot = "normal"` resamples the whole data set with equal weights. In a real application, the number of bootstrap replications should be much larger than the `nReps = 3` used here for demonstration; common choices range from $500$ to $2{,}000$ depending on compute budget and the precision needed for inference at extreme quantiles.

### Estimation with the `qte` Package

The `qte` package collects a range of quantile-based estimators in a unified interface. We illustrate six of them: QTET in a randomized setting, QTE and QTET under a [conditional independence assumption (CIA)](#sec-conditional-ignorability-assumption), panel QTET under a distributional DiD assumption, partial-identification bounds when the distributional DiD is the only assumption available, a two-period estimator that adds a restriction on dependence, and QDiD and CiC themselves.

#### Quantile Treatment Effects in a Randomized Setting

When treatment is randomly assigned, the QTE and QTET coincide because the treated and untreated subpopulations are exchangeable. The following call uses the experimental sub-sample of the well-known LaLonde job-training data.

Figure \@ref(fig:cic-qtet-experimental) plots the result.


``` r
set.seed(123)
library(qte)
data(lalonde)

# randomized setting: QTE and QTET coincide
jt.rand <-
    ci.qtet(
        re78 ~ treat,
        data = lalonde.exp,
        iters = 10
    )
summary(jt.rand)
#> 
#> Quantile Treatment Effect:
#> 		
#> tau	QTE	Std. Error
#> 0.05	   0.00	   0.00
#> 0.1	   0.00	   0.00
#> 0.15	   0.00	   0.00
#> 0.2	   0.00	   0.00
#> 0.25	 338.65	 277.63
#> 0.3	 846.40	 313.98
#> 0.35	1451.51	 369.60
#> 0.4	1177.72	1007.26
#> 0.45	1396.08	 919.86
#> 0.5	1123.55	 892.72
#> 0.55	1181.54	1051.03
#> 0.6	1466.51	 974.32
#> 0.65	2115.04	1170.63
#> 0.7	1795.12	1086.49
#> 0.75	2347.49	1023.23
#> 0.8	2278.12	1474.06
#> 0.85	2178.28	1247.34
#> 0.9	3239.60	1584.91
#> 0.95	3979.62	2642.85
#> 
#> Average Treatment Effect:	1794.34
#> 	 Std. Error: 		884.73
ggqte(jt.rand)
```

<div class="figure" style="text-align: center">
<img src="31-changes-in-changes_files/figure-html/cic-qtet-experimental-1.png" alt="Line chart of the effect in dollars at quantiles 0.05 to 0.95, with dashed confidence limits. The effect is zero up to quantile 0.2, between about 1,100 and 1,500 from quantile 0.35 to 0.6, and rises to about 4,000 at quantile 0.95. The upper limit rises well above the estimate at high quantiles, while the lower limit lies close to zero or below it at nearly every quantile." width="90%" />
<p class="caption">(\#fig:cic-qtet-experimental)Quantile treatment effects of job training on 1978 earnings in the experimental LaLonde sample, with confidence limits.</p>
</div>

The `iters = 10` argument is again the bootstrap replication count, kept low for speed; a published analysis would use several hundred to several thousand iterations.

#### QTE and QTET under Conditional Independence

Outside of randomized experiments, identification of quantile effects requires an additional assumption. The [conditional independence assumption (CIA)](#sec-conditional-ignorability-assumption), discussed in detail in the [foundations chapter](#sec-quasi-experimental), says that treatment is as good as random conditional on a vector of observed covariates. Under CIA, both QTE and QTET are identified.

Figures \@ref(fig:cic-qte-cia-1) and \@ref(fig:cic-qte-cia-2) plot the two sets of estimates.


``` r
set.seed(123)
# QTE under CIA: population-level quantile effect
jt.cia <- ci.qte(
    re78 ~ treat,
    xformla =  ~ age + education,
    data = lalonde.psid,
    iters = 10
)
summary(jt.cia)
#> 
#> Quantile Treatment Effect:
#> 		
#> tau	QTE	Std. Error
#> 0.05	     0.00	     0.00
#> 0.1	     0.00	     0.00
#> 0.15	 -4433.18	  1101.94
#> 0.2	 -8219.15	   626.15
#> 0.25	-10435.74	   809.88
#> 0.3	-12232.03	   724.55
#> 0.35	-12428.30	   849.69
#> 0.4	-14195.24	  1781.81
#> 0.45	-14248.66	  1736.68
#> 0.5	-15538.67	  1892.33
#> 0.55	-16550.71	  2467.90
#> 0.6	-15595.02	  2886.28
#> 0.65	-15827.52	  3572.89
#> 0.7	-16090.32	  4368.91
#> 0.75	-16091.49	  4115.65
#> 0.8	-17864.76	  3957.97
#> 0.85	-16756.71	  4172.59
#> 0.9	-17914.99	  3583.29
#> 0.95	-23646.22	  2401.92
#> 
#> Average Treatment Effect:	-13435.40
#> 	 Std. Error: 		1910.85
ggqte(jt.cia)
```

<div class="figure" style="text-align: center">
<img src="31-changes-in-changes_files/figure-html/cic-qte-cia-1.png" alt="Line chart of the effect in dollars at quantiles 0.05 to 0.95. The effect is zero at the two lowest quantiles, falls to about minus 12,000 at quantile 0.3, stays near minus 16,000 through the upper middle, and reaches about minus 24,000 at quantile 0.95. The dashed limits are below zero from quantile 0.15 upward." width="90%" />
<p class="caption">(\#fig:cic-qte-cia-1)Quantile treatment effects for the whole population under conditional independence, with confidence limits.</p>
</div>

``` r

# QTET under CIA: quantile effect within the treated subpopulation
jt.ciat <- ci.qtet(
    re78 ~ treat,
    xformla =  ~ age + education,
    data = lalonde.psid,
    iters = 10
)
summary(jt.ciat)
#> 
#> Quantile Treatment Effect:
#> 		
#> tau	QTE	Std. Error
#> 0.05	     0.00	     0.00
#> 0.1	 -1018.15	   560.52
#> 0.15	 -3251.00	  1080.52
#> 0.2	 -7240.86	  1473.48
#> 0.25	 -8379.94	   626.56
#> 0.3	 -8758.82	   528.71
#> 0.35	 -9897.44	   752.02
#> 0.4	-10239.57	   840.02
#> 0.45	-10751.39	   981.05
#> 0.5	-10570.14	   738.41
#> 0.55	-11348.96	  1059.83
#> 0.6	-11550.84	   978.65
#> 0.65	-12203.56	  1106.77
#> 0.7	-13277.72	  1022.16
#> 0.75	-14011.74	   613.52
#> 0.8	-14373.95	   848.42
#> 0.85	-14499.18	  1117.51
#> 0.9	-15008.63	  1287.20
#> 0.95	-15954.05	  1888.58
#> 
#> Average Treatment Effect:	4266.19
#> 	 Std. Error: 		584.26
ggqte(jt.ciat)
```

<div class="figure" style="text-align: center">
<img src="31-changes-in-changes_files/figure-html/cic-qte-cia-2.png" alt="Line chart of the effect in dollars at quantiles 0.05 to 0.95. The effect starts at zero, falls to about minus 7,000 at quantile 0.2 and about minus 10,500 at the median, and reaches about minus 16,000 at quantile 0.95. The dashed limits are below zero from quantile 0.15 upward." width="90%" />
<p class="caption">(\#fig:cic-qte-cia-2)Quantile treatment effects for the treated under conditional independence, with confidence limits.</p>
</div>

One line of the printed output should be ignored. With covariates, the version of `ci.qtet()` used here (`qte` 1.3.1) subtracts the reweighted mean of the untreated from the mean outcome of the whole sample instead of the mean outcome of the treated, which is why it prints a positive average effect of about 4,266 dollars. The same weights with the mean of the treated give an average effect of about minus 9,900 dollars, in line with the quantile estimates, which average about minus 10,100 dollars.

The distinction between QTE and QTET is worth pausing on. QTE compares quantiles of the entire population's potential outcomes under treatment versus under control, so it answers a population-level question: how does treatment shift the $\theta$-th quantile of outcomes if applied to everyone? QTET compares quantiles *within the treated subpopulation*, so it answers a subgroup question: among the people who actually received treatment, how does it shift the $\theta$-th quantile of their outcome distribution?

The two estimands need not agree, and their disagreement is informative. When treatment effects are uniform across subpopulations, QTE and QTET will be close. When effects concentrate in a particular slice of the population (and that slice is over-represented or under-represented among the treated), QTE and QTET diverge, and the gap reveals the selection structure of the design. CIA identifies both estimands but does not equate them.

#### Panel-Data QTET under Distributional DiD

Several DiD-style extensions of quantile estimation are available when the data are panel rather than cross-sectional. The first is panel QTET under the *distributional DiD assumption* [@fan2012partial; @callaway2019quantile], a quantile-level analogue of the parallel-trends assumption: in the absence of treatment, the *change* in outcomes would have had the same distribution in the treated and control groups. This alone yields only bounds. @callaway2019quantile obtain point identification by adding copula stability, the assumption that the dependence between the initial level and the change in untreated outcomes is stable over time, which requires a third period of data. Intuitively, if the units with the highest outcomes were also the units improving the most before the treatment, we expect that pattern to hold in the current period as well.

Figure \@ref(fig:cic-panel-qtet) plots the estimates.


``` r
set.seed(123)
# QTET under distributional DiD plus copula stability
jt.pqtet <- panel.qtet(
    re ~ treat,
    t = 1978,
    tmin1 = 1975,
    tmin2 = 1974,
    tname = "year",
    idname = "id",
    data = lalonde.psid.panel,
    iters = 10
)
summary(jt.pqtet)
#> 
#> Quantile Treatment Effect:
#> 		
#> tau	QTE	Std. Error
#> 0.05	 4779.21	 1426.10
#> 0.1	 1987.35	  955.85
#> 0.15	  842.95	  778.27
#> 0.2	-7366.04	 3269.54
#> 0.25	-8449.96	 1379.13
#> 0.3	-7992.15	 1498.72
#> 0.35	-7429.21	 1554.47
#> 0.4	-6597.37	 1832.12
#> 0.45	-5519.45	 1802.08
#> 0.5	-4702.88	 1621.53
#> 0.55	-3904.52	 1644.21
#> 0.6	-2741.80	 1678.07
#> 0.65	-1507.31	 1651.33
#> 0.7	 -771.12	 1598.98
#> 0.75	  707.81	 1576.95
#> 0.8	  580.00	  673.08
#> 0.85	  821.75	 1204.49
#> 0.9	 -250.77	 1601.37
#> 0.95	-1874.54	 2261.77
#> 
#> Average Treatment Effect:	2326.51
#> 	 Std. Error: 		469.74
ggqte(jt.pqtet)
```

<div class="figure" style="text-align: center">
<img src="31-changes-in-changes_files/figure-html/cic-panel-qtet-1.png" alt="Line chart of the effect in dollars at quantiles 0.05 to 0.95. The effect is about 4,800 at quantile 0.05, falls to about minus 8,500 at quantile 0.25, rises gradually to about 800 at quantile 0.85, and ends near minus 1,900. The dashed limits are both below zero only from about quantile 0.2 to 0.55." width="90%" />
<p class="caption">(\#fig:cic-panel-qtet)Quantile treatment effects for the treated under the distributional difference-in-differences and copula stability assumptions, with confidence limits.</p>
</div>

#### Partial Identification Bounds with Two Periods

The distributional DiD assumption by itself does not point-identify the QTET. With two periods and no restriction on the copula, it delivers bounds [@fan2012partial]. The `bounds()` function reports a range of QTET estimates consistent with the assumption rather than a single point. Reporting bounds is the honest move whenever full identification is not credible: the headline result is a feasible interval rather than a tight estimate that hides modeling commitments. Figure \@ref(fig:cic-qtet-bounds) plots the resulting partial-identification interval across quantiles.


``` r
# Partial identification of QTET under distributional DiD
res_bound <-
    bounds(
        re ~ treat,
        t = 1978,
        tmin1 = 1975,
        data = lalonde.psid.panel,
        idname = "id",
        tname = "year"
    )
summary(res_bound)
#> 
#> Bounds on the Quantile Treatment Effect on the Treated:
#> 		
#> tau	Lower Bound	Upper Bound
#>         tau	Lower Bound	Upper Bound
#>        0.05	     -51.72	          0
#>         0.1	   -1220.84	          0
#>        0.15	    -1881.9	          0
#>         0.2	   -2601.32	          0
#>        0.25	   -2916.38	     485.23
#>         0.3	   -3080.16	     943.05
#>        0.35	   -3327.89	    1505.98
#>         0.4	   -3240.59	    2133.59
#>        0.45	   -2982.51	    2616.84
#>         0.5	   -3108.01	     2566.2
#>        0.55	   -3342.66	    2672.82
#>         0.6	    -3491.4	     3065.7
#>        0.65	   -3739.74	    3349.74
#>         0.7	   -4647.82	    2992.03
#>        0.75	   -4826.78	    3219.32
#>         0.8	    -5801.7	    2702.33
#>        0.85	   -6588.61	    2499.41
#>         0.9	   -8953.84	    2020.84
#>        0.95	  -14283.61	     397.04
#> 
#> Average Treatment Effect on the Treated:	2326.51
plot(res_bound)
```

<div class="figure" style="text-align: center">
<img src="31-changes-in-changes_files/figure-html/cic-qtet-bounds-1.png" alt="Two lines, an upper and a lower bound on the effect, plotted against quantiles from 0.05 to 0.95. The upper bound is zero up to quantile 0.2, rises to about 3,300 near quantile 0.65, and falls to about 400 at the top. The lower bound falls from zero to about minus 3,000 across the lower half and to about minus 14,000 at quantile 0.95. Zero lies between the bounds at every quantile." width="90%" />
<p class="caption">(\#fig:cic-qtet-bounds)Partial-identification bounds for QTET under the distributional DiD assumption with two periods, plotted across quantiles for the LaLonde-PSID panel.</p>
</div>

#### Two-Period Distributional DiD with a Copula Restriction

A different restriction on the copula gives point identification with only two periods. @callaway2018quantile combine the distributional DiD assumption with the assumption that the dependence between the initial level and the change in untreated outcomes is the same in the treated and control groups, so the dependence observed among the controls stands in for the one that is missing for the treated. The `ddid2()` function implements this estimator. It is a useful companion to panel QTET, because it replaces stability of the copula over time with equality of the copula across groups and does not need a third period. Figure \@ref(fig:cic-mean-did-benchmark) plots the resulting QTET curve. The average effect printed below the quantiles is the mean DiD estimate, which can serve as a benchmark.


``` r
set.seed(123)
# Two periods: distributional DiD plus the same copula in both groups
jt.ddid2 <- ddid2(
    re ~ treat,
    t = 1978,
    tmin1 = 1975,
    tname = "year",
    idname = "id",
    data = lalonde.psid.panel,
    iters = 10
)
summary(jt.ddid2)
#> 
#> Quantile Treatment Effect:
#> 		
#> tau	QTE	Std. Error
#> 0.05	10616.61	  900.33
#> 0.1	 5019.83	  593.65
#> 0.15	 2388.12	  388.97
#> 0.2	 1033.23	  367.62
#> 0.25	  485.23	  289.34
#> 0.3	  943.05	  413.24
#> 0.35	  931.45	  491.20
#> 0.4	  945.35	  705.11
#> 0.45	 1205.88	  702.71
#> 0.5	 1362.11	  581.61
#> 0.55	 1279.05	  626.66
#> 0.6	 1618.13	  833.23
#> 0.65	 1834.30	  842.69
#> 0.7	 1326.06	  792.98
#> 0.75	 1586.35	  774.75
#> 0.8	 1256.09	  605.58
#> 0.85	  723.10	  796.97
#> 0.9	  251.36	 1008.12
#> 0.95	-1509.92	 1485.82
#> 
#> Average Treatment Effect:	2326.51
#> 	 Std. Error: 		469.74
plot(jt.ddid2)
```

<div class="figure" style="text-align: center">
<img src="31-changes-in-changes_files/figure-html/cic-mean-did-benchmark-1.png" alt="Line chart of the quantile effect with dashed confidence limits. The estimate falls from about 10,500 at quantile 0.05 to about 500 at quantile 0.25, stays between about 900 and 1,900 up to quantile 0.8, and drops to about minus 1,500 at quantile 0.95. The limits lie close to or on both sides of zero over most of the range above quantile 0.3 and widen sharply at the top." width="90%" />
<p class="caption">(\#fig:cic-mean-did-benchmark)Quantile treatment effects for the treated from the two-period estimator in ddid2, under distributional difference-in-differences and a copula that is the same in both groups, with confidence limits.</p>
</div>

#### QDiD versus CiC

Both QDiD and CiC can be implemented in the `qte` package. They rest on different assumptions. QDiD assumes that the change over time at each quantile of the untreated outcome would have been the same in both groups. CiC instead assumes a common outcome function that is strictly increasing in a single unobserved characteristic, a distribution of that characteristic that is stable over time within each group, and a containment condition between the treated and control distributions of the unobserved heterogeneity. Table \@ref(tab:cic-vs-qdid-summary) summarizes the high-level contrast between the two; a more detailed comparison appears in the [next section](#sec-cic-vs-qdid).

| **Aspect**                      | **QDiD**                       | **CiC**                          |
|---------------------------------|--------------------------------|----------------------------------|
| **Treatment of Time and Group** | Symmetric                      | Asymmetric                       |
| **Counterfactual distribution** | Depends on the outcome scale   | Same for any increasing rescaling |

Table: (\#tab:cic-vs-qdid-summary) High-level contrast between QDiD and CiC.

The code below runs both estimators on the same data. The syntax mirrors the panel QTET call above.


``` r
set.seed(123)
# QDiD
jt.qdid <- QDiD(
    re ~ treat,
    t = 1978,
    tmin1 = 1975,
    tname = "year",
    idname = "id",
    data = lalonde.psid.panel,
    iters = 10,
    panel = T
)
summary(jt.qdid)
#> 
#> Quantile Treatment Effect:
#> 		
#> tau	QTE	Std. Error
#> 0.05	    0.00	    0.00
#> 0.1	   64.45	  602.60
#> 0.15	  536.67	 1010.70
#> 0.2	 -988.94	  535.13
#> 0.25	-1194.26	  668.50
#> 0.3	 -287.93	  587.89
#> 0.35	   28.62	  792.54
#> 0.4	 -177.15	 1033.27
#> 0.45	  578.25	  932.49
#> 0.5	 1447.37	  672.28
#> 0.55	 2305.26	  858.47
#> 0.6	 3389.17	 1013.81
#> 0.65	 3338.47	  768.98
#> 0.7	 4208.92	  670.15
#> 0.75	 4767.96	  789.38
#> 0.8	 4649.06	  917.75
#> 0.85	 5075.03	 1071.56
#> 0.9	 4900.29	 1346.09
#> 0.95	 8915.09	 2128.45
#> 
#> Average Treatment Effect:	1684.96
#> 	 Std. Error: 		680.03

# CiC
jt.cic <- CiC(
    re ~ treat,
    t = 1978,
    tmin1 = 1975,
    tname = "year",
    idname = "id",
    data = lalonde.psid.panel,
    iters = 10,
    panel = T
)
summary(jt.cic)
#> 
#> Quantile Treatment Effect:
#> 		
#> tau	QTE	Std. Error
#> 0.05	    0.00	    0.00
#> 0.1	    0.00	    0.00
#> 0.15	    0.00	    0.00
#> 0.2	    0.00	  176.91
#> 0.25	  485.23	  364.50
#> 0.3	  929.88	  455.94
#> 0.35	 1460.36	  419.57
#> 0.4	 2321.11	  669.87
#> 0.45	 3462.56	  623.32
#> 0.5	 4232.31	  719.68
#> 0.55	 5010.34	  849.07
#> 0.6	 6210.67	 1039.38
#> 0.65	 7458.11	  922.99
#> 0.7	 8173.91	  759.19
#> 0.75	 9643.00	 1024.84
#> 0.8	 9860.76	  754.84
#> 0.85	10824.63	 1927.80
#> 0.9	 8670.99	 2410.00
#> 0.95	11394.77	 1786.83
#> 
#> Average Treatment Effect:	5089.64
#> 	 Std. Error: 		498.31
```

The two estimators disagree on these data. At the median, CiC gives an effect of about 4,232 dollars and QDiD about 1,447 dollars, and the CiC estimate is the larger one at every quantile from 0.2 upward. Both need care here, because 60 percent of the treated but only 10 percent of the comparison group had no earnings in 1975. A mass of identical outcomes conflicts with the strictly increasing outcome function that point identification of CiC relies on. @athey2006identification treat discrete outcomes separately and show that the model then delivers bounds unless further assumptions are added.

------------------------------------------------------------------------

## Aggregating QTT to ATT and Other Summaries

Producing a curve of estimates across quantiles is informative, but it leaves a question that policymakers and editors keep asking: what is the single number? The answer is that any summary of the QTT curve is itself a perfectly valid causal estimand, and several are useful in practice.

The most common is the average treatment effect on the treated (ATT), recoverable as the integral of the QTT over $\theta$:

$$
\text{ATT} \;=\; \int_0^1 \Delta_\theta^{\text{QTT}}\, d\theta.
$$

In words, the area under the QTT curve, with respect to the uniform distribution on $\theta$, is the ATT. This identity is mechanical: the integral of a quantile function over $\theta$ is the mean of the distribution, so the area under the QTT curve is the difference between the observed and the counterfactual mean. Empirically, the integral is approximated by averaging the estimated QTT values across a fine grid of $\theta$. Reporting the aggregated ATT alongside the [DiD](#sec-difference-in-differences) ATT is a useful internal-consistency check: large divergence implies that one of the two estimators is leaning on an assumption that the data will not support. The panel QTET example above shows such a gap. The printed average effect (2,327 dollars) is the mean DiD estimate, whereas the quantile estimates average about minus 2,600 dollars. The source is a mass of zeros: 71 percent of the treated had no earnings in 1974 and 59 percent had no change in earnings from 1974 to 1975. Each set of ties receives a single high rank, although the estimator is built for continuous outcomes. When these ties are broken at random, the average rises to about 2,400 dollars, close to the mean DiD estimate, so the printed curve should not be taken at face value.

Other summaries are tailored to specific policy questions:

-   Tail-conditional averages. $\mathbb{E}[\Delta \mid \text{below the median}]$ or $\mathbb{E}[\Delta \mid \text{below the 25th percentile}]$ summarizes the effect on the lower tail of the distribution, which is what a welfare analyst typically cares about. A symmetric upper-tail summary speaks to questions about inequality or top-end concentration.

-   Distributional inequality measures. Changes in standard inequality measures (the Gini coefficient, percentile ratios such as P90/P10, P50/P10, P90/P50) before and after treatment can be computed from the estimated counterfactual and observed distributions. Each is a functional of the two quantile functions, not of the QTT curve alone, and each gives a quantitative answer to a question about distributional shape.

-   Stochastic dominance comparisons. Plotting the observed and counterfactual CDFs reveals whether the treatment shifts the distribution in a way that is unambiguous (first-order stochastic dominance) or ambiguous (crossing CDFs). When the CDFs cross, the headline question of whether the treatment "improves" the outcome distribution depends on the welfare criterion, and CiC delivers exactly the input needed for a Sen-style or Atkinson-style welfare comparison.

The takeaway is that the QTT curve is not a substitute for the ATT but a generalization of it. Once the observed and counterfactual quantile functions are in hand, aggregating to any policy-relevant summary is straightforward, and the user can present whichever combination of curve, point summary, and inequality measure best matches the audience for the analysis.

------------------------------------------------------------------------

## Connections to Other Quantile Methods

CiC sits inside a broader family of quantile-based estimators. Understanding where it fits clarifies when alternatives are preferable.

**Conditional quantile regression** (Koenker-Bassett) estimates the $\theta$-th conditional quantile of $Y$ given covariates $X$ by minimizing an asymmetric absolute-loss objective. It is the workhorse for descriptive distributional analysis, but it answers a fundamentally different question than CiC: it characterizes the conditional quantile of $Y \mid X$, not the *unconditional* quantile of the potential-outcome distribution. Conditional quantile regression is therefore appropriate when the analyst wants to know how covariates shift the conditional distribution; CiC is appropriate when the analyst wants the unconditional distributional impact of a treatment.

**Unconditional quantile regression** (the recentered influence function approach of Firpo-Fortin-Lemieux) addresses precisely this gap by estimating the effect of covariates on unconditional quantiles. It is closer in spirit to CiC, but it does not directly handle the time-and-group structure of a panel quasi-experiment. Where the data structure is a [DiD](#sec-difference-in-differences) panel and the question concerns distributional impact of a discrete treatment, CiC and panel QTET methods are the appropriate tools; where the data are cross-sectional with continuous regressors, unconditional quantile regression is the natural choice.

The two ideas can also be combined. In the *RIF-DiD* approach, the analyst computes the recentered influence function of the distributional statistic of interest [@firpo2009unconditional], a quantile, the variance, the Gini coefficient, or any other functional with a well-defined influence function, and then uses the RIF values as the dependent variable in an otherwise standard two-way fixed effects DiD regression. The coefficient on the treatment indicator is the DiD estimate of the policy effect on that statistic, so a single familiar regression delivers, for example, the effect of a minimum wage change on the 10th percentile of wages or on wage inequality. The convenience comes at a price: identification now requires parallel trends in the RIF of the outcome rather than in its mean, an assumption that must be defended statistic by statistic, and unlike the CiC counterfactual the procedure is a local approximation that depends on the scale of the outcome. RIF-DiD is therefore best treated as a quick, transparent complement to CiC rather than a substitute, with agreement between the two lending credibility to both.

Quantile [Instrumental Variables](#sec-instrumental-variables) (Chernozhukov-Hansen) estimates quantile treatment effects when treatment is endogenous and an instrument is available. It is an alternative to CiC when an instrument is available and the group-by-time structure that CiC needs is not. The Frölich-Melly extension referenced in @frolich2013unconditional combines the IV machinery with the unconditional-quantile target.

Distribution regression (Chernozhukov-Fernandez-Val-Melly) takes the opposite slicing of the same problem: instead of modeling the quantile function $F^{-1}(\theta \mid X)$, it models the CDF $F(y \mid X)$ at a grid of $y$ values via repeated binary-outcome regressions. The two approaches are duals of one another and tend to agree in moderate samples, but distribution regression is sometimes more numerically stable in the tails and is easier to extend to discrete outcomes.

The practical implication of this taxonomy is that the right quantile method depends on three features of the setting: the data structure (cross-section, panel, repeated cross-section), the source of identification (random assignment, conditional independence, distributional parallel trends, instrumental variation), and the target estimand (conditional vs. unconditional quantile, treatment effect vs. covariate effect). Mismatching the method to the setting can produce confidently estimated artifacts; matching them produces the right answer to the right question.

------------------------------------------------------------------------

## CiC vs. QDiD: A More Detailed Contrast {#sec-cic-vs-qdid}

CiC and QDiD both deliver quantile treatment effects in panel settings, but they rest on *different* identifying assumptions and answer *different* counterfactual questions. The distinction matters in applied work, because the two estimators can disagree, and the disagreement is informative about which assumption is binding. Table \@ref(tab:cic-vs-qdid-detailed) lays out the contrast along the dimensions that most often shape the choice in practice.

| **Aspect**                          | **QDiD (Quantile DiD)**                                                                                                     | **CiC (Athey-Imbens)**                                                                                                              |
|-----------------------------------|-----------------------------|-----------------------------|
| **Target estimand**                 | QTT at each quantile $\theta$                                                                                               | QTT at each quantile $\theta$                                                                                                       |
| **Identifying assumption**          | The change over time at each quantile of the untreated outcome is the same in both groups (a distributional parallel-trends form) | Stable distribution of the unobserved scalar within each group over time, and an outcome strictly increasing in it                  |
| **Treatment of time vs. group**     | Symmetric (the roles of the two dimensions are interchangeable)                                                             | Asymmetric (explicit monotone production function in an unobserved scalar)                                                          |
| **Scale-invariance**                | Counterfactual depends on whether you use $Y$, $\log Y$, or $\sqrt{Y}$                                                     | Counterfactual distribution is the same for any increasing transformation of the outcome, and the QTT is then expressed in the chosen units (a major advantage in applied work) |
| **Additional structure**            | None beyond the quantile-by-quantile assumption, but the implied counterfactual quantile function need not be increasing    | Requires that the distribution of the unobserved heterogeneity in the treated group is contained in that of the control            |
| **Interpretation of heterogeneity** | Captures differences in quantile shifts                                                                                      | Captures shifts in the latent outcome-generating function                                                                           |

Table: (\#tab:cic-vs-qdid-detailed) Detailed comparison of QDiD and CiC along identifying assumptions, scale-invariance, and interpretation of heterogeneity.

Which to pick? Several considerations push toward one or the other.

-   Choose CiC when the outcome can plausibly be modeled as a monotone function of an unobserved scalar (productivity to wages is the canonical example), when scale-invariance matters because reviewers will push back on functional-form choices, and when the treated group's pre-treatment outcome support is contained in the control group's.

-   Choose QDiD when the distributional parallel-trends assumption is defensible (pre-treatment quantiles for treated and control track each other closely), and when the outcome has a natural scale that need not be robust to monotone reparameterization.

-   Choose neither when the data do not support either assumption: in that case, partial-identification approaches (bounds) and sensitivity analyses are more honest than a point estimate that hides the assumption's fragility.

When feasible, report estimates from CiC, QDiD, and the standard [DiD](#sec-difference-in-differences) point estimate together. Concordance across the three increases credibility, because the result then does not depend on which assumption is doing the work; divergence is a signal that distributional heterogeneity is doing real work in the data and deserves explicit discussion. Either pattern is more informative than presenting a single estimate from a single estimator and asserting that it is correct.

------------------------------------------------------------------------

## Inference and Diagnostics

Inference for CiC is almost always done by the bootstrap, and the choice of bootstrap matters more than for mean-based estimators. Three considerations recur.

The first is the type of bootstrap. The standard nonparametric bootstrap, which resamples observations with replacement, is the simplest and most common. The option `boot = "weighted"` in `ecic` is a variant of it that resamples observations with weights based on the size of their period-cohort cell. For panel-structure data, a *cluster bootstrap* that resamples entire units rather than observation-period pairs preserves within-unit dependence and is the appropriate default. Whichever variant is used, the bootstrap should respect the unit of analysis at which treatment was assigned, in line with the [clustering discipline](#sec-quasi-experimental) discussed in the foundations chapter.

The second is the number of replications. A QTT curve estimated at a fine grid of $\theta$ values is a multivariate object, and the precision of the entire curve (not just any single quantile) depends on the number of replications. For interior quantiles ($\theta \in [0.1, 0.9]$), a few hundred replications usually suffice. For tail quantiles ($\theta < 0.05$ or $\theta > 0.95$), where the local density is low and bootstrap variance is correspondingly high, several thousand replications may be needed before the confidence band stabilizes. The `iters = 10` and `nReps = 3` arguments in the application examples above are deliberately small for runtime; production analyses use much larger values.

The third is how to construct uniform confidence bands. A naive approach plots pointwise confidence intervals at each quantile, but a band that covers the entire QTT curve with simultaneous probability $1 - \alpha$ requires a slightly different construction (typically a sup-t band based on bootstrap draws). Reporting both pointwise and uniform bands is the most informative choice when the audience cares about whether the QTT is, say, monotone across quantiles.

Several diagnostics deserve attention in any CiC application.

-   Pre-treatment density overlap. Plot the densities of the outcome for treated and control groups in the pre-period. Quantiles where one group has substantially more mass than the other are quantiles where the support-containment assumption is most strained, and the resulting QTT estimates rely most heavily on the structural extrapolation.

-   Group composition over time. The stability of the unobserved characteristic cannot be tested directly, but its observable implications can be checked. Compare entry, exit, and the distribution of predetermined covariates across periods within each group. Large changes suggest that the mix of units has shifted and that the structural model is mis-specified for this population. Movement of individual ranks between periods is not evidence against CiC.

-   Concordance with DiD/QDiD. As discussed in the [previous section](#sec-cic-vs-qdid), the comparison between CiC, QDiD, and the mean DiD is itself a diagnostic. Concordance increases credibility; divergence flags the assumption that is doing the work.

-   Sensitivity to bandwidth and grid. When CiC is implemented with smoothed CDFs (e.g., via kernel-based density estimation), the choice of bandwidth and the grid of $\theta$-values can affect the resulting estimate at the margin. Reporting results across a small range of bandwidths is the standard guard against this, in the same spirit as the bandwidth-sensitivity checks recommended for [regression discontinuity](#sec-regression-discontinuity) designs.

------------------------------------------------------------------------

## Practical Guidance on CiC

CiC becomes interesting in applications where the whole distribution of outcomes, not just the mean, carries policy weight. Several settings recur in applied work.

-   Income support and welfare programs. The effect at the bottom of the distribution is more important to a welfare analyst than the effect at the median, because the policy is targeted at the bottom. Quantile estimates make the targeting visible.

-   Job-training and human-capital programs. Gains can concentrate in the middle of the ability distribution, with little effect at the tails. The mean estimate misses this entirely; a quantile estimate locates the effect.

-   Heavy-tailed marketing outcomes. When response is concentrated in a heavy upper tail (a small number of big spenders reacting strongly to a price promotion, for example), the [ATT](#sec-difference-in-differences) gives a misleadingly small picture of an effect that is in fact concentrated in the right tail of the distribution.

-   Inequality-relevant outcomes. Whenever the policy debate is about distributional shape, CiC offers the right object of inference. Examples include effects on income inequality, wealth concentration, and access disparities.

Before reaching for CiC, several checks are worth running. First, is the underlying outcome plausibly a monotone function of an unobserved scalar (ability, latent demand, willingness-to-pay)? The Athey-Imbens derivation relies on exactly that production-function structure. Second, is the treated group's pre-treatment outcome support contained inside the control group's support? If not, some quantiles are not identified and the estimator extrapolates beyond the data. Third, will scale-invariance buy you something? CiC's main operational advantage over QDiD is that the counterfactual distribution it produces is the same whether you work with the outcome, its log, or any other increasing transformation (the QTT is then expressed in the chosen units), which is a useful feature when reviewers push back on functional-form choices.

The single strongest assumption is that the distribution of the unobserved characteristic within each group is stable over time, together with a common, strictly increasing production function. Individual ranks may change between periods. What must not change is the composition of each group in terms of that characteristic. This is an assumption that needs to be argued in context, not asserted from a template. In some settings (short panels, relatively stable populations) it is plausible; in others (long panels, high turnover of units) it is hard to defend, and the QTT estimates should be interpreted with the corresponding caution.

A few practical limitations are worth keeping in mind. Confidence intervals come from the bootstrap and are often wide at extreme quantiles where density is low; do not chase statistical significance into the tails of a thin sample. CiC identifies the marginal distribution of potential outcomes, not individual-level effects, so a headline of the form "the treatment raised the 90th percentile by \$$X$" should not be read as "the 90th-percentile units gained \$$X$ from the treatment", because the units at the 90th percentile of the treated distribution are not necessarily the same units who would have been at the 90th percentile of the counterfactual untreated distribution. And like all panel-quantile estimators, CiC inherits the [overlap](#sec-overlap-positivity-assumption) requirement of the underlying DiD design: when the treated and control distributions barely overlap in the pre-period, the resulting QTT estimates are heavily extrapolated.

A complete CiC writeup typically has several elements:

-   A plot of estimated QTT across quantiles with bootstrap bands.
-   The corresponding DiD/ATT estimate as a benchmark, so a reader can see how the headline number compares.
-   [Overlap](#sec-overlap-positivity-assumption) diagnostics showing pre-treatment outcome densities for treated and control.
-   Wherever feasible, both CiC and QDiD estimates side by side, so the reader can see whether the result is robust to the choice of identifying assumption.
-   A discussion of the assumption that the distribution of unobservables within each group is stable, in the substantive context of the application, including (where possible) auxiliary evidence on changes in group composition across periods.

Concordance across estimators builds credibility; divergence is itself a finding worth discussing, because it tells the reader that the choice of distributional identification assumption is doing real work and that the headline result depends on which assumption one is willing to defend.
