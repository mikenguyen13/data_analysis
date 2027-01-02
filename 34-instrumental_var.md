# Instrumental Variables {#sec-instrumental-variables}

::: {.chapter-abstract}
**Abstract.** Instrumental variables recover a causal effect when the explanatory variable is correlated with unobserved determinants of the outcome. This chapter develops the method from conditional expectations and projection to current practice. It covers two-stage least squares, the generalized method of moments, limited information and jackknife estimators, control functions, and the local average treatment effect that instruments identify when effects differ. Weak instruments receive extended treatment, with diagnostics and inference that stay valid when the first stage is weak, followed by many-instrument bias and instruments learned by machine learning. A field guide then examines the instrument families used in applied work, among them shift-share, granular, decision-maker, simulated, distance, weather, genetic and network instruments, along with dynamic panel, higher-moment and financial shock designs. Each is judged by where its exogeneity comes from and how it fails. The chapter also treats proxy variables and binary endogenous regressors. Replications and simulations in R show how conclusions depend on the instrument.

**Keywords:** Instrumental variables, Two-stage least squares, Weak instruments, Local average treatment effect, Shift-share instruments, Examiner design
:::

Instrumental variables (IV) estimation recovers the causal effect of an explanatory variable $X$ on an outcome $Y$ by using an instrument, a variable that shifts $X$ but affects $Y$ only through $X$; it applies when $X$ is endogenous (correlated with the error term through omitted variables, measurement error, or simultaneity) and a credible instrument is available. A common starting point for estimating the effect of $X$ on $Y$ is the [Ordinary Least Squares] regression:

$$ 
Y = \beta_0 + \beta_1 X + \varepsilon. 
$$

For OLS to provide an unbiased and consistent estimate of $\beta_1$, the explanatory variable $X$ must satisfy the *exogeneity condition*:

$$ \mathbb{E}[\varepsilon \mid X] = 0. $$

However, when $X$ is correlated with the error term $\varepsilon$, this assumption is violated, leading to *endogeneity*. As a result, the OLS estimator is biased and inconsistent. Common causes of endogeneity include:

-   Omitted Variable Bias (OVB): When a relevant variable is omitted from the regression, leading to correlation between $X$ and $\varepsilon$.
-   Simultaneity: When $X$ and $Y$ are jointly determined, such as in supply-and-demand models.
-   Measurement Error: Errors in measuring $X$ introduce bias in estimation.
    -   Attenuation Bias in Errors-in-Variables: measurement error in the independent variable leads to an underestimate of the true effect (biasing the coefficient toward zero).

Instrumental Variables (IV) estimation addresses endogeneity by introducing an instrument $Z$ that affects $Y$ *only* through $X$. Similar to [RCT](#sec-experimental-design), we try to introduce randomization (random assignment to treatment) to our treatment variable by using only variation in the instrument.

Logic of using an instrument:

-   Use only exogenous variation to see the variation in treatment (try to exclude all endogenous variation in the treatment)

-   Use only exogenous variation to see the variation in outcome (try to exclude all endogenous variation in the outcome)

-   See the relationship between treatment and outcome in terms of residual variations that are exogenous to omitted variables.

For an instrument $Z$ to be valid, it must satisfy two conditions:

1.  Relevance Condition: The instrument $Z$ must be correlated with the endogenous variable $X$: $$ \text{Cov}(Z, X) \neq 0. $$

2.  Exogeneity Condition (Exclusion Restriction): The instrument $Z$ must be uncorrelated with the error term $\varepsilon$ and affect $Y$ *only* through $X$: $$ \text{Cov}(Z, \varepsilon) = 0. $$

These conditions ensure that $Z$ provides exogenous variation in $X$, allowing us to isolate the causal effect of $X$ on $Y$. [Random assignment](#sec-the-gold-standard-randomized-controlled-trials) of $Z$ helps ensure exogeneity, but we must also confirm that $Z$ influences $Y$ *only* through $X$ to satisfy the exclusion restriction.

::: {.rmdcaution}
A note on weak instruments before we go further. Relevance is a quantitative requirement, not a binary one: a statistically significant first stage is not sufficient evidence that the instrument is strong enough. Even a mildly weak instrument can produce 2SLS estimates that are severely biased toward OLS, with confidence intervals that undercover dramatically in finite samples.

The conventional rules of thumb you will encounter later in this chapter are:

-   A first-stage F-statistic below 10 (the Staiger-Stock threshold) indicates a weak instrument and unreliable 2SLS estimates.
-   F-statistics between 10 and 20 were historically considered adequate, but @lee2022valid show the conventional critical values are too permissive in this range. Weak-instrument-robust inference (Anderson-Rubin, CLR) is preferable to reading the 2SLS t-statistic directly.
-   For a conventional 5% $t$-test to be valid with one instrument whatever the degree of endogeneity, the first-stage F-statistic must exceed 104.7 [@lee2022valid].
-   With multiple instruments (overidentified models), use the Montiel Olea-Pflueger effective F-statistic [@montiel2013robust] rather than the standard first-stage F. See the weak-instruments section later in this chapter for implementation details.

One point is worth internalizing now: a large sample is no protection by itself. The bias depends on the concentration parameter, which the first-stage F-statistic measures, and with a small enough first-stage coefficient that can be low even with hundreds of thousands of observations [@bound1995problems]. When the instrument is weak, the remedies are weak-instrument-robust inference (Anderson-Rubin, CLR) or partial identification bounds.
:::

It is worth a brief detour through the history, because the trajectory of the IV idea explains a great deal about how the method is used today. The technique dates back to early econometric work in the 1920s and 1930s, when researchers grappling with simultaneous-equations models needed a way to disentangle systems in which prices and quantities, or any pair of jointly determined variables, were chasing each other. One of the earliest applications was @wright1928tariff's study of supply and demand for butter and flaxseed, and the identification problem it addressed would resurface a generation later in the Cowles Commission programme. For decades thereafter IV remained a specialist's tool, used mostly in macroeconomics and demand estimation.

The method's modern centrality dates from the *credibility revolution* of the 1990s and 2000s, which reframed identification as a research-design problem rather than a modeling one. @angrist1991does's use of quarter-of-birth as an instrument for years of schooling is the canonical example: a clever, almost incidental source of variation that arguably has no business affecting earnings except through its effect on education. That paper, along with a wave of similar designs, repositioned IV as a workhorse for applied research in economics, political science, and epidemiology, wherever a credible exogenous shock to the variable of interest could be located in nature, in policy, or in institutional accident.

------------------------------------------------------------------------

## Challenges with Instrumental Variables

While IVs can provide a solution to endogeneity, the practical difficulties cluster into three families: assumption failures (an exclusion restriction that does not actually hold, or an instrument that is too weak to identify anything reliably), interpretation traps (the [LATE](#sec-instrumental-variables) applies only to compliers, not to the population the reader probably has in mind), and design hygiene (the same instrument used many times across literatures eventually becomes implausible). In any given application, the exclusion restriction and weak-instrument concerns are usually the ones that decide whether the analysis is publishable, but each of the points below has historically been the issue that broke a published result.

-   **[Exclusion-restriction violations](#sec-exogeneity-assumption).** If the instrument $Z$ affects $Y$ through any channel other than $X$, the IV estimate is biased. The bias is not signed in general: a backdoor channel that pushes $Y$ in the same direction as the treatment makes IV overstate the effect, while a channel that pushes the other way makes IV understate it. The exclusion restriction is fundamentally untestable, so the discipline here is to argue it explicitly from institutional knowledge and to probe it with falsification tests on placebo outcomes. The aggregate evidence suggests the problem is not rare: replicating 67 IV papers from leading political-science journals, @lal2024much find that 2SLS estimates are systematically larger in magnitude than their OLS counterparts, and that the gap widens as the instrument weakens, a pattern more easily explained by exclusion or unconfoundedness failures than by a genuinely different complier effect. Measurement error is a competing explanation for the same pattern. A valid instrument also removes attenuation from a mismeasured regressor, so IV exceeds OLS whenever proxy quality is low enough, even when omitted variable bias pushes OLS up; across 1,040 comparable OLS and IV pairs in economics and finance, @pancost2026measuring estimate that measurement error shrinks the typical OLS coefficient by a factor of two to four (Section \@ref(sec-measuring-measurement-error)).

-   **Repeated use of instruments.** Common instruments such as weather, distance to a regulator, or sweeping policy changes can be invalidated by their widespread application across studies: an instrument that has been shown to predict many outcomes is one that almost certainly violates the exclusion restriction for at least some of them. The canonical illustration is @mellon2025rain, who reviews 289 social-science studies using weather as an instrument and catalogs *194 distinct variables* that prior work has linked to weather, each one a candidate backdoor channel for every other weather-IV study. Sensitivity analysis in that paper shows that the magnitude of many of these violations is enough to overturn the published result. The defensive moves are to argue for the exclusion in your specific setting rather than relying on the literature's collective use of the instrument, to use formal tests for invalid instruments (Hausman-like tests, overidentification tests, the Conley-Hansen-Rossi plausibly exogenous bounds [@conley2012plausibly]), and to run sensitivity analyses across the modest violations of exclusion that the most plausible alternative channels would imply.

-   **Heterogeneous treatment effects and the LATE.** The Local Average Treatment Effect estimated by IV applies only to *compliers*: units whose treatment status is shifted by the instrument. The complier subpopulation is rarely the one a policymaker has in mind, and it is *unobservable* to the analyst, so the estimate corresponds to a weighted average of unit-level effects with weights the analyst cannot directly inspect. When the treatment effect is constant across units, the LATE coincides with the ATE and the distinction does not matter; when effects are heterogeneous, the LATE can be substantively different from the ATE, and reporting the LATE without flagging the distinction misleads readers.

-   **Weak instruments.** Insufficient correlation between the instrument and the endogenous regressor produces unstable 2SLS estimates with confidence intervals that undercover the truth in finite samples. The standard test is the [first-stage F-statistic](#sec-first-stage-f-statistic), with thresholds discussed at length in the [weak-instruments section](#sec-weak-instruments-problem) later in this chapter; the standard remedies are weak-instrument-robust inference (Anderson-Rubin, CLR) or partial-identification approaches when robust inference is too imprecise to be useful.

-   **Invalid instruments more broadly.** Even when the first stage is strong and the instrument has not been used elsewhere, it can fail the exogeneity assumption for institution-specific reasons that the analyst missed. The best safeguard is a careful institutional argument paired with placebo and balance tests: an instrument that predicts pre-treatment outcomes or covariates that should be unaffected by it is an instrument that has not survived scrutiny.

-   **Interpretation mistakes.** Even when everything else is correct, the IV result identifies only the effect for the marginal units whose treatment status is shifted by the instrument. A policy that rolls out a treatment to a different subpopulation will not, in general, have the LATE-implied effect. Reporting the estimand explicitly, distinguishing it from the ATE and from the ATT, and discussing the share of compliers in the sample are the disciplines that keep the interpretation honest.

------------------------------------------------------------------------

## Econometric Foundations: Conditional Expectations, Projection, and Endogeneity {#sec-iv-foundations}

Before turning to the mechanics of instrumental variable estimation, it is worth establishing the conceptual scaffolding on which the entire method rests. Instrumental variables exist to solve a single problem: the parameter an economist wants to learn about is not, in general, the parameter that ordinary least squares recovers. Making that statement precise requires three ingredients, namely a clear definition of what it means for a parameter to be identified, a careful distinction between the conditional expectation function and the linear projection that least squares actually estimates, and a catalog of the reasons the two can diverge. Once those pieces are in place, the role of an instrument follows almost mechanically. This section develops that foundation, and in doing so turns the relevance and exogeneity conditions stated above into the moment and rank conditions that the rest of the chapter builds on. The exposition follows the framework in @angrist2009mostly and the moment based development of identification associated with @hansen1982large.

### Identification

A population parameter, written generically as $\Theta$, is some functional of the distribution $F$ of the observable data, say $\Theta = g(F)$ for $F$ in a class of admissible distributions $\mathcal{F}$. The parameter is said to be identified when it both exists and is unique for every $F \in \mathcal{F}$. Identification is a statement about the population, not about any particular sample. It asks whether, given perfect knowledge of the joint distribution of the observables, the parameter is pinned down at all. No amount of data can rescue a parameter that is not identified, and identification therefore logically precedes estimation.

Two examples make the idea concrete. The conditional mean $E(Y \mid X = x)$ is identified whenever $E|Y| < \infty$, because the distribution of the data determines it directly. The coefficients of a linear projection, introduced below, are identified as long as the second moment matrix $E(\mathbf{X}'\mathbf{X})$ is nonsingular. In both cases the parameter is written as a function of moments of the observable random variables, and the equality sign in $\Theta = g(F)$ carries the dual meaning of existence and uniqueness.

Consider the linear model $Y = \beta_0 + \beta_1 X + U$. Suppose we impose the identification assumption that the error has conditional mean zero, $E(U \mid X) = 0$, so that the conditional expectation is itself linear, $E(Y \mid X) = \beta_0 + \beta_1 X$. The intercept is then identified as $\beta_0 = E(Y \mid X = 0)$. The slope follows from the covariance,

$$
\text{Cov}(Y, X) = \text{Cov}(\beta_0, X) + \beta_1 \text{Var}(X) + \text{Cov}(U, X) = \beta_1 \text{Var}(X),
$$

so that $\beta_1 = \text{Cov}(Y, X) / \text{Var}(X)$ provided the additional condition $\text{Var}(X) \neq 0$ holds, that is, provided $X$ is not degenerate. Identification thus rests on two pieces: a stochastic restriction on the error and a support condition on the regressor. The first is the substantive assumption that may fail; the second is usually innocuous but still necessary.

It is useful to keep in mind a hierarchy of restrictions on the relationship between a regressor and an error term, ordered from weakest to strongest. The weakest is zero covariance, $\text{Cov}(X, U) = 0$, which is equivalent to $E(XU) = E(X)E(U)$ and is exactly what the linear projection imposes. Mean independence, $E(U \mid X) = E(U)$, is stronger because it implies $E(g(X) U) = E(g(X)) E(U)$ for any function $g$, not merely for $g$ linear. Full independence, $U \perp X$, is strongest of all and implies $E(g(X) h(U)) = E(g(X)) E(h(U))$ for arbitrary $g$ and $h$. The distinctions matter because different estimators and different interpretations require different rungs of this ladder, and much of the difficulty in applied work lies in arguing that a given rung is actually reached.

### The Conditional Expectation Function

Most economic questions are questions about a conditional expectation function, written compactly as

$$
E(Y \mid W, \mathbf{C}),
$$

where $Y$ is the outcome, $W$ is the variable of primary interest, and $\mathbf{C}$ is a vector of control variables, some of which may be unobserved. We focus on the conditional expectation rather than the full conditional distribution $F_{Y \mid W, \mathbf{C}}$ because the conditional mean is a single, tractable summary of the relationship that requires fewer assumptions to estimate credibly. Modeling the entire conditional distribution demands considerably more structure and tends to buy less internal validity in return, though conditional quantiles and other features of the distribution are sometimes of independent interest.

The conditional expectation function can be read in three quite different ways, and the reading determines which assumptions are required and what conclusions are licensed. Take the familiar wage equation,

$$
\ln(\text{wage}) = \beta_0 + \beta_1 \, \text{educ} + \beta_2 \, \text{exp} + \beta_3 \, \text{married} + U,
$$

where $U$ collects all unobserved factors affecting the wage offer. If we treat this as a structural or causal model, then the coefficients carry behavioral meaning and the equation should in principle be derivable from an underlying optimization problem; the cost is a heavy set of assumptions and restrictions needed to justify that derivation. If we treat it as a conditional expectation function, then the relevant worry is whether $E(U \mid \mathbf{X}) = 0$ actually holds, since unobserved factors lurking in $U$ may well be correlated with schooling or experience. If we treat it merely as a linear projection, then there is nothing to worry about at all, because the projection always exists, but the interpretation becomes purely descriptive rather than causal.

Specifying a conditional expectation also requires specifying the population of interest, since the same conditioning variables can describe very different populations. A poorly chosen population is one in which the variable of interest exhibits little or no variation, leaving nothing for the data to identify.

A model for the conditional expectation can be classified along several dimensions. A specification such as $E(Y \mid X_1, X_2) = \beta_0 + \beta_1 X_1 + \beta_2 X_2$ is linear in the variables, because it is a linear combination of $(1, X_1, X_2)$, and adding a term like $\beta_3 X_2^2$ or $\beta_3 X_1 X_2$ would violate linearity in variables while remaining linear in parameters. It is linear in the parameters because it is a linear combination of $(\beta_0, \beta_1, \beta_2)$, and a term like $X_1^{\gamma}$ would violate that. It is parametric because it involves a finite number of unknown parameters rather than an unknown function; replacing $\beta_2 X_2$ with an unknown $g(X_2)$ would make it nonparametric. A semiparametric model combines a finite dimensional parameter of interest with an infinite dimensional nuisance component. These are modeling choices rather than properties of the data: the very same equation $Y = \mathbf{X}\boldsymbol{\beta} + U$ can be approached as parametric, semiparametric, or nonparametric depending on what one is willing to assume.

### Linear Projection

Most of the examples above quietly imposed linearity on the conditional expectation function, an assumption that need not hold. The linear projection provides a way to obtain an estimable equation without that assumption, at the price of a weaker interpretation. Let $\mathbf{X} = (X_1, \dots, X_k)$ be a $1 \times k$ vector whose $k \times k$ variance matrix is positive definite. The linear projection of $Y$ on a constant and $\mathbf{X}$ then exists and is unique,

$$
L(Y \mid 1, \mathbf{X}) = \gamma_0 + \gamma_1 X_1 + \dots + \gamma_k X_k,
$$

with slope coefficients and intercept defined by

$$
\boldsymbol{\gamma} = [\text{Var}(\mathbf{X})]^{-1} \text{Cov}(\mathbf{X}, Y), \qquad \gamma_0 = E(Y) - E(\mathbf{X}) \boldsymbol{\gamma}.
$$

These objects are functions of population moments and are therefore identified and estimable. Equivalently, we may write $Y = \gamma_0 + \gamma_1 X_1 + \dots + \gamma_k X_k + U$, where the projection error satisfies, by construction, $E(U) = 0$ and $\text{Cov}(X_j, U) = 0$ for every $j$. It is essential to recognize what these properties do not say. Zero covariance does not imply that $U$ is independent of $\mathbf{X}$, nor even that it is mean independent. The projection error can depend on the regressors in arbitrarily rich ways so long as it is linearly uncorrelated with each of them.

The linear projection has several properties that explain why it is the natural object of least squares estimation. First, the projection coefficient is the minimum mean square linear predictor, since it solves $\min_{b_0, \mathbf{b}} E[(Y - b_0 - \mathbf{X}\mathbf{b})^2]$. Second, the conditional expectation function is the minimum mean square predictor among all functions, since it solves $\min_{g} E[(Y - g(\mathbf{X}))^2]$. Third, when the conditional expectation happens to be linear in $\mathbf{X}$, the projection coincides exactly with the conditional expectation. Fourth, and most usefully, even when the conditional expectation is not linear, the projection is the best linear approximation to it in the mean square sense.

The last claim deserves a short proof, because it is what justifies reporting a linear regression even when one does not believe the truth is linear. The best linear approximation to the conditional expectation solves $\min_{b_0, \mathbf{b}} E[(E(Y \mid \mathbf{X}) - b_0 - \mathbf{X}\mathbf{b})^2]$, whereas the projection solves $\min_{b_0, \mathbf{b}} E[(Y - b_0 - \mathbf{X}\mathbf{b})^2]$. For any $b_0$ and $\mathbf{b}$, add and subtract the conditional expectation inside the square,

$$
\begin{aligned}
E[(Y - b_0 - \mathbf{X}\mathbf{b})^2] &= E[(Y - E(Y \mid \mathbf{X}))^2] + E[(E(Y \mid \mathbf{X}) - b_0 - \mathbf{X}\mathbf{b})^2] \\
&\quad + 2 E[(Y - E(Y \mid \mathbf{X}))(E(Y \mid \mathbf{X}) - b_0 - \mathbf{X}\mathbf{b})].
\end{aligned}
$$

The cross term vanishes by the law of iterated expectations, since conditioning on $\mathbf{X}$ leaves $E(Y \mid \mathbf{X}) - b_0 - \mathbf{X}\mathbf{b}$ fixed while $E(Y - E(Y \mid \mathbf{X}) \mid \mathbf{X}) = 0$. Because the first term does not depend on the choice of $b_0$ and $\mathbf{b}$, the two minimization problems share the same argument minimizer,

$$
\arg\min_{b_0, \mathbf{b}} E[(Y - b_0 - \mathbf{X}\mathbf{b})^2] = \arg\min_{b_0, \mathbf{b}} E[(E(Y \mid \mathbf{X}) - b_0 - \mathbf{X}\mathbf{b})^2].
$$

The projection coefficient is therefore the best mean square linear approximation to the conditional expectation function, which is precisely why least squares remains informative as a descriptive device even when the causal model is nonlinear.

The decomposition is easy to see in a small simulation. The conditional expectation below is genuinely nonlinear in $x$, yet the population projection coefficient recovered by least squares matches the slope obtained by regressing the true conditional mean on $x$, confirming that the projection is approximating $E(Y \mid X)$ rather than $Y$ itself.


``` r
set.seed(123)
n <- 100000
x <- runif(n, -2, 2)
cef <- 1 + 0.8 * x + 0.5 * x^2          # nonlinear conditional expectation
y <- cef + rnorm(n)                     # outcome adds mean-zero noise

# projection of the outcome on (1, x)
coef_outcome <- coef(lm(y ~ x))["x"]
# projection of the conditional expectation on (1, x)
coef_cef <- coef(lm(cef ~ x))["x"]

round(c(projection_on_Y = coef_outcome,
        projection_on_CEF = coef_cef), 4)
#>   projection_on_Y.x projection_on_CEF.x 
#>              0.7979              0.8005
```

The two slopes agree up to sampling noise, illustrating that the linear projection of $Y$ is the best linear approximation to the conditional expectation function and not merely a summary of the raw outcome.

### Endogeneity in the Linear Model

Now suppose the object of interest is genuinely structural. Write the population model as linear in parameters,

$$
Y = \beta_0 + \beta_1 X_1 + \dots + \beta_k X_k + U = \mathbf{X}\boldsymbol{\beta} + U,
$$

where $\mathbf{X}$ stacks a constant with the regressors and the $\beta_j$ are the behavioral parameters we wish to estimate. Ordinary least squares is consistent for these parameters when the orthogonality condition $E(\mathbf{X}' U) = 0$ holds. A regressor $X_j$ is called endogenous precisely when this condition fails through $\text{Cov}(X_j, U) \neq 0$. When that happens, the structural coefficient $\beta_j$ cannot coincide with the linear projection coefficient, even though the latter always exists and is always estimable. This is the formal version of the warning that correlation, which the projection captures, is not the same as causation, which is what the structural coefficient is meant to represent.

There are three classic sources of endogeneity, each of which recurs throughout applied work and each of which motivates the instrumental variable solution. The first is omitted variables, where a determinant of the outcome that is correlated with an included regressor is left out of the equation, often because it is unobservable. The second is measurement error, where the analyst would like to study the effect of a true variable $X_k^{*}$ but observes only an imperfect proxy $X_k$, or would like to explain a true outcome $Y^{*}$ but observes only a noisy measure $Y$. The third is simultaneity, where outcome and regressor are jointly determined, as in a market where price depends on quantity demanded while quantity demanded depends on price; this case is central to general equilibrium and supply and demand systems and was the setting in which instrumental variables were first developed [@wright1928tariff].

The omitted variable case repays a careful look because it shows exactly how the structural parameter and the projection parameter separate. Suppose the true causal model is

$$
Y = \beta_0 + \beta_1 X + \gamma Q + V, \qquad E(V \mid X, Q) = 0,
$$

so that $\beta_1$ is the effect of $X$ on $Y$ holding the omitted variable $Q$ fixed. If $Q$ is dropped, the working error becomes $U = \gamma Q + V$, and the orthogonality of $X$ with $U$ reduces to

$$
\text{Cov}(X, U) = \gamma \, \text{Cov}(X, Q),
$$

which is nonzero whenever $X$ is correlated with $Q$ and $Q$ genuinely affects $Y$, that is, $\gamma \neq 0$. To see what least squares then estimates, project the omitted variable on the included regressor, $Q = \delta_0 + \delta_1 X + R$, with $\delta_1 = \text{Cov}(X, Q)/\text{Var}(X)$ and $\text{Cov}(X, R) = 0$ by construction. Substituting,

$$
Y = (\beta_0 + \gamma \delta_0) + (\beta_1 + \gamma \delta_1) X + (\gamma R + V),
$$

and the composite error $\gamma R + V$ now satisfies both projection conditions. Least squares is therefore consistent for the projection slope $\beta_1 + \gamma \delta_1$, so that

$$
\text{plim}\, \hat{\beta}_1 = \beta_1 + \gamma \frac{\text{Cov}(X, Q)}{\text{Var}(X)}.
$$

The inconsistency, $\text{plim}\, \hat{\beta}_1 - \beta_1 = \gamma \, \text{Cov}(X, Q)/\text{Var}(X)$, is the omitted variable bias, and its sign is the product of two pieces: the direction of the correlation between the included regressor and the omitted variable, and the direction of the omitted variable's effect on the outcome. Both must be nonzero and their signs jointly determine whether least squares overstates or understates the causal effect.

### Instrumental Variables and the Method of Moments

Return to the simplest endogenous model, $Y = \beta_0 + \beta_1 X + U$ with $\text{Cov}(X, U) \neq 0$. The identification problem is that the observed covariation between $X$ and $Y$ blends two distinct sources of variation,

$$
\text{Cov}(X, Y) = \beta_1 \text{Var}(X) + \text{Cov}(X, U),
$$

so that the projection slope $\text{Cov}(X, Y)/\text{Var}(X)$ equals $\beta_1$ plus a bias term $\text{Cov}(X, U)/\text{Var}(X)$ that does not vanish. Variation in $X$ that is correlated with $U$ contaminates the comparison, and no reweighting of the existing data can separate the two.

The instrumental variable solution is to bring in a new source of variation through an instrument $Z$ that satisfies two conditions. The relevance condition, $\text{Cov}(Z, X) \neq 0$, requires that the instrument actually move the endogenous regressor and is testable from the data. The exogeneity condition, or exclusion restriction, $\text{Cov}(Z, U) = 0$, requires that the instrument be uncorrelated with the structural error and is fundamentally a matter of judgment that cannot be verified directly. The canonical illustration is the use of quarter of birth as an instrument for years of schooling in studies of the returns to education [@angrist1991does], though later work questioning the strength of the instrument and documenting systematic differences in family background across birth seasons is a reminder that the relevance and exclusion conditions are never beyond challenge [@bound1995problems; @buckles2013season].

To see why a valid instrument solves the problem, project the endogenous regressor on the instrument, $X = \delta_0 + \theta Z + R$, splitting $X$ into an exogenous part driven by $Z$ and a residual part $R$ with $E(R) = 0$ and $\text{Cov}(Z, R) = 0$. The endogeneity of $X$ then lives entirely in the residual,

$$
\text{Cov}(X, U) = \theta \, \text{Cov}(Z, U) + \text{Cov}(R, U) = \text{Cov}(R, U),
$$

because the instrument is exogenous. Using only the $Z$ driven part of $X$ therefore strips out the contaminated variation and isolates the causal effect.

The argument generalizes cleanly to the multiple regressor case and connects directly to the method of moments. Write the model as $Y = \mathbf{X}\boldsymbol{\beta} + U$ with a single endogenous regressor $X_k$, so that $\text{Cov}(X_k, U) \neq 0$ while the remaining regressors are exogenous. It is worth stressing that there is no such thing as an OLS model as opposed to an IV model; least squares and instrumental variables are competing estimation strategies for the same underlying linear model. Given an external instrument $Z_k$ for $X_k$, build the instrument vector $\mathbf{Z} = (1, X_2, \dots, X_{k-1}, Z_k)$ alongside the regressor vector $\mathbf{X} = (1, X_2, \dots, X_{k-1}, X_k)$, both $1 \times k$, in which every exogenous regressor instruments for itself. Two assumptions then drive identification. Exogeneity becomes $E(\mathbf{Z}' U) = 0$. The rank condition, which replaces simple relevance in the vector setting, is $\text{rank}\,[E(\mathbf{Z}' \mathbf{X})] = k$, equivalently the requirement that $E(\mathbf{Z}' \mathbf{X})$ be invertible.

The exogeneity assumption is best understood as a moment condition. Substituting the model,

$$
E(\mathbf{Z}' U) = 0 \quad \Longleftrightarrow \quad E(\mathbf{Z}'(Y - \mathbf{X}\boldsymbol{\beta})) = 0,
$$

expresses the expectation of a known function of observables and unknown parameters as equal to zero. Moment conditions of exactly this form are the foundation of generalized method of moments estimation [@hansen1982large], and the overidentification tests associated with it descend from the early work on testing instrument validity in simultaneous systems [@sargan1958estimation]. The rank condition is the matrix counterpart of relevance combined with the absence of perfect multicollinearity. Concretely, assuming no perfect collinearity among $1, X_2, \dots, X_{k-1}$, the rank condition holds if and only if the coefficient $\theta$ on the instrument in the first stage projection

$$
L(X_k \mid 1, X_2, \dots, X_{k-1}, Z_k) = \delta_1 + \delta_2 X_2 + \dots + \delta_{k-1} X_{k-1} + \theta Z_k
$$

is nonzero. In words, after partialling out the other exogenous regressors, the instrument must still be correlated with the endogenous variable, and because this is a statement about a regression coefficient it is testable.

Under exogeneity and the rank condition the instrument identifies the structural parameter. Premultiply the model by $\mathbf{Z}'$ and take expectations,

$$
E(\mathbf{Z}' Y) = E(\mathbf{Z}' \mathbf{X}) \boldsymbol{\beta} + E(\mathbf{Z}' U) = E(\mathbf{Z}' \mathbf{X}) \boldsymbol{\beta},
$$

and invert the now nonsingular cross moment matrix to obtain

$$
\boldsymbol{\beta} = [E(\mathbf{Z}' \mathbf{X})]^{-1} E(\mathbf{Z}' Y).
$$

The sample analogue replaces population moments with their empirical counterparts, yielding the instrumental variable estimator

$$
\hat{\boldsymbol{\beta}}_{IV} = (\mathbf{Z}' \mathbf{X})^{-1} \mathbf{Z}' \mathbf{Y} = \boldsymbol{\beta} + (\mathbf{Z}' \mathbf{X})^{-1} \mathbf{Z}' \mathbf{U}.
$$

Consistency follows because the second term converges to zero in probability under exogeneity, while the rank condition guarantees that the inverse exists in large samples. The interpretation of the resulting estimand, the local average treatment effect that applies to the compliers whose treatment is shifted by the instrument, is developed in the [framework that follows](#sec-iv-framework) and in the foundational treatment of @imbens1994identification. A practical caution carries over from the structural setting: if any of the variables treated as controls are themselves endogenous, the resulting inconsistency contaminates every coefficient in $\hat{\boldsymbol{\beta}}_{IV}$, not merely the coefficient on the variable for which an instrument was sought.

The same logic can be visualized in a short simulation that contrasts the inconsistent least squares estimator with the consistent instrumental variable estimator when the regressor is endogenous and a valid instrument is available.


``` r
set.seed(456)
n <- 200000
z <- rnorm(n)                       # exogenous instrument
u <- rnorm(n)                       # structural error
x <- 0.7 * z + u + rnorm(n)         # x is correlated with u (endogenous)
beta_true <- 2
y <- 1 + beta_true * x + u          # u enters both x and y

ols <- coef(lm(y ~ x))["x"]                 # biased by Cov(x, u)
# IV via the ratio of covariances in the just-identified case
iv  <- cov(z, y) / cov(z, x)

round(c(true = beta_true, ols = ols, iv = iv), 4)
#>   true  ols.x     iv 
#> 2.0000 2.4010 1.9983
```

Least squares is pulled away from the true value of two by the correlation between $x$ and the error, whereas the instrumental variable estimator, formed here as the ratio $\text{Cov}(Z, Y)/\text{Cov}(Z, X)$ in the just identified case, recovers the structural parameter up to sampling noise. This is the payoff of the entire construction: by importing exogenous variation through a valid instrument, the method of moments identifies the structural coefficient that ordinary least squares cannot.

------------------------------------------------------------------------

## Framework for Instrumental Variables {#sec-iv-framework}

We consider a binary treatment framework where:

-   $D_i \sim Bernoulli(p)$ is a dummy treatment variable.

-   $(Y_{0i}, Y_{1i})$ are the potential outcomes under control and treatment.

-   The observed outcome is: $$ Y_i = Y_{0i} + (Y_{1i} - Y_{0i}) D_i. $$

-   We introduce an instrumental variable $Z_i$ satisfying: $$ Z_i \perp (Y_{0i}, Y_{1i}, D_{0i}, D_{1i}). $$

    -   This means $Z_i$ is independent of potential outcomes and potential treatment status.
    -   $Z_i$ must also be correlated with $D_i$ to satisfy the relevance condition.

### Constant-Treatment-Effect Model

Under the constant treatment effect assumption (i.e., the treatment effect is the same for all individuals),

$$
\begin{aligned}
Y_{0i} &= \alpha + \eta_i, \\
Y_{1i} - Y_{0i} &= \rho, \\
Y_i &= Y_{0i} + D_i (Y_{1i} - Y_{0i}) \\
    &= \alpha + \eta_i  + D_i \rho \\
    &= \alpha + \rho D_i + \eta_i.
\end{aligned}
$$

where:

-   $\eta_i$ captures individual-level heterogeneity.
-   $\rho$ is the constant treatment effect.

The problem with OLS estimation is that $D_i$ may be correlated with $\eta_i$, leading to endogeneity bias.

### Instrumental Variable Solution

A valid instrument $Z_i$ allows us to estimate the causal effect $\rho$ via:

$$
\begin{aligned}
\rho &= \frac{\text{Cov}(Y_i, Z_i)}{\text{Cov}(D_i, Z_i)} \\
     &= \frac{\text{Cov}(Y_i, Z_i) / V(Z_i) }{\text{Cov}(D_i, Z_i) / V(Z_i)} \\
     &= \frac{\text{Reduced form estimate}}{\text{First-stage estimate}} \\
     &= \frac{E[Y_i |Z_i = 1] - E[Y_i | Z_i = 0]}{E[D_i |Z_i = 1] - E[D_i | Z_i = 0 ]}.
\end{aligned}
$$

This ratio measures the treatment effect *only if* $Z_i$ is a valid instrument.

### Heterogeneous Treatment Effects and the LATE Framework

In a more general framework where treatment effects vary across individuals,

-   Define potential outcomes as: $$ Y_i(d,z) = \text{outcome for unit } i \text{ given } D_i = d, Z_i = z. $$

-   Define treatment status based on $Z_i$: $$ D_i = D_{0i} + Z_i (D_{1i} - D_{0i}). $$

    where:

    -   $D_{1i}$ is the treatment status when $Z_i = 1$.
    -   $D_{0i}$ is the treatment status when $Z_i = 0$.
    -   $D_{1i} - D_{0i}$ is the causal effect of $Z_i$ on $D_i$.

### Assumptions for LATE Identification

#### Independence (Instrument Randomization)

The instrument must be *as good as randomly assigned*:

$$ [\{Y_i(d,z); \forall d, z \}, D_{1i}, D_{0i} ] \perp Z_i. $$

This ensures that $Z_i$ is uncorrelated with potential outcomes and potential treatment status.

This assumption lets the first-stage equation be the average causal effect of $Z_i$ on $D_i$:

$$ \begin{aligned} E[D_i |Z_i = 1] - E[D_i | Z_i = 0] &= E[D_{1i} |Z_i = 1] - E[D_{0i} |Z_i = 0] \\ &= E[D_{1i} - D_{0i}] \end{aligned} $$

This assumption also is sufficient for a causal interpretation of the reduced form, where we see the effect of the instrument $Z_i$ on the outcome $Y_i$:

$$ E[Y_i |Z_i = 1 ] - E[Y_i|Z_i = 0] = E[Y_i (D_{1i}, Z_i = 1) - Y_i (D_{0i} , Z_i = 0)] $$

#### Exclusion Restriction

This is also known as the existence of the instrument assumption [@imbens1994identification]. The instrument should only affect $Y_i$ through $D_i$ (i.e., the treatment $D_i$ fully mediates the effect of $Z_i$ on $Y_i$):

$$ 
\begin{aligned}
Y_{1i} &= Y_i (1,1) = Y_i (1,0)\\
Y_{0i} &= Y_i (0,1) = Y_i (0,0)
\end{aligned}
$$

Under this assumption (and assume $Y_{1i}, Y_{0i}$ already satisfy the independence assumption), the observed outcome $Y_i$ can be rewritten as:

$$
\begin{aligned}
  Y_i &= Y_i (0, Z_i) + [Y_i (1 , Z_i) - Y_i (0, Z_i)] D_i \\
      &= Y_{0i} + (Y_{1i} - Y_{0i}) D_i.
  \end{aligned}
$$

This assumption lets us go from reduced-form causal effects to treatment effects [@angrist1995two].

#### Monotonicity (No Defiers)

We assume that $Z_i$ affects $D_i$ in a *monotonic* way:

$$ D_{1i} \geq D_{0i}, \quad \forall i. $$

-   This assumption lets us assume that there is a first stage, in which we examine the proportion of the population that $D_i$ is driven by $Z_i$. It implies that $Z_i$ only moves individuals *toward* treatment, but never away. This rules out "defiers" (i.e., individuals who would have taken the treatment when not assigned but refuse when assigned).
-   This assumption is used to solve the problem of the shifts between participation status back to non-participation status.
    -   Alternatively, one can solve the same problem by assuming constant (homogeneous) treatment effect [@imbens1994identification], but this is rather restrictive.

    -   A third solution is the assumption that there exists a value of the instrument, where the probability of participation conditional on that value is 0 [@heckman1990varieties; @angrist1991sources].

Under monotonicity,

$$
\begin{aligned}
  E[D_{1i} - D_{0i} ] = P[D_{1i} > D_{0i}].
  \end{aligned}
$$

### Local Average Treatment Effect Theorem

Given Independence, Exclusion, Monotonicity, and a non-zero first stage, we obtain the LATE result [@angrist2009mostly, 4.4.1]:

$$
\begin{aligned}
\frac{E[Y_i | Z_i = 1] - E[Y_i | Z_i = 0]}{E[D_i |Z_i = 1] - E[D_i |Z_i = 0]} = E[Y_{1i} - Y_{0i} | D_{1i} > D_{0i}].
\end{aligned}
$$

This states that the IV estimator recovers the causal effect *only for compliers*, units whose treatment status changes due to $Z_i$.

IV only identifies treatment effects for switchers (compliers); Table \@ref(tab:iv-compliance-types) defines the standard compliance types.

| Switcher Type | Compliance Type | Definition                                                        |
|--------------|--------------|-------------------------------------------|
| Switchers     | Compliers       | $D_{1i} > D_{0i}$ (take treatment if $Z_i = 1$, not if $Z_i = 0$) |
| Non-switchers | Always-Takers   | $D_{1i} = D_{0i} = 1$ (always take treatment)                     |
| Non-switchers | Never-Takers    | $D_{1i} = D_{0i} = 0$ (never take treatment)                      |

Table: (\#tab:iv-compliance-types) Compliance types in IV: switchers (compliers) versus non-switchers (always- and never-takers).

-   IV estimates nothing for always-takers and never-takers since their treatment status is unaffected by $Z_i$ (Similar to the fixed-effects models).

### IV in Randomized Trials (Noncompliance)

-   In randomized trials, if compliance is imperfect (i.e., compliance is voluntary), where individuals in the treatment group will not always take the treatment (e.g., selection bias), intention-to-treat (ITT) estimates are valid but contaminated by noncompliance.
-   IV estimation using [random assignment](#sec-the-gold-standard-randomized-controlled-trials) ($Z_i$) as an instrument for actual treatment received ($D_i$) recovers the LATE.

$$
\begin{aligned}
&\frac{E[Y_i \mid Z_i = 1] - E[Y_i \mid Z_i = 0]}{E[D_i \mid Z_i = 1] - E[D_i \mid Z_i = 0]} \;=\; \frac{\text{Intent-to-Treat Effect}}{\text{Compliance Rate}} \\
&\qquad \;=\; E[Y_{1i} - Y_{0i} \mid \text{compliers}].
\end{aligned}
$$

The Wald-form denominator is the *difference* in treatment uptake between the two instrument arms, which equals the share of compliers under monotonicity. Some treatments of the formula write only $E[D_i \mid Z_i = 1]$ in the denominator; that simplification is correct only under one-sided non-compliance (no always-takers), in which case $E[D_i \mid Z_i = 0] = 0$. In that one-sided case every treated unit is a complier, so the LATE also equals the [Average Treatment Effect on the Treated](#sec-notation-quasi-experimental).

#### Common Pitfall: ITT Divided by the Wrong Complier Share

A common applied mistake is to compute "LATE = ITT / complier share" with the complier share replaced by $\Pr(D = 1 \mid Z = 1)$, i.e. the takeup rate in the treated assignment arm. That is correct only when $\Pr(D = 1 \mid Z = 0) \approx 0$, meaning no always-takers and no treatment uptake in the control assignment group. In general,

$$
\begin{aligned}
\Pr(D = 1 \mid Z = 1) &= \Pr(\text{always-taker}) + \Pr(\text{complier}), \\
\Pr(D = 1 \mid Z = 0) &= \Pr(\text{always-taker}),
\end{aligned}
$$

so the correct denominator is the first-stage *difference* $\Pr(D = 1 \mid Z = 1) - \Pr(D = 1 \mid Z = 0)$. The following simulation makes the mistake visible: a data-generating process with always-takers, compliers, and never-takers, where the treatment effect is non-zero only for compliers.


``` r
set.seed(12345)

simulate_binary_iv <- function(N = 20000,
                               p_complier = 0.40,
                               p_always   = 0.10,
                               tau_c      = 2.0,
                               sigma      = 1.0) {
    types <- sample(
        c("C", "A", "N"),
        size    = N,
        replace = TRUE,
        prob    = c(p_complier, p_always, 1 - p_complier - p_always)
    )
    Z  <- rbinom(N, 1, 0.5)
    D0 <- ifelse(types == "A", 1, 0)
    D1 <- ifelse(types %in% c("A", "C"), 1, 0)
    D  <- ifelse(Z == 1, D1, D0)
    U  <- rnorm(N)
    Y0 <- 1.0 + 1.5 * U + rnorm(N, sd = sigma)
    tau <- ifelse(types == "C", tau_c, 0.0)
    Y1  <- Y0 + tau
    Y   <- ifelse(D == 1, Y1, Y0)
    data.frame(Y, D, Z, type = types)
}

wald_late <- function(df) {
    ITT_Y <- mean(df$Y[df$Z == 1]) - mean(df$Y[df$Z == 0])
    FS    <- mean(df$D[df$Z == 1]) - mean(df$D[df$Z == 0])
    list(ITT_Y = ITT_Y, FS = FS, LATE = ITT_Y / FS)
}

df1 <- simulate_binary_iv()
w1  <- wald_late(df1)

# 2SLS with intercept only
stage1     <- lm(D ~ Z, data = df1)
df1$Dhat   <- fitted(stage1)
beta_2sls  <- coef(lm(Y ~ Dhat, data = df1))[["Dhat"]]

# Wrong "complier share" = Pr(D = 1 | Z = 1)
takeup_assigned <- mean(df1$D[df1$Z == 1])
late_wrong      <- w1$ITT_Y / takeup_assigned

data.frame(
    quantity = c(
        "ITT_Y",
        "First stage = E[D|Z=1] - E[D|Z=0]",
        "Wald LATE = ITT_Y / First stage",
        "2SLS coefficient",
        "Wrong denominator Pr(D = 1 | Z = 1)",
        "ITT_Y / Pr(D = 1 | Z = 1) (not LATE)"
    ),
    value = c(w1$ITT_Y, w1$FS, w1$LATE, beta_2sls,
              takeup_assigned, late_wrong)
)
#>                               quantity     value
#> 1                                ITT_Y 0.7734676
#> 2    First stage = E[D|Z=1] - E[D|Z=0] 0.4010699
#> 3      Wald LATE = ITT_Y / First stage 1.9285108
#> 4                     2SLS coefficient 1.9285108
#> 5  Wrong denominator Pr(D = 1 | Z = 1) 0.4984815
#> 6 ITT_Y / Pr(D = 1 | Z = 1) (not LATE) 1.5516476
```

The Wald ratio equals the 2SLS coefficient because the design is exactly identified with no controls. The wrong denominator divides by always-takers $+$ compliers, so it produces a smaller-magnitude estimate that is *not* a LATE.

#### Pitfall: Controls and the Residualized Wald

The second common reason a hand-computed ratio disagrees with 2SLS output is that the IV regression includes controls or fixed effects while the manual ITT and first stage are computed as raw mean differences. With controls $X$, 2SLS coincides with the *residualized* Wald,

$$
\hat\beta_{2SLS} = \frac{\widehat{\mathrm{Cov}}(\tilde Z, \tilde Y)}{\widehat{\mathrm{Cov}}(\tilde Z, \tilde D)},
$$

where tildes denote residuals after partialling out the constant and $X$. The clean way to match 2SLS by hand is to take the ratio of the $Z$ coefficient from $\mathrm{lm}(Y \sim Z + X)$ to the $Z$ coefficient from $\mathrm{lm}(D \sim Z + X)$. The simulation below confirms this:


``` r
simulate_with_covariate <- function(N = 30000,
                                    p_complier = 0.35,
                                    p_always   = 0.15,
                                    tau_c      = 2.0,
                                    sigma      = 1.0,
                                    z_strength = 0.8) {
    types <- sample(
        c("C", "A", "N"),
        size    = N,
        replace = TRUE,
        prob    = c(p_complier, p_always, 1 - p_complier - p_always)
    )
    X  <- rnorm(N)
    pZ <- 1 / (1 + exp(-z_strength * X))    # Z correlated with X
    Z  <- rbinom(N, 1, pZ)
    D0 <- ifelse(types == "A", 1, 0)
    D1 <- ifelse(types %in% c("A", "C"), 1, 0)
    D  <- ifelse(Z == 1, D1, D0)
    U  <- rnorm(N)
    Y0 <- 1.0 + 1.0 * X + 1.3 * U + rnorm(N, sd = sigma)
    tau <- ifelse(types == "C", tau_c, 0.0)
    Y   <- ifelse(D == 1, Y0 + tau, Y0)
    data.frame(Y, D, Z, X)
}

df2 <- simulate_with_covariate()
w2  <- wald_late(df2)               # naive Wald, ignores X

fs2 <- lm(D ~ Z + X, data = df2)
df2$Dhat   <- fitted(fs2)
beta_2sls_X <- coef(lm(Y ~ Dhat + X, data = df2))[["Dhat"]]

# Residualized Wald
residualize <- function(v, Xmat) {
    fit <- lm.fit(x = Xmat, y = v)
    v - Xmat %*% fit$coefficients
}
Xmat <- cbind(1, df2$X)
Ztil <- as.numeric(residualize(df2$Z, Xmat))
Ytil <- as.numeric(residualize(df2$Y, Xmat))
Dtil <- as.numeric(residualize(df2$D, Xmat))
beta_resid_wald <- mean(Ztil * Ytil) / mean(Ztil * Dtil)

data.frame(
    estimator = c(
        "Naive Wald using group means (no X)",
        "2SLS with X in both stages",
        "Residualized Wald after partialling out X"
    ),
    value = c(w2$LATE, beta_2sls_X, beta_resid_wald)
)
#>                                   estimator    value
#> 1       Naive Wald using group means (no X) 3.929947
#> 2                2SLS with X in both stages 1.908661
#> 3 Residualized Wald after partialling out X 1.908661
```

The naive Wald is biased because $Z$ is correlated with $X$. The 2SLS and the residualized Wald agree numerically.

#### Debugging Checklist When a Manual Ratio Disagrees With 2SLS

1. Confirm the denominator is the first-stage *difference*, not the takeup rate in the treated arm.
2. Confirm both numerator and denominator are computed from the *same* specification: if 2SLS includes controls, fixed effects, or weights, the manual reduced-form and first-stage regressions must also include them. The ratio of the $Z$ coefficients from $\mathrm{lm}(Y \sim Z + X)$ and $\mathrm{lm}(D \sim Z + X)$ matches 2SLS exactly.
3. Confirm the analysis sample is identical across steps. Differential missingness silently changes the sample.
4. Confirm the design is exactly identified. With multiple instruments, 2SLS is not the simple Wald ratio; the manual ratio must use the matrix-form reduced-form and first-stage coefficients.

#### Standard Errors and the One-Term Rule

The delta-method variance of $\hat\beta = \hat\pi / \hat\gamma$ is

$$
\mathrm{Var}(\hat\beta) \approx \frac{1}{\hat\gamma^2} \mathrm{Var}(\hat\pi)
+ \frac{\hat\pi^2}{\hat\gamma^4} \mathrm{Var}(\hat\gamma)
- 2 \frac{\hat\pi}{\hat\gamma^3} \mathrm{Cov}(\hat\pi, \hat\gamma).
$$

The widely-cited shortcut $\mathrm{SE}(\hat\beta) \approx \mathrm{SE}(\hat\pi) / |\hat\gamma|$ drops the second and third terms. It is reasonable when the first stage is precisely estimated and well away from zero. It can be misleading when instruments are weak; with weak instruments, use [weak-instrument-robust inference](#sec-weak-instruments-problem) instead.

------------------------------------------------------------------------

## Estimation {#sec-estimation}

### Two-Stage Least Squares Estimation {#sec-two-stage-least-squares-estimation}

Two-Stage Least Squares (2SLS) is the most widely used IV estimator. It's a special case of [IV-GMM]. Consider the structural equation:

$$
Y_i = X_i \beta + \varepsilon_i,
$$

where $X_i$ is endogenous. We introduce an instrument $Z_i$ satisfying:

1.  Relevance: $Z_i$ is correlated with $X_i$.
2.  Exogeneity: $Z_i$ is uncorrelated with $\varepsilon_i$.

2SLS Steps

1.  First-Stage Regression: Predict $X_i$ using the instrument: $$
    X_i = \pi_0 + \pi_1 Z_i + v_i.
    $$

    -   Obtain fitted values $\hat{X}_i = \hat{\pi}_0 + \hat{\pi}_1 Z_i$.

2.  Second-Stage Regression: Use $\hat{X}_i$ in place of $X_i$: $$
    Y_i = \beta_0 + \beta_1 \hat{X}_i + \varepsilon_i.
    $$

    -   The estimated $\hat{\beta}_1$ is our IV estimator.

The variables below are invented to show the syntax. The second instrument is even built from the outcome, so it is not a valid instrument and the estimates have no causal meaning.


``` r
library(fixest)
base = iris
names(base) = c("y", "x1", "x_endo_1", "x_inst_1", "fe")
set.seed(2)
base$x_inst_2 = 0.2 * base$y + 0.2 * base$x_endo_1 + rnorm(150, sd = 0.5)
base$x_endo_2 = 0.2 * base$y - 0.2 * base$x_inst_1 + rnorm(150, sd = 0.5)

# IV Estimation
est_iv = feols(y ~ x1 | x_endo_1 + x_endo_2 ~ x_inst_1 + x_inst_2, base)
summary(est_iv)
#> TSLS estimation - Dep. Var.: y
#>                   Endo.    : x_endo_1, x_endo_2
#>                   Instr.   : x_inst_1, x_inst_2
#> Second stage: Dep. Var.: y
#> Observations: 150
#> Standard-errors: IID 
#>              Estimate Std. Error  t value   Pr(>|t|)    
#> (Intercept)  1.831380   0.411435  4.45121 1.6844e-05 ***
#> fit_x_endo_1 0.444982   0.022086 20.14744  < 2.2e-16 ***
#> fit_x_endo_2 0.639916   0.307376  2.08186 3.9100e-02 *  
#> x1           0.565095   0.084715  6.67051 4.9180e-10 ***
#> ---
#> Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
#> RMSE: 0.398842   Adj. R2: 0.725033
#> F-test (1st stage), x_endo_1: stat = 903.1628, p < 2.2e-16 , on 2 and 146 DoF.
#> F-test (1st stage), x_endo_2: stat =   3.2583, p = 0.041268, on 2 and 146 DoF.
#>                   Wu-Hausman: stat =   6.7918, p = 0.001518, on 2 and 144 DoF.
```

Diagnostic Tests

To assess model fit and instrument strength:


``` r
fitstat(est_iv, type = c("n", "f", "ivf", "ivf1", "ivf2", "ivwald", "cd"))
#>                 Observations: 150
#>                       F-test: stat = 131.9612, p < 2.2e-16 , on 3 and 146 DoF.
#> F-test (1st stage), x_endo_1: stat = 903.1628, p < 2.2e-16 , on 2 and 146 DoF.
#> F-test (1st stage), x_endo_2: stat =   3.2583, p = 0.041268, on 2 and 146 DoF.
#>           F-test (2nd stage): stat = 194.1967, p < 2.2e-16 , on 2 and 146 DoF.
#> Wald (1st stage), x_endo_1  : stat = 903.1628, p < 2.2e-16 , on 2 and 146 DoF, VCOV: IID.
#> Wald (1st stage), x_endo_2  : stat =   3.2583, p = 0.041268, on 2 and 146 DoF, VCOV: IID.
#>                 Cragg-Donald: 3.11162
```

To set default printing


``` r
# always add second-stage Wald test
setFixest_print(fitstat = ~ . + ivwald2)
est_iv
```

To see results from different stages


``` r
# first-stage
summary(est_iv, stage = 1)

# second-stage
summary(est_iv, stage = 2)

# both stages
etable(summary(est_iv, stage = 1:2), fitstat = ~ . + ivfall + ivwaldall.p)
etable(summary(est_iv, stage = 2:1), fitstat = ~ . + ivfall + ivwaldall.p)
# .p means p-value, not statistic
# `all` means IV only
```

### IV-GMM

The Generalized Method of Moments (GMM) provides a flexible estimation framework that generalizes the Instrumental Variables (IV) approach, including [2SLS](#sec-two-stage-least-squares-estimation) as a special case. The key idea behind GMM is to use moment conditions derived from economic models to estimate parameters efficiently, even in the presence of endogeneity.

Consider the standard linear regression model:

$$
Y = X\beta + u, \quad u \sim (0, \Omega)
$$

where:

-   $Y$ is an $N \times 1$ vector of the dependent variable.
-   $X$ is an $N \times k$ matrix of endogenous regressors.
-   $\beta$ is a $k \times 1$ vector of coefficients.
-   $u$ is an $N \times 1$ vector of error terms.
-   $\Omega$ is the variance-covariance matrix of $u$.

To address endogeneity in $X$, we introduce an $N \times l$ matrix of instruments, $Z$, where $l \geq k$. The moment conditions are then given by:

$$
E[Z_i' u_i] = E[Z_i' (Y_i - X_i \beta)] = 0.
$$

In practice, these expectations are replaced by their sample analogs. The empirical moment conditions are given by:

$$
\bar{g}(\beta) = \frac{1}{N} \sum_{i=1}^{N} Z_i' (Y_i - X_i \beta) = \frac{1}{N} Z' (Y - X\beta).
$$

GMM estimates $\beta$ by minimizing a quadratic function of these sample moments.

------------------------------------------------------------------------

#### IV and GMM Estimators

1.  Exactly Identified Case ($l = k$)

When the number of instruments equals the number of endogenous regressors ($l = k$), the moment conditions uniquely determine $\beta$. In this case, the IV estimator is:

$$
\hat{\beta}_{IV} = (Z'X)^{-1}Z'Y.
$$

This is equivalent to the classical 2SLS estimator.

2.  Overidentified Case ($l > k$)

When there are more instruments than endogenous variables ($l > k$), the system has more moment conditions than parameters. In this case, we project $X$ onto the instrument space:

$$
\hat{X} = Z(Z'Z)^{-1} Z' X = P_Z X.
$$

The 2SLS estimator is then given by:

$$
\begin{aligned}
\hat{\beta}_{2SLS} &= (\hat{X}'X)^{-1} \hat{X}' Y \\
&= (X'P_Z X)^{-1} X' P_Z Y.
\end{aligned}
$$

However, 2SLS does not optimally weight the instruments when $l > k$. The IV-GMM approach resolves this issue.

------------------------------------------------------------------------

#### IV-GMM Estimation

The GMM estimator is obtained by minimizing the objective function:

$$
J (\hat{\beta}_{GMM} ) = N \bar{g}(\hat{\beta}_{GMM})' W \bar{g} (\hat{\beta}_{GMM}),
$$

where $W$ is an $l \times l$ symmetric weighting matrix.

For the IV-GMM estimator, solving the first-order conditions yields:

$$
\hat{\beta}_{GMM} = (X'ZWZ' X)^{-1} X'ZWZ'Y.
$$

For any weighting matrix $W$, this is a consistent estimator. The optimal choice of $W$ is $S^{-1}$, where $S$ is the covariance matrix of the moment conditions:

$$
S = \lim_{N \to \infty} N^{-1} E[Z' u u' Z] = \lim_{N \to \infty} N^{-1} E[Z' \Omega Z].
$$

A feasible estimator replaces $S$ with its sample estimate from the 2SLS residuals:

$$
\hat{\beta}_{FEGMM} = (X'Z \hat{S}^{-1} Z' X)^{-1} X'Z \hat{S}^{-1} Z'Y.
$$

When $\Omega$ satisfies standard assumptions:

1.  Errors are independently and identically distributed.
2.  $\Omega = \sigma_u^2 I_N$, so that $S = \sigma_u^2 \, E[Z_i' Z_i]$.
3.  The optimal weighting matrix is proportional to $(Z'Z/N)^{-1}$.

Then, the IV-GMM estimator simplifies to the standard IV (or 2SLS) estimator.

------------------------------------------------------------------------

Comparison of 2SLS and IV-GMM is summarized in Table \@ref(tab:iv-2sls-vs-gmm).

| Feature                 | 2SLS                                   | IV-GMM                               |
|------------------|----------------------------|--------------------------|
| Instrument usage        | Uses all available instruments         | Uses all available instruments       |
| Weighting               | Weights moments by $(Z'Z)^{-1}$        | Weights moments by $\hat{S}^{-1}$    |
| Efficiency              | Efficient only under homoskedasticity  | Efficient when $W = S^{-1}$          |
| Overidentification test | Sargan test (homoskedastic errors)     | Hansen's $J$-test (robust)           |

Table: (\#tab:iv-2sls-vs-gmm) 2SLS versus IV-GMM along instrument usage, weighting, efficiency, and overidentification testing.

Key Takeaways:

-   Use IV-GMM whenever overidentification is a concern (i.e., $l > k$).
-   2SLS is the special case of IV-GMM with weighting matrix proportional to $(Z'Z)^{-1}$, which is optimal under homoskedastic errors.
-   IV-GMM improves efficiency by optimally weighting the moment conditions.


``` r
# Standard approach: x1 is an exogenous control, x_endo_1 is endogenous,
# and x_inst_1 and x_inst_2 are the excluded instruments

library(gmm)
gmm_model <- gmm(y ~ x1 + x_endo_1, ~ x1 + x_inst_1 + x_inst_2,
                 data = base, vcov = "iid")
summary(gmm_model)
#> 
#> Call:
#> gmm(g = y ~ x1 + x_endo_1, x = ~x1 + x_inst_1 + x_inst_2, vcov = "iid", 
#>     data = base)
#> 
#> 
#> Method:  twoStep 
#> 
#> Coefficients:
#>              Estimate     Std. Error   t value      Pr(>|t|)   
#> (Intercept)   2.4051e+00   2.5019e-01   9.6133e+00   7.0271e-22
#> x1            5.6566e-01   6.9376e-02   8.1536e+00   3.5327e-16
#> x_endo_1      4.5471e-01   1.7678e-02   2.5722e+01  6.5665e-146
#> 
#> J-Test: degrees of freedom is 1 
#>                 J-test    P-value 
#> Test E(g)=0:    6.462603  0.011017
#> 
#> Initial values of the coefficients
#> (Intercept)          x1    x_endo_1 
#>   2.4051095   0.5656630   0.4547109
```

------------------------------------------------------------------------

#### Overidentification Test: Hansen's $J$-Statistic

A key advantage of IV-GMM is that it allows testing of instrument validity through the Hansen $J$-test. (Its close relative, the GMM distance or C-statistic, is the difference between two $J$ statistics and tests a subset of the instruments.) The test statistic is:

$$
J = N \bar{g}(\hat{\beta}_{GMM})' \hat{S}^{-1} \bar{g} (\hat{\beta}_{GMM}),
$$

which follows a $\chi^2$ distribution with degrees of freedom equal to the number of overidentifying restrictions ($l - k$). A significant $J$-statistic suggests that the instruments may not be valid. In the output above the test rejects ($J = 6.46$, $p = 0.011$), as it should, because `x_inst_2` was built from the outcome.

------------------------------------------------------------------------

#### Cluster-Robust Standard Errors

In empirical applications, errors often exhibit heteroskedasticity or intra-group correlation (clustering), violating the assumption of independently and identically distributed errors. Standard IV-GMM estimators remain consistent but may not be efficient if clustering is ignored.

To address this, we adjust the GMM weighting matrix by incorporating cluster-robust variance estimation. Specifically, the covariance matrix of the moment conditions $S$ is estimated as:

$$
\hat{S} = \frac{1}{N} \sum_{c=1}^{C} \left( \sum_{i \in c} Z_i' u_i \right) \left( \sum_{i \in c} Z_i' u_i \right)',
$$

where:

-   $C$ is the number of clusters,

-   $i \in c$ represents observations belonging to cluster $c$,

-   $u_i$ is the residual for observation $i$,

-   $Z_i$ is the vector of instruments.

Using this robust weighting matrix, we compute a clustered GMM estimator that remains consistent and improves inference when clustering is present.

------------------------------------------------------------------------


``` r
# Load required packages
library(gmm)
library(dplyr)
library(MASS)  # For generalized inverse if needed

# General IV-GMM function with clustering
gmmcl <- function(formula, instruments, data, cluster_var, lambda = 1e-6) {
  
  # Ensure cluster_var exists in data
  if (!(cluster_var %in% colnames(data))) {
    stop("Error: Cluster variable not found in data.")
  }
  
  # Step 1: Initial GMM estimation (identity weighting matrix)
  initial_gmm <- gmm(formula, instruments, data = data, vcov = "TrueFixed", 
                      weightsMatrix = diag(ncol(model.matrix(instruments, data))))
  
  # Compute residuals (gmm objects have no residuals() method)
  X <- model.matrix(formula, data)
  y <- model.response(model.frame(formula, data))
  u_hat <- drop(y - X %*% coef(initial_gmm))
  
  # Matrix of instruments
  Z <- model.matrix(instruments, data)
  
  # Ensure clusters are treated as a factor
  data[[cluster_var]] <- as.factor(data[[cluster_var]])
  
  # Compute clustered weighting matrix
  cluster_groups <- split(seq_along(u_hat), data[[cluster_var]])
  
  # Remove empty clusters (if any)
  cluster_groups <- cluster_groups[lengths(cluster_groups) > 0]
  
  # Initialize cluster-based covariance matrix
  S_cluster <- matrix(0, ncol(Z), ncol(Z))  # Zero matrix
  
  # Compute clustered weight matrix
  for (indices in cluster_groups) {
    if (length(indices) > 0) {  # Ensure valid clusters
      u_cluster <- matrix(u_hat[indices], ncol = 1)  # Convert to column matrix
      Z_cluster <- Z[indices, , drop = FALSE]        # Keep matrix form
      S_cluster <- S_cluster + t(Z_cluster) %*% (u_cluster %*% t(u_cluster)) %*% Z_cluster
    }
  }
  
  # Normalize by sample size
  S_cluster <- S_cluster / nrow(data)
  
  # Ensure S_cluster is invertible
  S_cluster <- S_cluster + lambda * diag(ncol(S_cluster))  # Regularization

  # Compute inverse or generalized inverse if needed
  if (qr(S_cluster)$rank < ncol(S_cluster)) {
    S_cluster_inv <- ginv(S_cluster)  # Use generalized inverse (MASS package)
  } else {
    S_cluster_inv <- solve(S_cluster)
  }

  # Step 2: GMM estimation using clustered weighting matrix
  final_gmm <- gmm(formula, instruments, data = data, vcov = "TrueFixed", 
                    weightsMatrix = S_cluster_inv)
  
  return(final_gmm)
}

# Example: Simulated Data for IV-GMM with Clustering
set.seed(123)
n <- 200   # Total observations
C <- 50    # Number of clusters
cluster <- rep(1:C, each = n / C)  # Cluster variable

# Instruments and errors both share a cluster component
z1 <- rnorm(C)[cluster] + rnorm(n)
z2 <- rnorm(C)[cluster] + rnorm(n)
v  <- rnorm(C)[cluster] + rnorm(n)  # First-stage error
u  <- 0.5 * v + rnorm(n)            # Structural error, correlated with v

data <- data.frame(cluster, z1, z2, x1 = z1 + z2 + v)  # x1 is endogenous
data$y1 <- data$x1 + u                                 # True effect is 1

# Run standard IV-GMM (robust to heteroskedasticity, ignores clustering)
gmm_results_standard <- gmm(y1 ~ x1, ~ z1 + z2, data = data, vcov = "MDS")

# Run IV-GMM with clustering
gmm_results_clustered <- gmmcl(y1 ~ x1, ~ z1 + z2, data = data, cluster_var = "cluster")

# Display results for comparison
summary(gmm_results_standard)
#> 
#> Call:
#> gmm(g = y1 ~ x1, x = ~z1 + z2, vcov = "MDS", data = data)
#> 
#> 
#> Method:  twoStep 
#> 
#> Kernel:  Quadratic Spectral
#> 
#> Coefficients:
#>              Estimate     Std. Error   t value      Pr(>|t|)   
#> (Intercept)   7.8133e-02   8.2219e-02   9.5029e-01   3.4196e-01
#> x1            9.6139e-01   4.4993e-02   2.1367e+01  2.6838e-101
#> 
#> J-Test: degrees of freedom is 1 
#>                 J-test   P-value
#> Test E(g)=0:    0.44277  0.50579
#> 
#> Initial values of the coefficients
#> (Intercept)          x1 
#>  0.07080746  0.96216698
summary(gmm_results_clustered)
#> 
#> Call:
#> gmm(g = formula, x = instruments, vcov = "TrueFixed", weightsMatrix = S_cluster_inv, 
#>     data = data)
#> 
#> 
#> Method:  One step GMM with fixed W 
#> 
#> Kernel:  Quadratic Spectral
#> 
#> Coefficients:
#>              Estimate    Std. Error  t value     Pr(>|t|)  
#> (Intercept)  8.5111e-02  9.4540e-02  9.0027e-01  3.6798e-01
#> x1           9.6359e-01  4.8960e-02  1.9681e+01  3.1300e-86
#> 
#> J-Test: degrees of freedom is 1 
#>                 J-test   P-value
#> Test E(g)=0:    0.49364  0.48231
```

Both estimates of the slope are close to the true value of 1 (0.961 and 0.964), and neither $J$-test rejects. The standard error of the slope rises from 0.045 to 0.049 once clustering is taken into account, because the instruments and the errors both share a cluster component.

------------------------------------------------------------------------

### Limited Information Maximum Likelihood

LIML is an alternative to 2SLS that performs better when instruments are weak.

LIML is a $k$-class estimator with $k = \kappa_{LIML}$, the smallest root $\kappa$ of $$
\det\left(W'M_1W - \kappa\, W'M_ZW\right) = 0, \qquad W = (Y, D),
$$ where $M_1$ partials out the included exogenous regressors and $M_Z$ partials out all exogenous variables, instruments included.

### Fuller and Bias-Reduced IV

Fuller adjusts LIML for bias reduction. LIML uses $k = \kappa_{LIML}$, the smallest root above, and Fuller's version uses $k = \kappa_{LIML} - b/(n - L)$, where $L$ is the number of instruments including exogenous regressors, and $b = 1$ is the usual choice because it makes the estimator approximately unbiased and gives it finite moments. Neither `AER::ivreg` nor `ivreg::ivreg` has a Fuller option, but the `ivmodel` package does.


``` r
iv_fit <- ivmodel::ivmodel(Y = base$y, D = base$x_endo_1, Z = base$x_inst_1)
fuller_model <- ivmodel::Fuller(iv_fit, b = 1)
fuller_model[c("k", "point.est", "std.err", "ci")]
#> $k
#> [1] 0.9932432
#> 
#> $point.est
#>       Estimate
#> [1,] 0.3985532
#> 
#> $std.err
#>      Std. Error
#> [1,] 0.01963466
#> 
#> $ci
#>          2.5 %    97.5 %
#> [1,] 0.3597527 0.4373537
```

------------------------------------------------------------------------

### Jackknife IV

JIVE reduces small-sample bias by leaving each observation out when estimating first-stage fitted values:

$$
\begin{aligned}
\hat{X}_i^{(-i)} &= Z_i (Z_{-i}'Z_{-i})^{-1} Z_{-i}'X_{-i}. \\
\hat{\beta}_{JIVE} &= (\hat{X}^{(-i)'}X)^{-1}\hat{X}^{(-i)'} Y
\end{aligned}
$$

Neither `AER::ivreg` nor `ivreg::ivreg` implements JIVE, but the leave-one-out fitted values have a closed form through the first-stage leverages $h_i$: $\hat{X}_i^{(-i)} = (\hat{X}_i - h_i X_i)/(1 - h_i)$. Using them as the instrument gives the JIVE1 estimator of @angrist1999jackknife.


``` r
# Leave-one-out first-stage fitted values via the leverages
Z_mat  <- model.matrix(~ x_inst_1, data = base)
fs_fit <- lm.fit(Z_mat, base$x_endo_1)
lev    <- rowSums((Z_mat %*% solve(crossprod(Z_mat))) * Z_mat)
base_jive <- base
base_jive$x_endo_1_loo <- (fs_fit$fitted.values - lev * base$x_endo_1) / (1 - lev)

# JIVE1: the leave-one-out fitted value is the instrument
jive_model <- ivreg::ivreg(y ~ x_endo_1 | x_endo_1_loo, data = base_jive)
summary(jive_model)
#> 
#> Call:
#> ivreg::ivreg(formula = y ~ x_endo_1 | x_endo_1_loo, data = base_jive)
#> 
#> Residuals:
#>      Min       1Q   Median       3Q      Max 
#> -1.23888 -0.30242 -0.02065  0.27743  1.00432 
#> 
#> Coefficients:
#>             Estimate Std. Error t value Pr(>|t|)    
#> (Intercept)  4.34647    0.08104   53.63   <2e-16 ***
#> x_endo_1     0.39831    0.01966   20.26   <2e-16 ***
#> 
#> Diagnostic tests:
#>                  df1 df2 statistic p-value    
#> Weak instruments   1 148  1825.323  <2e-16 ***
#> Wu-Hausman         1 147     3.968  0.0482 *  
#> Sargan             0  NA        NA      NA    
#> ---
#> Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
#> 
#> Residual standard error: 0.4075 on 148 degrees of freedom
#> Multiple R-Squared: 0.7594,	Adjusted R-squared: 0.7578 
#> Wald test: 410.3 on 1 and 148 DF,  p-value: < 2.2e-16
```

------------------------------------------------------------------------

### Control Function Approach {#sec-control-function-approach}

The Control Function (CF) approach, also known as two-stage residual inclusion (2SRI), is a method used to address endogeneity in regression models. This approach is particularly suited for models with nonadditive errors, such as discrete choice models or cases where both the endogenous variable and the outcome are binary.

The control function approach is particularly useful in:

-   Binary outcome and binary endogenous variable models:
    -   In rare events, the second stage typically uses a logistic model [@tchetgen2014note].
    -   In non-rare events, a risk ratio regression is often more appropriate.
    -   The residual-plug-in control function above assumes a continuous endogenous regressor; when the endogenous regressor itself is binary, the two-step correction and the recursive bivariate probit alternative are covered separately in [Binary Endogenous Regressors](#sec-binary-endogenous-regressors).
-   Marketing applications:
    -   Used in consumer choice models to account for endogeneity in demand estimation [@petrin2010control].

The general model setup is:

$$
Y = g(X) + U  
$$

$$
X = \pi(Z) + V  
$$

with the key assumptions:

1.  Conditional mean independence:\
    $$E(U |Z,V) = E(U|V)$$\
    This implies that once we control for $V$, the instrumental variable $Z$ does not directly affect $U$.

2.  First-stage error:\
    $$E(V|Z) = 0$$\
    This makes $\pi(Z) = E(X|Z)$, so that $V$ is recovered as the first-stage residual. Relevance is the separate requirement that $\pi(Z)$ varies with $Z$.

Under the control function approach, the expectation of $Y$ conditional on $(Z,V)$ can be rewritten as:

$$
E(Y|Z,V) = g(X) + E(U|Z,V) = g(X) + E(U|V) = g(X) + h(V).
$$

Here, $h(V)$ is the control function that captures endogeneity through the first-stage residuals.

#### Implementation

Rather than replacing the endogenous variable $X_i$ with its predicted value $\hat{X}_i$, the CF approach explicitly incorporates the residuals from the first-stage regression:

Stage 1: Estimate First-Stage Residuals

Estimate the endogenous variable using its instrumental variables:

$$
X_i = Z_i \pi + v_i.
$$

Obtain the residuals:

$$
\hat{v}_i = X_i - Z_i \hat{\pi}.
$$

Stage 2: Include Residuals in Outcome Equation

Regress the outcome variable on $X_i$ and the first-stage residuals:

$$
Y_i = X_i \beta + \gamma \hat{v}_i + \varepsilon_i.
$$

If endogeneity is present, $\gamma \neq 0$; otherwise, the endogenous regressor $X$ would be exogenous.

#### Comparison to Two-Stage Least Squares

The control function method differs from [2SLS](#sec-two-stage-least-squares-estimation) depending on whether the model is linear or nonlinear:

1.  Linear Endogenous Variables:
    -   When both $X$ and $Y$ are continuous, the CF approach is equivalent to 2SLS.
2.  Nonlinear Endogenous Variables:
    -   If the first stage is nonlinear (e.g., a probit for a binary treatment), CF differs from 2SLS and often performs better. With a linear first stage and an outcome that is linear in $X$, the two stay identical, even when $X$ depends nonlinearly on the unobservables.
3.  Nonlinear Structural Function:
    -   In models where $g(X)$ is nonlinear, whether in the endogenous regressor (a quadratic) or in the parameters (logit/probit models), CF is typically superior to 2SLS because it explicitly models endogeneity via the control function $h(V)$. The price is the conditional mean assumption above, where 2SLS needs only that $Z$ is uncorrelated with $U$ [@wooldridge2015control].


``` r
library(fixest)
library(tidyverse)
library(modelsummary)

# Set the seed for reproducibility
set.seed(123)
n = 1000
# Generate the exogenous variable from a normal distribution
exogenous <- rnorm(n, mean = 5, sd = 1)

# Generate the omitted variable, independent of the exogenous variable (the instrument)
omitted <- rnorm(n, mean = 2, sd = 1)

# Generate the endogenous variable as a function of the omitted variable and the exogenous variable
endogenous <- 5 * omitted + 2 * exogenous + rnorm(n, mean = 0, sd = 1)

# nonlinear endogenous variable
endogenous_nonlinear <- 5 * omitted^2 + 2 * exogenous + rnorm(n, mean = 0, sd = 1)

unrelated <- rexp(n, rate = 1)

# Generate the response variable as a function of the endogenous variable and the omitted variable
response <- 4 +  3 * endogenous + 6 * omitted + rnorm(n, mean = 0, sd = 1)

response_nonlinear <- 4 +  3 * endogenous_nonlinear + 6 * omitted + rnorm(n, mean = 0, sd = 1)

response_nonlinear_para <- 4 +  3 * endogenous ^ 2 + 6 * omitted + rnorm(n, mean = 0, sd = 1)


# Combine the variables into a data frame
my_data <-
    data.frame(
        exogenous,
        omitted,
        endogenous,
        endogenous_nonlinear,
        response,
        unrelated,
        response_nonlinear,
        response_nonlinear_para
    )

# View the first few rows of the data frame
# head(my_data)

wo_omitted <- feols(response ~ endogenous + sw0(unrelated), data = my_data)
w_omitted  <- feols(response ~ endogenous + omitted + unrelated, data = my_data)


# ivreg::ivreg(response ~ endogenous + unrelated | exogenous, data = my_data)
iv <- feols(response ~ 1 + sw0(unrelated) | endogenous ~ exogenous, data = my_data)

etable(
    wo_omitted,
    w_omitted,
    iv, 
    digits = 2
    # vcov = list("each", "iid", "hetero")
)
#>                   wo_omitted.1   wo_omitted.2     w_omitted
#> Dependent Var.:       response       response      response
#>                                                            
#> Constant        -3.5*** (0.30) -3.4*** (0.31) 4.3*** (0.16)
#> endogenous       4.0*** (0.01)  4.0*** (0.01) 3.0*** (0.01)
#> unrelated                        -0.09 (0.08)  -0.02 (0.03)
#> omitted                                       6.1*** (0.08)
#> _______________ ______________ ______________ _____________
#> S.E. type                  IID            IID           IID
#> Observations             1,000          1,000         1,000
#> R2                     0.98740        0.98741       0.99807
#> Adj. R2                0.98738        0.98739       0.99807
#> 
#>                          iv.1          iv.2
#> Dependent Var.:      response      response
#>                                            
#> Constant        12.3*** (1.4) 12.2*** (1.4)
#> endogenous      3.2*** (0.07) 3.2*** (0.07)
#> unrelated                       0.17 (0.17)
#> omitted                                    
#> _______________ _____________ _____________
#> S.E. type                 IID           IID
#> Observations            1,000         1,000
#> R2                    0.11382       0.11578
#> Adj. R2               0.11293       0.11401
#> ---
#> Signif. codes: 0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
```

Linear in parameter and linear in endogenous variable. Table \@ref(tab:iv-2sls-linear-manual) reports the manual two-stage and control-function estimates side by side for the linear case. The coefficients on the endogenous regressor are identical. The standard errors are not, and neither is right: the manual second stage computes its residuals from the fitted value rather than from the actual regressor, and the control-function regression treats the estimated residual as data. Use `ivreg` or `feols` for 2SLS standard errors, and for the control function bootstrap both stages, as in Table \@ref(tab:iv-2sls-nonlinear-params).


``` r
# manual
# 2SLS
first_stage = lm(endogenous ~ exogenous, data = my_data)
new_data = cbind(my_data, new_endogenous = predict(first_stage, my_data))
second_stage = lm(response ~ new_endogenous, data = new_data)
summary(second_stage)
#> 
#> Call:
#> lm(formula = response ~ new_endogenous, data = new_data)
#> 
#> Residuals:
#>     Min      1Q  Median      3Q     Max 
#> -69.796 -14.796   0.385  14.589  73.060 
#> 
#> Coefficients:
#>                Estimate Std. Error t value Pr(>|t|)    
#> (Intercept)     12.3208     5.7479   2.144   0.0323 *  
#> new_endogenous   3.1953     0.2822  11.322   <2e-16 ***
#> ---
#> Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
#> 
#> Residual standard error: 21.42 on 998 degrees of freedom
#> Multiple R-squared:  0.1138,	Adjusted R-squared:  0.1129 
#> F-statistic: 128.2 on 1 and 998 DF,  p-value: < 2.2e-16

new_data_cf = cbind(my_data, residual = resid(first_stage))
second_stage_cf = lm(response ~ endogenous + residual, data = new_data_cf)
summary(second_stage_cf)
#> 
#> Call:
#> lm(formula = response ~ endogenous + residual, data = new_data_cf)
#> 
#> Residuals:
#>     Min      1Q  Median      3Q     Max 
#> -4.4101 -1.0593  0.0256  1.0739  5.2433 
#> 
#> Coefficients:
#>             Estimate Std. Error t value Pr(>|t|)    
#> (Intercept) 12.32079    0.40190   30.66   <2e-16 ***
#> endogenous   3.19534    0.01973  161.93   <2e-16 ***
#> residual     0.95068    0.02177   43.66   <2e-16 ***
#> ---
#> Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
#> 
#> Residual standard error: 1.498 on 997 degrees of freedom
#> Multiple R-squared:  0.9957,	Adjusted R-squared:  0.9957 
#> F-statistic: 1.147e+05 on 2 and 997 DF,  p-value: < 2.2e-16

modelsummary(
  list(second_stage, second_stage_cf),
  output = "kableExtra",
  title = paste(
    "Manual two-stage least squares and the control-function estimator on the",
    "linear structural equation. The coefficients agree, as they must when the",
    "outcome is linear in the endogenous regressor."
  )
)
```

<table class="table" style="width: auto !important; margin-left: auto; margin-right: auto;">
<caption>(\#tab:iv-2sls-linear-manual)Manual two-stage least squares and the control-function estimator on the linear structural equation. The coefficients agree, as they must when the outcome is linear in the endogenous regressor.</caption>
 <thead>
  <tr>
   <th style="text-align:left;">   </th>
   <th style="text-align:center;"> &amp;nbsp;(1) </th>
   <th style="text-align:center;"> &amp;nbsp;&amp;nbsp;(2) </th>
  </tr>
 </thead>
<tbody>
  <tr>
   <td style="text-align:left;"> (Intercept) </td>
   <td style="text-align:center;"> 12.321 </td>
   <td style="text-align:center;"> 12.321 </td>
  </tr>
  <tr>
   <td style="text-align:left;">  </td>
   <td style="text-align:center;"> (5.748) </td>
   <td style="text-align:center;"> (0.402) </td>
  </tr>
  <tr>
   <td style="text-align:left;"> new_endogenous </td>
   <td style="text-align:center;"> 3.195 </td>
   <td style="text-align:center;">  </td>
  </tr>
  <tr>
   <td style="text-align:left;">  </td>
   <td style="text-align:center;"> (0.282) </td>
   <td style="text-align:center;">  </td>
  </tr>
  <tr>
   <td style="text-align:left;"> endogenous </td>
   <td style="text-align:center;">  </td>
   <td style="text-align:center;"> 3.195 </td>
  </tr>
  <tr>
   <td style="text-align:left;">  </td>
   <td style="text-align:center;">  </td>
   <td style="text-align:center;"> (0.020) </td>
  </tr>
  <tr>
   <td style="text-align:left;"> residual </td>
   <td style="text-align:center;">  </td>
   <td style="text-align:center;"> 0.951 </td>
  </tr>
  <tr>
   <td style="text-align:left;box-shadow: 0px 1.5px">  </td>
   <td style="text-align:center;box-shadow: 0px 1.5px">  </td>
   <td style="text-align:center;box-shadow: 0px 1.5px"> (0.022) </td>
  </tr>
  <tr>
   <td style="text-align:left;"> Num.Obs. </td>
   <td style="text-align:center;"> 1000 </td>
   <td style="text-align:center;"> 1000 </td>
  </tr>
  <tr>
   <td style="text-align:left;"> R2 </td>
   <td style="text-align:center;"> 0.114 </td>
   <td style="text-align:center;"> 0.996 </td>
  </tr>
  <tr>
   <td style="text-align:left;"> R2 Adj. </td>
   <td style="text-align:center;"> 0.113 </td>
   <td style="text-align:center;"> 0.996 </td>
  </tr>
  <tr>
   <td style="text-align:left;"> AIC </td>
   <td style="text-align:center;"> 8970.4 </td>
   <td style="text-align:center;"> 3650.6 </td>
  </tr>
  <tr>
   <td style="text-align:left;"> BIC </td>
   <td style="text-align:center;"> 8985.1 </td>
   <td style="text-align:center;"> 3670.2 </td>
  </tr>
  <tr>
   <td style="text-align:left;"> Log.Lik. </td>
   <td style="text-align:center;"> −4482.183 </td>
   <td style="text-align:center;"> −1821.279 </td>
  </tr>
  <tr>
   <td style="text-align:left;"> F </td>
   <td style="text-align:center;"> 128.184 </td>
   <td style="text-align:center;"> 114681.018 </td>
  </tr>
  <tr>
   <td style="text-align:left;"> RMSE </td>
   <td style="text-align:center;"> 21.40 </td>
   <td style="text-align:center;"> 1.50 </td>
  </tr>
</tbody>
</table>



Nonlinear endogenous variable. Here the endogenous regressor is a nonlinear function of the omitted variable (it loads on $U^2$), but the outcome is still linear in it. Table \@ref(tab:iv-2sls-nonlinear-endo) shows that the manual two-stage and control-function coefficients still coincide. The equivalence is a property of two linear stages, not of the data-generating process, so CF parts ways with 2SLS only when the first stage is nonlinear, as with a probit for a binary treatment (see [Binary Endogenous Regressors](#sec-binary-endogenous-regressors)), or when the structural function is nonlinear in the endogenous regressor, the next case. Because most of the variation in the endogenous regressor now comes from $U^2$ rather than from $Z$, the instrument is much weaker than in the linear case, and the shared estimate is correspondingly noisy.


``` r
# 2SLS
first_stage = lm(endogenous_nonlinear ~ exogenous, data = my_data)

new_data = cbind(my_data, new_endogenous_nonlinear = predict(first_stage, my_data))
second_stage = lm(response_nonlinear ~ new_endogenous_nonlinear, data = new_data)
summary(second_stage)
#> 
#> Call:
#> lm(formula = response_nonlinear ~ new_endogenous_nonlinear, data = new_data)
#> 
#> Residuals:
#>     Min      1Q  Median      3Q     Max 
#> -101.67  -53.56  -15.09   38.84  376.28 
#> 
#> Coefficients:
#>                          Estimate Std. Error t value Pr(>|t|)    
#> (Intercept)               11.4211    21.3643   0.535    0.593    
#> new_endogenous_nonlinear   3.1340     0.5906   5.306 1.38e-07 ***
#> ---
#> Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
#> 
#> Residual standard error: 70.8 on 998 degrees of freedom
#> Multiple R-squared:  0.02744,	Adjusted R-squared:  0.02647 
#> F-statistic: 28.16 on 1 and 998 DF,  p-value: 1.378e-07

new_data_cf = cbind(my_data, residual = resid(first_stage))
second_stage_cf = lm(response_nonlinear ~ endogenous_nonlinear + residual, data = new_data_cf)
summary(second_stage_cf)
#> 
#> Call:
#> lm(formula = response_nonlinear ~ endogenous_nonlinear + residual, 
#>     data = new_data_cf)
#> 
#> Residuals:
#>      Min       1Q   Median       3Q      Max 
#> -13.2822  -0.6884   0.4374   1.3964   4.1004 
#> 
#> Coefficients:
#>                      Estimate Std. Error t value Pr(>|t|)    
#> (Intercept)          11.42110    0.66794  17.099  < 2e-16 ***
#> endogenous_nonlinear  3.13404    0.01847 169.726  < 2e-16 ***
#> residual              0.12619    0.01875   6.732 2.82e-11 ***
#> ---
#> Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
#> 
#> Residual standard error: 2.213 on 997 degrees of freedom
#> Multiple R-squared:  0.9991,	Adjusted R-squared:  0.999 
#> F-statistic: 5.244e+05 on 2 and 997 DF,  p-value: < 2.2e-16

modelsummary(
  list(second_stage, second_stage_cf),
  output = "kableExtra",
  title = paste(
    "Manual two-stage least squares and the control-function estimator when the",
    "endogenous regressor is a nonlinear function of the omitted variable but",
    "enters the outcome linearly. The coefficients still coincide, because both",
    "stages remain linear."
  )
)
```

<table class="table" style="width: auto !important; margin-left: auto; margin-right: auto;">
<caption>(\#tab:iv-2sls-nonlinear-endo)Manual two-stage least squares and the control-function estimator when the endogenous regressor is a nonlinear function of the omitted variable but enters the outcome linearly. The coefficients still coincide, because both stages remain linear.</caption>
 <thead>
  <tr>
   <th style="text-align:left;">   </th>
   <th style="text-align:center;"> &amp;nbsp;(1) </th>
   <th style="text-align:center;"> &amp;nbsp;&amp;nbsp;(2) </th>
  </tr>
 </thead>
<tbody>
  <tr>
   <td style="text-align:left;"> (Intercept) </td>
   <td style="text-align:center;"> 11.421 </td>
   <td style="text-align:center;"> 11.421 </td>
  </tr>
  <tr>
   <td style="text-align:left;">  </td>
   <td style="text-align:center;"> (21.364) </td>
   <td style="text-align:center;"> (0.668) </td>
  </tr>
  <tr>
   <td style="text-align:left;"> new_endogenous_nonlinear </td>
   <td style="text-align:center;"> 3.134 </td>
   <td style="text-align:center;">  </td>
  </tr>
  <tr>
   <td style="text-align:left;">  </td>
   <td style="text-align:center;"> (0.591) </td>
   <td style="text-align:center;">  </td>
  </tr>
  <tr>
   <td style="text-align:left;"> endogenous_nonlinear </td>
   <td style="text-align:center;">  </td>
   <td style="text-align:center;"> 3.134 </td>
  </tr>
  <tr>
   <td style="text-align:left;">  </td>
   <td style="text-align:center;">  </td>
   <td style="text-align:center;"> (0.018) </td>
  </tr>
  <tr>
   <td style="text-align:left;"> residual </td>
   <td style="text-align:center;">  </td>
   <td style="text-align:center;"> 0.126 </td>
  </tr>
  <tr>
   <td style="text-align:left;box-shadow: 0px 1.5px">  </td>
   <td style="text-align:center;box-shadow: 0px 1.5px">  </td>
   <td style="text-align:center;box-shadow: 0px 1.5px"> (0.019) </td>
  </tr>
  <tr>
   <td style="text-align:left;"> Num.Obs. </td>
   <td style="text-align:center;"> 1000 </td>
   <td style="text-align:center;"> 1000 </td>
  </tr>
  <tr>
   <td style="text-align:left;"> R2 </td>
   <td style="text-align:center;"> 0.027 </td>
   <td style="text-align:center;"> 0.999 </td>
  </tr>
  <tr>
   <td style="text-align:left;"> R2 Adj. </td>
   <td style="text-align:center;"> 0.026 </td>
   <td style="text-align:center;"> 0.999 </td>
  </tr>
  <tr>
   <td style="text-align:left;"> AIC </td>
   <td style="text-align:center;"> 11361.5 </td>
   <td style="text-align:center;"> 4432.0 </td>
  </tr>
  <tr>
   <td style="text-align:left;"> BIC </td>
   <td style="text-align:center;"> 11376.3 </td>
   <td style="text-align:center;"> 4451.6 </td>
  </tr>
  <tr>
   <td style="text-align:left;"> Log.Lik. </td>
   <td style="text-align:center;"> −5677.773 </td>
   <td style="text-align:center;"> −2211.992 </td>
  </tr>
  <tr>
   <td style="text-align:left;"> F </td>
   <td style="text-align:center;"> 28.158 </td>
   <td style="text-align:center;"> 524414.808 </td>
  </tr>
  <tr>
   <td style="text-align:left;"> RMSE </td>
   <td style="text-align:center;"> 70.73 </td>
   <td style="text-align:center;"> 2.21 </td>
  </tr>
</tbody>
</table>



Nonlinear structural function. Now the outcome depends on the square of the endogenous regressor, $Y = 4 + 3X^2 + 6U + \varepsilon$, with $X$ generated as in the linear case. The equation is still linear in the parameters, so every estimator below is a least squares fit, but $g(X)$ is nonlinear and the estimators no longer coincide. Table \@ref(tab:iv-2sls-nonlinear-params) compares four of them, all aimed at the coefficient on $X^2$, whose true value is 3:

-   OLS of $Y$ on $X^2$, which ignores the endogeneity.
-   The plug-in regression: square the first-stage fitted value and regress $Y$ on $\hat{X}^2$. Pushing a fitted value through a nonlinear function in the second stage is the forbidden regression [@angrist2009mostly].
-   2SLS that treats $X^2$, the regressor that actually enters the structural equation, as the endogenous variable and instruments it with $Z$.
-   The control function: regress $Y$ on $X^2$ and the residual $\hat{v}$ from the first-stage regression of $X$ on $Z$.

Because the plug-in and control-function regressions contain estimated regressors, their least squares standard errors are invalid, so the table reports bootstrap standard errors for every column, re-estimating the first stage in each resample.


``` r
fit_nonlinear_g = function(d) {
  # The first stage is for endogenous itself; its square enters the outcome
  first_stage = lm(endogenous ~ exogenous, data = d)
  d$new_endogenous = predict(first_stage, d)
  d$residual = resid(first_stage)
  list(
    "OLS" = lm(response_nonlinear_para ~ I(endogenous^2), data = d),
    # plug-in: square the first-stage fitted value
    "Plug-in" = lm(response_nonlinear_para ~ I(new_endogenous^2), data = d),
    # 2SLS: instrument endogenous^2 itself with exogenous
    "2SLS" = ivreg::ivreg(response_nonlinear_para ~ I(endogenous^2) | exogenous,
                          data = d),
    # control function: keep endogenous^2 and add the first-stage residual
    "Control function" = lm(response_nonlinear_para ~ I(endogenous^2) + residual,
                            data = d)
  )
}
models = fit_nonlinear_g(my_data)

# Bootstrap both stages together, since two of the regressors are estimated
set.seed(2026)
boot_coefs = replicate(
  500,
  lapply(fit_nonlinear_g(my_data[sample.int(nrow(my_data), replace = TRUE), ]), coef),
  simplify = FALSE
)
boot_vcov = lapply(names(models), function(m)
  cov(do.call(rbind, lapply(boot_coefs, `[[`, m))))

modelsummary(
  models,
  vcov = boot_vcov,
  coef_map = c(
    "I(endogenous^2)" = "endogenous^2",
    "I(new_endogenous^2)" = "endogenous^2",
    "residual" = "first-stage residual"
  ),
  gof_map = "nobs",
  fmt = 4,
  output = "kableExtra",
  title = paste(
    "Four estimators of the coefficient on the squared endogenous regressor",
    "(true value 3) when the structural function is nonlinear in the endogenous",
    "regressor. OLS is biased and the plug-in estimate is noisy; 2SLS on the",
    "squared regressor and the control function are both consistent, the",
    "control function more precise."
  ),
  notes = paste(
    "Bootstrap standard errors in parentheses (500 resamples, first stage",
    "re-estimated in each)."
  )
)
```

<table style="NAborder-bottom: 0; width: auto !important; margin-left: auto; margin-right: auto;" class="table">
<caption>(\#tab:iv-2sls-nonlinear-params)Four estimators of the coefficient on the squared endogenous regressor (true value 3) when the structural function is nonlinear in the endogenous regressor. OLS is biased and the plug-in estimate is noisy; 2SLS on the squared regressor and the control function are both consistent, the control function more precise.</caption>
 <thead>
  <tr>
   <th style="text-align:left;">   </th>
   <th style="text-align:center;"> OLS </th>
   <th style="text-align:center;"> Plug-in </th>
   <th style="text-align:center;"> &amp;nbsp;2SLS </th>
   <th style="text-align:center;"> Control function </th>
  </tr>
 </thead>
<tbody>
  <tr>
   <td style="text-align:left;"> endogenous^2 </td>
   <td style="text-align:center;"> 3.0233 </td>
   <td style="text-align:center;"> 3.0140 </td>
   <td style="text-align:center;"> 3.0048 </td>
   <td style="text-align:center;"> 3.0039 </td>
  </tr>
  <tr>
   <td style="text-align:left;">  </td>
   <td style="text-align:center;"> (0.0005) </td>
   <td style="text-align:center;"> (0.0641) </td>
   <td style="text-align:center;"> (0.0017) </td>
   <td style="text-align:center;"> (0.0014) </td>
  </tr>
  <tr>
   <td style="text-align:left;"> first-stage residual </td>
   <td style="text-align:center;">  </td>
   <td style="text-align:center;">  </td>
   <td style="text-align:center;">  </td>
   <td style="text-align:center;"> 0.9964 </td>
  </tr>
  <tr>
   <td style="text-align:left;box-shadow: 0px 1.5px">  </td>
   <td style="text-align:center;box-shadow: 0px 1.5px">  </td>
   <td style="text-align:center;box-shadow: 0px 1.5px">  </td>
   <td style="text-align:center;box-shadow: 0px 1.5px">  </td>
   <td style="text-align:center;box-shadow: 0px 1.5px"> (0.0597) </td>
  </tr>
  <tr>
   <td style="text-align:left;"> Num.Obs. </td>
   <td style="text-align:center;"> 1000 </td>
   <td style="text-align:center;"> 1000 </td>
   <td style="text-align:center;"> 1000 </td>
   <td style="text-align:center;"> 1000 </td>
  </tr>
</tbody>
<tfoot><tr><td style="padding: 0; " colspan="100%">
<sup></sup> Bootstrap standard errors in parentheses (500 resamples, first stage re-estimated in each).</td></tr></tfoot>
</table>



OLS is biased upward. The plug-in estimate lands near 3, but only because of a feature of this design. Write the first stage as $X = \pi(Z) + V$, so that $X^2 = \pi(Z)^2 + 2\pi(Z)V + V^2$. The cross term is uncorrelated with $\pi(Z)^2$ because $E(V|Z) = 0$, and $V^2$ is uncorrelated with it only because the first-stage error is homoskedastic and independent of $Z$, which lets its mean fall into the intercept. A heteroskedastic or misspecified first stage breaks this, and even here the leftover terms make the plug-in estimate the noisiest in the table by a wide margin. 2SLS and the control function are both consistent. The control function is the more precise of the two because it also uses the variation in $X^2$ that comes from $\hat{v}^2$ and $Z\hat{v}$, which is legitimate only because $E(U|Z,V)$ is linear in $V$ (as it is here, by joint normality). 2SLS uses only the variation that $Z$ predicts and needs nothing beyond $Z$ being uncorrelated with $U$ [@wooldridge2015control]. The coefficient on the residual is far from zero, and its $t$-test is the control-function test of exogeneity.

#### Control Functions in Hazard Models: An IV Hazard of Loan Default {#sec-cf-iv-hazard}

Duration outcomes are where the control function earns its keep. A hazard model is nonlinear in the index, so plugging first-stage fitted values into the hazard (the "forbidden regression") does not deliver a consistent estimate, and 2SLS has no direct analogue. @palmer2026ivhazard develops a control function methodology for hazard models that is robust to endogenous or mismeasured regressors, gives conditions under which the estimator is consistent and asymptotically normal, and uses it to ask why the foreclosure rate tripled across the 2003 to 2007 cohorts of subprime mortgages. Was it loose credit, meaning worse borrowers and riskier loan terms in later cohorts, or the collapse in house prices that later cohorts happened to face early in their lives, before they had built any equity? Instrumenting local house price changes with, among other instruments, historical variation in the cyclicality of local house prices, the paper attributes much of the rise in defaults across cohorts to falling house prices rather than to weaker lending standards, although the standards mattered too. By its estimate, a 10 percent fall in prices raises subprime default by about half.

##### The model

The data are loan-month panels: a 1 percent random sample of first-lien subprime mortgages in private-label securities originated from 2003 to 2007, followed monthly through April 2013, which gives over a million loan-months across several hundred core-based statistical areas (CBSAs). Default is the first month a loan enters foreclosure or becomes real-estate owned, provided it never pays off in full. The model is a proportional hazard with time-varying covariates estimated in grouped time [@prentice1978regression]. If loan $i$ has survived to age $t$, the probability that it defaults in month $t$ is

$$
h_{it} = 1 - \exp\left\{-\exp\left(\psi_t + \gamma_{c(i)} + W_i'\theta + \alpha_{g(i)} + \mu \, \Delta p_{g(i)t}\right)\right\},
$$

which is a binary regression with a complementary log-log link estimated by quasi-maximum likelihood. A dummy for every loan age makes the baseline hazard $\psi_t$ nonparametric, $\gamma_c$ are cohort effects, $W_i$ are origination characteristics (credit score, debt-to-income, combined loan-to-value, documentation, occupancy, interest rate, and product features such as adjustable rates, interest-only periods, balloons, and second liens), $\alpha_g$ are CBSA fixed effects, and $\Delta p_{gt}$ is the 12-month change in the log of the CBSA's repeat-sales price index in the calendar month in which loan $i$ is $t$ months old. Prepayment is a competing risk, treated as censoring of the default hazard. That is valid when the unobserved components of the two hazards are independent, and the paper checks it with a mixed proportional hazard that adds a normal frailty.

The cohort effects carry the substantive question. Without covariates, $\hat\gamma_c$ measures how much worse each cohort performed than 2003 at the same loan age. As origination characteristics and prices are added, $\hat\gamma_c$ shrinks to the part of cohort performance neither explains, which is the closest the data come to latent cohort quality. Whether that residual is large decides whether the cohort pattern is evidence about lending standards.

The price coefficient is where identification is at risk, for two reasons. First, prices are an equilibrium outcome. A local credit expansion can raise prices on the way up and then, by lowering the quality of the marginal borrower, raise defaults and depress prices on the way down, and defaults themselves push prices down through forced sales and foreclosure externalities. Second, a CBSA index is a noisy measure of the value of any one house, so $\Delta p$ is mismeasured. A third problem is specific to hazards. Even an omitted factor that is independent of $X$ in the population becomes correlated with $X$ among survivors, because loans with risky observables that are still alive at age $t$ are disproportionately loans with low unobserved risk. Random effects can handle independent heterogeneity, but correlated omitted factors need instruments.

##### The instrument and the control function

Cities whose house prices swung hard in the 1980s also swung hard in the 2000s. @palmer2026ivhazard summarizes this persistence by $\sigma_g$, the standard deviation of monthly changes in CBSA $g$'s price index from 1980 to 1995, a period that predates the subprime expansion. Each calendar month gets its own loading on $\sigma_g$, so the first stage is

$$
\Delta p_{igt} = \sum_s \pi_s \, \sigma_g \, \mathbb{1}\{s = t_0(i) + t\} + Z_{2,igt}'\delta + v_{igt},
$$

where $t_0(i)$ is the origination month and $Z_2$ holds every control in the hazard (age dummies, cohort effects, origination characteristics, CBSA fixed effects), so that the instrumented variation is orthogonal to them. Calendar-month main effects are left out on purpose. National month-to-month movements load on the $\pi_s$, and date effects are the very thing the hazard model is trying to explain. The fitted values are a counterfactual price path in which every CBSA moves in the same direction each month and differs only in amplitude, according to how cyclical it was historically. The control function step then adds the OLS residual to the hazard index,

$$
h_{it} = 1 - \exp\left\{-\exp\left(\psi_t + \gamma_{c(i)} + W_i'\theta + \alpha_{g(i)} + \mu \, \Delta p_{g(i)t} + c(\hat v_{igt})\right)\right\},
$$

with $c(v) = \rho v$ in the main specification and third- and fifth-order polynomials as robustness checks. Identification rests on four assumptions. Conditional on current covariates, past and future covariates do not enter the hazard and censoring is noninformative. Conditional on $X$ and $c(v)$, the hazard is proportional with the stated index, so $c(v)$ absorbs the dependence between $\Delta p$ and the omitted factor. The first stage is linear with $\pi \neq 0$. The instruments and controls are independent of $(v, \omega)$, where $\omega$ is the omitted factor. Because the instrument also handles classical measurement error, $\hat v$ contains the measurement error in $\Delta p$ as well as its endogenous component, and the same correction fixes both. A $t$-test of $\rho = 0$ is the hazard-model version of the @rivers1988limited exogeneity test. Because $\hat v$ is estimated, second-stage standard errors that treat it as data are too small. The paper stacks the first-stage OLS moments and the hazard score moments and computes the two-step GMM sandwich, clustered by CBSA, which is the standard correction for two-step estimators surveyed by @wooldridge2015control.

With CBSA fixed effects, it is no threat that cyclical places are permanently riskier. The threat is a time-varying channel, for instance that historically cyclical places also had faster subprime growth or sharper unemployment cycles in the 2000s. The paper checks this three ways. Subprime origination shares from 2003 to 2007 do not differ across quartiles of $\sigma_g$. The most cyclical quartile had slightly lower unemployment in the Great Recession. And regressing each origination characteristic on $\sigma_g$ interacted with origination month yields no pattern across months. Historical cyclicality is also useful because many places with the strongest subprime expansions did not have large 1980s cycles, so the instrument puts little weight on the price declines most confounded with credit supply.

##### What the paper finds

The first-stage instruments explain about half of the variation in 12-month CBSA price changes. Treating prices as exogenous, the price coefficient with full controls is about $-3.9$, and the control function raises it to about $-4.6$. The residual coefficient is positive and significant, so exogeneity is rejected. An elasticity of $-4.5$ means a 10 log point price decline raises the default hazard by 45 log points, a little over 50 percent. That instrumenting makes the estimate larger in magnitude fits measurement error attenuating the naive estimate, and it could also reflect larger effects among places that respond to the instrument. Four alternative instruments, with first-stage $F$-statistics from 20 to 309, give elasticities from $-4.5$ to $-4.7$ for all but one of them. They are each CBSA's estimated sensitivity to regional price cycles from @guren2021housing, house price shocks to socially connected out-of-state counties measured with Facebook connectedness as in @bailey2018economic, the share of land unavailable for development from @saiz2010geographic, which is the exception and gives a somewhat different elasticity, in line with the concern of @davidoff2016supply that supply constraints are correlated with demand, and the book value of locally headquartered public companies relative to local income. Across instruments, price declines alone explain about 60 percent of the cross-cohort increase in default, origination characteristics about 30 percent, and the full model about 95 percent, leaving little for unobserved cohort quality.

The decomposition is reported as counterfactual default rates, which avoids reading a conditional log hazard coefficient as a marginal effect. Hazard ratios are non-collapsible, so two-stage instrumental variable estimates do not in general recover a marginal causal hazard ratio [@wan2015bias; @tchetgen2015instrumental]. Using the control function model with $\hat\rho \hat v$ held at its actual value, the paper predicts each loan's probability of defaulting within 24 months of origination,

$$
\hat F_{i,24} = 1 - \exp\left\{-\sum_{t=1}^{24} \exp\left(\hat X_{it}'\hat\beta + \hat\rho \, \hat v_{it} + \hat\psi_t\right)\right\},
$$

for every loan, including loans that defaulted or prepaid earlier, and averages within cohort. In the model with actual covariates, the predicted two-year default rate is about 8 percent for the 2003 cohort and 22 percent for the 2006 cohort. Had 2003 loans faced the price changes the average 2006 loan faced at the same age, their default rate would have been about 17 percent, and had 2006 loans faced 2003 prices it would have been about 10 percent. With common prices, the 2006 cohort defaults only 2 to 3.5 percentage points more than 2003 instead of 14. Holding origination characteristics fixed instead narrows the gap by a quarter to two fifths, and holding both fixed eliminates it. Comparing raw default rates across vintages therefore says little about lending standards. Code for the estimator is distributed with the paper, including a Stata implementation (`ivcloglog`).

##### Replication on simulated data

The paper's loan-level data are proprietary, so the simulation below reproduces the structure of the design rather than its estimates, and every number it prints is simulation output. Fifty housing markets differ in historical cyclicality $\sigma_g$ and go through a national boom to mid-2006 and a bust through mid-2009. A market's true price change is its cyclicality times the national cycle plus a persistent local shock $v$, and the same shock raises default risk directly (by $3v$ on the log hazard), which is the omitted local factor. The analyst observes the market's index with classical measurement error. Twenty thousand loans in five annual cohorts are followed monthly for up to five years. Later cohorts are slightly riskier at origination, so loose credit is real but modest, and prepayment rises with prices. The true price coefficient is $\mu = -4.5$, and the baseline hazard is set so that two-year default rates are close to the paper's.


``` r
library(data.table)
library(fixest)
library(Matrix)
setFixest_notes(FALSE)
set.seed(20261001)

ph_mu    <- -4.5   # true effect of the 12-month log price change on the log hazard
ph_rho   <-  3.0   # omitted local default risk = ph_rho x local price shock
ph_gamma <- c(`2003` = 0, `2004` = 0.05, `2005` = 0.15, `2006` = 0.10, `2007` = 0.05)

# Housing markets: 50 CBSAs; calendar month 1 = Jan 2003, 120 = Dec 2012
ph_G   <- 50
ph_nat <- function(s)   # national log price factor: boom to mid-2006, bust to mid-2009
    ifelse(s <= 42, 0.10 * s / 12, 0.10 * 42 / 12 - 0.13 * (pmin(s, 78) - 42) / 12)
ph_cbsa <- data.table(g = 1:ph_G, sigma = exp(rnorm(ph_G, 0, 0.35)))  # past cyclicality
# Time-invariant market risk correlated with cyclicality: absorbed by market FE
ph_cbsa[, alpha_g := 0.3 * as.numeric(scale(sigma)) + rnorm(ph_G, 0, 0.2)]
ph_ar1 <- function(n, phi = 0.9, sd = 0.10) {
    x <- numeric(n); x[1] <- rnorm(1, 0, sd)
    e <- rnorm(n, 0, sd * sqrt(1 - phi^2))
    for (k in 2:n) x[k] <- phi * x[k - 1] + e[k]
    x
}
ph_mk <- CJ(g = 1:ph_G, s = -11:120)[ph_cbsa, on = "g"]
setorder(ph_mk, g, s)
ph_mk[, v := ph_ar1(.N), by = g]                                    # local price shock
ph_mk[, znat := sigma * (ph_nat(s) - ph_nat(s - 12))]               # cyclicality x national change
ph_mk[, dp_true := znat + v]                                        # true 12-month change
ph_mk[, dp := dp_true + rnorm(.N, 0, 0.03)]                         # observed index, with error
ph_mk[, omega := ph_rho * v]                                        # omitted local default risk

# Loans: five annual cohorts, followed monthly for up to 60 months
ph_N  <- 20000
ph_ln <- data.table(id = 1:ph_N, cohort = rep(2003:2007, each = ph_N / 5))
ph_ln[, orig := (cohort - 2003) * 12 + sample(0:11, .N, TRUE)]
ph_ln[, g    := sample.int(ph_G, .N, TRUE)]
ph_ln[, fico := rnorm(.N)]                                   # standardized credit score
ph_ln[, cltv := rnorm(.N, mean = 0.15 * (cohort - 2003) / 4)] # leverage drifts up
ph_ln[, gam  := ph_gamma[as.character(cohort)]]

ph_pp <- ph_ln[, .(age = 1:60), by = id][ph_ln, on = "id"]
ph_pp[, s := orig + age]
ph_pp <- ph_mk[, .(g, s, sigma, znat, alpha_g, dp_true, dp, v, omega)][ph_pp, on = .(g, s)]
setorder(ph_pp, id, age)

ph_psi <- function(a) log(0.0012 + 0.0060 * (a / 24) * exp(1 - a / 24))  # hump-shaped baseline
ph_h   <- function(eta) -expm1(-exp(eta))                                 # grouped-time hazard
ph_pp[, eta_d := ph_psi(age) + gam - 0.4 * fico + 0.3 * cltv + alpha_g +
          ph_mu * dp_true + omega]
ph_pp[, eta_p := log(0.02) + 3 * dp_true + 0.2 * fico - 0.15 * cltv]      # prepayment
ph_pp[, ev := fifelse(runif(.N) < ph_h(eta_d), 1L,
                      fifelse(runif(.N) < ph_h(eta_p), 2L, 0L))]
ph_pp[, last := { w <- which(ev > 0L); if (length(w)) w[1] else .N }, by = id]
ph_est <- ph_pp[age <= last]                                 # observed loan-months
ph_est[, default := as.integer(ev == 1L & age == last)]
ph_est[, prepay  := as.integer(ev == 2L & age == last)]

c(loans = ph_N, loan_months = nrow(ph_est),
  defaults = sum(ph_est$default), prepayments = sum(ph_est$prepay))
#>       loans loan_months    defaults prepayments 
#>       20000      553259        5094       11643
```

Figure \@ref(fig:iv-hazard-instrument-fig) is the simulated analogue of the paper's picture of the instrument. The left panel shows observed 12-month price changes averaged by quartile of historical cyclicality, local shocks and measurement error included. The right panel shows the fitted values from regressing them on $\sigma_g$ interacted with calendar month and market fixed effects. Every market moves in the same direction each month, and the more cyclical markets move further.


``` r
library(ggplot2)
ph_fig <- ph_mk[s >= 1]
ph_fig[, pred := fitted(feols(dp ~ i(s, sigma) | g, ph_fig))]
ph_fig[, quartile := paste0("Q", cut(sigma, quantile(sigma, 0:4 / 4),
                                    include.lowest = TRUE, labels = FALSE))]
ph_figl <- melt(ph_fig[, .(Observed = mean(dp),
                           `Predicted by cyclicality x month` = mean(pred)),
                       by = .(quartile, s)],
                id.vars = c("quartile", "s"))
ggplot(ph_figl, aes(2003 + (s - 1) / 12, value, colour = quartile)) +
    geom_hline(yintercept = 0, colour = "grey60") +
    geom_line() +
    facet_wrap(~variable) +
    scale_x_continuous(breaks = seq(2004, 2012, 2)) +
    labs(x = NULL, y = "12-month change in log prices",
         colour = "Historical cyclicality") +
    theme_minimal() + theme(legend.position = "bottom")
```

<div class="figure" style="text-align: center">
<img src="34-instrumental_var_files/figure-html/iv-hazard-instrument-fig-1.png" alt="Two line charts of 12-month price changes from 2003 to 2012, each with one line for each quartile of historical cyclicality. In both charts the changes are positive before 2007, sharply negative from 2007 to 2010, and near zero or slightly positive afterward. The most cyclical quartile rises the most and falls the most, to about minus 0.25, while the least cyclical falls only to about minus 0.1. The predicted lines are smoother than the observed ones and keep the quartiles in order during both the boom and the bust." width="90%" />
<p class="caption">(\#fig:iv-hazard-instrument-fig)Observed 12-month changes in log prices (left) and the part predicted by historical cyclicality interacted with calendar month (right), averaged within quartiles of historical cyclicality. Simulated markets.</p>
</div>

The estimation follows the paper's recipe: an OLS first stage on the full set of cyclicality-by-month instruments with every hazard control, a naive complementary log-log hazard, the control function hazard with a linear and a cubic $c(\hat v)$, and the two-step GMM standard errors clustered by market.


``` r
ph_rhs <- "fico + cltv + i(cohort, ref = 2003)"
ph_fe  <- "| age + g"                        # nonparametric baseline + market FE
ph_fam <- binomial("cloglog")
ph_s0  <- min(ph_est$s)                      # reference month for the instrument set

# First stage: cyclicality x calendar month, plus the same controls as the hazard
ph_fs <- feols(as.formula(paste("dp ~ i(s, sigma, ref = ph_s0) +", ph_rhs, ph_fe)),
               ph_est, cluster = ~g)
ph_est[, vhat := resid(ph_fs)]
# Joint test of the excluded instruments. With more instruments than markets the
# clustered Wald matrix is singular, so the test uses the iid variance.
ph_F <- wald(ph_fs, keep = "sigma", vcov = "iid", print = FALSE)
# Single-index version: sigma times the national 12-month change, clustered by market
ph_fs1 <- feols(as.formula(paste("dp ~ znat +", ph_rhs, ph_fe)), ph_est, cluster = ~g)

ph_naive <- feglm(as.formula(paste("default ~ dp +", ph_rhs, ph_fe)), ph_est,
                  family = ph_fam, cluster = ~g)
ph_cf    <- feglm(as.formula(paste("default ~ dp + vhat +", ph_rhs, ph_fe)), ph_est,
                  family = ph_fam, cluster = ~g)
ph_cf3   <- feglm(as.formula(paste("default ~ dp + vhat + I(vhat^2) + I(vhat^3) +",
                                   ph_rhs, ph_fe)),
                  ph_est, family = ph_fam, cluster = ~g)

# Two-step GMM variance: stack the first-stage OLS moments and the cloglog
# score moments, sum within markets, and use the expected Hessian.
ph_Z   <- sparseMatrix(i = seq_len(nrow(ph_est)), j = as.integer(factor(ph_est$s)),
                       x = ph_est$sigma)[, -1]                  # sigma x month, ref dropped
ph_W1  <- cbind(ph_Z, sparse.model.matrix(~ fico + cltv + factor(cohort) + factor(age) +
                                              factor(g), ph_est))
ph_W2  <- sparse.model.matrix(~ dp + vhat + fico + cltv + factor(cohort) + factor(age) +
                                  factor(g), ph_est)
ph_XtX <- crossprod(ph_W1)
# the stacked first stage must reproduce fixest's residuals exactly
stopifnot(max(abs(ph_est$dp - ph_W1 %*% solve(ph_XtX, crossprod(ph_W1, ph_est$dp)) -
                  ph_est$vhat)) < 1e-6)
ph_eta <- predict(ph_cf, type = "link")
ph_m   <- ph_fam$linkinv(ph_eta)
ph_me  <- ph_fam$mu.eta(ph_eta)
ph_w   <- ph_me^2 / ph_fam$variance(ph_m)                         # information weights
ph_sc  <- (ph_est$default - ph_m) * ph_me / ph_fam$variance(ph_m) # score in the index
ph_Hi  <- solve(crossprod(ph_W2, ph_W2 * ph_w))
ph_M   <- t(solve(ph_XtX, crossprod(ph_W1, ph_W2 * ph_w)))        # d score / d first stage
ph_C   <- sparseMatrix(i = ph_est$g, j = seq_len(nrow(ph_est)), x = 1)  # market sums
ph_S2  <- ph_C %*% (ph_W2 * ph_sc)
ph_S1  <- ph_C %*% (ph_W1 * ph_est$vhat)
ph_adj <- (ph_G / (ph_G - 1)) * ((nrow(ph_est) - 1) / (nrow(ph_est) - ncol(ph_W2)))
ph_A   <- ph_S2 + coef(ph_cf)[["vhat"]] * ph_S1 %*% t(ph_M)
ph_se_gmm <- sqrt(diag(as.matrix(ph_adj * ph_Hi %*% crossprod(ph_A) %*% ph_Hi)))[2:3]

options(knitr.kable.NA = "")
knitr::kable(data.frame(
    Model = c("Naive cloglog hazard", "Control function, linear c(v)",
              "Control function, cubic c(v)", "Truth"),
    `Price coefficient` = c(coef(ph_naive)[["dp"]], coef(ph_cf)[["dp"]],
                            coef(ph_cf3)[["dp"]], ph_mu),
    `SE, second stage only` = c(se(ph_naive)[["dp"]], se(ph_cf)[["dp"]],
                                se(ph_cf3)[["dp"]], NA),
    `SE, two-step GMM` = c(NA, ph_se_gmm[1], NA, NA),
    `Residual coefficient` = c(NA, coef(ph_cf)[["vhat"]], coef(ph_cf3)[["vhat"]], ph_rho),
    `Residual SE, two-step GMM` = c(NA, ph_se_gmm[2], NA, NA),
    check.names = FALSE
), digits = 3,
caption = "Default hazard estimates on simulated loan-month data. The price coefficient is the effect of the 12-month change in the observed log price index on the log hazard. Standard errors are clustered by market.")
```



Table: (\#tab:iv-hazard-estimate)Default hazard estimates on simulated loan-month data. The price coefficient is the effect of the 12-month change in the observed log price index on the log hazard. Standard errors are clustered by market.

|Model                         | Price coefficient| SE, second stage only| SE, two-step GMM| Residual coefficient| Residual SE, two-step GMM|
|:-----------------------------|-----------------:|---------------------:|----------------:|--------------------:|-------------------------:|
|Naive cloglog hazard          |            -3.077|                 0.145|                 |                     |                          |
|Control function, linear c(v) |            -4.626|                 0.186|            0.246|                3.166|                     0.312|
|Control function, cubic c(v)  |            -4.625|                 0.188|                 |                3.248|                          |
|Truth                         |            -4.500|                      |                 |                3.000|                          |



The first stage is strong. The joint Wald statistic for the 118 cyclicality-by-month instruments is 4109 with iid errors. That overstates the precision of the first stage, because prices vary only by market and month and the local shocks persist, and a clustered version cannot be computed with more instruments than markets. Collapsing the set to one index, $\sigma_g$ times the national 12-month price change, gives a first-stage $t$-statistic of 21.1 clustered by market. Table \@ref(tab:iv-hazard-estimate) shows what the correction buys. The naive hazard understates the price coefficient by about a third. Part of that is attenuation from the noisy index, and part is the omitted local risk, because local shocks that raise prices also raise default risk directly, which makes falling prices look less dangerous than they are. The control function hazard recovers the true coefficient within sampling error, and the residual coefficient is close to the strength of the omitted local risk, so the exogeneity test rejects decisively. The cubic control function changes nothing, which is what a correctly specified linear $c(v)$ should look like, and the likelihood ratio test of the two extra terms is 0.19 on two degrees of freedom. The two-step standard error is noticeably larger than the second-stage standard error that treats $\hat v$ as data, which is why the correction matters for inference even when the point estimate is right.

The paper's falsification check regresses each origination characteristic on the instrument set, with market and cohort fixed effects, and asks whether historical cyclicality predicts how borrowers changed over time. The same check on the simulated loans uses origination month in place of calendar month.


``` r
ph_bal <- ph_cbsa[ph_ln, on = "g"]
sapply(c(fico = "fico", cltv = "cltv"), function(y) {
    fit <- feols(as.formula(paste(y, "~ i(orig, sigma, ref = 0) | g + cohort")), ph_bal)
    round(unlist(wald(fit, keep = "sigma", vcov = "hetero", print = FALSE)[c("stat", "p")]), 3)
})
#>       fico  cltv
#> stat 1.362 1.107
#> p    0.034 0.267
```

Because the simulation draws origination characteristics independently of cyclicality, any rejection here is a false positive. With dozens of month-specific coefficients per characteristic and several characteristics, an occasional small $p$-value is expected, which is why the paper reads these regressions for a systematic pattern or trend across months rather than for a single test.

Coefficients on the log hazard are not the object a policymaker cares about, so the last step converts them into the paper's counterfactuals. For every loan, including those that defaulted or prepaid early, the code predicts the 24-month cumulative default probability $\hat F_{i,24}$ from the formula above, holding the control function at its actual value. It does so under seven scenarios that mirror the paper's: actual covariates, every loan given the average characteristics of the 2003 or the 2006 cohort, every loan given the average price change the 2003 or the 2006 cohort faced at the same loan age, and both at once. For the true model the omitted factor $\omega$ is held fixed in the same way.


``` r
ph_cfd <- ph_pp[age <= 24]                                    # every loan, first two years
ph_cfd[, vhat := dp - predict(ph_fs, newdata = ph_cfd)]      # control function at actual values
ph_F24 <- function(eta, id)                                    # 1 - exp(-cumulative hazard)
    data.table(id, eta)[, .(f = 1 - exp(-sum(exp(eta)))), by = id]$f
ph_path  <- function(co, var) ph_cfd[cohort == co, .(x = mean(get(var))), by = age]
ph_chars <- function(co) ph_ln[cohort == co, .(fico = mean(fico), cltv = mean(cltv))]
ph_scen <- list(
    "1. Actual characteristics and prices"     = list(ch = NULL, pr = NULL),
    "2. 2003 characteristics, actual prices"   = list(ch = 2003, pr = NULL),
    "3. 2006 characteristics, actual prices"   = list(ch = 2006, pr = NULL),
    "4. Actual characteristics, 2003 prices"   = list(ch = NULL, pr = 2003),
    "5. Actual characteristics, 2006 prices"   = list(ch = NULL, pr = 2006),
    "6. 2003 characteristics and prices"       = list(ch = 2003, pr = 2003),
    "7. 2006 characteristics and prices"       = list(ch = 2006, pr = 2006))
ph_out <- rbindlist(lapply(names(ph_scen), function(nm) {
    d <- copy(ph_cfd); sc <- ph_scen[[nm]]
    d[, eta_t := eta_d]                                        # true index
    if (!is.null(sc$ch)) {
        w <- ph_chars(sc$ch)
        d[, eta_t := eta_t - 0.4 * (w$fico - fico) + 0.3 * (w$cltv - cltv)]
        d[, `:=`(fico = w$fico, cltv = w$cltv)]
    }
    if (!is.null(sc$pr)) {
        d <- ph_path(sc$pr, "dp")[d, on = "age"]                # observed price path
        d <- ph_path(sc$pr, "dp_true")[, .(age, xt = x)][d, on = "age"]  # true price path
        setorder(d, id, age)
        d[, eta_t := eta_t + ph_mu * (xt - dp_true)][, dp := x]
    }
    data.table(Scenario = nm, cohort = d[age == 1, cohort],
               Truth = ph_F24(d$eta_t, d$id),
               `Naive hazard` = ph_F24(predict(ph_naive, newdata = d, type = "link"), d$id),
               `Control function` = ph_F24(predict(ph_cf, newdata = d, type = "link"), d$id))
}))
ph_tab <- ph_out[, lapply(.SD, function(x) 100 * mean(x)), by = .(Scenario, cohort)]

ph_wide <- dcast(ph_tab, Scenario ~ cohort, value.var = "Control function")
knitr::kable(ph_wide, digits = 1,
caption = "Predicted two-year cumulative default rates (percent) by cohort from the control function hazard under counterfactual characteristics and price paths. Simulated data.")
```



Table: (\#tab:iv-hazard-counterfactual)Predicted two-year cumulative default rates (percent) by cohort from the control function hazard under counterfactual characteristics and price paths. Simulated data.

|Scenario                               | 2003| 2004| 2005| 2006| 2007|
|:--------------------------------------|----:|----:|----:|----:|----:|
|1. Actual characteristics and prices   |  8.3|  9.3| 16.3| 26.0| 27.7|
|2. 2003 characteristics, actual prices |  7.3|  8.1| 14.5| 23.3| 25.0|
|3. 2006 characteristics, actual prices |  7.7|  8.5| 15.2| 24.3| 26.0|
|4. Actual characteristics, 2003 prices |  8.8|  9.5| 10.7| 10.6| 10.0|
|5. Actual characteristics, 2006 prices | 21.4| 23.0| 25.7| 25.3| 23.9|
|6. 2003 characteristics and prices     |  7.8|  8.3|  9.3|  9.0|  8.4|
|7. 2006 characteristics and prices     | 20.7| 21.7| 24.2| 23.5| 22.0|




``` r
ph_cols <- c("Truth", "Naive hazard", "Control function")
ph_gap  <- ph_tab[cohort %in% c(2003, 2006), lapply(.SD, diff), by = Scenario,
                  .SDcols = ph_cols]
ph_b    <- c(ph_mu, coef(ph_naive)[["dp"]], coef(ph_cf)[["dp"]])
ph_share <- 100 * (1 - colMeans(ph_gap[c(4, 5), ..ph_cols]) / unlist(ph_gap[1, ..ph_cols]))
knitr::kable(rbind(
    data.frame(Quantity = "Rise in the default hazard from a 10 log point price decline (%)",
               t(setNames(100 * (exp(-0.10 * ph_b) - 1), ph_cols)), check.names = FALSE),
    data.frame(Quantity = paste("2006 minus 2003 two-year default rate (pp), scenario",
                                substr(ph_gap$Scenario, 1, 1)),
               ph_gap[, ..ph_cols], check.names = FALSE),
    data.frame(Quantity = "Share of the 2006 minus 2003 gap explained by prices (%)",
               t(ph_share), check.names = FALSE)
), digits = 1, row.names = FALSE,
caption = "Counterfactual quantities from the true model, the naive hazard, and the control function hazard. Scenario numbers refer to the previous table. The last row averages scenarios 4 and 5, in which both cohorts face the same price path.")
```



Table: (\#tab:iv-hazard-cf-compare)Counterfactual quantities from the true model, the naive hazard, and the control function hazard. Scenario numbers refer to the previous table. The last row averages scenarios 4 and 5, in which both cohorts face the same price path.

|Quantity                                                         | Truth| Naive hazard| Control function|
|:----------------------------------------------------------------|-----:|------------:|----------------:|
|Rise in the default hazard from a 10 log point price decline (%) |  56.8|         36.0|             58.8|
|2006 minus 2003 two-year default rate (pp), scenario 1           |  16.9|         16.1|             17.7|
|2006 minus 2003 two-year default rate (pp), scenario 2           |  15.3|         14.4|             16.0|
|2006 minus 2003 two-year default rate (pp), scenario 3           |  15.9|         15.0|             16.6|
|2006 minus 2003 two-year default rate (pp), scenario 4           |   1.3|          4.5|              1.8|
|2006 minus 2003 two-year default rate (pp), scenario 5           |   2.6|          7.5|              3.9|
|2006 minus 2003 two-year default rate (pp), scenario 6           |   0.7|          3.6|              1.2|
|2006 minus 2003 two-year default rate (pp), scenario 7           |   1.6|          6.5|              2.9|
|Share of the 2006 minus 2003 gap explained by prices (%)         |  88.5|         62.6|             83.8|



Table \@ref(tab:iv-hazard-counterfactual) has the shape of the paper's counterfactual table. With actual covariates, the 2003 cohort defaults at 8.3 percent within two years and the 2006 cohort at 26 percent. Giving every cohort the 2003 cohort's price path lowers the 2006 cohort to 10.6 percent, and giving every cohort the 2006 path raises the 2003 cohort to 21.4 percent. Equalizing characteristics moves the rates far less, because in this simulation, as in the paper's data, loose credit is real but modest. Table \@ref(tab:iv-hazard-cf-compare) compares the three models. The true model and the control function hazard both say that a 10 log point price decline raises the default hazard by more than half and that common prices close most of the gap between the 2003 and 2006 cohorts. The naive hazard says the price effect is about a third smaller and, because it understates the price elasticity, leaves about three times as much of the gap to cohort characteristics. An analyst using it would overstate the role of loose credit, which is the direction of the bias that @palmer2026ivhazard corrects in the real data. The control function model is not exact either. Conditioning on $\hat v$ removes the part of the omitted factor that moves with prices, but the rest of it is unobserved heterogeneity that a hazard model does not average out, the issue the paper's frailty robustness check addresses.

A few points of practice follow. Report the first stage and the exogeneity test on the residual, and check a polynomial $c(v)$ against the linear one. Use standard errors that account for the generated regressor, either the stacked GMM sandwich above or a cluster bootstrap that re-estimates both stages in every replication. Put every hazard control in the first stage, or the residual will pick up variation the hazard already explains. Treat prepayment, or any competing exit, explicitly. Here it is independent censoring once the controls are included, and a competing exit that responds to the omitted local shock would violate that. Defend the exclusion restriction at the level the fixed effects leave open. With market fixed effects, historical cyclicality may be correlated with permanent differences in default risk, and the threat is a time-varying channel through which cyclical markets became riskier in the bust for reasons other than prices. Show that the estimate survives other instruments with different threats, as the paper does with five. Finally, report decompositions as counterfactual default rates rather than as coefficients. Section \@ref(sec-binary-endogenous-regressors) covers the case in which the endogenous regressor is itself binary, where the residual inclusion logic needs modification.

### Negative $R^2$ in IV

In IV estimation, particularly 2SLS and 3SLS, it is common and not problematic to encounter negative $R^2$ values in the second-stage regression. Where ordinary least squares uses $R^2$ as a measure of in-sample fit, IV is targeting consistency of the coefficient on the endogenous regressor, not goodness-of-fit. The two objectives are not aligned, and a negative $R^2$ is what you get when 2SLS deliberately throws away variation that OLS would have used to drive up $R^2$. Reviewers occasionally interpret a negative $R^2$ as evidence that "the model fits poorly", which is the wrong frame; the right frame is that the IV estimate has *traded* in-sample fit for the exogeneity that licenses a causal interpretation.

The diagnostics that *do* matter in IV regression line up with the assumptions the estimator depends on.

-   **Instrument relevance.** Report the first-stage $F$-statistic and the partial $R^2$ of the instrument in the first stage; these speak to whether the instrument has enough power to identify the second-stage coefficient. The thresholds and modern guidance are covered in the [weak-instruments section](#sec-weak-instruments-problem).

-   **Weak-instrument robust tests.** When the first stage is suspect, the [Anderson-Rubin test](#sec-anderson-rubin-test), the [Stock-Wright test](#sec-stock-wright-test), and the conditional likelihood ratio test provide inference on $\beta$ that does not depend on the instrument being strong. The [Kleibergen-Paap](#sec-kleibergen-paap-rk-statistic) and [Cragg-Donald](#sec-cragg-donald-test) statistics are diagnostics of instrument strength.

-   **Instrument validity.** Overidentification tests (Sargan-Hansen $J$) check whether the multiple instruments are consistent with one another in identifying the same parameter. They reject when at least one instrument violates the exclusion restriction, but they are silent when all instruments are biased in the same direction.

-   **Endogeneity tests.** The Durbin-Wu-Hausman test compares the OLS and IV estimates and rejects when the two diverge significantly, which is evidence that the regressor in question is in fact endogenous.

-   **Inference on $\hat{\beta}$.** Confidence intervals and standard errors for the structural coefficient are the right summary of what the data say, and the [inference section](#sec-inference-iv) discusses the modern weak-instrument-robust approaches.

The geometric intuition explains the negative-$R^2$ phenomenon directly. In OLS, the fitted values $\hat{y}$ are the orthogonal projection of $y$ onto the column space of $X$, so they are the closest possible point to $y$ within that space. In 2SLS, $\hat{y} = X\hat{\beta}_{2SLS}$ also lies in the column space of $X$, but it is not the orthogonal projection of $y$ onto that space, because the coefficients are chosen to make the residuals orthogonal to the instruments rather than to $X$. The 2SLS fit is not optimizing distance from $y$ in any sense; it is targeting the parameter that the instrument identifies. The angle between $y$ and the resulting $\hat{y}$ can be larger than in OLS, producing a residual sum of squares larger than the total sum of squares and a negative $R^2$. This is a feature of the estimator, not a bug.

------------------------------------------------------------------------

Recall the formula for the coefficient of determination ($R^2$) in a regression model:

$$
R^2 = 1 - \frac{RSS}{TSS} \quad \left( = \frac{MSS}{TSS} \text{ for OLS with an intercept} \right)
$$

Where:

-   $TSS$ is the Total Sum of Squares: $$
    TSS = \sum_{i=1}^n (y_i - \bar{y})^2
    $$
-   $MSS$ is the Model Sum of Squares: $$
    MSS = \sum_{i=1}^n (\hat{y}_i - \bar{y})^2
    $$
-   $RSS$ is the Residual Sum of Squares: $$
    RSS = \sum_{i=1}^n (y_i - \hat{y}_i)^2
    $$

In OLS, the $R^2$ measures the proportion of variance in $Y$ that is explained by the regressors $X$.

Key Properties in OLS:

-   $R^2 \in [0, 1]$
-   Adding more regressors (even irrelevant ones) never decreases $R^2$.
-   $R^2$ measures in-sample goodness-of-fit, not causal interpretation.

------------------------------------------------------------------------

Algebraically, OLS solves $\hat{\beta}^{OLS} = (X'X)^{-1} X'Y$ and minimizes $RSS = (Y - X\hat{\beta}^{OLS})'(Y - X\hat{\beta}^{OLS})$ by construction, so its $R^2$ is bounded in $[0,1]$. The 2SLS estimator instead solves $\hat{\beta}^{IV} = (X'P_Z X)^{-1} X'P_Z Y$ where $P_Z = Z(Z'Z)^{-1}Z'$ is the projection matrix onto the column space of $Z$. Equivalently, the 2SLS estimator satisfies $X'P_Z(Y - X\hat{\beta}) = 0$ (which is $Z'(Y - X\hat{\beta}) = 0$ in the just-identified case), which carries no guarantee that the resulting $RSS$ is minimized. The residual vector $e^{IV} = Y - X\hat{\beta}^{IV}$ typically has larger norm than its OLS counterpart, because IV uses only the variation in $X$ that is spanned by $Z$. When $RSS > TSS$, the formula $R^2 = 1 - RSS/TSS$ delivers a negative number; for instance, $TSS = 100$ and $RSS = 120$ gives $R^2 = -0.20$. The same caveat carries over to 3SLS and GMM IV, which operate under moment conditions or system estimation rather than residual minimization, so their reported $R^2$ values are similarly uninformative as goodness-of-fit summaries.

------------------------------------------------------------------------

## Asymptotic Properties of the IV Estimator

IV estimation provides consistent and asymptotically normal estimates of structural parameters under a specific set of assumptions. Understanding the asymptotic properties of the IV estimator requires clarity on the identification conditions and the large-sample behavior of the estimator.

Consider the linear structural model:

$$
Y = X \beta + u
$$

Where:

-   $Y$ is the dependent variable ($n \times 1$)

-   $X$ is a matrix of endogenous regressors ($n \times k$)

-   $u$ is the error term

-   $\beta$ is the parameter vector of interest ($k \times 1$)

Suppose we have a matrix of instruments $Z$ ($n \times m$), with $m \ge k$.

The **IV estimator** of $\beta$ is:

$$
\hat{\beta}_{IV} = (Z'X)^{-1} Z'Y \qquad (m = k)
$$

With more instruments than regressors ($m > k$) this is replaced by **2SLS**, which reduces to the formula above when $m = k$:

$$
\hat{\beta}_{2SLS} = (X'P_ZX)^{-1} X'P_ZY
$$

Where:

-   $P_Z = Z (Z'Z)^{-1} Z'$ is the projection matrix onto the column space of $Z$.

### Consistency {#sec-consistency-iv}

For $\hat{\beta}_{IV}$ to be **consistent**, the following conditions must hold as $n \to \infty$:

1.  **Instrument Exogeneity**

$$
\mathbb{E}[Z'u] = 0
$$

-   Instruments must be uncorrelated with the structural error term.

-   Guarantees instrument validity.

2.  **Instrument Relevance**

$$
\mathrm{rank}(\mathbb{E}[Z'X]) = k
$$

-   Instruments must be correlated with the endogenous regressors.

-   Ensures identification of $\beta$.

-   If this fails, the model is underidentified, and $\hat{\beta}_{IV}$ does not converge to the true $\beta$.

3.  **Random Sampling (IID Observations)**

-   $\{(Y_i, X_i, Z_i)\}_{i=1}^n$ are independent and identically distributed (i.i.d.).
-   In more general settings, stationarity and mixing conditions can relax this.

4.  **Finite Moments**

-   $\mathbb{E}[||Z||^2] < \infty$, $\mathbb{E}[||X||^2] < \infty$, and $\mathbb{E}[u^2] < \infty$
-   Ensures Law of Large Numbers applies to sample moments.

If these conditions are satisfied: $$
\hat{\beta}_{IV} \overset{p}{\to} \beta
$$ This means the IV estimator is consistent.

### Asymptotic Normality

In addition to [consistency](#sec-consistency-iv) conditions, we require:

5.  **Homoskedasticity (Optional but Simplifying)**

$$
\mathbb{E}[u u' | Z] = \sigma^2 I
$$

-   Simplifies variance estimation.

-   If violated, heteroskedasticity-robust variance estimators must be used.

6.  **[Central Limit Theorem] Conditions**

-   Sample moments must satisfy a CLT: $$
    \sqrt{n} \left( \frac{1}{n} \sum_{i=1}^n Z_i u_i \right) \overset{d}{\to} N(0, \Omega)
    $$ Where $\Omega = \mathbb{E}[Z_i Z_i' u_i^2]$.

Under the above conditions: $$
\sqrt{n}(\hat{\beta}_{IV} - \beta) \overset{d}{\to} N(0, V)
$$

Where the asymptotic variance-covariance matrix $V$ is: $$
V = (Q_{ZX})^{-1} Q_{Zuu} (Q_{ZX}')^{-1}
$$ With:

-   $Q_{ZX} = \mathbb{E}[Z_i X_i']$

-   $Q_{Zuu} = \mathbb{E}[Z_i Z_i' u_i^2]$

This is the just-identified case. For 2SLS with $m > k$, and with $Q_{ZZ} = \mathbb{E}[Z_i Z_i']$, the variance is

$$
V = (Q_{ZX}'Q_{ZZ}^{-1}Q_{ZX})^{-1} \, Q_{ZX}'Q_{ZZ}^{-1} Q_{Zuu} Q_{ZZ}^{-1}Q_{ZX} \, (Q_{ZX}'Q_{ZZ}^{-1}Q_{ZX})^{-1}
$$

### Asymptotic Efficiency

7.  **Optimal Instrument Choice**

-   Under homoskedasticity, **2SLS** is efficient among IV estimators that use linear combinations of the instruments in $Z$.
-   Generalized Method of Moments (GMM) can deliver efficiency gains in the presence of heteroskedasticity, by optimally weighting the moment conditions.

GMM Estimator

$$
\hat{\beta}_{GMM} = \arg \min_{\beta} \left( \frac{1}{n} \sum_{i=1}^n Z_i (Y_i - X_i' \beta) \right)' W \left( \frac{1}{n} \sum_{i=1}^n Z_i (Y_i - X_i' \beta) \right)
$$

Where $W$ is an optimal weighting matrix, typically:

$$
W = \Omega^{-1}
$$

Result

-   If $Z$ is overidentified ($m > k$), GMM can be more efficient than 2SLS.
-   When instruments are exactly identified ($m = k$), IV, 2SLS, and GMM coincide.

Table \@ref(tab:iv-summary-conditions) summarizes the conditions required for IV/GMM identification and inference.

| **Condition**               | **Requirement**                      | **Purpose**                  |
|----------------------|----------------------------|----------------------|
| Instrument Exogeneity       | $\mathbb{E}[Z'u] = 0$                | Instrument validity          |
| Instrument Relevance        | $\mathrm{rank}(\mathbb{E}[Z'X]) = k$ | Model identification         |
| Random Sampling             | IID (or stationary and mixing)       | LLN and CLT applicability    |
| Finite Second Moments       | $\mathbb{E}[||Z||^2] < \infty$, etc. | LLN and CLT applicability    |
| Homoskedasticity (optional) | $\mathbb{E}[u u' | Z] = \sigma^2 I$  | Simplifies variance formulas |
| Optimal Weighting           | $W = \Omega^{-1}$ in GMM             | Asymptotic efficiency        |

Table: (\#tab:iv-summary-conditions) IV and GMM identification and inference conditions, with their formal requirements and purposes.

------------------------------------------------------------------------

## Weak Instruments and Inference {#sec-inference-iv}

Inference in IV models, particularly when instruments are weak, presents serious challenges that can undermine standard testing and confidence interval procedures. In this section, we explore the core issues of IV inference under weak instruments, show how instrument strength is diagnosed, discuss the standard and alternative approaches to inference, and close with the many-instruments problem, where weakness arrives through the sheer number of instruments.

Consider the just-identified linear IV model:

$$
Y = \beta X + u
$$

where:

-   $X$ is endogenous: $\text{Cov}(X, u) \neq 0$.

-   $Z$ is an instrumental variable satisfying:

    -   Relevance: $\text{Cov}(Z, X) \neq 0$.

    -   Exogeneity: $\text{Cov}(Z, u) = 0$.

The IV estimator of $\beta$ is consistent under these assumptions.

A commonly used approach for inference is the t-ratio method, constructing a 95% confidence interval as:

$$
\hat{\beta} \pm 1.96 \sqrt{\hat{V}_N(\hat{\beta})}
$$

However, this approach is invalid when instruments are weak. Specifically:

-   The t-ratio does not follow a standard normal distribution under weak instruments.

-   Confidence intervals based on this method can severely under-cover the true parameter.

-   Hypothesis tests can over-reject, even in large samples.

This problem was first systematically identified by @staiger1997instrumental and @dufour1997some. Weak instruments create distortions in the finite-sample distribution of $\hat{\beta}$.

Common Practices and Misinterpretations

1.  Overreliance on t-Ratio Tests

-   Popular but problematic when instruments are weak.
-   Known to over-reject null hypotheses and under-cover confidence intervals.
-   Documented extensively by @nelson1990distribution, @bound1995problems, @dufour1997some, and @lee2022valid.

2.  Weak Instrument Diagnostics

-   First-Stage F-Statistic:
    -   Rule of thumb: $F > 10$ often used but simplistic and misleading.
    -   More accurate critical values provided by @stock2005testing.
    -   With one instrument, 16.38 is the @stock2005testing critical value for keeping the actual size of a nominal 5% test below 10%.

3.  Misinterpretations and Pitfalls

-   Interpreting $\hat{\beta} \pm 1.96 \times \hat{SE}$ as a 95% CI is a mistake when the instrument may be weak. Even with the rule $F > 16.38$, the Bonferroni argument of @staiger1997instrumental guarantees only 85% coverage, and only if the whole real line is reported whenever $F$ falls short [@lee2022valid].
-   Pretesting for weak instruments can exacerbate inference problems [@hall1996judging].
-   Selective model specification based on weak instrument diagnostics may introduce additional distortions [@andrews2019weak].

------------------------------------------------------------------------

### Weak Instruments Problem {#sec-weak-instruments-problem}

In the just-identified model the conventional squared $t$-ratio equals the Anderson-Rubin (AR) statistic times a distortion factor, which shows where weak instruments do their damage [@lee2022valid]:

$$
\hat{t}^2 = \hat{t}^2_{AR} \times \frac{1}{1 - 2 \hat{\rho} \frac{\hat{t}_{AR}}{\hat{f}} + \frac{\hat{t}^2_{AR}}{\hat{f}^2}}
$$

Where:

-   $\hat{t}^2_{AR} \sim \chi^2(1)$ under the null, even with weak instruments [@anderson1949estimation].

-   $\hat{t}_{AR} = \dfrac{\hat{\pi}(\hat{\beta} - \beta_0)}{\sqrt{\hat{V}_N (\hat{\pi} (\hat{\beta} - \beta_0))}} \sim N(0,1)$.

-   $\hat{f} = \dfrac{\hat{\pi}}{\sqrt{\hat{V}_N(\hat{\pi})}}$ measures instrument strength (the first-stage $t$-ratio, whose square is the first-stage $F$).

-   $\hat{\pi}$ is the coefficient from the first-stage regression of $X$ on $Z$.

-   $\hat{\rho} = \widehat{\text{Corr}}(Zv, Zu)$ is the estimated correlation between $Zv$ and $Zu$, where $v$ is the first-stage error. Under homoskedasticity it is the correlation between $v$ and $u$.

Implications

-   Even in large samples, $\hat{t}^2 \neq \hat{t}^2_{AR}$ because the distortion factor does not converge to one unless the instrument is strong.
-   The distribution of $\hat{t}$ does not match the standard normal but follows a more complex distribution described by @staiger1997instrumental and @stock2005testing.

------------------------------------------------------------------------

The divergence between $\hat{t}^2$ and $\hat{t}^2_{AR}$ depends on:

1.  Instrument Strength ($\pi$): Higher correlation between $Z$ and $X$ mitigates the problem.
2.  First-Stage F-statistic ($E(F)$): A weak first-stage regression increases the bias and distortion.
3.  Endogeneity Level ($|\rho|$): Greater correlation between $X$ and $u$ exacerbates inference errors.

------------------------------------------------------------------------

Table \@ref(tab:iv-inference-scenarios) summarizes how inference quality depends on instrument strength and endogeneity.

| Scenario          | Conditions                                                       | Inference Quality                                                        |
|---------------|---------------------------|------------------------------|
| Worst Case        | $\pi = 0$, $|\rho| = 1$                                          | $\hat{\beta} \pm 1.96 \times SE$ fails; Type I error = 100%              |
| Best Case         | $\rho = 0$ (No endogeneity) or very large $\hat{f}$ (strong $Z$) | Standard inference is safe, and intervals cover $\beta$ at the nominal rate or above |
| Intermediate Case | Moderate $\pi$, $\rho$, and $F$                                  | Coverage and Type I error lie between extremes; standard inference risky |

Table: (\#tab:iv-inference-scenarios) Quality of standard IV inference under best-case, worst-case, and intermediate combinations of instrument strength and endogeneity.

------------------------------------------------------------------------

### Diagnosing Weak Instruments {#sec-relevance-assumption}

In IV estimation, instrument relevance ensures that the instrument(s) $Z$ can explain sufficient variation in the endogenous regressor(s) $X_2$ to identify the structural equation:

$$
Y = \beta_1 X_1 + \beta_2 X_2 + \epsilon
$$

The relevance condition requires that the instrument(s) $Z$ be correlated with the endogenous variable(s) $X_2$, conditional on other covariates $X_1$. Formally, writing $\tilde{Z}$ for the residual from projecting $Z$ on $X_1$:

$$
Cov(\tilde{Z}, X_2) \ne 0
$$

Or, in matrix notation for multiple instruments and regressors, the matrix of correlations (or more generally, the projection matrix) between $Z$ and $X_2$ must be of full column rank. This guarantees that $Z$ has non-trivial explanatory power for $X_2$.

An equivalent condition in terms of population moment conditions is that:

$$
E[\tilde{Z}' X_2] \ne 0
$$

With several endogenous regressors this matrix must have full column rank. This condition ensures the identification of $\beta_2$. Without it, the IV estimator would be undefined due to division by zero in its ratio form:

$$
\hat{\beta}_2^{IV} = \frac{Cov(\tilde{Z}, Y)}{Cov(\tilde{Z}, X_2)}
$$

The first-stage regression operationalizes the relevance assumption:

$$
X_2 = Z \pi + X_1 \gamma + u
$$

-   $\pi$: Vector of first-stage coefficients, measuring the effect of instruments on the endogenous regressor(s).
-   $u$: First-stage residual.

Identification of $\beta_2$ requires that $\pi \ne 0$. If $\pi = 0$, the instrument has no explanatory power for $X_2$, and the IV procedure collapses.

#### Weak Instruments

Even when $Cov(Z, X_2) \ne 0$, weak instruments pose a serious problem in finite samples:

-   Bias: The IV estimator becomes biased in the direction of the OLS estimator.
-   Size distortion: Hypothesis tests can have inflated Type I error rates.
-   Variance: Estimates become highly variable and unreliable.

Asymptotic vs. Finite Sample Problems

-   IV estimators are consistent as $n \to \infty$ if the relevance condition holds.
-   With weak instruments, convergence can be so slow that finite-sample behavior is practically indistinguishable from inconsistency.

Boundaries between relevance and strength are thus critical in applied work.

------------------------------------------------------------------------

#### First-Stage F-Statistic {#sec-first-stage-f-statistic}

In a single endogenous regressor case, the first-stage F-statistic is the standard test for instrument strength.

First-Stage Regression:

$$
X_2 = Z \pi + X_1 \gamma + u
$$

We test:

$$
\begin{aligned}
H_0&: \pi = 0 \quad \text{(Instruments have no explanatory power)}  \\
H_1&: \pi \ne 0 \quad \text{(Instruments explain variation in $X_2$)}
\end{aligned}
$$

F-Statistic Formula:

$$
F = \frac{(SSR_r - SSR_{ur}) / q}{SSR_{ur} / (n - k - q - 1)}
$$

-   $SSR_r$: Sum of squared residuals from the restricted model (no instruments).
-   $SSR_{ur}$: Sum of squared residuals from the unrestricted model (with instruments).
-   $q$: Number of excluded instruments (restrictions tested).
-   $n$: Number of observations.
-   $k$: Number of control variables.

Interpretation has accumulated layers of guidance over the years, and it is worth tracing them rather than treating the F-statistic as a single-number verdict. The original rule of thumb is @staiger1997instrumental: if $F < 10$, declare the instruments weak and treat the 2SLS estimates with suspicion. That heuristic has held up culturally but has worn poorly statistically. @lee2022valid show that the conventional threshold is too permissive, confidence intervals built around 2SLS estimates with $F$ in the 10-20 range can undercover badly, and they propose the [tF procedure](#sec-tf-procedure), which lets the critical value vary with the observed $F$, in place of a universal cutoff. When weakness is a serious concern, the recommended remedy is to switch from the 2SLS $t$-statistic to weak-instrument-robust inference; the Conditional Likelihood Ratio test of @moreira2003conditional [@andrews2008efficient] is the standard tool for this and should be the default whenever the first-stage strength is in doubt.

Use `linearHypothesis()` in R to test instrument relevance.

#### Cragg-Donald Test {#sec-cragg-donald-test}

The Cragg-Donald statistic is essentially the same as the Wald statistic of the joint significance of the instruments in the first stage [@cragg1993testing], and it's used specifically when you have multiple endogenous regressors. It's calculated as:

$$
CD = \frac{n - k - q - 1}{q} \cdot \frac{R_{ur}^2 - R_r^2}{1 - R_{ur}^2} \quad \text{(one endogenous regressor)}
$$

where:

-   $R_{ur}^2$ and $R_r^2$ are the R-squared values from the unrestricted and restricted models respectively.

-   $n$ is the number of observations, $q$ the number of excluded instruments, and $k$ the number of control variables.

With one endogenous regressor this is the first-stage $F$ for the excluded instruments. With several, it is the smallest eigenvalue of the matrix analogue given in the [Stock-Yogo] subsection below.

For one endogenous variable, the Cragg-Donald test results should align closely with those from Stock and Yogo. The Anderson canonical correlation test, a likelihood ratio test, also works under similar conditions, contrasting with Cragg-Donald's Wald statistic approach. Both are valid with one endogenous variable and at least one instrument.


``` r
library(cragg)
library(AER) # for dataset
data("WeakInstrument")

cragg_donald(
    # control variables
    X = ~ 1, 
    # endogenous variables
    D = ~ x, 
    # instrument variables 
    Z = ~ z, 
    data = WeakInstrument
)
#> Cragg-Donald test for weak instruments:
#> 
#>      Data:                        WeakInstrument 
#>      Controls:                    ~1 
#>      Treatments:                  ~x 
#>      Instruments:                 ~z 
#> 
#>      Cragg-Donald Statistic:        4.566136 
#>      Df:                                 198
```

Large CD statistic implies that the instruments are strong, but not in our case here. But to judge it against some critical value, we have to look at the [Stock-Yogo] critical values.

#### Stock-Yogo

The Stock-Yogo test does not directly compute a statistic like the F-test or Cragg-Donald, but rather uses pre-computed critical values to assess the strength of instruments. It uses the first-stage analogue of the concentration matrix:

$$
G = \frac{1}{m} \, \hat{\Sigma}_{VV}^{-1/2} \, X' P_Z X \, \hat{\Sigma}_{VV}^{-1/2}
$$

where $Z$ is the matrix of the $m$ excluded instruments, $X$ is the matrix of endogenous regressors, both with the exogenous controls partialled out, $P_Z$ is the projection onto $Z$, and $\hat{\Sigma}_{VV}$ is the estimated covariance matrix of the first-stage errors.

Stock and Yogo provide critical values for different scenarios (bias, size distortion) for a given number of instruments and endogenous regressors, based on the smallest eigenvalue of $G$, which is the Cragg-Donald statistic. The test compares this eigenvalue against critical values that correspond to thresholds of permissible bias or size distortion in a 2SLS estimator.

-   Critical Values and Test Conditions: The critical values derived by Stock and Yogo depend on the level of acceptable bias, the number of endogenous regressors, and the number of instruments. For example, with a 5% maximum acceptable bias relative to OLS, one endogenous variable, and three instruments, the critical value for a sufficient first stage F-statistic is 13.91. Note that the bias criterion requires at least two overidentifying degrees of freedom. @stock2002testing tabulate critical values for maximal relative biases of 5, 10, 20, and 30%, and the function below uses 5% by default. The example uses the `iris` data because the instrument in `WeakInstrument` leaves no overidentifying restrictions.

$H_0:$ Instruments are weak

$H_1:$ Instruments are not weak


``` r
library(cragg)

stock_yogo_test(
    # control variables
    X =  ~ Sepal.Length,
    # endogenous variables
    D =  ~ Sepal.Width,
    # instrument variables
    Z =  ~ Petal.Length + Petal.Width + Species,
    size_bias = "bias",
    data = iris
)
#> Results of Stock and Yogo test for weak instruments:
#> 
#>      Null Hypothesis:             Instruments are weak 
#>      Alternative Hypothesis:      Instruments are not weak 
#> 
#>      Data:                        iris       
#>      Controls:                    ~Sepal.Length 
#>      Treatments:                  ~Sepal.Width 
#>      Instruments:                 ~Petal.Length + Petal.Width + Species 
#> 
#>      Alpha:                             0.05 
#>      Acceptable level of bias:    5% relative to OLS.
#>      Critical Value:                   16.85 
#> 
#>      Cragg-Donald Statistic:        61.30973 
#>      Df:                                 144
```

#### Kleibergen-Paap rk Statistic {#sec-kleibergen-paap-rk-statistic}

Traditional diagnostics for instrument relevance, such as:

-   The [first-stage](#sec-first-stage-f-statistic) $F$-statistic (for single endogenous variables with homoskedastic errors)

-   The [Cragg-Donald statistic](#sec-cragg-donald-test) (for multiple endogenous regressors under homoskedasticity)

are not valid when errors exhibit heteroskedasticity or non-i.i.d. behavior.

The Kleibergen-Paap (KP) rk statistic addresses these limitations by providing a robust test for underidentification and weak identification in IV models, even in the presence of heteroskedasticity.

Consider the linear IV model:

$$
Y = X \beta + u
$$

-   $Y$: Dependent variable ($n \times 1$)
-   $X$: Matrix of endogenous regressors ($n \times k$)
-   $Z$: Instrument matrix ($n \times m$), with $m \ge k$
-   $u$: Structural error term

The moment conditions under exogeneity are:

$$
\mathbb{E}[Z'u] = 0
$$

The relevance assumption requires:

$$
\mathrm{rank}(\mathbb{E}[Z'X]) = k
$$

If this condition fails, the model is underidentified, and consistent estimation of $\beta$ is impossible.

The Kleibergen-Paap rk statistic performs two key functions:

1.  Test for underidentification (whether the instruments identify the equation)
2.  Weak identification diagnostics, analogous to the [Cragg-Donald statistic](#sec-cragg-donald-test), but robust to heteroskedasticity.

Why "rk"?

-   "rk" stands for rank: the statistic tests whether the matrix of reduced-form coefficients has full rank, necessary for identification.

The KP rk statistic builds on the generalized method of moments framework and the canonical correlations between $X$ and $Z$.

The reduced-form for $X$ is:

$$
X = Z \Pi + V
$$

-   $\Pi$: Matrix of reduced-form coefficients ($m \times k$)
-   $V$: First-stage residuals ($n \times k$)

Under the null hypothesis of underidentification, the matrix $\Pi$ is rank deficient, meaning $\Pi$ does not have full rank $k$.

The Kleibergen-Paap rk statistic tests the null hypothesis:

$$
H_0: \mathrm{rank}(\mathbb{E}[Z'X]) < k
$$

Against the alternative:

$$
H_A: \mathrm{rank}(\mathbb{E}[Z'X]) = k
$$

The Kleibergen-Paap rk statistic is derived from the first-stage canonical correlations between $X$ and $Z$, adjusted for heteroskedasticity. It has a Lagrange Multiplier form and a Wald form.

Computation Outline

1.  Compute first-stage residuals for each endogenous regressor.
2.  Estimate the covariance matrix of the residuals, allowing for heteroskedasticity.
3.  Calculate the rank test statistic, which has an asymptotic chi-squared distribution with $m - k + 1$ degrees of freedom under the null that the rank is $k - 1$.

Under $H_0$, the KP rk statistic follows:

$$
KP_{rk} \sim \chi^2_{m - k + 1}
$$

Intuition Behind the KP rk Statistic

-   The statistic examines whether the moment conditions based on $Z$ provide enough information to identify $\beta$.
-   If $Z$ fails to explain sufficient variation in $X$, the instruments are not relevant, and the model is underidentified.
-   The KP rk test is a necessary condition for relevance, though not a sufficient measure of instrument strength.

Practical Usage

-   A rejection of $H_0$ suggests that the instruments are relevant enough for identification.
-   A failure to reject $H_0$ means that underidentification cannot be ruled out, and the IV estimates should not be relied on.

The two forms have different uses. The LM form tests underidentification. The Wald $F$ form (the Wald statistic divided by the number of instruments, up to a degrees-of-freedom correction) serves as a weak-identification diagnostic with non-i.i.d. errors. It is usually compared with the Stock-Yogo critical values, although those were derived for homoskedastic errors. With one endogenous regressor the effective $F$ of @montiel2013robust is the better-founded choice.

Comparison: Kleibergen-Paap rk vs Cragg-Donald Statistic, summarized in Table \@ref(tab:iv-kp-vs-cd).

| Feature                       | [Kleibergen-Paap rk Statistic](#sec-kleibergen-paap-rk-statistic) | [Cragg-Donald Statistic](#sec-cragg-donald-test) |
|-----------------|-------------------------------|------------------------|
| Robust to Heteroskedasticity  | Yes                                                               | No                                               |
| Valid Under Non-i.i.d. Errors | Yes                                                               | No                                               |
| Underidentification Test      | Yes                                                               | No (tests weak instruments)                      |
| Null Distribution             | $\chi^2$ with $m - k + 1$ degrees of freedom (LM and Wald forms)  | $F$ form is compared with Stock-Yogo critical values |
| Applicability                 | Always preferred in practice                                      | Homoskedastic errors only                        |

Table: (\#tab:iv-kp-vs-cd) Kleibergen-Paap rk versus Cragg-Donald statistics for IV identification and weak-instrument diagnostics.


``` r
# Load necessary packages
library(AER)       # For IV estimation with ivreg
library(fixest)    # For the Kleibergen-Paap rk statistic

# Simulate data
set.seed(123)
n <- 500
Z1 <- rnorm(n)
Z2 <- rnorm(n)
Z <- cbind(1, Z1, Z2) # Instruments (include intercept)

# Weak instrument case
X1 <- 0.1 * Z1 + 0.1 * Z2 + rnorm(n)
X <- cbind(X1)
beta_true <- 1
u <- rnorm(n)
Y <- X %*% beta_true + u

# The ivreg diagnostics are the homoskedastic first-stage F, Wu-Hausman, and Sargan
iv_model <- ivreg(Y ~ X1 | Z1 + Z2)
summary(iv_model, diagnostics = TRUE)
#> 
#> Call:
#> ivreg(formula = Y ~ X1 | Z1 + Z2)
#> 
#> Residuals:
#>        Min         1Q     Median         3Q        Max 
#> -3.2259666 -0.6433047  0.0004169  0.8384112  3.4831350 
#> 
#> Coefficients:
#>             Estimate Std. Error t value Pr(>|t|)    
#> (Intercept)  0.05389    0.04810   1.120    0.263    
#> X1           1.16437    0.22129   5.262 2.12e-07 ***
#> 
#> Diagnostic tests:
#>                  df1 df2 statistic  p-value    
#> Weak instruments   2 497    11.793 9.91e-06 ***
#> Wu-Hausman         1 497     2.356  0.12541    
#> Sargan             1  NA     6.934  0.00846 ** 
#> ---
#> Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
#> 
#> Residual standard error: 1.066 on 498 degrees of freedom
#> Multiple R-Squared: 0.3593,	Adjusted R-squared: 0.358 
#> Wald test: 27.69 on 1 and 498 DF,  p-value: 2.123e-07

# Kleibergen-Paap rk statistic, robust to heteroskedasticity.
# fixest returns the F form: the Wald statistic divided by the number of instruments.
kp_fit <- feols(
  Y ~ 1 | X1 ~ Z1 + Z2,
  data = data.frame(Y = drop(Y), X1, Z1, Z2),
  vcov = "hetero"
)
rk_F <- drop(fitstat(kp_fit, ~ kpr)$kpr$stat)
rk_Wald <- 2 * rk_F # two excluded instruments

signif(c(
  cragg_donald = fitstat(kp_fit, ~ cd)$cd,
  rk_F = rk_F,
  rk_Wald = rk_Wald,
  p_value = pchisq(rk_Wald, df = 2, lower.tail = FALSE) # m - k + 1 = 2
), 4)
#> cragg_donald         rk_F      rk_Wald      p_value 
#>    1.177e+01    1.222e+01    2.444e+01    4.930e-06
```

Interpretation

-   The rk Wald statistic is 24.44 with $m - k + 1 = 2$ degrees of freedom ($p < 0.001$), so underidentification is rejected.

-   Rejection says that the rank condition holds. It does not say that the instruments are strong. For that, look at the $F$ form, which is 12.22 here and close to the Cragg-Donald statistic of 11.77 because the simulated errors are homoskedastic. With two instruments the Stock-Yogo critical values are 11.59 for a maximal size of 15% and 19.93 for 10%, so these instruments are not strong.

-   The Sargan test in the `ivreg` output rejects ($p = 0.008$) although both instruments are valid by construction. In this sample that is a false positive.

#### Comparison of Weak Instrument Tests

Table \@ref(tab:iv-weak-instrument-tests) compares the main weak-instrument diagnostics on description, use case, and assumptions.

| Test                    | Description                                                   | Use Case                                                                               | Assumptions                |
|--------------|------------------|--------------------------|--------------|
| First-Stage F-Statistic | Joint significance of instruments on $X_2$                    | Simple IV models (1 endogenous regressor, 1+ instruments)                              | i.i.d. errors              |
| Cragg-Donald Wald       | Wald test for multiple instruments and endogenous variables   | Multi-equation IV models                                                               | i.i.d. errors              |
| Stock-Yogo              | Critical values for bias/size distortion                      | Assess bias and size distortions in 2SLS estimator                                     | i.i.d. errors              |
| Anderson-Rubin          | Joint significance of $Z$ in a regression of $Y - \beta_0 X_2$ on $Z$ | Robust to weak instruments; tests hypotheses on $\beta_2$                      | Exogenous instruments, and i.i.d. errors in the classical form |
| Kleibergen-Paap rk      | Generalized Cragg-Donald for heteroskedastic/clustered errors | Robust inference when classical assumptions fail; heteroskedastic-consistent inference | Allows heteroskedasticity  |

Table: (\#tab:iv-weak-instrument-tests) Weak-instrument diagnostics, with their description, typical use case, and required assumptions.

All the mentioned tests (Stock Yogo, Cragg-Donald, Anderson canonical correlation test) assume errors are independently and identically distributed. If this assumption is violated, the Kleibergen-Paap test is robust against violations of the iid assumption and can be applied even with a single endogenous variable and instrument, provided the model is properly identified [@baum2019advice].

------------------------------------------------------------------------

### Solutions and Approaches for Valid Inference

1.  Assume the Problem Away (Risky Assumptions)
    1.  High First-Stage F-statistic:
        -   Require $E(F) > 142.6$ for near-validity [@lee2022valid].
        -   While the first-stage $F$ is observable, this threshold is high and often impractical.
    2.  Low Endogeneity:
        -   Assume $|\rho| < 0.565$ [@angrist2024one; @lee2022valid]. In other words, we assume endogeneity to be less than moderate level.
        -   This undermines the motivation for IV in the first place, which exists precisely because of suspected endogeneity.
2.  Confront the Problem Directly (Robust Methods)
    1.  [Anderson-Rubin (AR) Test](#sec-anderson-rubin-approach) [@anderson1949estimation]:
        -   Valid under weak instruments.
        -   Tests whether $Z$ explains variation in $Y - \beta_0 X$.
    2.  [tF Procedure](#sec-tf-procedure) [@lee2022valid]:
        -   Combines t-statistics and F-statistics in a unified testing framework.
        -   Offers valid inference in presence of weak instruments.
    3.  [Angrist-Kolesár (AK) Reappraisal](#sec-ak-approach) [@angrist2024one]:
        -   Not a new test: shows conventional just-identified t-tests are reliable when endogeneity is moderate.
        -   Recommends screening on the sign of the first stage rather than on the size of $F$.
        -   Assumes every estimate is reported; under selection on significance the conclusions change [@stevenson2026humans].
    4.  Effective First-Stage $F$ [@montiel2013robust]:
        -   With more than one instrument and errors that are heteroskedastic, autocorrelated, or clustered, the conventional first-stage $F$ no longer maps onto the Stock-Yogo critical values, so comparing it to 10 is comparing it to nothing in particular.
        -   The effective $F$ restores that mapping, and its critical values are computed for the worst-case bias the analyst is willing to tolerate.
    5.  Jackknife AR for Many Weak Instruments [@mikusheva2022inference]:
        -   When the number of instruments grows with the sample size, 2SLS and the conventional AR statistic both break down, the latter because the $\chi^2$ approximation to its null distribution fails.
        -   Removing own-observation terms from the projection yields a jackknifed AR statistic whose normal approximation remains valid under many weak instruments, including the case where identification is weak in every direction.

Two closing points apply regardless of which robust procedure is chosen. Instrument strength is not a hurdle to be cleared once and then forgotten: the mapping from first-stage strength to the reliability of second-stage inference depends on the estimator, the error structure, and the degree of endogeneity, and @keane2023instrument work through that mapping and its reporting implications case by case. The failures are also not confined to simulations. Resampling a large sample of published IV papers, @young2022consistency finds that 2SLS results are far more sensitive to outliers and to the treatment of clustered errors than their published standard errors suggest, and that bootstrap-based inference removes conventional significance from a substantial share of them. Reporting an AR or tF interval next to the 2SLS point estimate costs one line of code and pre-empts most of this criticism.

------------------------------------------------------------------------

### Anderson-Rubin Approach {#sec-anderson-rubin-approach}

The Anderson-Rubin (AR) test, originally proposed by @anderson1949estimation, remains one of the most robust inferential tools in the context of instrumental variable estimation, particularly when instruments are weak or endogenous regressors exhibit complex error structures.

The AR test directly evaluates the joint null hypothesis that:

$$
H_0: \beta = \beta_0
$$

by testing whether the instruments explain any variation in the residuals $Y - \beta_0 X$. Under the null, the model becomes:

$$
Y - \beta_0 X = u
$$

Given that $\text{Cov}(Z, u) = 0$ (by the IV exogeneity assumption), the test regresses $(Y - \beta_0 X)$ on $Z$. The test statistic is constructed as:

$$
AR(\beta_0) = \frac{(Y - \beta_0 X)' P_Z (Y - \beta_0 X)}{\hat{\sigma}^2}
$$

-   $P_Z$ is the projection matrix onto the column space of $Z$: $P_Z = Z (Z'Z)^{-1} Z'$.
-   $\hat{\sigma}^2$ is an estimate of the error variance (under homoskedasticity).

Under $H_0$, the statistic follows a chi-squared distribution:

$$
AR(\beta_0) \sim \chi^2(q)
$$

where $q$ is the number of instruments (1 in a just-identified model).

------------------------------------------------------------------------

Key Properties of the AR Test

-   Robust to Weak Instruments:
    -   The AR test does not rely on the strength of the instruments.
    -   Its distribution under the null hypothesis remains valid even when the instruments are weak [@staiger1997instrumental].
-   Robust to Non-Normal Errors:
    -   Maintains correct Type I error rates even under non-normal errors [@staiger1997instrumental].
    -   Optimality properties under homoskedastic errors are established in @andrews2006optimal and @moreira2009tests.
-   Robust to Heteroskedasticity, Clustering, and Autocorrelation:
    -   The AR test has been generalized to account for heteroskedasticity, clustered errors, and autocorrelation [@stock2000gmm; @moreira2019optimal].
    -   Valid inference is possible when combined with heteroskedasticity-robust variance estimators or cluster-robust techniques.

Table \@ref(tab:iv-ar-validity) summarizes the validity of the Anderson-Rubin (AR) test under different error structures.

| Setting                            | Validity                                                                  | Reference                                |
|------------------|----------------------------------|--------------------|
| Non-Normal, Homoskedastic Errors   | Valid without distributional assumptions                                  | [@staiger1997instrumental]               |
| Heteroskedastic Errors             | Generalized AR test remains valid; robust variance estimation recommended | [@stock2000gmm]                          |
| Clustered or Autocorrelated Errors | Extensions available using cluster-robust and HAC variance estimators     | [@moreira2019optimal]                    |
| Optimality under Homoskedasticity  | Uniformly most powerful unbiased when just identified. With several instruments the CLR test has better power | [@andrews2006optimal; @moreira2009tests] |

Table: (\#tab:iv-ar-validity) Validity of the Anderson-Rubin test across different error settings, with supporting references.

------------------------------------------------------------------------

The AR test is relatively simple to implement and is available in most econometric software. Here's an intuitive step-by-step breakdown:

1.  Specify the null hypothesis value $\beta_0$.
2.  Compute the residual $u = Y - \beta_0 X$.
3.  Regress $u$ on $Z$ and obtain the $R^2$ from this regression.
4.  Compute the test statistic:

$$
AR(\beta_0) = n \cdot R^2
$$

5.  Compare $AR(\beta_0)$ to the $\chi^2(q)$ distribution to determine significance, where $q$ is the number of instruments ($q=1$ in a just-identified model).

Figure \@ref(fig:iv-ivdiag-coef) compares the resulting intervals.


``` r
library(ivDiag)

# AR test (robust to weak instruments)
# example by the package's authors
ivDiag::AR_test(
    data = rueda,
    Y = "e_vote_buying",
    # treatment
    D = "lm_pob_mesa",
    # instruments
    Z = "lz_pob_mesa_f",
    controls = c("lpopulation", "lpotencial"),
    cl = "muni_code",
    CI = FALSE
)
#> $Fstat
#>         F       df1       df2         p 
#>   48.4768    1.0000 4350.0000    0.0000

g <- ivDiag::ivDiag(
    data = rueda,
    Y = "e_vote_buying",
    D = "lm_pob_mesa",
    Z = "lz_pob_mesa_f",
    controls = c("lpopulation", "lpotencial"),
    cl = "muni_code",
    cores = 4,
    bootstrap = FALSE
)
g$AR
#> $Fstat
#>         F       df1       df2         p 
#>   48.4768    1.0000 4350.0000    0.0000 
#> 
#> $ci.print
#> [1] "[-1.2626, -0.7073]"
#> 
#> $ci
#> [1] -1.2626 -0.7073
#> 
#> $bounded
#> [1] TRUE
ivDiag::plot_coef(g)
```

<div class="figure" style="text-align: center">
<img src="34-instrumental_var_files/figure-html/iv-ivdiag-coef-1.png" alt="Four estimates with vertical confidence intervals. The OLS estimate is about minus 0.68, with an interval from about minus 0.87 to minus 0.48. The three 2SLS intervals, from the analytic, Anderson-Rubin and tF methods, are almost identical. Each is centered at about minus 0.98 and runs from about minus 1.26 to minus 0.71. No interval includes zero." width="90%" />
<p class="caption">(\#fig:iv-ivdiag-coef)OLS and 2SLS estimates of the effect of polling-station size on vote buying, with 95 percent confidence intervals from three methods.</p>
</div>

------------------------------------------------------------------------

#### Matrix Form and Confidence Sets {#sec-anderson-rubin-test}

Written for a general instrument matrix, the AR test [@anderson1949estimation] makes explicit why it does not rely on the strength of the instruments to control size, and inverting it delivers confidence sets that remain valid when instrument relevance is questionable.

Consider the following linear IV model:

$$
Y = X \beta + u
$$

-   $Y$: Dependent variable ($n \times 1$)
-   $X$: Endogenous regressor ($n \times k$)
-   $Z$: Instrument matrix ($n \times m$), assumed to satisfy:
    -   Instrument Exogeneity: $\mathbb{E}[Z'u] = 0$
    -   Instrument Relevance: $\mathrm{rank}(\mathbb{E}[Z'X]) = k$

The relevance assumption ensures that $Z$ contains valid information for predicting $X$.

Relevance is typically assessed in the first-stage regression:

$$
X = Z \Pi + V
$$

If $Z$ is weakly correlated with $X$, $\Pi$ is close to zero, and the relevance assumption nearly fails.

The AR test is a Wald-type test for the null hypothesis:

$$
H_0: \beta = \beta_0
$$

It is constructed by examining whether the residuals from imposing $\beta_0$ are orthogonal to the instruments $Z$. Specifically:

1.  Compute the reduced-form residuals under $H_0$:

$$
r(\beta_0) = Y - X \beta_0
$$

2.  The AR test statistic is:

$$
AR(\beta_0) = \frac{r(\beta_0)' P_Z r(\beta_0)}{\hat{\sigma}^2}
$$

-   $P_Z = Z (Z'Z)^{-1} Z'$ is the projection matrix onto the column space of $Z$.
-   $\hat{\sigma}^2 = \frac{r(\beta_0)' M_Z r(\beta_0)}{n - m}$ is the residual variance estimator, with $M_Z = I - P_Z$.

Under $H_0$, and assuming homoskedasticity, the AR statistic divided by the number of instruments follows an F-distribution (exactly so with normal errors):

$$
AR(\beta_0) / m \sim F(m, n - m)
$$

Alternatively, for large $n$, the AR statistic can be approximated by a chi-squared distribution:

$$
AR(\beta_0) \sim \chi^2_m
$$

Interpretation

-   If $AR(\beta_0) / m$ exceeds the critical value from the $F$ distribution (or $AR(\beta_0)$ the one from the $\chi^2_m$ distribution), we reject $H_0$.
-   The test assesses whether $r(\beta_0)$ is orthogonal to $Z$. If not, $H_0$ is inconsistent with the moment conditions.

The key advantage of the AR test is that its size is correct even when instruments are weak. The AR statistic does not depend on the strength of the instruments (i.e., the magnitude of $\Pi$), making it valid under weak identification.

This contrasts with standard 2SLS-based Wald tests, whose distribution depends on the first-stage relevance and can be severely distorted if $Z$ is weakly correlated with $X$.

-   The relevance assumption is necessary for point identification and consistent estimation in IV.
-   If instruments are weak, point estimates of $\beta$ from 2SLS can be biased.
-   The AR test allows for valid hypothesis testing, even if instrument relevance is weak.

However, if instruments are completely irrelevant (i.e., $Z'X = 0$), the IV model is unidentified, and the AR test lacks power (i.e., it does not reject $H_0$ for any $\beta_0$).

The AR test can be inverted to form confidence sets for $\beta$:

1.  Compute $AR(\beta)$ for a grid of $\beta$ values.
2.  Include all $\beta$ values for which $AR(\beta)$ does not reject $H_0$ at the chosen significance level.

These confidence sets are robust to weak instruments and can be disconnected or unbounded if identification is weak.


``` r
set.seed(123)

# Simulate data
n <- 500
Z <- cbind(1, rnorm(n)) # Instrument (include constant)
X <- 0.1 * Z[,2] + rnorm(n) # Weak first-stage relationship
beta_true <- 1
u <- rnorm(n)
Y <- X * beta_true + u


library(ivmodel)
ivmodel(Y = Y, D = X, Z = Z[, 2]) # ivmodel adds the intercept itself
#> 
#> Call:
#> ivmodel(Y = Y, D = X, Z = Z[, 2])
#> sample size: 500
#> _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 
#> 
#> First Stage Regression Result:
#> 
#> F=0.9795581, df1=1, df2=498, p-value is 0.32279
#> R-squared=0.001963123,   Adjusted R-squared=-4.09674e-05
#> Residual standard error: 1.010552 on 499 degrees of freedom
#> _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 
#> 
#> Coefficients of k-Class Estimators:
#> 
#>              k Estimate Std. Error t value Pr(>|t|)    
#> OLS    0.00000  1.05559    0.04396  24.015   <2e-16 ***
#> Fuller 0.99799  1.67056    0.82368   2.028   0.0431 *  
#> TSLS   1.00000  2.30086    1.60324   1.435   0.1519    
#> LIML   1.00000  2.30086    1.60324   1.435   0.1519    
#> ---
#> Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
#> _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 
#> 
#> Alternative tests for the treatment effect under H_0: beta=0.
#> 
#> Anderson-Rubin test (under F distribution):
#> F=2.504977, df1=1, df2=498, p-value is 0.11412
#> 95 percent confidence interval:
#>  Whole Real Line
#> 
#> Conditional Likelihood Ratio test (under Normal approximation):
#> Test Stat=2.504977, p-value is 0.11412
#> 95 percent confidence interval:
#>  (-Infinity, 0.282891663606591] union [0.282891694861804, Infinity)
```

The instrument is very weak in this sample (the first-stage $F$ is 0.98), and the 95 percent AR confidence set is the whole real line. The data do not bound $\beta$ in either direction, which the finite 2SLS standard error would hide.

------------------------------------------------------------------------

### Stock-Wright Test {#sec-stock-wright-test}

While the [Anderson-Rubin test](#sec-anderson-rubin-test) offers one solution by constructing test statistics that are valid regardless of instrument strength, another approach is the Stock-Wright S-test [@stock2000gmm]. It evaluates the continuously updated GMM objective function at the hypothesized value $\beta_0$, which makes it the GMM generalization of the Anderson-Rubin test to heteroskedastic, clustered, or nonlinear settings. It is a different test from the score (LM) test and from the conditional likelihood ratio test of @moreira2003conditional.

Consider the linear IV model:

$$
Y = X \beta + u
$$

-   $Y$: Outcome variable ($n \times 1$)
-   $X$: Endogenous regressor ($n \times k$)
-   $Z$: Instrument matrix ($n \times m$), where $m \ge k$

The exogeneity and relevance assumptions for $Z$ are:

1.  $\mathbb{E}[Z'u] = 0$ (Exogeneity)
2.  $\mathrm{rank}(\mathbb{E}[Z'X]) = k$ (Relevance)

Weak instruments imply that the matrix $\mathbb{E}[Z'X]$ is close to rank-deficient or nearly zero, which can invalidate standard inference.

The goal is to test the null hypothesis:

$$
H_0: \beta = \beta_0
$$

The Stock-Wright test uses the fact that under $H_0$, the moment condition:

$$
\mathbb{E}[Z'(Y - X \beta_0)] = 0
$$

should hold. Deviations from this condition can be tested using a quadratic form in the sample moments, whose distribution under $H_0$ does not depend on the strength of the instruments.

The reduced-form equations are:

$$
\begin{aligned}
Y &= Z \pi_Y + \epsilon_Y \\
X &= Z \pi_X + \epsilon_X
\end{aligned}
$$

Under this system:

-   $\epsilon_Y$ and $\epsilon_X$ are jointly normally distributed with covariance matrix $\Sigma$.

-   The structural model implies a restriction on $\pi_Y$: $\pi_Y = \pi_X \beta$.

The Stock-Wright test statistic is given by:

$$
S(\beta_0) = (Z'(Y - X \beta_0))' \left[ \hat{\Omega}^{-1} \right] (Z'(Y - X \beta_0))
$$

Where:

-   $\hat{\Omega}$ is an estimator of the covariance matrix of the moment condition $Z'u$, often estimated by $Z'Z$ times an estimator of $\mathrm{Var}(u)$.

-   In homoskedastic settings, $\hat{\Omega} = \hat{\sigma}^2 Z'Z$, with $\hat{\sigma}^2$ estimated from the residuals under $H_0$:

$$
\hat{\sigma}^2 = \frac{(Y - X \beta_0)' (Y - X \beta_0)}{n}
$$

Under the null hypothesis $H_0$, the test statistic $S(\beta_0)$ follows a chi-squared distribution with $m$ degrees of freedom:

$$
S(\beta_0) \sim \chi^2_m
$$

The Stock-Wright test is closely related to the [Anderson-Rubin test](#sec-anderson-rubin-test). Both test whether $Z$ is orthogonal to the residuals $Y - X \beta_0$, and both are robust to weak instruments. With the homoskedastic $\hat{\Omega}$ above, the two statistics are monotone transformations of each other. The S-test differs only in that $\hat{\Omega}$ can be made robust to heteroskedasticity or clustering.

The Stock-Wright S-test can be inverted to form confidence regions:

1.  For a grid of $\beta$ values, compute $S(\beta)$.
2.  The confidence region consists of all $\beta$ values where $S(\beta)$ does not reject $H_0$ at the chosen significance level.

These regions are robust to weak instruments, and can be disconnected or unbounded if the instruments are too weak to deliver informative inference.


``` r
set.seed(42)

# Simulate data
n <- 500
Z <- cbind(1, rnorm(n)) # Instrument (include constant)
X <- 0.1 * Z[,2] + rnorm(n) # Weak first-stage relationship
beta_true <- 1
u <- rnorm(n)
Y <- X * beta_true + u

# Null hypothesis to test
beta_0 <- 0

# Residuals under H0
r_beta0 <- Y - X * beta_0

# Estimate variance of residuals under H0
sigma2_hat <- mean(r_beta0^2)

# Compute Omega matrix
Omega_hat <- sigma2_hat * t(Z) %*% Z

# Compute the Stock-Wright S-statistic
S_stat <- t(t(Z) %*% r_beta0) %*% solve(Omega_hat) %*% (t(Z) %*% r_beta0)

# p-value from chi-squared distribution
df <- ncol(Z) # degrees of freedom
p_val <- 1 - pchisq(S_stat, df = df)

# Output
cat("Stock-Wright S-Statistic:", round(S_stat, 4), "\n")
#> Stock-Wright S-Statistic: 5.0957
cat("p-value:", round(p_val, 4), "\n")
#> p-value: 0.0783
```

### tF Procedure {#sec-tf-procedure}

@lee2022valid introduce the tF procedure, an inference method specifically designed for just-identified IV models (single endogenous regressor and single instrument). It addresses the shortcomings of traditional 2SLS $t$-tests under weak instruments and offers a solution that is conceptually familiar to researchers trained in standard econometric practices.

Unlike the [Anderson-Rubin test](#sec-anderson-rubin-approach), which inverts hypothesis tests to form confidence sets, the tF procedure adjusts standard $t$-statistics and standard errors directly, making it a more intuitive extension of traditional hypothesis testing.

The tF procedure is widely applicable in settings where just-identified IV models arise, including:

-   Randomized controlled trials with imperfect compliance\
    (e.g., [Local Average Treatment Effects] in @imbens1994identification).

-   [Fuzzy Regression Discontinuity Designs](#sec-fuzzy-regression-discontinuity-design)\
    (e.g., @lee2010regression).

-   [Fuzzy Regression Kink Designs](#sec-identification-in-fuzzy-regression-kink-design)\
    (e.g., [@card2015inference]).

A comparison of the [AR approach](#sec-anderson-rubin-approach) and the [tF procedure](#sec-tf-procedure) can be found in @lee2022valid (see also Table \@ref(tab:iv-ar-vs-tf)).

| Feature                     | Anderson-Rubin                                                 | tF Procedure                                               |
|-----------------|-----------------------------|---------------------------|
| Robustness to Weak IV       | Yes (valid under weak instruments)                             | Yes (valid under weak instruments)                         |
| Finite Confidence Intervals | Only when $F > 3.84$ (unbounded otherwise)                     | Only when $F > 3.84$ (the critical value is infinite otherwise) |
| Interval Length             | Often longer, especially when $F$ is moderate (e.g., $F = 16$) | Typically shorter than AR intervals for $F > 3.84$         |
| Ease of Interpretation      | Requires inverting tests; less intuitive                       | Directly adjusts $t$-based standard errors; more intuitive |
| Computational Simplicity    | Moderate (inversion of hypothesis tests)                       | Simple (multiplicative adjustment to standard errors)      |

Table: (\#tab:iv-ar-vs-tf) Anderson-Rubin test versus the tF procedure for weak-instrument-robust inference in just-identified IV.

-   When $F > 3.84$ both intervals are bounded. Conditional on that event, the expected length of the AR interval is infinite, whereas that of the tF interval is finite [@lee2022valid].

The tF procedure adjusts the conventional 2SLS $t$-ratio for the first-stage F-statistic strength. Instead of relying on a pre-testing threshold (e.g., $F > 10$), the tF approach provides a smooth adjustment to the standard errors.

Key Features:

-   Adjusts the 2SLS $t$-ratio based on the observed first-stage F-statistic.
-   Applies different adjustment factors for different significance levels (e.g., 95% and 99%).
-   Remains valid even when the instrument is weak. The interval is finite whenever $F > 3.84$ and unbounded otherwise.

Advantages of the tF Procedure

1.  Smooth Adjustment for First-Stage Strength

-   The tF procedure smoothly adjusts inference based on the observed first-stage F-statistic, avoiding the need for arbitrary pre-testing thresholds (e.g., $F > 10$).

-   It produces finite and usable confidence intervals even when the first-stage F-statistic is low:

    $$
    F > 3.84
    $$

-   This threshold is the same as for a 95% [Anderson-Rubin](#sec-anderson-rubin-approach) confidence interval:

    -   The AR interval becomes unbounded (i.e., infinite length) when $F \le 3.84$.
    -   The tF interval is unbounded in the same region. No interval that is always finite can be valid when the instrument may be arbitrarily weak [@dufour1997some]. The advantage of tF appears when $F > 3.84$, where its expected length is shorter.

------------------------------------------------------------------------

2.  Clear and Interpretable Confidence Levels

-   The tF procedure offers transparent confidence intervals that:

    -   Directly incorporate the impact of first-stage instrument strength on the critical values used for inference.

    -   Mirror the distortion-free properties of robust methods like the [Anderson-Rubin](#sec-anderson-rubin-approach) test, but remain closer in spirit to conventional $t$-based inference.

-   Researchers can interpret tF-based 95% and 99% confidence intervals using familiar econometric tools, without needing to invert hypothesis tests or construct confidence sets.

------------------------------------------------------------------------

3.  Robustness to Common Error Structures

-   The tF procedure remains robust in the presence of:

    -   Heteroskedasticity
    -   Clustering
    -   Autocorrelation

-   No additional adjustments are necessary beyond the use of a robust variance estimator for both:

    -   The first-stage regression
    -   The second-stage IV regression

-   As long as the same robust variance estimator is applied consistently, the tF adjustment maintains valid inference without imposing additional computational complexity.

------------------------------------------------------------------------

4.  Applicability to Published Research

-   One of the most powerful features of the tF procedure is its flexibility for re-evaluating published studies:

    -   Researchers only need the reported first-stage F-statistic and standard errors from the 2SLS estimates.

    -   No access to the original data is required to recalculate confidence intervals or test statistical significance using the tF adjustment.

-   This makes the tF procedure particularly valuable for meta-analyses, replications, and robustness checks of published IV studies, where:

    -   Raw data may be unavailable, or
    -   Replication costs are high.

------------------------------------------------------------------------

Consider the linear IV model with additional covariates $W$:

$$
Y = X \beta + W \gamma + u
$$

$$
X = Z \pi + W \xi + \nu
$$

Where:

-   $Y$: Outcome variable.

-   $X$: Endogenous regressor of interest.

-   $Z$: Instrumental variable (single instrument case).

-   $W$: Vector of exogenous controls, possibly including an intercept.

-   $u$, $\nu$: Error terms.

Key Statistics:

-   $t$-ratio for the IV estimator:

    $$
    \hat{t} = \frac{\hat{\beta} - \beta_0}{\sqrt{\hat{V}_N (\hat{\beta})}}
    $$

-   $t$-ratio for the first-stage coefficient:

    $$
    \hat{f} = \frac{\hat{\pi}}{\sqrt{\hat{V}_N (\hat{\pi})}}
    $$

-   First-stage F-statistic:

    $$
    \hat{F} = \hat{f}^2
    $$

where

-   $\hat{\beta}$: Instrumental variable estimator.
-   $\hat{V}_N (\hat{\beta})$: Estimated variance of $\hat{\beta}$, possibly robust to deal with non-iid errors.
-   $\hat{t}$: $t$-ratio under the null hypothesis.
-   $\hat{f}$: $t$-ratio under the null hypothesis of $\pi=0$.

------------------------------------------------------------------------

Under traditional asymptotics large samples, the $t$-ratio statistic follows:

$$
\hat{t}^2 \to^d t^2
$$

With critical values:

-   $\pm 1.96$ for a 5% significance test.

-   $\pm 2.58$ for a 1% significance test.

However, in IV settings (particularly with weak instruments):

-   The distribution of the $t$-statistic is distorted (i.e., $t$-distribution might not be normal), even in large samples.

-   The distortion arises because the strength of the instrument ($F$) and the degree of endogeneity ($\rho$) affect the $t$-distribution.

@stock2005testing provide a formula to quantify this distortion (in the just-identified case) for Wald test statistics using 2SLS:

$$
t^2 = \frac{t_{AR}^2}{1 - 2 \rho \frac{t_{AR}}{f} + \frac{t_{AR}^2}{f^2}}
$$

Where:

-   $\hat{f} \to^d f$, where $f$ is normal with mean $\bar{f}$ and unit variance

-   $\bar{f} = \dfrac{\pi}{\sqrt{\dfrac{1}{N} AV(\hat{\pi})}}$ and $AV(\hat{\pi})$ is the asymptotic variance of $\hat{\pi}$

-   $t_{AR}$ is asymptotically standard normal ($AR = t^2_{AR}$)

-   $\rho$ measures the correlation (degree of endogeneity) between $Zu$ and $Z\nu$ (when data are homoskedastic, $\rho$ is the correlation between $u$ and $\nu$).

Implications:

-   For low $\rho$ ($\rho \in [0, 0.5]$), rejection probabilities can be below nominal levels.
-   For high $\rho$ ($\rho = 0.8$), rejection rates can be inflated, e.g., 13% rejection at a nominal 5% significance level.
-   Reliance on standard $t$-ratios leads to incorrect test sizes and invalid confidence intervals.

------------------------------------------------------------------------

The tF procedure corrects for these distortions by adjusting the standard error of the 2SLS estimator based on the observed first-stage F-statistic.

Steps:

1.  Estimate $\hat{\beta}$ and its conventional SE from 2SLS.
2.  Compute the first-stage $\hat{F}$.
3.  Multiply the conventional SE by an adjustment factor, which depends on $\hat{F}$ and the desired confidence level.
4.  Compute new $t$-ratios and construct confidence intervals using standard critical values (e.g., $\pm 1.96$ for 95% CI).

@lee2022valid refer to the adjusted standard errors as "0.05 tF SE" (for a 5% significance level) and "0.01 tF SE" (for 1%).

------------------------------------------------------------------------

@lee2022valid conducted a review of recent single-instrument studies in the American Economic Review.

Key Findings:

-   For at least 25% of the examined specifications:
    -   tF-adjusted confidence intervals were at least 49% longer at the 5% level.
    -   tF-adjusted confidence intervals were at least 136% longer at the 1% level.
-   Even among specifications with $F > 10$ and $t > 1.96$:
    -   Approximately 25% became statistically insignificant at the 5% level after applying the tF adjustment.

Takeaway:

-   The tF procedure can substantially alter inference conclusions.
-   Published studies can be re-evaluated with the tF method using only the reported first-stage F-statistics, without requiring access to the underlying microdata.

------------------------------------------------------------------------


``` r
library(ivDiag)
g <- ivDiag::ivDiag(
    data = rueda,
    Y = "e_vote_buying",
    D = "lm_pob_mesa",
    Z = "lz_pob_mesa_f",
    controls = c("lpopulation", "lpotencial"),
    cl = "muni_code",
    cores = 4,
    bootstrap = FALSE
)
g$tF
#>         F        cF      Coef        SE         t    CI2.5%   CI97.5% 
#> 8598.3264    1.9600   -0.9835    0.1424   -6.9071   -1.2626   -0.7044 
#>   p-value 
#>    0.0000
```

The same function works from any reported coefficient, standard error, and first-stage $F$. The next example relabels the columns of `iris` to show the syntax, so its estimates have no causal meaning. The tF procedure requires one endogenous regressor and one instrument.


``` r
# example in fixest package
library(fixest)
library(tidyverse)
base = iris
names(base) = c("y", "x1", "x_endo_1", "x_inst_1", "fe")

est_iv = feols(y ~ x1 | x_endo_1 ~ x_inst_1, base)
est_iv
#> TSLS estimation - Dep. Var.: y
#>                   Endo.    : x_endo_1
#>                   Instr.   : x_inst_1
#> Second stage: Dep. Var.: y
#> Observations: 150
#> Standard-errors: IID 
#>              Estimate Std. Error  t value   Pr(>|t|)    
#> (Intercept)  2.438955   0.253499  9.62116  < 2.2e-16 ***
#> fit_x_endo_1 0.450976   0.017948 25.12676  < 2.2e-16 ***
#> x1           0.559183   0.070243  7.96073 4.2617e-13 ***
#> ---
#> Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
#> RMSE: 0.331613   Adj. R2: 0.703254
#> F-test (1st stage), x_endo_1: stat = 1,664.958, p < 2.2e-16 , on 1 and 147 DoF.
#>                   Wu-Hausman: stat =    19.035, p = 2.413e-5, on 1 and 146 DoF.

res_est_iv <- est_iv$coeftable |> 
    rownames_to_column()


coef_of_interest <-
    res_est_iv[res_est_iv$rowname == "fit_x_endo_1", "Estimate"]
se_of_interest <-
    res_est_iv[res_est_iv$rowname == "fit_x_endo_1", "Std. Error"]
fstat_1st <- fitstat(est_iv, type = "ivf1")[[1]]$stat

# To get the correct SE based on 1st-stage F-stat (This result is similar without adjustment since F is large)
# the results are the new CIs and p-value
tF(coef = coef_of_interest, se = se_of_interest, Fstat = fstat_1st) |> 
    causalverse::nice_tab(5)
#>          F   cF  Coef     SE       t CI2.5. CI97.5. p.value
#> 1 1664.958 1.96 0.451 0.0179 25.1268 0.4158  0.4862       0

# We can try to see a different 1st-stage F-stat and how it changes the results
tF(coef = coef_of_interest, se = se_of_interest, Fstat = 10) |> 
    causalverse::nice_tab(5)
#>    F     cF  Coef     SE       t CI2.5. CI97.5. p.value
#> 1 10 3.4353 0.451 0.0179 25.1268 0.3893  0.5126       0
```

With the actual first-stage $F$ of 1,665 the critical value is 1.96 and the interval is unchanged. Had the same estimate come with $F = 10$, the critical value would be 3.44 and the interval would widen from $[0.416, 0.486]$ to $[0.389, 0.513]$. For $F$ at or below 3.84 the correct critical value is infinite. The function returns its last tabulated value, 18.66, for every $F$ of 4 or less, so do not use it in that range.

------------------------------------------------------------------------

### AK Approach {#sec-ak-approach}

@angrist2024one offer a reappraisal of just-identified IV models, focusing on the finite-sample properties of conventional inference in cases where a single instrument is used for a single endogenous variable. Their findings challenge some of the more pessimistic views about weak instruments and inference distortions in microeconometric applications.

Rather than propose a new estimator or test, Angrist and Kolesár provide a framework and rationale supporting the validity of traditional just-ID IV inference in many practical settings. Their insights clarify when conventional t-tests and confidence intervals can be trusted, and they offer practical guidance on first-stage pretesting, bias reduction, and endogeneity considerations.

AK apply their framework to three canonical studies:

1.  @angrist1991does - Education returns
2.  @angrist1998children - Family size and female labor supply
3.  @angrist1999using - Class size effects

Findings:

-   Endogeneity ($\rho$) in these studies is moderate (typically $|\rho| < 0.47$).

-   Conventional t-tests and confidence intervals work reasonably well.

-   In many micro applications, theoretical bounds on causal effects and plausible OVB scenarios limit $\rho$, supporting the validity of conventional inference.

------------------------------------------------------------------------

Key Contributions of the AK Approach

-   Reassessing Bias and Coverage:\
    AK demonstrate that conventional IV estimates and t-tests in just-ID IV models often perform better than theory might suggest, provided the degree of endogeneity ($\rho$) is moderate, and the first-stage F-statistic is not extremely weak.

-   First-Stage Sign Screening:

    -   They propose sign screening as a simple, costless strategy to halve the median bias of IV estimators.
    -   Screening on the sign of the estimated first-stage coefficient (i.e., using only samples where the first-stage estimate has the correct sign) improves the finite-sample performance of just-ID IV estimates without degrading confidence interval coverage.

-   Bias-Minimizing Screening Rule:

    -   AK show that setting the first-stage t-statistic threshold $c = 0$, i.e., requiring only the correct sign of the first-stage estimate, minimizes median bias while preserving conventional coverage properties.

-   Practical Implication:

    -   They argue that conventional just-ID IV inference, including t-tests and confidence intervals, is likely valid in most microeconometric applications, especially where theory or institutional knowledge suggests the direction of the first-stage relationship.

------------------------------------------------------------------------

#### Model Setup and Notation

AK adopt a reduced-form and first-stage specification for just-ID IV models:

$$
\begin{aligned}
Y_i &= Z_i \delta + X_i' \psi_1 + u_i \\
D_i &= Z_i \pi + X_i' \psi_2 + v_i
\end{aligned}
$$
where

-   $Y_i$: Outcome variable
-   $D_i$: Endogenous treatment variable
-   $Z_i$: Instrumental variable (single instrument)
-   $X_i$: Control variables
-   $u_i, v_i$: Error terms

Parameter of Interest:

$$
\beta = \frac{\delta}{\pi}
$$

------------------------------------------------------------------------

#### Endogeneity and Instrument Strength

AK characterize the two key parameters governing finite-sample inference:

-   Instrument Strength:\
    $$ E[F] = \frac{\pi^2}{\sigma^2_{\hat{\pi}}} + 1 $$\
    (Expected value of the first-stage F-statistic.)

-   Endogeneity:\
    $$ \rho = \text{cor}(\hat{\delta} - \hat{\pi} \beta, \hat{\pi}) $$\
    Measures the degree of correlation between reduced-form and first-stage residuals (or between $u$ and $v$ under homoskedasticity).

Key Insight:

For $|\rho| < 0.76$, the coverage of conventional 95% confidence intervals falls short by less than 5 percentage points (coverage is at least 90%), regardless of the first-stage F-statistic.

------------------------------------------------------------------------

#### First-Stage Sign Screening

AK argue that pre-screening based on the sign of the first-stage estimate ($\hat{\pi}$) offers bias reduction without compromising confidence interval coverage.

Screening Rule:

-   Screen if $\hat{\pi} > 0$\
    (or $\hat{\pi} < 0$ if the theoretical sign is negative).

Results:

-   Halves median bias of the IV estimator.
-   No degradation of confidence interval coverage.

This screening approach:

-   Avoids the pitfalls of pre-testing based on first-stage F-statistics (which can exacerbate bias and distort inference). This holds when every estimate is reported; once reporting is filtered on significance, an $F$ threshold reduces bias instead (Section \@ref(sec-ak-humans-in-loop)).

-   Provides a "free lunch": bias reduction with no coverage cost.

------------------------------------------------------------------------

#### Rejection Rates and Confidence Interval Coverage

-   Rejection rates of conventional 5% t-tests stay below 10% if $|\rho| < 0.76$, independent of instrument strength.
-   For $|\rho| < 0.565$, conventional t-tests exhibit no over-rejection, aligning with findings from @lee2022valid.

Comparison with AR and tF Procedures is summarized in Table \@ref(tab:iv-ak-ar-tf).

| Approach          | Bias Reduction             | Coverage     | CI Length (F \> 3.84)                      |
|---------------|----------------|---------------|--------------------------|
| AK Sign Screening | Halves median bias         | Near-nominal | Finite                                     |
| AR Test           | Not applicable (a test, not an estimator) | Exact        | Finite in each sample, infinite in expectation |
| tF Procedure      | None (only the standard error is adjusted) | At least nominal | Longer than AK (especially for moderate F) |

Table: (\#tab:iv-ak-ar-tf) AK first-stage sign screening, the AR test, and the tF procedure compared on bias reduction, coverage, and confidence-interval length.

#### When the Researcher Is in the Loop {#sec-ak-humans-in-loop}

Every result in the AK analysis describes an estimator that is run once and reported whatever it says. @stevenson2026humans argue that this treats the researcher as a calculator, and that the conclusions change once the person running the regression is modeled as part of the procedure. Their central case is significance bias: a result is written up, submitted, or published only if it clears the conventional threshold. Under that filter, the distribution of reported IV estimates is not the sampling distribution AK study but a truncated version of it, and the truncation bites hardest on exactly the estimators that are noisy, which IV is relative to OLS.

Three claims follow, and each cuts against a piece of the conventional reading of AK.

1.  Strong first stages do not protect against selection. Because the IV standard error is large, a significant IV estimate is disproportionately one that drew far from the truth. In the authors' simulations, conditioning on significance produces substantial IV bias even at an expected first-stage $F$ of 200, well past both the rule of thumb of 10 and the $E(F) > 142.6$ bound of @lee2022valid. When the true effect is zero the conditional distribution of the IV estimate is bimodal, with the center carved out, and IV is frequently more biased than the OLS estimate it was meant to improve on.

2.  Pretesting on the first-stage $F$ helps rather than hurts. AK, like @hall1996judging before them, warn that keeping only estimates whose observed first stage clears a threshold makes bias worse and distorts inference, and they recommend screening on the sign of the first stage alone. That is correct for a researcher who reports everything. When reporting is already filtered on significance, an additional filter on $F$ removes the draws where a weak realized first stage inflated the second-stage estimate, and median bias falls as the threshold rises. The authors note that the mean of the just-identified IV estimator does not exist, so they judge bias by the median.

3.  Standard errors understate uncertainty. A reported standard error captures sampling variation for one specification. It does not capture variation across the specifications a different, equally reasonable researcher would have chosen, which is the dispersion that many-analyst studies measure directly. A nominal 95 percent interval therefore covers less than 95 percent of what the research process actually produces.

A small simulation in the spirit of their continuous design makes the first two points concrete. The instrument, an omitted confounder $X$, and both structural errors are standard normal. $X$ enters both equations with the same coefficient, chosen so that the first-stage and structural errors have correlation $\rho = 0.15$, and the first-stage coefficient is set to hit a target $E(F)$. Each sample has 1,000 observations.


``` r
set.seed(2026)
n_obs <- 1000
n_rep <- 4000
rho   <- 0.15
gam   <- sqrt(rho / (1 - rho))  # confounder loading giving cor(errors) = rho

sim_iv_ols <- function(EF, beta) {
    pi <- sqrt((EF - 1) * (gam^2 + 1) / n_obs)
    out <- matrix(NA_real_, n_rep, 5,
                  dimnames = list(NULL, c("b_iv", "t_iv", "b_ols", "t_ols", "F")))
    for (r in seq_len(n_rep)) {
        z <- rnorm(n_obs); x <- rnorm(n_obs)
        d <- pi * z + gam * x + rnorm(n_obs)
        y <- beta * d + gam * x + rnorm(n_obs)
        szd <- sum(z * d); szz <- sum(z^2); sdd <- sum(d^2)
        b_iv   <- sum(z * y) / szd
        se_iv  <- sqrt(sum((y - b_iv * d)^2) / (n_obs - 1) * szz) / abs(szd)
        b_ols  <- sum(d * y) / sdd
        se_ols <- sqrt(sum((y - b_ols * d)^2) / (n_obs - 1) / sdd)
        pihat  <- szd / szz
        se_pi  <- sqrt(sum((d - pihat * z)^2) / (n_obs - 1) / szz)
        out[r, ] <- c(b_iv, b_iv / se_iv, b_ols, b_ols / se_ols, (pihat / se_pi)^2)
    }
    as.data.frame(out)
}

grid <- expand.grid(EF = c(20, 80, 200), beta = c(0, 0.1))
sims <- Map(sim_iv_ols, grid$EF, grid$beta)

hitl_tab <- do.call(rbind, Map(function(s, EF, beta) {
    sig_iv  <- abs(s$t_iv)  > 1.96
    sig_ols <- abs(s$t_ols) > 1.96
    data.frame(
        `E(F)` = EF, beta = beta,
        `IV, all`          = median(abs(s$b_iv - beta)),
        `IV, significant`  = median(abs(s$b_iv[sig_iv] - beta)),
        `OLS, significant` = median(abs(s$b_ols[sig_ols] - beta)),
        `Share IV significant` = mean(sig_iv),
        check.names = FALSE
    )
}, sims, grid$EF, grid$beta))

knitr::kable(hitl_tab, digits = 3,
             caption = "Median absolute error of IV and OLS with and without a significance filter ($\\rho = 0.15$, $n = 1000$).")
```



Table: (\#tab:iv-humans-in-loop-sim)Median absolute error of IV and OLS with and without a significance filter ($\rho = 0.15$, $n = 1000$).

| E(F)| beta| IV, all| IV, significant| OLS, significant| Share IV significant|
|----:|----:|-------:|---------------:|----------------:|--------------------:|
|   20|  0.0|   0.157|           0.512|            0.147|                0.026|
|   80|  0.0|   0.075|           0.264|            0.138|                0.043|
|  200|  0.0|   0.048|           0.158|            0.125|                0.048|
|   20|  0.1|   0.162|           0.393|            0.147|                0.061|
|   80|  0.1|   0.074|           0.155|            0.140|                0.143|
|  200|  0.1|   0.048|           0.074|            0.126|                0.306|



Read across a row. Without the filter, the IV error is mostly sampling noise around the truth and shrinks steadily with instrument strength, which is the AK picture. With the filter, the IV error grows between two and a half and three and a half times at $E(F) = 20$ and remains larger than the OLS error at $E(F) = 80$ for both values of $\beta$. When the true effect is zero, the significant IV estimates are still further from the truth than OLS at $E(F) = 200$. OLS is nearly unaffected by the filter because its confounding bias makes almost every OLS estimate significant, so conditioning removes almost nothing. Only at $E(F) = 200$ with a true effect of 0.1, where about a third of IV estimates are significant on their merits, does the filtered IV estimate beat OLS.

Now add a threshold on the realized first-stage $F$ on top of the significance filter, holding $E(F) = 20$ and $\beta = 0.1$.


``` r
s20 <- sims[[which(grid$EF == 20 & grid$beta == 0.1)]]
thresholds <- c(0, 10, 20, 30)
thr_tab <- do.call(rbind, lapply(thresholds, function(c0) {
    keep <- s20$F > c0 & abs(s20$t_iv) > 1.96
    data.frame(`F threshold` = c0,
               `Median absolute error` = median(abs(s20$b_iv[keep] - 0.1)),
               `Reported estimates` = sum(keep),
               check.names = FALSE)
}))
knitr::kable(thr_tab, digits = 3,
             caption = "Significant IV estimates screened on the realized first-stage F ($E(F) = 20$, $\\beta = 0.1$).")
```



Table: (\#tab:iv-humans-in-loop-threshold)Significant IV estimates screened on the realized first-stage F ($E(F) = 20$, $\beta = 0.1$).

| F threshold| Median absolute error| Reported estimates|
|-----------:|---------------------:|------------------:|
|           0|                 0.393|                243|
|          10|                 0.389|                239|
|          20|                 0.335|                168|
|          30|                 0.293|                 71|



Raising the threshold lowers the error of what survives, the reverse of the warning against pretesting, though the surviving set shrinks quickly. The two results are not in conflict with AK as mathematics. They answer a different question. AK characterize the estimator; @stevenson2026humans characterize the estimator as filtered by the people who use it. For a reader of a published IV estimate, the second question is usually the relevant one, and it argues for reporting the realized first-stage $F$ prominently, preferring weak-instrument robust intervals such as AR and tF, and discounting significant just-identified IV estimates that are large relative to the corresponding OLS estimate. Section \@ref(sec-publication-bias-phacking) treats the selection mechanism itself and the tools for detecting it in a literature.

------------------------------------------------------------------------

### Many-Instruments Bias {#sec-many-instruments-bias}

While IV is powerful, it is also delicate. One critical issue that arises is **the many-instruments problem**, also known as **many-IV bias**.

Consider the structural model:

$y_i = \beta x_i + u_i$

where $x_i$ is endogenous: $\mathbb{E}[x_i u_i] \neq 0$. To address this, we introduce instruments $z_i$ such that:

1.  Relevance: $\mathbb{E}[z_i x_i] \neq 0$
2.  Exogeneity: $\mathbb{E}[z_i u_i] = 0$

The standard 2SLS estimator is given by:

$\hat{\beta}_{2SLS} = (X'P_ZX)^{-1} X'P_Zy$

where $P_Z = Z(Z'Z)^{-1}Z'$ is the projection matrix onto the column space of $Z$.

The many-IV problem arises when the number of instruments $L$ is large relative to the number of observations $n$. In particular, the issue becomes severe as $L/n \to \alpha > 0$, leading to several problems:

-   Bias Toward OLS: The 2SLS estimator becomes increasingly biased toward the OLS estimator.
-   Overfitting: The first-stage regression overfits the endogenous variable, capturing noise rather than true variation.
-   False Precision: The variance of 2SLS falls as instruments are added while its bias grows, so conventional intervals are narrow and centered on the wrong value.

Traditional IV asymptotics assume $L$ is fixed as $n \to \infty$. @bekker1994alternative proposed an alternative framework where:

$L/n \to \alpha \in (0, 1) \quad \text{as } n \to \infty$

Under Bekker asymptotics:

-   2SLS is **biased and inconsistent** unless the instruments are very strong.
-   The bias grows with $\alpha$, approaching that of OLS.

This formalized the intuition that adding more instruments, especially weak ones, does not help and can actually harm estimation.

------------------------------------------------------------------------

#### Sources of Many-IV Bias

1.  [**Weak Instruments**](#sec-weak-instruments-problem)

Many instruments are individually weak (i.e., contribute little to explaining $x$), and collectively, they inflate the projection without improving identification.

2.  **Overfitting the First Stage**

With too many instruments, the first-stage regression captures random noise, leading to poor out-of-sample performance and contamination of the second stage.

3.  **Endogeneity Leakage**

Overfit first-stage predictions may reintroduce endogeneity due to incidental correlation with the structural error term.

------------------------------------------------------------------------

#### Diagnostic Tools

1.  First-Stage F-Statistic

A weak instrument test: rule of thumb is $F > 10$ for a single instrument, with more stringent thresholds for many instruments. Once the model is overidentified and the errors are not i.i.d., the relevant statistic is the effective $F$ [@montiel2013robust], and when the instrument count grows with the sample the appropriate inference is designed for that regime directly [@mikusheva2022inference].

2.  Overidentification Tests

-   Sargan Test: Assumes homoskedastic errors
-   Hansen's J-Test: Robust to heteroskedasticity

3.  Eigenvalue Diagnostics

-   Kleibergen-Paap rk statistic (generalized for clustered or heteroskedastic settings)

------------------------------------------------------------------------

#### Remedies and Alternatives

1.  Instrument Selection

-   Lasso IV / Post-Double Selection: Use regularization to build the first stage from a large instrument set, which recovers the optimal instrument without paying the many-IV bias of using all of them [@belloni2012sparse].
-   Factor-Based Methods: Project instruments onto principal components.
-   Machine-Learned Instruments: Learn a single instrument function from all the candidates on held-out folds, so the second stage uses one instrument however many candidates feed it (Section \@ref(sec-ml-instruments)).

2.  Estimators Less Sensitive to Many Instruments

-   Limited Information Maximum Likelihood (LIML): More robust to many-IV bias.
-   Jackknife IV Estimator (JIVE): Adjusts for the overfitting bias in the first stage.

3.  Grouped or Aggregated Instruments

-   Collapse multiple instruments into a smaller number of aggregated measures.

------------------------------------------------------------------------

#### Practical Guidelines

1.  Avoid Including All Possible Instruments: Parsimony matters more than volume.
2.  Always Check First-Stage Strength: Even if $R^2$ is high, individual instrument strength matters.
3.  Report Robustness with Alternative Estimators: LIML or JIVE can serve as robustness checks.
4.  Test for Overidentification: But interpret results cautiously when $L$ is large.

------------------------------------------------------------------------

### Machine-Learned Instruments {#sec-ml-instruments}

The remedies above treat a weak first stage as a selection problem: keep the few good instruments, shrink the rest, or correct the bias that the many leave behind. @singh2026machine reframe it as a learning problem. If the candidate instruments $z$ are exogenous in the strong, conditional-mean sense, then every function $h(z)$ of them is also a valid instrument, and the econometrician's job is to find the function that makes the estimator most precise. That function is the optimal instrument of @amemiya1974nonlinear and @chamberlain1987asymptotic. It is generally unknown, it depends on the parameter being estimated, and it can be an arbitrarily complicated function of a high-dimensional $z$. Singh, Hosanagar, and Gandhi call the instruments that a learning algorithm produces for this purpose machine-learned instrumental variables (MLIV), and they show that cross-fitting makes them safe: the learned instrument is never fit on the observation it instruments, so the overfitting that drives 2SLS toward OLS with many instruments (Section \@ref(sec-many-instruments-bias)) cannot leak into the estimate.

This section develops the method from the efficiency bound up, proves the two results that make it work, reproduces the paper's simulation evidence, and reruns its empirical application on public data. A note on sources. The published article appeared online in *Marketing Science* in October 2026 and its two empirical applications are political-cycle instruments for television advertising and the ready-to-eat cereal demand system. The theory, algorithms, and simulation designs below follow the authors' 2021 manuscript of the same paper. The colonial-origins application survives into the published version's online appendix, which prints the same estimates as the manuscript and calls the algorithm MLAOIV. Wherever we report our own reruns, we say so.

#### What Makes a Transformation of an Instrument Valid {#sec-ml-instruments-validity}

Write the model as a conditional moment restriction. A scalar residual $\rho(w_i; \theta)$, built from the data $w_i = (y_i, x_i, z_i)$ and a $p$-vector of parameters $\theta$, satisfies

\begin{equation}
\mathbb{E}[\rho(w_i; \theta_0) \mid z_i] = 0 .
(\#eq:mliv-cmr)
\end{equation}

For the linear model $y = x'\theta + \varepsilon$ the residual is $\rho = y - x'\theta$, and \@ref(eq:mliv-cmr) says $\mathbb{E}[\varepsilon \mid z] = 0$. Multiply by any function $h(z)$ and take expectations; the law of iterated expectations gives

$$
\mathbb{E}[\rho(w_i; \theta_0)\, h(z_i)] = \mathbb{E}\big[h(z_i)\, \mathbb{E}[\rho(w_i; \theta_0) \mid z_i]\big] = 0 \quad \text{for every } h .
$$

So each $h$ yields a just-identified GMM estimator, and they all estimate the same $\theta_0$. This step is the entire license for MLIV, and it is stronger than what many applied papers defend. An argument that $z$ is uncorrelated with $\varepsilon$, $\mathbb{E}[z \varepsilon] = 0$, licenses linear combinations of $z$ and nothing else. A learned instrument such as $\mathbb{1}\{z_1 > c\} z_2^2$ is valid only if $\varepsilon$ is mean independent of $z$, so a design that is credible "on average" can fail once a flexible learner hunts through the tails or interactions of $z$ for variation. MLIV improves relevance. It does nothing for the exclusion restriction (Section \@ref(sec-exogeneity-assumption)), and it asks more of it.

#### The Optimal Instrument and the Efficiency Bound

For a just-identified instrument $h(z)$ (a $p$-vector), standard GMM theory gives

$$
\sqrt{n}(\hat\theta_h - \theta_0) \xrightarrow{d} N\big(0, V(h)\big), \qquad
V(h) = \mathbb{E}[h D]^{-1}\, \mathbb{E}[h\, \Omega\, h']\, \mathbb{E}[D' h']^{-1},
$$

with $D(z) = \mathbb{E}[\partial \rho(w;\theta_0)/\partial \theta' \mid z]$, a $1 \times p$ row, and $\Omega(z) = \mathbb{E}[\rho(w;\theta_0)^2 \mid z]$. @chamberlain1987asymptotic shows that no estimator based on \@ref(eq:mliv-cmr) can beat

$$
V^* = \Big(\mathbb{E}\big[D(z)'\, \Omega(z)^{-1} D(z)\big]\Big)^{-1},
$$

and that the instrument $h^*(z) = D(z)' / \Omega(z)$ attains it. The proof is two lines. Let $a = \mathbb{E}[hD]^{-1} h$ and $b = V^* h^*$. Then $\mathbb{E}[a\,\Omega\, b'] = \mathbb{E}[hD]^{-1}\mathbb{E}[h D] V^* = V^*$ and $\mathbb{E}[b\, \Omega\, b'] = V^*$, so

\begin{equation}
V(h) - V^* = \mathbb{E}\big[(a - b)\, \Omega\, (a - b)'\big] \succeq 0 .
(\#eq:mliv-bound-gap)
\end{equation}

The gap is a weighted mean square distance between the instrument you used and the optimal one, which is why a learning algorithm that gets close to $h^*$ in mean square gets close to the bound.

Two special cases organize everything that follows. In the linear model, $\partial\rho/\partial\theta' = -x'$, so $D(z) = -\mathbb{E}[x \mid z]'$ and

$$
h^*(z) \propto \frac{\mathbb{E}[x \mid z]}{\sigma^2(z)}, \qquad \sigma^2(z) = \mathbb{E}[\varepsilon^2 \mid z] .
$$

Under conditional homoskedasticity the optimal instrument is just the best prediction of the endogenous regressors from the instruments (and the exogenous regressors, which are their own predictions). Building the instrument is then an ordinary supervised learning problem: predict $x$ from $z$ as well as possible. Under heteroskedasticity the prediction must be reweighted by $1/\sigma^2(z)$, and prediction accuracy alone no longer identifies the best instrument. In nonlinear models such as random-coefficients demand, $D(z)$ is the conditional expectation of the derivative of the structural error with respect to the nonlinear parameters, which depends on $\theta_0$ itself [@newey1990efficient; @reynaert2014improving]. That dependence is why the paper needs a more general algorithm than "predict $x$."

#### Learning the Instrument: A Bilevel Criterion

Parameterize a class of instrument functions $H(z; \phi)$: a lasso or ridge index, a spline basis, a forest, a neural network. The paper proposes choosing $\phi$ to minimize the estimated variance of the very estimator the instrument feeds:

\begin{equation}
\begin{aligned}
\min_{\phi}\;& \operatorname{tr}\, \hat V_n\big(\hat\theta(\phi), \phi\big) \\
\text{s.t.}\;& \hat\theta(\phi) = \arg\min_\theta \Big[\tfrac1n \textstyle\sum_i \rho(w_i;\theta) H(z_i;\phi)\Big]' \\
&\qquad\qquad\qquad\quad W_n \Big[\tfrac1n \textstyle\sum_i \rho(w_i;\theta) H(z_i;\phi)\Big],
\end{aligned}
(\#eq:mliv-bilevel)
\end{equation}

where $\hat V_n$ is the sandwich $(\hat G' W \hat G)^{-1} \hat G' W \hat S W \hat G (\hat G' W \hat G)^{-1}$ evaluated at $(\hat\theta(\phi), \phi)$. The outer problem picks the instrument; the inner problem is the GMM estimation that the instrument induces. The two are coupled because the variance depends on residuals, and the residuals depend on the estimate. The paper solves \@ref(eq:mliv-bilevel) by gradient descent on $\phi$, with the total derivative

$$
\frac{d\, \operatorname{tr}\hat V}{d\phi} = \frac{\partial\, \operatorname{tr}\hat V}{\partial \phi} + \frac{\partial\, \operatorname{tr}\hat V}{\partial \theta}\, \frac{\partial \hat\theta}{\partial \phi},
\qquad
\frac{\partial \hat\theta}{\partial \phi} = -\big(\nabla_{\theta\theta} \hat Q\big)^{-1} \nabla_{\theta\phi} \hat Q
$$

from the implicit function theorem applied to the inner first-order condition. Re-solving the inner GMM problem after every outer step is expensive, so the paper's practical version takes a few "lazy" outer steps with $\theta$ held fixed, then updates $\theta$ with a few Gauss-Newton steps, $\theta_{j} = \theta_{j-1} + (F'WF)^{-1} F' W \hat f_n(\theta_{j-1})$ with $F = -\hat G_n$, and alternates. Early stopping on a validation split regularizes the outer problem, exactly as in neural network training.

What does the criterion find? Inside a linear sieve the bilevel problem has a closed form that makes the answer transparent. Let $H(z;\Phi) = B(z)\Phi$ for a basis $B(z)$ of dimension $L$ (splines, polynomials, dummies) and an $L \times p$ coefficient matrix $\Phi$, and write $A = \mathbb{E}[\rho^2 B B']$ and $C = \mathbb{E}[B\, \partial\rho/\partial\theta']$. Then

$$
V(\Phi) = (\Phi' C)^{-1} \Phi' A \Phi\, (C'\Phi)^{-1},
$$

and the same argument as \@ref(eq:mliv-bound-gap) shows it is minimized at $\Phi^* = A^{-1} C$, with $V(\Phi^*) = (C' A^{-1} C)^{-1}$. That is the variance of efficient two-step GMM that uses all $L$ basis functions as instruments with weight matrix $A^{-1}$. So within a sieve the variance-minimizing instrument is the efficient GMM instrument [@newey1990efficient], and the alternation "estimate $\theta$, form residuals, set $\Phi = \hat A(\theta)^{-1}\hat C$" is the exact solution of the lazy update. The learning formulation earns its keep when the class is not linear in parameters, or when $L$ would be far too large for GMM with $L$ instruments, because the learned instrument always enters the second stage as $p$ instruments, however rich the class that produced it.

#### Why the Instrument Must Be Learned Out of Sample

Suppose we learn $\hat\phi$ on the full sample $\mathcal{D}$ and then estimate with $H(z_i;\hat\phi)$ on the same $\mathcal{D}$. The instrument now depends on every $x_j$ in the sample, including $x_i$, and $x_i$ contains the first-stage error $v_i$ that is correlated with $\varepsilon_i$. So $\mathbb{E}[\varepsilon_i H(z_i;\hat\phi(\mathcal{D}))] \neq 0$. In the limit of a learner flexible enough to interpolate, $H(z_i;\hat\phi) = x_i$ and the IV estimator is OLS, which is the many-instruments problem in its purest form. Lasso and ridge only slow this down.

The MLIV recipe removes the dependence by cross-fitting:

1.  Partition the sample into $K$ folds $\mathcal{D}_1, \dots, \mathcal{D}_K$.
2.  For each fold $k$, learn $\hat\phi_k$ on the excluded data $\mathcal{D}_k^c$ only. Any tuning (penalty, depth, number of gradient steps, choice among learners) is done by cross-validation inside $\mathcal{D}_k^c$. In the published online appendix this inner loop is a nested cross-validation: $\mathcal{D}_k^c$ is split into sub-folds, every learner and hyperparameter combination in a pre-specified grid is scored by its average validation loss, and the winner is refit on all of $\mathcal{D}_k^c$.
3.  Construct $\hat z_i = H(z_i; \hat\phi_{k(i)})$ for each $i \in \mathcal{D}_k$, where $k(i)$ is the fold containing $i$.
4.  Estimate $\theta$ by GMM on the pooled sample with instruments $\hat z_i$.

The validity of the constructed instrument now follows in one line [@singh2026machine, Lemma 6 of the manuscript]. For $i \in \mathcal{D}_k$, the learned parameters are a function of $\mathcal{D}_k^c$, which is independent of observation $i$, so

$$
\mathbb{E}\big[\rho(w_i;\theta_0)\, H(z_i; \hat\phi_k)\big]
= \mathbb{E}\Big[H(z_i;\hat\phi_k)\; \mathbb{E}\big[\rho(w_i;\theta_0) \mid z_i, \mathcal{D}_k^c\big]\Big] = 0 .
$$

The leakage is not reduced; it is gone. The recipe has two familiar ancestors. With $K = 2$ and a linear first stage it is split-sample IV [@angrist1995split], and with $K = n$ it is the jackknife IV estimator [@angrist1999jackknife] of Section \@ref(sec-estimation), here with an arbitrary learner in place of OLS. What it adds is the reduction of all candidate instruments to $p$ learned ones, one per parameter. That matters because the leading finite-sample bias of 2SLS grows with the number of instruments $J$. In the approximation of @hahn2002new,

$$
\mathbb{E}[\hat\beta_{2SLS}] - \beta \approx \frac{J\, \sigma_{\varepsilon v}}{n\, R^2\, \operatorname{var}(x)} ,
$$

so a learned instrument with the same first-stage $R^2$ as $J$ selected instruments carries roughly $1/J$ of the bias.

#### Asymptotic Theory

The paper's theory builds on the cross-fitting arguments of @chernozhukov2018double and the GMM conditions of @newey1994large. The assumptions on the learner are mild:

-   Assumption 1 (a mean-square limit exists). For some $\bar\phi$ and each fold, $\int \| h(z;\bar\phi) - h(z;\hat\phi_k) \|^2 dP_0 \xrightarrow{p} 0$.
-   Assumption 2 (the limit is optimal). The same holds with $\bar\phi$ replaced by the optimal $\phi_0$, so the learner is mean-square consistent for $h^*$.

Under Assumption 1, standard identification, continuity, dominance, and bounded fourth moments, $\hat\theta_{MLIV}$ is consistent (Theorem 1 of the manuscript), and under Assumptions 1 to 3 (the third is a Lipschitz condition that makes the Jacobian converge) it is asymptotically normal with the usual GMM sandwich, $\sqrt{n}(\hat\theta - \theta_0) \xrightarrow{d} N\big(0, (G'WG)^{-1}G'WSW G(G'WG)^{-1}\big)$ (Theorem 2), where $G$ and $S$ are evaluated at the limiting instrument. The plug-in sandwich is consistent for that variance (Theorem 3). If Assumption 2 also holds, the variance is $V^*$ and the estimator is semiparametrically efficient.

The key step, Lemma 3 of the manuscript, is that learning the instrument has no first-order effect on the sample moment:

$$
\sqrt{n}\, \hat f(\theta_0) = \frac{1}{\sqrt n} \sum_{i=1}^n \rho(w_i;\theta_0)\, h(z_i;\phi_0) + o_p(1) .
$$

The proof is worth seeing because it shows why MLIV needs less than double machine learning does. Define $\Delta_i = \rho(w_i;\theta_0)\big[h(z_i;\hat\phi_k) - h(z_i;\phi_0)\big]$ for $i \in \mathcal{D}_k$. Conditional on $\mathcal{D}_k^c$ the $\Delta_i$ are independent with mean zero, so

$$
\begin{aligned}
\mathbb{E}\Big[\Big(\tfrac{1}{\sqrt n}\textstyle\sum_{i\in\mathcal{D}_k} \Delta_i\Big)^2 \,\Big|\, \mathcal{D}_k^c\Big]
&= \frac{1}{n}\sum_{i \in \mathcal{D}_k} \mathbb{E}[\Delta_i^2 \mid \mathcal{D}_k^c] \\
&\le \frac1K \Big(\mathbb{E}[\rho^4]\Big)^{1/2} \Big(\int \big(h(z;\hat\phi_k) - h(z;\phi_0)\big)^4 dP_0\Big)^{1/2},
\end{aligned}
$$

which vanishes under mean-square consistency (with bounded instruments), and the conditional Markov inequality finishes the argument. No rate of convergence appears. In the partially linear IV model of @chernozhukov2018double (Section \@ref(sec-dml-ajr)), the learned nuisance functions enter the moment nonlinearly through the residualized outcome and treatment, the product of their estimation errors appears in the remainder, and each must converge faster than $n^{-1/4}$. Here the instrument enters linearly, multiplied by a residual that is conditionally mean zero, so the moment is insensitive to the instrument in every direction, not only locally: $\mathbb{E}[\rho(w;\theta_0)\, h(z)] = 0$ for all $h$. A slow or even inconsistent learner costs efficiency, never validity. Once exogenous controls are also partialled out with machine learning, the rate conditions return, and the right tool is the DML version.

What the theory does not deliver is protection against weak identification. The numerator of $\hat\theta - \theta_0$ is mean zero by construction; the denominator, $\frac1n \sum_i \hat z_i x_i$, is small when the learned instrument is poor, and then the normal approximation fails exactly as it does for any weak instrument. A learned instrument is still a single instrument whose strength must be reported (the first-stage $F$ of $x$ on $\hat z$) and, when it is marginal, paired with weak-instrument-robust inference that treats $\hat z$ as given, such as the Anderson-Rubin test (Section \@ref(sec-anderson-rubin-approach)) or the tF adjustment (Section \@ref(sec-tf-procedure)). Both remain valid with a cross-fitted instrument because, conditional on the training folds, $\hat z$ is an exogenous instrument like any other.

#### A Reusable Implementation

The function below implements the linear MLIV recipe under the homoskedastic heuristic, with any learner supplied as a pair of fit and predict functions. Because a single random partition into folds is itself a source of variation, it repeats the cross-fitting over `n_splits` partitions and aggregates with the median rule of @chernozhukov2018double: the reported estimate is the median across splits, and the reported standard error adds the across-split dispersion to the within-split variance, $\hat\sigma^2 = \operatorname{med}_s\{\hat\sigma_s^2 + (\hat\theta_s - \hat\theta)^2\}$. It also reports the first-stage $F$ of each split's learned instrument, because a strong median estimate built on instruments that are weak in most splits is not a strong result.


``` r
library(ivreg)

# Cross-fitted machine-learned instrument (linear model, homoskedastic heuristic).
# fit(df) returns a model trained to predict the endogenous variable; pred(m, df)
# returns predictions. The learned instrument is always produced out of fold.
mliv <- function(data, y, x, z, controls = character(0), fit, pred,
                 K = 3, n_splits = 50, seed = 1) {
  ctrl <- if (length(controls)) paste("+", paste(controls, collapse = " + ")) else ""
  one_split <- function(s) {
    set.seed(seed + s)
    fold <- sample(rep(seq_len(K), length.out = nrow(data)))
    zhat <- numeric(nrow(data))
    for (k in seq_len(K)) {
      m <- fit(data[fold != k, c(x, z, controls)])
      zhat[fold == k] <- pred(m, data[fold == k, c(x, z, controls)])
    }
    d <- data; d$zhat_ <- zhat
    iv <- ivreg(as.formula(paste(y, "~", x, ctrl, "| zhat_", ctrl)), data = d)
    fs <- lm(as.formula(paste(x, "~ zhat_", ctrl)), data = d)
    c(est = unname(coef(iv)[x]), se = unname(sqrt(vcov(iv)[x, x])),
      F = unname(summary(fs)$coefficients["zhat_", "t value"]^2))
  }
  draws <- t(sapply(seq_len(n_splits), one_split))
  med <- median(draws[, "est"])
  list(estimate = med,
       se = sqrt(median(draws[, "se"]^2 + (draws[, "est"] - med)^2)),
       median_F = median(draws[, "F"]),
       share_F_above_10 = mean(draws[, "F"] > 10),
       draws = draws)
}
```

#### Demonstration 1: Many Weak Instruments

The paper's first linear design is the one where 2SLS is most clearly broken: $J = 500$ candidate instruments, each individually weak, with a strong signal only in their combination,

$$
\begin{gathered}
y = -0.9 + 0.75\, x + \varepsilon, \qquad x = \pi\, \mathbf{1}' z + v, \qquad z \sim N(0, I_{500}), \\
\begin{pmatrix}\varepsilon\\ v\end{pmatrix} \sim N\!\left(0, \begin{pmatrix}1 & \rho\\ \rho & 1\end{pmatrix}\right),
\end{gathered}
$$

with $n = 1{,}000$, $\pi \in \{0.05, 0.03\}$, and $\rho \in \{0.5, 0.3\}$. Each instrument explains about $\pi^2$ of the variance of $x$, a fraction of a percent, but together they explain $500\pi^2/(500\pi^2 + 1)$: 56 percent when $\pi = 0.05$ and 31 percent when $\pi = 0.03$. The sparsity that post-lasso instrument selection needs [@belloni2012sparse] is absent, and the manuscript reports that lasso selects no instrument in any replication. The MLIV learner is ridge regression, whose penalty is chosen by generalized cross-validation inside each training fold, with $K = 3$ folds. We compare it with OLS, 2SLS and LIML using all 500 instruments, and with the same ridge instrument learned on the full sample instead of out of fold. The Monte Carlo below runs 200 replications per design in parallel and caches the result.


``` r
library(parallel)

mliv_sim_file <- "data/mliv_many_weak_sim.rds"

if (file.exists(mliv_sim_file)) {
  mliv_sim <- readRDS(mliv_sim_file)
} else {
  sim_rep <- function(n, J, pi1, rho, K = 3) {
    # ridge with the penalty chosen by generalized cross-validation, via a thin SVD
    ridge <- function(Z, x, lambdas = 10^seq(-1, 4, length.out = 40)) {
      mz <- colMeans(Z); mx <- mean(x)
      s <- svd(sweep(Z, 2, mz)); uy <- crossprod(s$u, x - mx)
      gcv <- sapply(lambdas, function(l) {
        f <- s$d^2 / (s$d^2 + l)
        rss <- sum((x - mx)^2) - sum(uy^2) + sum(((1 - f) * uy)^2)
        rss / length(x) / (1 - sum(f) / length(x))^2
      })
      l <- lambdas[which.min(gcv)]
      list(mz = mz, mx = mx, beta = drop(s$v %*% (s$d / (s$d^2 + l) * uy)))
    }
    ridge_pred <- function(m, Z) drop(sweep(Z, 2, m$mz) %*% m$beta) + m$mx
    # just-identified IV slope and conventional SE with instrument h (and a constant)
    iv1 <- function(h, x, y) {
      b <- cov(h, y) / cov(h, x)
      e <- (y - mean(y)) - b * (x - mean(x))
      c(b, sqrt(sum(e^2) / (length(y) - 2) * sum((h - mean(h))^2)) /
           abs(sum((h - mean(h)) * (x - mean(x)))))
    }

    z <- matrix(rnorm(n * J), n, J)
    e <- rnorm(n); v <- rho * e + sqrt(1 - rho^2) * rnorm(n)
    x <- drop(z %*% rep(pi1, J)) + v
    y <- -0.9 + 0.75 * x + e

    qz <- qr(cbind(1, z))
    xhat <- qr.fitted(qz, x)
    tsls <- cov(xhat, y) / cov(xhat, x)
    # LIML: kappa is the smallest root of det(W'M_1 W - kappa W'M_Z W) = 0, W = (y, x)
    W <- cbind(y, x)
    M1W <- crossprod(scale(W, scale = FALSE)); MZW <- crossprod(qr.resid(qz, W))
    kap <- min(Re(eigen(solve(MZW, M1W), only.values = TRUE)$values))
    ex <- qr.resid(qz, x); ey <- qr.resid(qz, y)
    liml <- (sum((x - mean(x)) * (y - mean(y))) - kap * sum(ex * ey)) /
            (sum((x - mean(x))^2) - kap * sum(ex^2))

    fold <- sample(rep(1:K, length.out = n)); h <- numeric(n)
    for (k in 1:K) h[fold == k] <- ridge_pred(ridge(z[fold != k, ], x[fold != k]), z[fold == k, ])
    cf <- iv1(h, x, y)
    insample <- iv1(ridge_pred(ridge(z, x), z), x, y)[1]
    fs_F <- summary(lm(x ~ h))$coefficients["h", "t value"]^2

    c(ols = unname(coef(lm(y ~ x))[2]), tsls = tsls, liml = liml,
      ridge_full_sample = insample, mliv = cf[1], mliv_se = cf[2], mliv_F = fs_F)
  }

  grid <- expand.grid(pi1 = c(0.05, 0.03), rho = c(0.5, 0.3), rep = 1:200)
  cl <- makeCluster(max(1, min(14, detectCores() - 2)))
  clusterSetRNGStream(cl, 20261102)
  clusterExport(cl, "sim_rep", envir = environment())
  draws <- parLapply(cl, split(grid, seq_len(nrow(grid))),
                     function(g) sim_rep(1000, 500, g$pi1, g$rho))
  stopCluster(cl)
  mliv_sim <- cbind(grid, do.call(rbind, draws))
  saveRDS(mliv_sim, mliv_sim_file)
}
```



Table: (\#tab:mliv-weak-table)Many weak instruments: bias and RMSE of the slope (true value 0.75), 200 replications per design, with the biases printed in the manuscript's Table 3 for comparison.

| $\pi$| $\rho$|     |   OLS|  2SLS|   LIML| Ridge, full sample| MLIV (cross-fit ridge)| 2SLS bias (paper)| MLIV bias (paper)|
|-----:|------:|:----|-----:|-----:|------:|------------------:|----------------------:|-----------------:|-----------------:|
|  0.05|    0.5|Bias | 0.223| 0.144| -0.001|              0.127|                 -0.004|             0.135|             0.027|
|  0.05|    0.5|RMSE | 0.224| 0.145|  0.033|              0.129|                  0.043|                  |                  |
|  0.05|    0.3|Bias | 0.132| 0.085| -0.001|              0.075|                 -0.005|             0.076|            -0.014|
|  0.05|    0.3|RMSE | 0.134| 0.089|  0.038|              0.079|                  0.042|                  |                  |
|  0.03|    0.5|Bias | 0.346| 0.266| -0.003|              0.233|                 -0.010|             0.255|            -0.081|
|  0.03|    0.5|RMSE | 0.347| 0.267|  0.080|              0.235|                  0.092|                  |                  |
|  0.03|    0.3|Bias | 0.204| 0.156| -0.005|              0.137|                 -0.008|             0.145|            -0.082|
|  0.03|    0.3|RMSE | 0.206| 0.159|  0.086|              0.142|                  0.098|                  |                  |





Three things stand out, and all three match the manuscript qualitatively. First, 2SLS with all 500 instruments is pulled most of the way to OLS, and the pull is stronger when the first stage is weaker, just as the Bekker and Hahn-Hausman approximations predict: our 2SLS biases sit within about 0.01 of the printed ones in every design. Second, the cross-fitted ridge instrument removes essentially all of the bias, and its conventional standard error is honest: in the $\pi = 0.05$, $\rho = 0.5$ design the Monte Carlo standard deviation is 0.043 against an average reported standard error of 0.041, and the 95 percent interval covers in 94 percent of replications. Third, the same ridge instrument learned on the full sample is almost as biased as 2SLS. Ridge is regularized, so it does not interpolate, but it still fits enough of $v_i$ into $\hat z_i$ to carry the endogeneity into the second stage. The cross-fit, not the learner, is what fixes the problem.

The table also holds a result the manuscript does not report. LIML with all 500 instruments, which is consistent under the many-instrument asymptotics of @bekker1994alternative, is as unbiased as MLIV and somewhat more precise in every design. That is no accident: the instruments enter the first stage linearly and the errors are homoskedastic and Gaussian, which is the world LIML is built for, so collapsing the instruments into a learned index buys nothing over it. MLIV's advantage is specific to first stages that are not linear in the candidate instruments, or to error variances that move with them, and that is where the next demonstration goes. A fair benchmark for MLIV in applied work is therefore LIML on the raw instruments, not only 2SLS.

The manuscript's own MLIV biases are larger than ours in the weak $\pi = 0.03$ designs, about $-0.08$, and its printed RMSE equals the absolute bias in several cells even where the reported standard error is several times larger, which cannot both hold. We therefore compare biases only. In our runs the learned instrument's median first-stage $F$ is 379 when $\pi = 0.05$ and 104 when $\pi = 0.03$, so the weaker design is still comfortably identified once the 500 instruments are collapsed into one, and its sampling variance is the main cost: the Monte Carlo standard deviation there is 0.092.

#### Demonstration 2: A Misspecified First Stage and Heteroskedasticity

The published version of the paper makes a pointed empirical claim: political-cycle instruments for advertising look weak (first-stage $F$ below 10 for most product categories) not because the variation is absent, but because the first stage is misspecified, and a learned first stage recovers the variation. The cleanest way to see the mechanism, and the role of the variance criterion \@ref(eq:mliv-bilevel), is a design in which a linear first stage is not merely weak but blind:

$$
\begin{gathered}
y = 1 + 0.5\, x + \sigma(z)\, u, \qquad x = z^2 - \tfrac43 + v, \\
z \sim U(-2, 2), \qquad \sigma(z) = e^{0.6 z}, \qquad \operatorname{corr}(u, v) = 0.6 .
\end{gathered}
$$

Because $z$ is symmetric and the first stage is even, $\operatorname{cov}(z, x) = 0$: the linear instrument has no relevance at all, though $z$ explains more than half the variance of $x$. The structural error is heteroskedastic, so the optimal instrument for the slope is not the prediction of $x$ but $\mathbb{E}[x \mid z]/\sigma^2(z)$. We compare four estimators on the same draws: 2SLS with $z$; MLIV with the homoskedastic heuristic, which learns the projection of $(1, x)$ on a natural spline basis in $z$ out of fold; MLIV with the variance-minimizing criterion, which solves the sieve version of \@ref(eq:mliv-bilevel) in each training fold by the alternation $\hat\Phi = \hat A(\hat\theta)^{-1} \hat C$; and the infeasible oracle that uses $(1, \mathbb{E}[x\mid z])/\sigma^2(z)$.


``` r
library(splines)

het_gen <- function(n) {
  z <- runif(n, -2, 2)
  u <- rnorm(n); v <- 0.6 * u + 0.8 * rnorm(n)
  x <- z^2 - 4 / 3 + v
  data.frame(y = 1 + 0.5 * x + exp(0.6 * z) * u, x = x, z = z)
}

# just-identified IV with instrument matrix W and heteroskedasticity-robust SE
iv_w <- function(W, X, y) {
  WX_inv <- solve(crossprod(W, X))
  th <- drop(WX_inv %*% crossprod(W, y))
  e <- drop(y - X %*% th)
  list(th = th, se = sqrt(diag(WX_inv %*% crossprod(W * e) %*% t(WX_inv))))
}

het_rep <- function(d, K = 3, df = 8, iters = 2) {
  n <- nrow(d); X <- cbind(1, d$x)
  B <- ns(d$z, df = df, intercept = TRUE)
  fold <- sample(rep(1:K, length.out = n))
  W_pred <- W_vmin <- matrix(0, n, 2)
  for (k in 1:K) {
    tr <- fold != k; te <- fold == k
    Bt <- B[tr, ]; Xt <- X[tr, ]; yt <- d$y[tr]
    # homoskedastic heuristic: predict (1, x) from the basis
    Pi <- solve(crossprod(Bt), crossprod(Bt, Xt))
    W_pred[te, ] <- B[te, ] %*% Pi
    # variance-minimizing instrument: Phi = A(theta)^{-1} C, alternating with theta
    th <- iv_w(Bt %*% Pi, Xt, yt)$th
    for (it in seq_len(iters)) {
      e <- drop(yt - Xt %*% th)
      Phi <- solve(crossprod(Bt * e), crossprod(Bt, Xt))
      th <- iv_w(Bt %*% Phi, Xt, yt)$th
    }
    W_vmin[te, ] <- B[te, ] %*% Phi
  }
  lin <- iv_w(cbind(1, d$z), X, d$y)
  pred <- iv_w(W_pred, X, d$y)
  vmin <- iv_w(W_vmin, X, d$y)
  orc <- iv_w(cbind(1, d$z^2 - 4 / 3) / exp(1.2 * d$z), X, d$y)
  c(linear_2sls = lin$th[2], mliv_predict = pred$th[2], mliv_varmin = vmin$th[2],
    oracle = orc$th[2], se_predict = pred$se[2], se_varmin = vmin$se[2])
}

set.seed(11)
het <- as.data.frame(t(replicate(500, het_rep(het_gen(1000)))))
het_est <- c("linear_2sls", "mliv_predict", "mliv_varmin", "oracle")
knitr::kable(
  data.frame(estimator = c("2SLS, linear in z", "MLIV, predict x", "MLIV, minimize variance",
                           "Oracle optimal instrument"),
             bias = sapply(het_est, function(m) mean(het[[m]]) - 0.5),
             mc_sd = sapply(het_est, function(m) sd(het[[m]])),
             median_abs_error = sapply(het_est, function(m) median(abs(het[[m]] - 0.5)))),
  digits = 3, row.names = FALSE,
  caption = "Misspecified and heteroskedastic design: slope estimates (true value 0.5), 500 replications, n = 1,000.")
```



Table: (\#tab:mliv-het-demo)Misspecified and heteroskedastic design: slope estimates (true value 0.5), 500 replications, n = 1,000.

|estimator                 |   bias|  mc_sd| median_abs_error|
|:-------------------------|------:|------:|----------------:|
|2SLS, linear in z         |  1.392| 15.360|            0.954|
|MLIV, predict x           |  0.001|  0.044|            0.031|
|MLIV, minimize variance   | -0.002|  0.018|            0.011|
|Oracle optimal instrument | -0.001|  0.017|            0.011|



<div class="figure" style="text-align: center">
<img src="34-instrumental_var_files/figure-html/mliv-het-plot-1.png" alt="Three density curves of the estimated slope, with a dashed vertical line at the true value of 0.5. The curve for the instrument that minimizes variance nearly coincides with the oracle, and both are narrow, lying between about 0.44 and 0.55. The curve for the instrument that predicts the regressor has the same center but is much wider, running from about 0.38 to 0.63." width="90%" />
<p class="caption">(\#fig:mliv-het-plot)Sampling distributions of the slope under the two learned instruments and the oracle optimal instrument. The linear instrument is omitted because its estimates are spread over the real line.</p>
</div>



The linear instrument identifies nothing: its estimates have a Monte Carlo standard deviation of 15, for a slope of 0.5. Any flexible first stage fixes the identification problem, and the cross-fitted spline projection is unbiased with an honest standard error (95 percent coverage 97 percent). But it is not efficient. Predicting $x$ well is the right target only under homoskedasticity, and here the variance-minimizing instrument, which reweights by the inverse conditional variance it learns from the training residuals, is 2.4 times more precise and indistinguishable from the oracle (coverage 93 percent). This is the practical content of the distinction between the paper's general criterion and its linear heuristic: when the error variance moves with the instruments, which is the rule in market-level data where big and small markets share a model, the instrument should be chosen for the estimator's precision, not for its prediction score.

#### Replication: The Colonial Origins of Comparative Development

The manuscript's empirical application revisits @acemoglu2001colonial, the institutions-and-growth regressions whose single instrument, log settler mortality, becomes weak once the neo-Europes are dropped or continent dummies are added. In the published article this application moves to the online appendix, with the same numbers. Log GDP per capita in 1995 is regressed on average protection against expropriation risk, instrumented by log settler mortality, across six specifications from AJR's Table 4. The MLIV first stage replaces log mortality with a learned function of it. The paper's nested cross-validation selects a random forest, so we use a random forest directly, with three-fold cross-fitting as in the paper. Unlike the paper, which reports one partition, we repeat the partition 200 times and report the distribution, because with 64 countries each fold has about 21.


``` r
library(ranger)
data(AJR, package = "hdm")

ajr_specs <- list(
  "(1) Base" = list(x = character(0), keep = rep(TRUE, 64)),
  "(2) + latitude" = list(x = "Latitude", keep = rep(TRUE, 64)),
  "(3) No neo-Europes" = list(x = character(0), keep = AJR$Neo == 0),
  "(4) No neo-Europes + latitude" = list(x = "Latitude", keep = AJR$Neo == 0),
  "(5) Continents" = list(x = c("Africa", "Asia", "Namer", "Samer"), keep = rep(TRUE, 64)),
  "(6) Continents + latitude" = list(x = c("Latitude", "Africa", "Asia", "Namer", "Samer"),
                                     keep = rep(TRUE, 64)))

tsls_ajr <- function(d, controls) {
  ctrl <- if (length(controls)) paste("+", paste(controls, collapse = " + ")) else ""
  iv <- ivreg(as.formula(paste("GDP ~ Exprop", ctrl, "| logMort", ctrl)), data = d)
  fs <- lm(as.formula(paste("Exprop ~ logMort", ctrl)), data = d)
  c(est = unname(coef(iv)["Exprop"]), se = unname(sqrt(vcov(iv)["Exprop", "Exprop"])),
    F = unname(summary(fs)$coefficients["logMort", "t value"]^2))
}

rf_fit <- function(df) ranger(Exprop ~ logMort, data = df, num.trees = 500,
                              min.node.size = 5, seed = 1)
rf_pred <- function(m, df) predict(m, df)$predictions

ajr_file <- "data/mliv_ajr_splits.rds"
if (file.exists(ajr_file)) {
  ajr_mliv <- readRDS(ajr_file)
} else {
  ajr_mliv <- lapply(ajr_specs, function(s)
    mliv(AJR[s$keep, ], y = "GDP", x = "Exprop", z = "logMort", controls = s$x,
         fit = rf_fit, pred = rf_pred, K = 3, n_splits = 200, seed = 2026))
  saveRDS(ajr_mliv, ajr_file)
}
ajr_tsls <- sapply(ajr_specs, function(s) tsls_ajr(AJR[s$keep, ], s$x))
```



Table: (\#tab:mliv-ajr-table)AJR Table 4 with log settler mortality and with a cross-fitted random forest instrument. 'Paper' columns are the 2021 manuscript's Table 7, reprinted unchanged in the published online appendix, from a single partition; our MLIV columns summarize 200 partitions.

|Specification                 | 2SLS (AJR)| 2SLS (ours)|   SE| F (ours)| MLIV (paper)| F (paper)| MLIV median|   SE|    5%|  95%| Median F| Share F > 10|
|:-----------------------------|----------:|-----------:|----:|--------:|------------:|---------:|-----------:|----:|-----:|----:|--------:|------------:|
|(1) Base                      |       0.94|        0.92| 0.15|    23.34|         0.72|     28.68|        0.87| 0.18|  0.77| 1.02|    15.64|         0.86|
|(2) + latitude                |       1.00|        0.97| 0.20|    15.93|         0.68|     18.86|        0.91| 0.24|  0.77| 1.15|     9.40|         0.46|
|(3) No neo-Europes            |       1.28|        1.24| 0.34|     8.89|         0.85|     11.57|        1.46| 1.00| -1.02| 4.81|     1.55|         0.00|
|(4) No neo-Europes + latitude |       1.21|        1.22| 0.35|     8.17|         0.78|     10.67|        1.44| 1.12| -1.11| 5.28|     1.25|         0.00|
|(5) Continents                |       0.98|        0.93| 0.28|     6.34|         0.77|     12.29|        1.04| 0.41|  0.80| 1.78|     4.09|         0.01|
|(6) Continents + latitude     |       1.11|        1.04| 0.41|     3.85|         0.79|      8.72|        1.19| 0.62|  0.84| 3.11|     2.16|         0.00|



<div class="figure" style="text-align: center">
<img src="34-instrumental_var_files/figure-html/mliv-ajr-plot-1.png" alt="Six histograms of 200 estimates each. The base specification and the one that adds latitude are tightly clustered just below 1. The two specifications without the neo-Europes are widely spread from about 1 to 3, with bars piled at both truncation limits. The two specifications with continent indicators peak near 1 and have a long right tail. In every panel the solid line lies to the right of the dashed line." width="90%" />
<p class="caption">(\#fig:mliv-ajr-plot)MLIV estimates of the effect of institutions across 200 random three-fold partitions, by specification. Solid line: 2SLS with log settler mortality. Dashed line: the single-partition MLIV estimate printed in the manuscript. The axis is truncated at -1 and 4.</p>
</div>



The 2SLS columns reproduce AJR's pattern from the extract of their data distributed with the `hdm` package, though not to the third decimal: the base estimate is 0.924 against the printed 0.944, and the gaps in the other columns run from about $-0.01$ to 0.07. The MLIV columns do not reproduce the manuscript. The manuscript's learned instrument is stronger than log mortality in every specification (first-stage $F$ of 28.7 against 22.9 in the base sample) and its estimates are lower and more stable, around 0.7 to 0.85. In our 200 partitions the cross-fitted forest instrument is weaker than log mortality, not stronger: a median $F$ of 15.6 against 23.3 in the base sample, and 1.6 against 8.9 without the neo-Europes, where it clears 10 in none of the 200 partitions. The estimates move a great deal with the partition, and in the weak specifications their 90 percent range runs from negative values to several times the 2SLS estimate. Nor is the manuscript's result a lucky draw from this distribution: its single-partition estimate lies below our 5th percentile in 4 of the six specifications. Neither the manuscript nor the published appendix reports enough detail (the features given to the forest, its tuning grid, the partition, or how the first-stage $F$ of a cross-fitted instrument was computed) to locate the difference.

The reason is not a coding detail but the economics of the method. MLIV gains when the learner can find structure in the instruments that a linear first stage misses: many weak instruments that only matter together, a nonlinearity, heteroskedasticity. AJR have one instrument whose relationship with expropriation risk is close to linear, so the forest has nothing to discover, and it pays two costs a linear first stage does not. It estimates a step function from about 43 countries per training fold, and each country's instrument comes from a model that never saw it. A linear first stage on log mortality is already very nearly the optimal instrument here, and no learner can improve on the optimal instrument. The general lesson is the one Section \@ref(sec-dml-robustness) draws for double machine learning in the same data: with 64 observations, any procedure that depends on a random partition has to be reported over many partitions, and a single partition is an anecdote.

A second lesson concerns interpretation. If the effect of institutions differs across countries, a different instrument identifies a different weighted average of country effects (Section \@ref(sec-iv-heterogeneity)), so an MLIV estimate that differs from the 2SLS estimate need not mean that one is biased. MLIV's efficiency theory is for a model with a common $\theta_0$; under heterogeneity, the learned instrument also chooses the estimand.

#### Using MLIV in Practice

The workflow that makes an MLIV estimate defensible to a referee, or to opposing counsel, follows from the theory above.

1.  Defend strong exogeneity. State why $\mathbb{E}[\varepsilon \mid z] = 0$, not only $\mathbb{E}[z\varepsilon] = 0$, since the learner will exploit nonlinear features of $z$. If only linear exogeneity is defensible, restrict the learner class to linear indices.
2.  Pre-specify the learner library and the tuning protocol. Choose among learners by cross-validation inside each training fold, never by looking at the second-stage estimate. Searching over learners, seeds, and fold counts for a strong first stage or a significant coefficient is specification search with extra steps.
3.  Cross-fit, always. The demonstration above shows that a regularized learner fit on the full sample keeps most of the bias of 2SLS.
4.  Repeat the partition and report its distribution. Use the median estimate with the dispersion-adjusted standard error, and show the share of partitions in which the learned instrument is strong.
5.  Report instrument strength for the learned instrument, and when it is marginal use weak-instrument-robust inference with the learned instrument held fixed.
6.  Use the variance criterion when heteroskedasticity is plausible. The homoskedastic heuristic, predict $x$, is valid but can be far from efficient.
7.  Compare with the conventional estimator. A large gap between MLIV and 2SLS on the raw instruments is information: under constant effects it signals first-stage misspecification or weak-instrument bias, and under heterogeneous effects it signals a change in the complier population.

Where this matters most in industry and policy work is in the two settings the published paper studies. Demand estimation for merger review, pricing, and welfare analysis relies on instruments built from rivals' product characteristics or from cost shifters in other markets [@berry1995automobile; @nevo2001measuring], whose relevance for the nonlinear taste-heterogeneity parameters is notoriously weak [@reynaert2014improving]. And advertising-effectiveness studies lean on instruments, such as Hausman-type ad costs in other markets or the crowd-out of commercial advertising by political campaigns, that are many, individually weak, and related to ad spending in ways no one would write down as linear (compare the single-source design in Section \@ref(sec-single-source-tv-iv), which builds its instrument from when an ad airs within a show instead). In both settings the candidate instruments are already accepted as exogenous by the literature, and the question is only how much of their variation the analyst manages to use. That is exactly the question MLIV answers, and the cross-fitting discipline is what makes the answer survive scrutiny.

------------------------------------------------------------------------

## Heterogeneous Effects and What IV Estimates {#sec-iv-heterogeneity}

The [framework](#sec-iv-framework) at the start of this chapter established that once treatment effects vary across units, IV recovers a local average treatment effect for compliers rather than a population average. This section follows that result through its consequences: what happens when several instruments each move a different group of compliers, how the marginal treatment effect unifies the estimands that different instruments deliver, what two-stage least squares averages over when the treatment is continuous, and how to read an IV estimate when the outcome has a mass at zero. The validity checks in the next section lean on these ideas, because an instrument that identifies a different parameter can look exactly like an instrument that is invalid.

### Heterogeneous Effects in IV Estimation

#### Constant vs. Heterogeneous Treatment Effects

The standard instrumental variables framework assumes that the causal effect of an endogenous regressor $D_i$ on an outcome $Y_i$ is constant across individuals, i.e.:

$$
Y_i = \beta_0 + \beta_1 D_i + u_i
$$

This implies homogeneous treatment effects, where $\beta_1$ is a structural parameter that applies uniformly to all individuals $i$ in the population. We refer to this as the homogeneous treatment effects model, and it underlies the traditional IV assumptions:

-   Linearity with a constant effect $\beta_1$.

-   Instrument relevance: $\mathrm{Cov}(Z_i, D_i) \ne 0$.

-   Instrument exogeneity: $\mathrm{Cov}(Z_i, u_i) = 0$.

Under these assumptions, the IV estimator $\hat{\beta}_1^{IV}$ consistently estimates the causal effect $\beta_1$.

#### Heterogeneous Treatment Effects and the Problem for IV

In practice, treatment effects often vary across individuals. That is, the effect of $D_i$ on $Y_i$ depends on the individual's characteristics or other unobserved factors:

$$
Y_i = \beta_{1i} D_i + u_i
$$

Here, $\beta_{1i}$ represents the individual-specific causal effect, and the population [Average Treatment Effect] is:

$$
ATE = \mathbb{E}[\beta_{1i}]
$$

In the presence of treatment effect heterogeneity, the IV estimator $\hat{\beta}_1^{IV}$ does not, in general, estimate the ATE. Instead, it estimates a weighted average of the heterogeneous treatment effects, with weights determined by the instrumental variation in the data.

This distinction is critical:

-   OLS estimates a weighted average treatment effect, with weights depending on the variance of $D_i$, only when $D_i$ is as good as randomly assigned given the controls. Otherwise it also contains selection bias.

-   IV estimates a [Local Average Treatment Effect](#sec-local-average-treatment-effects) (LATE), depending on the instrument $Z_i$.

When there is one endogenous regressor $D_i$ and one instrument $Z_i$, both binary variables, we can interpret the IV estimator as the [Local Average Treatment Effect](#sec-local-average-treatment-effects) under specific assumptions. The setup is:

$$
Y_i = \beta_0 + \beta_{1i} D_i + u_i
$$

-   $D_i \in \{0, 1\}$: The treatment indicator.
-   $Z_i \in \{0, 1\}$: The binary instrument.

Assumptions for the LATE Interpretation

1.  [Instrument Exogeneity](#sec-exogeneity-assumption)

$$
Z_i \perp (u_i, \beta_{1i}, v_i)
$$

-   The instrument is as good as randomly assigned, and is independent of the structural error term $u_i$, the individual effect $\beta_{1i}$, and the unobserved determinants $v_i$ that affect treatment selection.

2.  [Relevance](#sec-relevance-assumption)

$$
\mathbb{P}(D_i = 1 | Z_i = 1) \ne \mathbb{P}(D_i = 1 | Z_i = 0)
$$

-   The instrument must affect the likelihood of receiving treatment $D_i$.

3.  [Monotonicity](#sec-monotonicity-assumption) [@imbens1994identification]

$$
D_i(1) \ge D_i(0) \quad \forall i
$$

-   There are no defiers: no individual who takes the treatment when $Z_i = 0$ but does not take it when $Z_i = 1$.

-   Monotonicity cannot be verified and must be defended on theoretical grounds, although together with instrument validity it has testable implications (Section \@ref(sec-instruments-disagree)).

Under these assumptions, $\hat{\beta}_1^{IV}$ estimates the [Local Average Treatment Effect](#sec-local-average-treatment-effects):

$$
LATE = \mathbb{E}[\beta_{1i} | \text{Compliers}]
$$

-   Compliers are individuals who receive the treatment when $Z_i = 1$, but not when $Z_i = 0$.
-   Local refers to the fact that the estimate pertains to this specific subpopulation of compliers.

**Implications**:

-   The LATE is not the ATE, unless treatment effects are homogeneous, or the complier subpopulation is representative of the entire population.
-   Different instruments define different complier groups, leading to different LATEs.

#### Multiple Instruments and Multiple LATEs

When we have multiple instruments $Z_i^{(1)}, Z_i^{(2)}, \dots, Z_i^{(m)}$, each can induce different complier groups:

-   Each instrument has its own LATE, corresponding to its own group of compliers.

-   If heterogeneous treatment effects exist, these LATEs may differ.

In an overidentified model, where $m > k$, the 2SLS estimator imposes the assumption that all instruments identify the same causal effect $\beta_1$. This leads to the moment conditions:

$$
\mathbb{E}[Z_i^{(j)}(Y_i - D_i \beta_1)] = 0 \quad \forall j = 1, \dots, m
$$

If instruments identify different LATEs:

-   These moment conditions can be inconsistent with one another.

-   The Sargan-Hansen J-test may reject, even though each instrument is valid (i.e., exogenous and relevant).

> **Key Insight**: The J-test rejects because the homogeneity assumption is violated, not because instruments are invalid in the exogeneity sense.

#### Illustration: Multiple Instruments, Different LATEs

Consider the following example:

-   $Z_i^{(1)}$ identifies a LATE of 1.0.

-   $Z_i^{(2)}$ identifies a LATE of 2.0.

-   If both instruments are included in an overidentified IV model, the 2SLS estimator tries to reconcile these LATEs as if they were identifying the same $\beta_1$, leading to:

    -   An average of these LATEs.

    -   A possible rejection of the overidentification restrictions via the J-test.

This scenario is common in:

-   **Labor economics** (e.g., different instruments for education identify different populations).

-   **Marketing and pricing experiments** (e.g., different price instruments impact different customer segments).

#### Practical Implications for Empirical Research

1.  Be Clear About Whose Effect You're Estimating

-   Different instruments often imply different complier groups.
-   Understanding who the compliers are is essential for policy implications.

2.  Interpret the J-Test Carefully

-   A rejection may indicate treatment effect heterogeneity, not necessarily instrument invalidity.
-   Supplement the J-test with:
    -   Subgroup analysis.
    -   Sensitivity analysis.
    -   Local Instrumental Variable or Marginal Treatment Effects frameworks.

3.  Use Structural Models When Needed

-   If you need an ATE, consider parametric or semi-parametric structural models that explicitly model heterogeneity.

4.  Don't Assume LATE = ATE

-   Be cautious in generalizing LATE estimates beyond the complier subpopulation.

#### Beyond LATE

The presence of heterogeneous treatment effects ($\beta_{1i}$ varying across individuals) raises a fundamental challenge for causal inference using IV methods. As we have seen, the traditional IV estimator identifies the [Local Average Treatment Effect](#sec-local-average-treatment-effects) (LATE) under certain assumptions. However, this approach implicitly adopts a **reverse engineering** strategy: it uses classical linear IV estimators designed under homogeneity, acknowledges their likely misspecification in the presence of unobserved heterogeneity, and interprets the resulting estimate in terms of a LATE.

This strategy has been highly influential and remains central to empirical work. Nevertheless, it comes with limitations:

-   The interpretation depends critically on the specific instrument used (i.e., the definition of the complier group).
-   It cannot recover the [Average Treatment Effect] (ATE) or other policy-relevant parameters unless strong additional assumptions hold.

#### Forward Engineering: The Marginal Treatment Effect

In contrast, recent work, including that of @mogstad2024instrumental, emphasizes a *forward engineering* approach. Rather than adapting estimators designed under homogeneity, this strategy builds models and estimators that explicitly allow for unobserved heterogeneity in treatment effects from the outset.

A key framework in this approach is the **Marginal Treatment Effect (MTE)** [@heckman2005structural], which builds on earlier selection models [@gronau1974wage; @heckman1979sample]. The idea is to model the treatment decision as the result of a latent index:

$$
D_i = \mathbb{1}[v_i \leq Z_i'\pi] = \mathbb{1}[U_i \leq P(Z_i)], \qquad U_i = F_v(v_i) \sim \text{Uniform}(0,1)
$$

and to let the treatment effect vary with unobserved selection variables. The MTE is then defined as:

$$
\text{MTE}(u) = \mathbb{E}[Y_i(1) - Y_i(0) | U_i = u]
$$

where $U_i$ is the unobserved resistance to treatment and $P(Z_i)$ is the propensity score. This function traces out how the treatment effect varies across individuals with different propensities to receive treatment, and it underlies other average effects such as:

-   ATE: $\int_0^1 \text{MTE}(u)  du$
-   LATE: average of MTE over complier margin
-   TT and TUT: other weighted averages of MTE

Comparison of IV, LATE, and MTE Approaches is summarized in Table \@ref(tab:iv-late-vs-mte).

| Feature                  | Traditional IV (LATE) | MTE / Selection Models                            |
|-------------------|------------------|------------------------------------|
| Assumes constant effects | Implicitly violated   | Explicitly allows heterogeneity                   |
| Interpretation           | LATE for compliers    | MTE curve + all average treatment effects         |
| Data requirements        | Instrument + outcome  | Richer variation in instrument (e.g., continuous) |
| Estimation complexity    | Low (2SLS)            | Higher (requires modeling selection)              |

Table: (\#tab:iv-late-vs-mte) Traditional IV (LATE) versus marginal treatment effect (MTE) and selection-model approaches under heterogeneous effects.

The MTE framework also connects to:

-   [**Control function methods**](#sec-control-function-approach): which account for selection via inclusion of latent variables (e.g., residuals) in outcome equations.
-   Partial identification / bounding methods: which avoid strong parametric assumptions and seek informative bounds on treatment effects.

Two results sharpen what this program buys. The first concerns overidentified designs. The familiar reading of 2SLS as a positively weighted average of LATEs rests on the Imbens-Angrist monotonicity condition, and @mogstad2021causal show that with several instruments this condition holds only if units respond to the instruments in an essentially homogeneous way. They replace it with *partial monotonicity*, the weaker condition that each instrument moves treatment in the same direction for every unit while the other instruments are held fixed. Under partial monotonicity some 2SLS weights can be negative, so the paper gives conditions, checkable in the data, under which they are all positive. When those conditions fail, the 2SLS estimand can fall outside the range spanned by the underlying LATEs, sign flips included, so the sensible report is the set of just-identified estimates one instrument at a time, with the overidentified combination presented as a summary rather than as a parameter anyone should interpret.

The second concerns extrapolation. Once the MTE curve is the target, moving from the complier margin to a policy-relevant parameter need not be an all-or-nothing parametric exercise. @mogstad2018using recast it as partial identification: the analyst states which shape restrictions on the MTE curve they are prepared to defend, such as boundedness, monotonicity in the unobserved resistance to treatment, or smoothness of a low-order polynomial, and a linear program returns the sharp bounds those restrictions imply for the target parameter. The output is an interval that widens as the assumptions weaken, which is a more honest object than a point estimate resting on a functional form nobody is willing to argue for.

These newer strategies reflect a shift in modern econometrics: away from treating unobserved heterogeneity as a nuisance, and toward modeling it directly for richer causal inference.

Understanding these two strategies helps practitioners choose appropriate methods based on:

-   Their identifying assumptions.
-   The richness of their instruments.
-   Their target estimand (e.g., ATE, LATE, MTE).
-   Their willingness to model the selection process.

Researchers should be cautious in interpreting IV estimates as general causal effects, especially when heterogeneous treatment effects are likely and the choice of instrument strongly influences the complier population.

------------------------------------------------------------------------

### Treatment Intensity

Two-Stage Least Squares is a powerful method for estimating the average causal effect when treatment intensity varies across units. Rather than simple binary treatment (treated vs. untreated), many empirical applications involve treatments that can take on a range of values. TSLS can identify causal effects in these settings, capturing "a weighted average of per-unit treatment effects along the length of a causal response function" [@angrist1995two, p. 431].

Common examples of treatment intensity include:

-   **Drug dosage** (e.g., milligrams administered)
-   **Hours of exam preparation** on test performance [@powers1984effects]
-   **Cigarette consumption** (e.g., packs per day) on infant birth weights [@permutt1989simultaneous]
-   **Years of education** and their effect on earnings
-   **Class size** and its impact on student test scores [@angrist1999using]
-   **Sibship size** and later-life earnings [@angrist2010multiple]
-   **Social media adoption intensity** (e.g., time spent, number of platforms)

The average causal effect here refers to the conditional expectation of the difference in outcomes between the treated unit (at a given treatment intensity) and what would have happened in the counterfactual scenario (at a different treatment intensity). Importantly:

-   Linearity is not required in the relationships between the dependent variable, treatment intensities, and instruments. TSLS can accommodate nonlinear causal response functions, provided the assumptions of the method hold.

------------------------------------------------------------------------

#### Example: Schooling and Earnings

In their seminal paper, @angrist1995two estimate the causal effect of **years of schooling** on **earnings**, using **quarter of birth** as an instrumental variable. The intuition is that individuals born early in the year start school at an older age and so reach the legal dropout age with less schooling than those born later. The same compulsory schooling laws therefore bind differently by quarter of birth, which affects educational attainment but is plausibly unrelated to unobserved ability or motivation (the typical omitted variables in this context).

The structural outcome equation is:

$$
Y = \gamma_0 + \gamma_1 X_1 + \rho S + \varepsilon
$$

where:

-   $Y$ is the log of earnings (the dependent variable)
-   $S$ is years of schooling (the endogenous regressor)
-   $X_1$ is a vector (or matrix) of exogenous covariates (e.g., demographic characteristics)
-   $\rho$ is the causal return to schooling we wish to estimate
-   $\varepsilon$ is the error term, capturing unobserved factors

Because schooling $S$ may be endogenous (e.g., correlated with $\varepsilon$), we model its first-stage relationship with the exogenous variables and instruments:

$$
S = \delta_0 + X_1 \delta_1 + X_2 \delta_2 + \eta
$$

where:

-   $X_2$ represents the instrumental variables (e.g., quarter of birth)
-   $\delta_2$ is the coefficient on the instrument
-   $\eta$ is the first-stage error term

The Two-Stage Procedure

1.  **First Stage Regression**\
    Regress $S$ on $X_1$ and $X_2$ to obtain the predicted (fitted) values $\hat{S}$.

$$
\hat{S} = \widehat{\delta_0} + X_1 \widehat{\delta_1} + X_2 \widehat{\delta_2}
$$

2.  **Second Stage Regression**\
    Replace $S$ with $\hat{S}$ in the structural equation and estimate:

$$
Y = \gamma_0 + \gamma_1 X_1 + \rho \hat{S} + \nu
$$

where $\nu$ is the new error term (different from $\varepsilon$ because $\hat{S}$ is constructed to be exogenous).

Under the standard IV assumptions, $\hat{\rho}$ is a consistent estimator of the causal effect of schooling on earnings.

------------------------------------------------------------------------

#### Causal Interpretation of $\rho$

For $\rho$ to have a valid causal interpretation, two key assumptions are essential:

1.  SUTVA ([Stable Unit Treatment Value Assumption])
    -   The potential outcomes of each individual are not affected by the treatment assignments of other units.
    -   There are no hidden variations of the treatment; "one year of schooling" means the same treatment type across individuals.
    -   While important, SUTVA is often assumed without extensive defense in empirical work, though violations (e.g., spillovers in education settings) should be acknowledged when plausible.
2.  [Local Average Treatment Effect](#sec-local-average-treatment-effects) (LATE)
    -   TSLS identifies a weighted average of marginal effects at the points where the instrument induces variation in treatment intensity.
    -   Formally, $\rho$ converges in probability to a weighted average of causal increments:

$$
\text{plim } \hat{\rho} = \sum_j w_j \cdot E[Y_j - Y_{j-1} \mid \text{Compliers at level } j]
$$

where $w_j$ are weights determined by the distribution of the instrument and treatment intensity.

-   This LATE interpretation means that TSLS estimates apply to compliers whose treatment intensity changes in response to the instrument. If there is heterogeneity in treatment effects across units, the interpretation of $\rho$ becomes instrument-dependent and may not generalize to the entire population.

------------------------------------------------------------------------

#### Beyond TSLS: Nonparametric and Control-Function IV for Continuous Treatments {#sec-nonparametric-iv-continuous}

The TSLS treatment of continuous treatment intensity in the previous subsections imposes a linear structure on the second-stage regression. That linearity buys a clean LATE interpretation in the @angrist1995two style, but it forces the entire dose-response function into a single slope. When the substantive question is whether the marginal effect of one more year of schooling differs at twelve years versus sixteen, or whether the dose-response of a continuous policy variable is concave, linear TSLS will average across these features and report a weighted-average slope whose weights are determined by the instrument rather than by any substantive interest. The literature on **nonparametric instrumental variables** developed in part to address exactly this loss of information.

Three closely related identification frameworks dominate the modern treatment.

**Nonparametric IV (NPIV).** @newey2003instrumental establish identification and estimation of the structural function $g(\cdot)$ in the model

$$
Y = g(D) + \varepsilon, \quad \mathbb{E}[\varepsilon \mid Z] = 0,
$$

where $D$ is a continuous endogenous treatment and $Z$ is a continuous instrument. Exogeneity is strengthened from zero covariance to $\mathbb{E}[\varepsilon \mid Z] = 0$, and the rank condition of TSLS is replaced with a *completeness condition* on the conditional distribution of $D$ given $Z$: the instrument must vary $D$ in enough ways to identify $g$ at every dose, not merely shift it on average. The estimator is a sieve regression of $Y$ on $D$ instrumented by $Z$, with the sieve dimension acting as the bandwidth-like tuning parameter. The output is a curve $\hat{g}(d)$ that traces the dose-response across the support of $D$, with confidence bands constructed by bootstrapping the residuals of the sieve regression. The framework is implemented in the `npiv` package on CRAN.

**Triangular structural models without additivity.** @imbens2009identification allow the structural function to depend on an unobservable in a non-additive way, $Y = g(D, U)$, where $U$ is correlated with $D$ but the instrument $Z$ is fully independent of the disturbances in both equations. Identification comes from a control variable, the conditional distribution function of $D$ given $Z$, rather than from completeness. The estimand of interest in this setting is typically a quantile structural function: for each dose $d$ and each quantile $\tau$, what is the $\tau$-th quantile of the potential outcome at dose $d$? The framework recovers the full distribution of the potential outcome at each dose, not just its mean, which is the right deliverable when the analyst suspects that the effects of the continuous treatment are heterogeneous in a way that the mean alone will not reveal.

**Control functions for continuous endogenous treatments.** @florens2008identification develop the control-function approach (Section \@ref(sec-control-function-approach)) for the continuous-treatment case with heterogeneous effects. The idea is to project out the endogeneity of $D$ by conditioning on a control variable $V$ (typically the first-stage residual from a regression of $D$ on $Z$ and covariates), under the assumption that, conditional on $V$, $D$ is independent of the structural error. The estimand is the average structural function $\mathbb{E}[g(D, \varepsilon)]$, evaluated at each dose; the average is over the marginal distribution of the unobservables. The framework is closely related to the NPIV approach but trades the completeness condition for a separability condition on the first stage, an assumption that is sometimes easier to defend (when there is a credible argument that the unobserved heterogeneity enters the dose equation additively).

The three frameworks coincide in the linear-Gaussian special case and agree, on the substantive question of how the dose-response varies across the dose distribution, in the broad sense. They differ in which functional-form sacrifices are required and in which estimand is delivered cleanly.

------------------------------------------------------------------------

#### Marginal Treatment Effects and the Heckman-Vytlacil Framework

A complementary framework, due to @heckman2005structural, recasts the continuous-treatment IV problem in the language of latent-index models. The dose received by unit $i$ is modeled as a deterministic function of observables and a continuous unobservable; the marginal treatment effect (MTE) at a given level of the unobservable answers: what would the effect on the outcome be of giving a marginally higher dose to a unit whose unobserved propensity to take the treatment is at this level?

Integrating the MTE function over the unobservable distribution recovers the average treatment effect; integrating it weighted by the relative density of treated units recovers the ATT; integrating it weighted by the change induced by a continuous instrument recovers the LATE-like estimand of TSLS. The MTE function is thus a *unifying* object: each conventional estimand corresponds to a particular weighted average of the same underlying function. Recovering the MTE function nonparametrically, when the instrument and treatment are both continuous, is feasible under additional smoothness assumptions and is implemented in several research codebases though without a settled CRAN package at the time of writing.

The practical value of the MTE framework in continuous-treatment IV is that it makes explicit which estimand the analyst is targeting and which compliers contribute to it. A reader of an MTE-based analysis sees the full function and can read off any of the conventional summaries; a reader of a TSLS analysis sees only a weighted average and has to take the weights on faith.

------------------------------------------------------------------------

#### Worked Example: Nonparametric IV, Demonstration First

We work through the continuous-treatment IV estimator in two passes. The first pass implements a polynomial-TSLS by hand to make the mechanics visible and to show what linear TSLS leaves on the table. The second pass calls the published `npiv` package on the same data and contrasts the results.

##### Demonstration: polynomial-TSLS by hand


``` r
suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
  library(AER)        # ivreg for TSLS
})

set.seed(20240515)

# Triangular system: continuous instrument Z, continuous endogenous D,
# outcome Y with a non-linear structural function g(D) = sin(D) + 0.3 D.
n  <- 2000
Z  <- runif(n, -3, 3)                       # instrument
U  <- rnorm(n, sd = 0.5)                    # structural error
V  <- rnorm(n, sd = 0.5) + 0.6 * U          # first-stage error,
                                            # correlated with U (endogeneity)
D  <- 0.8 * Z + V                           # endogenous treatment
Y  <- sin(D) + 0.3 * D + U                  # non-linear g(D) + error

dat <- data.frame(Y, D, Z)
head(dat)
#>            Y          D           Z
#> 1  1.3088495  1.4660636  1.30894489
#> 2 -0.6194982 -0.6651576 -0.63429301
#> 3  1.4406402  1.6474791  1.24417622
#> 4 -2.0037418 -1.0214914 -0.84389958
#> 5 -0.5200524 -0.5456064 -0.09375499
#> 6  1.3100310  1.2543102  2.38212793
```

The simulated structural function is non-monotone: $g'(d) = \cos(d) + 0.3$ is positive for $|d| < 1.88$ and negative beyond that on both sides of the support. A linear TSLS specification can only recover a single slope, so it will report a weighted average that hides this feature. A polynomial extension can capture some of the non-linearity, but only up to the chosen degree.

First, the linear TSLS benchmark:


``` r
linear_tsls <- ivreg(Y ~ D | Z, data = dat)
summary(linear_tsls)$coefficients[, ]
#>                 Estimate  Std. Error    t value Pr(>|t|)
#> (Intercept) -0.004130155 0.013196916 -0.3129636 0.754341
#> D            0.731509921 0.009403496 77.7912734 0.000000
```

The single TSLS coefficient on `D` is the constant-effect slope: it averages the marginal effects of $g(\cdot)$ across the support, weighted by the instrument-induced variation. It is not an estimate of $g'(d)$ at any specific dose.

Now a quadratic TSLS that allows the structural function to bend:


``` r
# Polynomial TSLS: instrument D and D^2 with Z and Z^2.
dat$D2 <- dat$D^2
dat$Z2 <- dat$Z^2

quad_tsls <- ivreg(Y ~ D + D2 | Z + Z2, data = dat)
summary(quad_tsls)$coefficients[, ]
#>                 Estimate  Std. Error    t value  Pr(>|t|)
#> (Intercept)  0.011923801 0.021768450  0.5477561 0.5839206
#> D            0.731784908 0.009409474 77.7710718 0.0000000
#> D2          -0.006960565 0.007505724 -0.9273676 0.3538478

# Recover the fitted dose-response on a grid. We compute the prediction
# manually from the fitted coefficients, since AER::predict.ivreg expects
# the instruments in newdata, not just the regressors.
d_grid <- seq(min(dat$D), max(dat$D), length.out = 100)
beta   <- coef(quad_tsls)
quad_curve <- data.frame(
  D      = d_grid,
  Y_hat  = beta["(Intercept)"] + beta["D"] * d_grid + beta["D2"] * d_grid^2,
  Y_true = sin(d_grid) + 0.3 * d_grid
)

ggplot(quad_curve, aes(x = D)) +
  geom_line(aes(y = Y_hat), linewidth = 1) +
  geom_line(aes(y = Y_true), linetype = "dashed", color = "red") +
  labs(x = "Endogenous treatment D",
       y = "g(D): structural outcome at dose D",
       title = "Quadratic-TSLS dose-response, by hand",
       subtitle = "Solid: fitted polynomial-TSLS. Dashed red: true g(D).") +
  theme_minimal()
```

<div class="figure" style="text-align: center">
<img src="34-instrumental_var_files/figure-html/npiv-tsls-quad-1.png" alt="Line chart of the structural outcome against the treatment from about minus 3.6 to 4. The solid fitted curve is almost a straight line, rising from about minus 2.7 to 2.8. The dashed true function falls to a trough of about minus 1.5 near minus 1.9, rises to a peak of about 1.5 near 1.9, and then turns down to about 0.5." width="90%" />
<p class="caption">(\#fig:npiv-tsls-quad)Quadratic two-stage least squares dose-response against the truth. The fitted curve (solid) is almost a straight line and misses both turns of the structural function (dashed), which is the cost of imposing a global low-order polynomial on a shape that is not one.</p>
</div>

Figure \@ref(fig:npiv-tsls-quad) makes the limitation visible: the quadratic-TSLS curve is almost a straight line and follows neither the trough of $g(D)$ on the left nor its peak on the right. The reason is symmetry. The structural function bends one way for negative doses and the other way for positive doses, so a single squared term, which can bend in only one direction, averages the two to almost nothing. The coefficient on $D^2$ in the table is accordingly small and statistically insignificant. An insignificant quadratic term therefore does not show that the structural function is linear. It shows only that a global quadratic cannot detect this particular departure from linearity.

Increasing the polynomial degree improves the fit but quickly runs into the classical NPIV pathology: as the basis grows, the conditioning of the first-stage matrix degrades and the estimator becomes high-variance. The principled fix is data-driven choice of the basis dimension, which is exactly what the `npiv` package provides.

##### Production: `npiv` package with data-driven sieve

The `npiv` package by Christensen and collaborators implements the @newey2003instrumental sieve estimator with data-driven choice of the sieve dimension and uniform confidence bands obtained by a bootstrap procedure. The interface mirrors a standard regression call: pass the outcome, the endogenous treatment, and the instrument.


``` r
# install.packages("npiv")  # CRAN, Christensen and collaborators
library(npiv)

# Fit the NPIV estimator on the same simulated data.
# The sieve dimension is chosen from the data, and boot.num sets the number of
# bootstrap draws behind the uniform confidence band.
set.seed(2026)
fit <- npiv(
  Y        = Y,
  X        = D,        # endogenous variable
  W        = Z,        # instrument
  boot.num = 999,
  progress = FALSE
)
summary(fit)
#> Call:
#> npiv.default(Y = Y, X = D, W = Z, boot.num = 999, progress = FALSE)
#> 
#> Nonparametric IV Model:
#> 
#> IV Regression Data: 2000 training points, in 1 endogenous variable(s)
#> 
#> B-spline degree for instruments:             4
#> B-spline segments for instruments:           16
#> 
#> B-spline degree for endogenous predictors:   3
#> B-spline segments for endogenous predictors: 4
#> 
#> Estimation time: 5.8 seconds

npiv_curve <- data.frame(
  D      = D,
  g_hat  = as.numeric(fit$h),
  lower  = as.numeric(fit$h.lower),
  upper  = as.numeric(fit$h.upper),
  g_true = sin(D) + 0.3 * D
)

ggplot(npiv_curve, aes(x = D)) +
  geom_ribbon(aes(ymin = lower, ymax = upper), fill = "grey80") +
  geom_line(aes(y = g_hat), linewidth = 1) +
  geom_line(aes(y = g_true), linetype = "dashed", color = "red") +
  coord_cartesian(ylim = c(-4, 4)) +
  labs(x = "Endogenous treatment D",
       y = "g(D): structural outcome at dose D",
       title = "NPIV dose-response",
       subtitle = "Solid: NPIV fit. Dashed red: true g(D). Shaded: 95% uniform band.") +
  theme_minimal()
```

<div class="figure" style="text-align: center">
<img src="34-instrumental_var_files/figure-html/npiv-pipeline-1.png" alt="Line chart of the structural outcome against the treatment from about minus 3.6 to 4. The solid fitted curve falls to a trough of about minus 1.5 near minus 1.7, rises to a peak of about 1.5 near 1.8, and dips before turning up to 2.4 at the right edge, where the dashed true function keeps falling. Between minus 2 and 2 the two lines almost coincide. The shaded confidence band is narrow in the middle, contains the true function everywhere, and runs off the plot at both ends." width="90%" />
<p class="caption">(\#fig:npiv-pipeline)Nonparametric IV dose-response with a data-driven B-spline sieve. The fitted curve (solid) follows both turns of the true structural function (dashed), and the 95 percent uniform confidence band (shaded) widens sharply where the data are thin.</p>
</div>

Figure \@ref(fig:npiv-pipeline) plots the fitted structural function $\hat{g}(d)$ with its uniform 95% confidence band. The call to `summary(fit)` reports the sieve that the data selected: a cubic B-spline with 4 segments for $D$ and a quartic B-spline with 16 segments for the instrument. Unlike the quadratic-TSLS curve, the fit recovers both turns of $g(D)$, and the band contains the true function at every dose. The tails are a different matter. Beyond about $|d| = 3$ the data are thin, the fitted curve drifts away from the truth, and the band is more than 10 units wide at the edges, against about 0.4 in the middle, so nothing should be read into the shape there.

Reading the demonstration and the production figures together is the right framing for the substantive payoff. The polynomial-TSLS line shows the failure mode of a fixed-basis approach: it cannot extrapolate beyond its functional form, and so it hides any feature of $g(d)$ that lies outside the chosen polynomial family. The NPIV line shows the cure: the sieve dimension grows with the sample size, the data choose the basis, and the uniform band makes the inferential statement honestly. The cost is computational (the bootstrap is the bottleneck) and statistical (NPIV is data-hungry and degrades quickly when the instrument is weak), but for a continuous-treatment problem with enough data and a credible instrument, the NPIV deliverable is a structural function, not a single slope.

------------------------------------------------------------------------

### Zero-Valued Outcomes {#sec-iv-zero-outcomes}

For outcomes that take zero values, log transformations can introduce interpretation issues. Specifically, the coefficient on a log-transformed outcome does not directly represent a percentage change [@chen2024logs]. We have to distinguish the treatment effect on the intensive (outcome: 10 to 11) vs. extensive margins (outcome: 0 to 1), and we can't readily interpret the treatment coefficient of log-transformed outcome regression as percentage change. In such cases, researchers use alternative methods:

#### Proportional LATE Estimation

When dealing with zero-valued outcomes, direct log transformations can lead to interpretation issues. To obtain an interpretable percentage change in the outcome due to treatment among *compliers*, we estimate the **proportional Local Average Treatment Effect (LATE)**, denoted as $\theta_{ATE\%}$ in the notation of @chen2024logs. Here it refers to compliers, not to the whole population.

Steps to Estimate Proportional LATE:

1.  **Estimate LATE using 2SLS:**

    We first estimate the treatment effect using a standard Two-Stage Least Squares regression: $$ Y_i = \beta D_i + X_i'\gamma + \epsilon_i, $$ where:

    -   $D_i$ is the endogenous treatment variable.
    -   $X_i$ includes any exogenous controls.
    -   $\beta$ represents the LATE in *levels*, that is, the average effect among compliers in the units of the outcome.

2.  **Estimate the control complier mean** ($\beta_{cc}$):

    Using the same 2SLS setup, we estimate the control mean for compliers by transforming the outcome variable [@abadie2003semiparametric]: $$ Y_i^{CC} = (D_i - 1) Y_i. $$ The estimated coefficient on $D_i$ from this regression, $\beta_{cc}$, is the mean untreated outcome among compliers.

3.  **Compute the proportional LATE:**

    The estimated proportional LATE is given by: $$ \theta_{ATE\%} = \frac{\hat{\beta}}{\hat{\beta}_{cc}}, $$ which provides a direct *percentage change* interpretation for the outcome among compliers induced by the instrument.

4.  **Obtain standard errors via non-parametric bootstrap:**

    Since $\theta_{ATE\%}$ is a ratio of estimated coefficients, standard errors are best obtained using non-parametric bootstrap methods.

5.  **Special case: Binary instrument**

    If the instrument is binary, $\theta_{ATE\%}$ for the intensive margin of compliers can be directly estimated using **Poisson IV regression** (`ivpoisson` in Stata).

#### Bounds on Intensive-Margin Effects

@lee2009training proposed bounds for a selected subpopulation, which here means compliers whose outcome would be positive with or without treatment (the intensive margin). The key assumption is monotonicity: treatment may move compliers from zero to a positive outcome but never from positive to zero (or never the reverse).

### Who the Compliers Are {#sec-complier-profiling}

A LATE is an average over compliers, so an IV estimate is only interpretable once the reader knows who the compliers are. Compliers cannot be identified one by one, since each unit reveals only one of its two potential treatment states, but their average characteristics can be. For a predetermined covariate $X$, and under independence and monotonicity [@abadie2003semiparametric; @imbens1997estimating],

$$
E[X \mid \text{complier}] = \frac{E[XD \mid Z = 1] - E[XD \mid Z = 0]}{E[D \mid Z = 1] - E[D \mid Z = 0]},
$$

which is the 2SLS coefficient from regressing $XD$ on $D$ with $Z$ as the instrument. Always-takers are described by $E[X \mid D = 1, Z = 0]$ and never-takers by $E[X \mid D = 0, Z = 1]$. @marbach2020profiling extend this to the profile of noncompliers when assignment is not random, and recommend reporting all three profiles as standard practice.

#### Profiling Compliers From Data on the Treated Only

The formula above needs $X$ for everyone, treated or not. Often the richest covariates exist only for the treated. Court records describe the people who file for bankruptcy, hospital records describe the people who are admitted, and loan files describe the people who borrow. @lee2026bankruptcy faces exactly this. The Federal Judicial Center records chapter, assets, liabilities, income, and prior filings for every filer, but for no one else. The credit panel, which covers everyone, delivers the first stage.

The two sources are enough. Among the treated at $Z = 1$, a share $s$ are compliers and the rest are always-takers, while the treated at $Z = 0$ are all always-takers. Writing $\mu_C$ and $\mu_A$ for the complier and always-taker means of $X$,

$$
\begin{gathered}
E[X \mid D = 1, Z = 1] = s\,\mu_C + (1 - s)\,\mu_A, \qquad
E[X \mid D = 1, Z = 0] = \mu_A, \\
s = 1 - \frac{P(D = 1 \mid Z = 0)}{P(D = 1 \mid Z = 1)}.
\end{gathered}
$$

Solving,

$$
\mu_C = \mu_A + \frac{E[X \mid D = 1, Z = 1] - E[X \mid D = 1, Z = 0]}{s}.
$$

The numerator is the coefficient from regressing $X$ on $Z$ in the treated sample. The denominator is the proportional first stage, the increase in the number treated as a share of those treated at $Z = 1$, which can come from a different data set. With a continuous instrument the same algebra holds locally. Differentiating the treated-sample mean gives

$$
\begin{aligned}
&\frac{\partial E[X \mid D = 1, Z = z]}{\partial z} \\
&\qquad = \left(\mu_{C}(z) - E[X \mid D = 1, Z = z]\right) \frac{\partial \log P(D = 1 \mid Z = z)}{\partial z},
\end{aligned}
$$

so the mean among units brought in at the margin is the treated mean plus the ratio of the treated-sample slope $\beta_X$ to the proportional first stage $\beta_{\log p}$.

Lee regresses filer characteristics on ad exposure among filers and reports the implied shares among ad-induced filers: 89.5 percent first-time filers against 84.5 percent of all filers, and an 87.6 percent discharge rate against 78.7 percent. These follow from the formula above. The reported slopes, 0.002 for first-time filing and 0.003 for discharge per 1,000 ads, are rounded, and both pairs of numbers are reproduced by a proportional first stage between 3 and 4 percent per 1,000 ads, the same order as the paper's 2.9 percent filing response.

Two cautions apply. The first concerns precision. Whether compliers differ from the average treated unit is tested by the $t$-statistic on $\beta_X$, and dividing by $s$ changes the units but not the evidence. The standard error on the complier mean is the standard error of $\beta_X$ divided by $s$, so a slope estimated to $\pm 0.001$ with $s$ near 0.03 pins the complier share down only to about $\pm 3$ percentage points.

The second concerns what $X$ is. The derivation assumes the instrument changes who is treated, not the characteristics of the always-takers. That holds for predetermined traits such as prior filings or age. It fails for choices made after the instrument, such as hiring a lawyer, choosing a chapter, or being discharged, because advertising can change those choices for people who would have filed anyway. For such variables the shift in the treated mean mixes a change in who files with a change in how existing filers behave, and dividing by a small $s$ magnifies the second. Lee acknowledges both forces. The simulation shows how far the second can move the answer.


``` r
set.seed(1977)
n    <- 4e6
z    <- rbinom(n, 1, 0.5)                 # high versus low ad exposure
type <- sample(c("always", "complier", "never"), n, replace = TRUE,
               prob = c(0.020, 0.005, 0.975))
d    <- as.integer(type == "always" | (type == "complier" & z == 1))

# Predetermined trait: first-time filer status
first_time <- rbinom(n, 1, c(always = 0.84, complier = 0.93, never = 0.80)[type])
# Post-instrument choice, observed only for filers: hiring a lawyer.
# Ads also nudge always-takers toward a lawyer (+2 points).
lawyer <- rbinom(n, 1, ifelse(type == "never", 0,
                 c(always = 0.90, complier = 0.97, never = 0)[type] +
                   0.02 * (type == "always") * z))

# Full-data complier mean (needs X for everyone)
complier_mean_full <- function(x) {
  (mean(x[z == 1] * d[z == 1]) - mean(x[z == 0] * d[z == 0])) /
    (mean(d[z == 1]) - mean(d[z == 0]))
}

# Treated-only complier mean: X from the filer records, s from the aggregate first stage
s <- 1 - mean(d[z == 0]) / mean(d[z == 1])
filers <- data.frame(first_time, lawyer, z)[d == 1, ]
complier_mean_treated <- function(var) {
  fit  <- lm(reformulate("z", var), data = filers)
  mu_a <- mean(filers[[var]][filers$z == 0])
  c(estimate = mu_a + coef(fit)[["z"]] / s,
    se       = sqrt(vcov(fit)["z", "z"]) / s)
}

data.frame(
  variable          = c("first_time (predetermined)", "lawyer (post-instrument)"),
  truth             = c(0.93, 0.97),
  all_filers        = c(mean(filers$first_time), mean(filers$lawyer)),
  full_data_formula = c(complier_mean_full(first_time), NA),
  treated_only      = c(complier_mean_treated("first_time")[["estimate"]],
                        complier_mean_treated("lawyer")[["estimate"]]),
  treated_only_se   = c(complier_mean_treated("first_time")[["se"]],
                        complier_mean_treated("lawyer")[["se"]]),
  complier_share_of_treated = s
) |> knitr::kable(digits = 3)
```



|variable                   | truth| all_filers| full_data_formula| treated_only| treated_only_se| complier_share_of_treated|
|:--------------------------|-----:|----------:|-----------------:|------------:|---------------:|-------------------------:|
|first_time (predetermined) |  0.93|      0.850|             0.922|        0.922|           0.012|                     0.198|
|lawyer (post-instrument)   |  0.97|      0.916|                  |        1.046|           0.009|                     0.198|



For the predetermined trait, the treated-only formula recovers the complier share as well as the full-data formula does, using nothing but the filer records and one aggregate number. For the lawyer choice, a two point nudge to always-takers is divided by a complier share of about 0.2 and turns into an implied complier rate above one. An implied share outside $[0, 1]$ is a clear sign that the variable is not predetermined. A contamination that leaves the answer inside the range is just as wrong and gives no warning.


------------------------------------------------------------------------

## Testing Assumptions

We are interested in estimating the causal effect of an endogenous regressor $X_2$ on an outcome variable $Y$, using instrumental variables $Z$ to address endogeneity.

The structural model of interest is:

$$
Y = \beta_1 X_1 + \beta_2 X_2 + \epsilon
$$

-   $X_1$: Exogenous regressors
-   $X_2$: Endogenous regressor(s)
-   $Z$: Instrumental variables

If $Z$ satisfies the relevance and exogeneity assumptions, we can identify $\beta_2$ as:

$$
\beta_2 = \frac{Cov(Z, Y)}{Cov(Z, X_2)}
$$

Alternatively, in terms of reduced form and first stage estimates:

-   Reduced Form (effect of $Z$ on $Y$):

$$
\rho = \frac{Cov(Y, Z)}{Var(Z)}
$$

-   First Stage (effect of $Z$ on $X_2$):

$$
\pi = \frac{Cov(X_2, Z)}{Var(Z)}
$$

-   IV Estimate:

$$
\beta_2 = \frac{Cov(Y,Z)}{Cov(X_2, Z)} = \frac{\rho}{\pi}
$$

To interpret $\beta_2$ as the causal effect of $X_2$ on $Y$, a set of assumptions must hold. Relevance, the only one with a direct statistical test, was covered with the weak-instrument diagnostics in Section \@ref(sec-relevance-assumption). The subsections below take up the rest.

### Independence (Unconfoundedness)

-   $Z$ is independent of any factors affecting $Y$, apart from through $X_2$.
-   Formally: $Z \perp \epsilon$.

This is stronger than exclusion restriction and typically requires randomized assignment of $Z$ or strong theoretical justification.

------------------------------------------------------------------------

### Monotonicity Assumption {#sec-monotonicity-assumption}

-   Relevant for identifying [Local Average Treatment Effects] [@imbens1994identification]
-   Assumes there are **no defiers**: the instrument $Z$ does not cause the treatment $X_2$ to increase for some units while decreasing it for others.

$$
X_2(Z = 1) \ge X_2(Z = 0) \quad \text{for all individuals}
$$

-   Ensures we are identifying a [Local Average Treatment Effect](#sec-local-average-treatment-effects) (LATE) for the group of compliers, individuals whose treatment status responds to the instrument.

This assumption is particularly important in empirical applications involving binary instruments and heterogeneous treatment effects.

In business settings, instruments often arise from policy changes, eligibility cutoffs, or randomized marketing campaigns. For instance:

-   A firm rolls out a new loyalty program ($Z = 1$) in selected regions to encourage purchases ($X_2$). The monotonicity assumption implies that no customer *reduces* their purchases because of the program; it only increases them or leaves them unchanged.

This assumption rules out defiers (individuals who respond to the instrument in the opposite direction), which would otherwise bias the IV estimate by introducing effects not attributable to compliers. Violations of monotonicity make the IV estimate difficult to interpret, as it may average over both compliers and defiers, yielding a non-causal or ambiguous LATE.

While monotonicity is an assumption about unobserved counterfactuals and thus not directly testable, several empirical strategies can provide suggestive evidence:

1.  First-Stage Regression

Estimate the impact of the instrument on the treatment. A strong, consistent sign across subgroups is suggestive of monotonicity.


``` r
set.seed(123)

# Sample size
n <- 1000

# Generate instrument (Z), treatment (D), and outcome (Y)
Z <- rbinom(n, 1, 0.5)  # Binary instrument (e.g., policy change)
U <- rnorm(n)           # Unobserved confounder
D <- 0.8 * Z + 0.3 * U + rnorm(n)  # Treatment variable
Y <- 2 * D + 0.5 * U + rnorm(n)    # Outcome variable

# Create a data frame
df <- data.frame(Z, D, Y)

# First-stage regression
first_stage <- lm(D ~ Z, data = df)
summary(first_stage)
#> 
#> Call:
#> lm(formula = D ~ Z, data = df)
#> 
#> Residuals:
#>     Min      1Q  Median      3Q     Max 
#> -3.2277 -0.7054  0.0105  0.7047  3.3846 
#> 
#> Coefficients:
#>             Estimate Std. Error t value Pr(>|t|)    
#> (Intercept)  0.02910    0.04651   0.626    0.532    
#> Z            0.74286    0.06623  11.216   <2e-16 ***
#> ---
#> Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
#> 
#> Residual standard error: 1.047 on 998 degrees of freedom
#> Multiple R-squared:  0.1119,	Adjusted R-squared:  0.111 
#> F-statistic: 125.8 on 1 and 998 DF,  p-value: < 2.2e-16

# Check F-statistic
fs_f_stat <- summary(first_stage)$fstatistic[1]
fs_f_stat
#>    value 
#> 125.7911
```

-   A positive and significant coefficient on $Z$ shows only that compliers outweigh defiers on average. It is necessary for monotonicity in this direction, not evidence for it.

-   If the coefficient is near zero or flips sign in subgroups, this may signal violations.

2.  Subgroup Analysis

Split the sample into subgroups (e.g., by market segment or region) and compare the first-stage coefficients.


``` r
# Create two random subgroups
df$subgroup <- ifelse(runif(n) > 0.5, "Group A", "Group B")

# First-stage regression in subgroups
first_stage_A <- lm(D ~ Z, data = df[df$subgroup == "Group A", ])
first_stage_B <- lm(D ~ Z, data = df[df$subgroup == "Group B", ])

# Compare coefficients
coef_A <- coef(first_stage_A)["Z"]
coef_B <- coef(first_stage_B)["Z"]

cat("First-stage coefficient for Group A:", coef_A, "\n")
#> First-stage coefficient for Group A: 0.6645617
cat("First-stage coefficient for Group B:", coef_B, "\n")
#> First-stage coefficient for Group B: 0.8256711
```

-   If both groups show a coefficient with the same sign, this is consistent with monotonicity, although it does not establish it.

-   Opposing signs raise concerns that some individuals may respond *against* the instrument.

When the treatment is binary, the inequality tests in Section \@ref(sec-instruments-disagree) go further, because they test instrument validity and monotonicity jointly.

------------------------------------------------------------------------

### Homogeneous Treatment Effects (Optional)

-   Assumes that the causal effect of $X_2$ on $Y$ is constant across individuals.
-   Without this, IV estimates a local rather than global average treatment effect (LATE vs ATE).

------------------------------------------------------------------------

### Linearity and Additivity {#sec-linearity-and-additivity}

-   The functional form is linear in parameters:

$$
Y = X \beta + \epsilon
$$

-   No interactions or non-linearities unless explicitly modeled.
-   Additivity means that $\epsilon$ enters as a separate term. It says nothing about its variance. Homoskedasticity is a separate assumption, needed only for the classical standard errors.

------------------------------------------------------------------------

### Exclusion Restriction (Instrument Exogeneity) {#sec-exogeneity-assumption}

-   $E[Z \epsilon] = 0$: Instruments must not be correlated with the error term.
-   $Z$ influences $Y$ only through $X_2$.
-   No omitted variable bias from unobserved confounders correlated with $Z$.

Key Interpretation:

-   $Z$ has no direct effect on $Y$.
-   Any pathway from $Z$ to $Y$ must operate exclusively through $X_2$.

The restriction cannot be tested directly, but it has a testable implication, which follows from writing the IV estimand as a ratio. The local average treatment effect (LATE) is defined as:

$$
\text{LATE} = \frac{\text{reduced form}}{\text{first stage}} = \frac{\rho}{\phi} 
$$

This implies that the reduced form ($\rho$) is the product of the first stage ($\phi$) and LATE:

$$
\rho = \phi \times \text{LATE}
$$

Thus, if the first stage ($\phi$) is 0, the reduced form ($\rho$) should also be 0.

The skeleton below describes a Shiny app that simulates the IV model and displays first-stage, reduced-form, calculated-LATE, and IV-LATE coefficients with confidence intervals as the user varies the true effect, the first-stage strength, and the direct effect of the instrument on the outcome.


``` r
# Load necessary libraries
library(shiny)
library(AER)  # for ivreg
library(ggplot2)  # for visualization
library(dplyr)  # for data manipulation

# Function to simulate the dataset
simulate_iv_data <- function(n, beta, phi, direct_effect) {
  Z <- rnorm(n)
  epsilon_x <- rnorm(n)
  epsilon_y <- rnorm(n)
  X <- phi * Z + epsilon_x
  Y <- beta * X + direct_effect * Z + epsilon_y
  data <- data.frame(Y = Y, X = X, Z = Z)
  return(data)
}

# Function to run the simulations and calculate the effects
run_simulation <- function(n, beta, phi, direct_effect) {
  # Simulate the data
  simulated_data <- simulate_iv_data(n, beta, phi, direct_effect)
  
  # Estimate first-stage effect (phi)
  first_stage <- lm(X ~ Z, data = simulated_data)
  phi <- coef(first_stage)["Z"]
  phi_ci <- confint(first_stage)["Z", ]
  
  # Estimate reduced-form effect (rho)
  reduced_form <- lm(Y ~ Z, data = simulated_data)
  rho <- coef(reduced_form)["Z"]
  rho_ci <- confint(reduced_form)["Z", ]
  
  # Estimate LATE using IV regression
  iv_model <- ivreg(Y ~ X | Z, data = simulated_data)
  iv_late <- coef(iv_model)["X"]
  iv_late_ci <- confint(iv_model)["X", ]
  
  # Calculate LATE as the ratio of reduced-form and first-stage coefficients
  calculated_late <- rho / phi
  # Delta-method standard error, including the covariance of the two estimates
  se_rho <- (rho_ci[2] - rho) / qt(0.975, n - 2)
  se_phi <- (phi_ci[2] - phi) / qt(0.975, n - 2)
  z_dev  <- simulated_data$Z - mean(simulated_data$Z)
  cov_rp <- sum(resid(reduced_form) * resid(first_stage)) / (n - 2) / sum(z_dev^2)
  calculated_late_se <- sqrt(
    se_rho^2 / phi^2 + rho^2 * se_phi^2 / phi^4 - 2 * rho * cov_rp / phi^3
  )
  calculated_late_ci <- c(calculated_late - 1.96 * calculated_late_se, 
                          calculated_late + 1.96 * calculated_late_se)
  
  # Return a list of results
  list(phi = phi, 
       phi_ci = phi_ci,
       rho = rho, 
       rho_ci = rho_ci,
       direct_effect = direct_effect,
       direct_effect_ci = c(direct_effect, direct_effect),  # Placeholder for direct effect CI
       iv_late = iv_late, 
       iv_late_ci = iv_late_ci,
       calculated_late = calculated_late, 
       calculated_late_ci = calculated_late_ci,
       true_effect = beta,
       true_effect_ci = c(beta, beta))  # Placeholder for true effect CI
}

# Define UI for the sliders
ui <- fluidPage(
  titlePanel("IV Model Simulation"),
  sidebarLayout(
    sidebarPanel(
      sliderInput("beta", "True Effect of X on Y (beta):", min = 0, max = 1.0, value = 0.5, step = 0.1),
      sliderInput("phi", "First Stage Effect (phi):", min = 0, max = 1.0, value = 0.7, step = 0.1),
      sliderInput("direct_effect", "Direct Effect of Z on Y:", min = -0.5, max = 0.5, value = 0, step = 0.1)
    ),
    mainPanel(
      plotOutput("dotPlot")
    )
  )
)

# Define server logic to run the simulation and generate the plot
server <- function(input, output) {
  output$dotPlot <- renderPlot({
    # Run simulation
    results <- run_simulation(n = 1000, beta = input$beta, phi = input$phi, direct_effect = input$direct_effect)
    
    # Prepare data for plotting
    plot_data <- data.frame(
      Effect = c("First Stage (phi)", "Reduced Form (rho)", "Direct Effect", "LATE (Ratio)", "LATE (IV)", "True Effect"),
      Value = c(results$phi, results$rho, results$direct_effect, results$calculated_late, results$iv_late, results$true_effect),
      CI_Lower = c(results$phi_ci[1], results$rho_ci[1], results$direct_effect_ci[1], results$calculated_late_ci[1], results$iv_late_ci[1], results$true_effect_ci[1]),
      CI_Upper = c(results$phi_ci[2], results$rho_ci[2], results$direct_effect_ci[2], results$calculated_late_ci[2], results$iv_late_ci[2], results$true_effect_ci[2])
    )
    
    # Create dot plot with confidence intervals
    ggplot(plot_data, aes(x = Effect, y = Value)) +
      geom_point(size = 3) +
      geom_errorbar(aes(ymin = CI_Lower, ymax = CI_Upper), width = 0.2) +
      labs(title = "IV Model Effects",
           y = "Coefficient Value") +
      coord_cartesian(ylim = c(-1, 1)) +  # Limits the y-axis to -1 to 1 but allows CI beyond
      theme_minimal() +
      theme(axis.text.x = element_text(angle = 45, hjust = 1))
  })
}

# Run the application 
shinyApp(ui = ui, server = server)

```

A statistically significant reduced form estimate without a corresponding first stage indicates an issue, suggesting an alternative channel linking instruments to outcomes or a direct effect of the IV on the outcome.

-   No Direct Effect: When the direct effect is 0 and the first stage is 0, the reduced form is 0.
    -   Note: Extremely rare cases with multiple additional paths that perfectly cancel each other out can also produce this result, but testing for all possible paths is impractical.
-   With Direct Effect: When there is a direct effect of the IV on the outcome, the reduced form can be significantly different from 0, even if the first stage is 0.
    -   This violates the exogeneity assumption, as the IV should only affect the outcome through the treatment variable.

To test the validity of the exogeneity assumption, we can use a sanity test:

-   Identify groups for which the effects of instruments on the treatment variable are small and not significantly different from 0. The reduced form estimate for these groups should also be 0. These "no-first-stage samples" provide evidence of whether the exogeneity assumption is violated.

The same logic can be applied to the instrument rather than the sample. When the mechanism that makes an instrument relevant has a known boundary, a version of the instrument built just outside that boundary has no first stage by construction but shares most of the confounding. @han2026mobile instrument a restaurant's exposure on a recommendation app with the number of rivals inside the app's 400 metre search radius, interacted with the app's launch. Rivals 800 to 1,200 metres away can never enter the same candidate set, so their count, interacted with the launch, serves as a control that carries neighborhood density without carrying the mechanism. The check is only as informative as the match between the outer ring's scale and the scale of the confounder one fears, a point the simulation in Section \@ref(sec-shift-share-recommender-launch) makes concrete.

The same paper shows the limit of the more familiar response, adding fixed effects at finer geographic levels. When the instrument varies mainly between areas, area-by-time fixed effects absorb the identifying variation along with the confounder: in their data the first-stage $F$ falls from 316 to 15.5 and the estimate loses significance and changes sign. A collapse of this kind is not evidence against the instrument, and survival would not have been evidence for it. It shows that the instrument and the confounder live at the same level, and that the exclusion argument has to be made with something other than fixed effects.

#### Endogeneity and Overidentification Tests {#overid-tests}

-   Wald test and Hausman test for exogeneity of $X$ assuming $Z$ is exogenous

    -   People might prefer Wald test over Hausman test.

-   Sargan (for 2SLS) is a simpler version of Hansen's J test (for IV-GMM)

-   Modified J test (i.e., Regularized jackknife IV): can handle weak instruments and small sample size [@carrasco2022testing] (also proposed a regularized F-test to test relevance assumption that is robust to heteroskedasticity).

-   New advances: endogeneity robust inference in finite sample and sensitivity analysis of inference [@kiviet2020testing]

The overidentification tests can provide evidence on the validity of the over-identifying restrictions but are neither sufficient nor necessary for the validity of the moment conditions (i.e., this assumption cannot be directly tested) [@deaton2010instruments; @parente2012cautionary]. The over-identifying restriction can still be valid even when the instruments are correlated with the error terms, in which case what you are estimating is no longer your parameter of interest. Conversely, rejection of the over-identifying restrictions can also be the result of parameter heterogeneity [@angrist2000interpretation]. The strongest framing is that these tests should be used to check whether different instruments identify the same parameter of interest, not to check their validity [@hausman1983specification; @parente2012cautionary]. The full deconstruction of why this matters appears in the [Standard Interpretation of the J-Test for Overidentifying Restrictions Is Misleading] subsection below.

##### Wald Test

Assuming that $Z$ is exogenous (a valid instrument), we want to know whether $X_2$ is exogenous.

1st stage:

$$
X_2 = \hat{\alpha} Z + \hat{\gamma} X_1 + \hat{\epsilon}
$$

2nd stage:

$$
Y = \delta_0 X_1 + \delta_1 X_2 + \delta_2 \hat{\epsilon} + u
$$

where

-   $\hat{\epsilon}$ is the residuals from the 1st stage

The Wald test of exogeneity assumes

$$
\begin{aligned}
H_0: \delta_2 &= 0 \\
H_1: \delta_2 &\neq 0
\end{aligned}
$$

If you have more than one endogenous variable with more than one instrument, $\delta_2$ is a vector of all residuals from all the first-stage equations. And the null hypothesis is that they are jointly equal 0.

If you reject this hypothesis, it means that $X_2$ is endogenous, and OLS is inconsistent. If you do not reject it, the data give no evidence against treating $X_2$ as exogenous.

If the test is not statistically significant, we might just not have enough information to reject the null.

When you have a valid instrument $Z$, whether $X_2$ is endogenous or exogenous, your coefficient estimates of $X_2$ should still be consistent. But if $X_2$ is exogenous, then 2SLS will be inefficient (i.e., larger standard errors).

Intuition:

$\hat{\epsilon}$ is the supposed endogenous part of $X_2$. When we regress $Y$ on $X_1$, $X_2$, and $\hat{\epsilon}$ and observe that the coefficient on $\hat{\epsilon}$ is not different from 0, it means that the exogenous part of $X_2$ can explain well the impact on $Y$, and there is no endogenous part.

##### Hausman's Test

Similar to [Wald Test] and identical to [Wald Test] when we have homoskedasticity (i.e., homogeneity of variances). Because of this assumption, it's used less often than the [Wald Test].

##### Hansen's J {#hansens-j}

-   [@hansen1982large]

-   J-test (over-identifying restrictions test): test whether additional instruments are exogenous

    -   Can only be applied in cases where you have more instruments than endogenous variables
        -   $dim(Z) > dim(X_2)$
    -   Assume at least one instrument within $Z$ is exogenous

Procedure (regression-based version, homoskedastic errors):

1.  Obtain the residuals of the 2SLS estimation
2.  Regress the residuals on all instruments and exogenous variables.
3.  Test the joint hypothesis that all coefficients of the residuals across instruments are 0 (i.e., this is true when instruments are exogenous).
    1.  Compute $J = mF$ where $m$ is the number of instruments, and $F$ is the $F$ statistic for the joint significance of the instruments in that regression (you can use `linearHypothesis()` again).

    2.  If your exogeneity assumption is true, then $J \sim \chi^2_{m-k}$ where $k$ is the number of endogenous variables.
4.  If you reject this hypothesis, it can be that
    1.  The first sets of instruments are invalid

    2.  The second sets of instruments are invalid

    3.  Both sets of instruments are invalid

Note: This regression-based version is the Sargan form of the test and is valid only under homoskedasticity. Hansen's $J$ uses the efficient GMM weight matrix.

For a heteroskedasticity-robust $J$-statistic, use the GMM version of the statistic [@hansen1982large], or the regularized jackknife variant when instruments are many or weak [@carrasco2022testing].

##### Sargan Test

[@sargan1958estimation]

Similar to [Hansen's J](#hansens-j), but it assumes homoskedasticity.

-   Have to be careful when sample is not collected exogenously. As such, when you have choice-based sampling design, the sampling weights have to be considered to have consistent estimates. However, even if we apply sampling weights, the tests are not suitable because the iid assumption of errors are already violated. Hence, the test is invalid in this case.

-   If one has heteroskedasticity in its design, the Sargan test is invalid, and the heteroskedasticity-robust GMM J-statistic should be used instead [@hansen1982large].

------------------------------------------------------------------------

#### Standard Interpretation of the J-Test for Overidentifying Restrictions Is Misleading

In IV estimation, particularly in overidentified models where the number of instruments $m$ exceeds the number of endogenous regressors $k$, it is standard practice to conduct the J-test [@sargan1958estimation; @hansen1982large]. Commonly, the J-test (or Sargan-Hansen test) is described as a method to test whether the instruments are valid. But this is misleading. The J-test *cannot* establish instrument validity merely because it "fails to reject" the null; at best, it can uncover evidence *against* validity.

**What the J-Test Actually Does**

Let $Z$ denote the $n \times m$ matrix of instruments, and let $u$ be the structural error term from the IV model. The J-test evaluates the following moment conditions implied by instrument exogeneity:

$$
\begin{aligned}
H_0 &: \mathbb{E}[Z'u] = 0 \quad \text{(All moment conditions hold simultaneously)},\\
H_A &: \mathbb{E}[Z'u] \neq 0 \quad \text{(At least one moment condition fails)}.
\end{aligned}
$$

-   **Reject** $H_0$: At least one instrument is invalid, or the model is otherwise misspecified.
-   **Fail to reject** $H_0$: There is *no sample evidence* that the instruments are invalid, but this *does not* mean they are necessarily valid.

The J-statistic can be written (in a Generalized Method of Moments context) as:

$$
J = n \hat{g}' W \hat{g},
$$

where $\hat{g} = \frac{1}{n} \sum_{i=1}^n z_i \hat{u}_i$ is the sample average of instrument--residual covariances (for residuals $\hat{u}_i$), and $W$ is an appropriate weighting matrix (often the inverse of the estimated variance matrix of $\sqrt{n}\,\hat{g}$).

Under the null, $J$ is asymptotically $\chi^2_{m - k}$. A large $J$ (relative to a $\chi^2$ critical value) indicates rejection.

> **Key Insight**: **Failing to reject** the J-test null **does not confirm validity**. It just means the test *did not detect* evidence of invalid instruments. If the test has *low power* (e.g., in small samples or with weak instruments), you may see "no rejection" even when instruments are truly invalid.

------------------------------------------------------------------------

Why the "J-Test as a Validity Test" Is the Wrong Way to Think About It

1.  **The Null Hypothesis Is Almost Always Too Strong**
    -   Economic models are approximations; strict exogeneity rarely holds perfectly.
    -   Even when instruments are "plausibly" exogenous, the population moment $\mathbb{E}[Z'u]$ may only approximately hold.
    -   The J-test requires *all* instruments to be perfectly valid. Failing to reject $H_0$ does not prove that they are.
2.  **Weak Instruments Lead to Weak Power**
    -   The J-test can have low power when instruments are weak.
    -   You may fail to reject even *invalid* instruments if the test cannot detect violations.
3.  **Rejection Does Not Pinpoint Which Instrument Is Invalid**
    -   You only learn that *one or more* instruments (or the entire model) is problematic; the J-test doesn't tell you which ones.
4.  **Model Specification Error Confounds Interpretation**
    -   A J-test rejection can stem from instrument invalidity *or* from broader model mis-specification (e.g., incorrect functional form).
    -   The test does not distinguish these sources.
5.  **Overidentification Itself Does Not Guarantee a Validity Check**
    -   The J-test is only available if $m > k$. If $m = k$ (exact identification), no J-test is possible.
    -   Ironically, exactly-identified models often go "unquestioned" because we *cannot* run a J-test, yet that does not mean they are more valid.
6.  **The Test Implicitly Assumes Homogeneous Treatment Effects, So It Can Reject Even When All Instruments Are Valid**
    -   The J-test treats the structural parameter $\beta$ as a single number. When different instruments identify *different* local average treatment effects (each instrument moving a different complier subpopulation), the moment conditions $\mathbb{E}[Z'u] = 0$ implicitly require these distinct parameters to coincide [@angrist2000interpretation; @parente2012cautionary].
    -   Concretely, if instrument $Z_1$ identifies a LATE for one complier group and $Z_2$ identifies a LATE for another, each instrument used alone is valid, but the over-identified system imposes a single $\beta$ on both, and the residuals cannot be made simultaneously orthogonal to both instruments. The J-test then rejects, not because exogeneity fails, but because no single parameter can make the errors orthogonal to both instruments [@parente2012cautionary, p. 316]. Conversely, when instruments share the same motivation and scale, the estimated parameters tend to coincide and the J-test holds little additional information.
    -   The result may seem confusing at first: if each subset of overidentifying restrictions is valid, the full set ought to be too. But the residual's orthogonality to the instruments depends on the chosen set of instruments, so the restrictions tested when using two sets of instruments together are not the union of the restrictions tested with each set separately [@parente2012cautionary, p. 316]. A rejection therefore signals heterogeneity (or misspecification) rather than invalidity per se.

------------------------------------------------------------------------

How to Think About the J-Test Instead

A Diagnostic, Not a Proof

-   **Rejection**: Suggests a problem, either invalid instruments or mis-specification.
-   **No rejection**: Implies no detected evidence of invalidity, but not a proof of validity.

> **Analogy**: Not rejecting the J-test null is like a blood test that does not detect a virus. It does *not* guarantee the patient is healthy; the test may have been insensitive or the sample might have been too small.

Contextual Evaluation Is Key

-   **Substantive/Theoretical Knowledge**: Instrument validity ultimately hinges on whether you can justify $Z$ being uncorrelated with the error term *in theory*.
-   The J-test is merely *complementary*, not a substitute for compelling arguments about why instruments are exogenous.

------------------------------------------------------------------------

**Practical Implications and Recommendations**

1.  **Don't Rely Solely on the J-Test**
    -   Use it as a screening tool, but always provide theoretical or institutional justification for instrument exogeneity.
2.  **Assess Instrument Strength Separately**
    -   The J-test says nothing about relevance.
    -   Weak instruments reduce the power of the J-test.
    -   Check first-stage $F$-statistics or Kleibergen-Paap rk statistics.
3.  **Sensitivity and Robustness Analysis**
    -   Test different subsets of instruments or alternative specifications.
    -   Perform leave-one-out analyses to see whether dropping a particular instrument changes conclusions.
4.  **Use Weak-Instrument-Robust Tests**
    -   Consider Anderson-Rubin, Stock-Wright, or Conditional Likelihood Ratio tests.
    -   These remain valid when instruments are weak, provided the instruments are exogenous.

------------------------------------------------------------------------

Summary Table: Common Misinterpretations vs. Reality, given in Table \@ref(tab:iv-jtest-misinterpretations).

| **Common Misinterpretation**                                 | **Correct Understanding**                                                                                                           |
|-----------------------|-------------------------------------------------|
| "The J-test proves my instruments are valid."                | Failing to reject does *not* prove validity; it only means no evidence *against* validity was found.                                |
| "A high p-value shows strong evidence of validity."          | A high p-value shows no evidence *against* validity, possibly due to low power or other limitations.                                |
| "Rejecting the J-test means I know which instrument is bad." | Rejection only indicates a problem. It doesn't pinpoint which instrument or whether the issue is broader model misspecification.    |
| "The J-test replaces theory in validating instruments."      | The J-test is *complementary* to theory or institutional knowledge; instrument exogeneity still requires substantive justification. |

Table: (\#tab:iv-jtest-misinterpretations) Common misinterpretations of the overidentification J-test paired with the correct understanding of each.

------------------------------------------------------------------------


``` r
# Load packages
library(AER)  # Provides ivreg function

# Simulate data for a small demonstration
set.seed(42)
n <- 500
Z1 <- rnorm(n)
Z2 <- rnorm(n)
Z  <- cbind(Z1, Z2)

# Construct a (potentially) weak first stage
X <- 0.2 * Z1 + 0.1 * Z2 + rnorm(n)
u <- rnorm(n)
Y <- 1.5 * X + u

# Fit IV (overidentified) using both Z1 and Z2 as instruments
iv_model <- ivreg(Y ~ X | Z1 + Z2)

# Summary with diagnostics, including Sargan-Hansen J-test
summary(iv_model, diagnostics = TRUE)
#> 
#> Call:
#> ivreg(formula = Y ~ X | Z1 + Z2)
#> 
#> Residuals:
#>      Min       1Q   Median       3Q      Max 
#> -2.62393 -0.68911 -0.01314  0.69803  3.53553 
#> 
#> Coefficients:
#>             Estimate Std. Error t value Pr(>|t|)    
#> (Intercept)  0.02941    0.04579   0.642    0.521    
#> X            1.47136    0.17654   8.335 7.63e-16 ***
#> 
#> Diagnostic tests:
#>                  df1 df2 statistic  p-value    
#> Weak instruments   2 497    17.289 5.51e-08 ***
#> Wu-Hausman         1 497     0.003    0.959    
#> Sargan             1  NA     0.131    0.717    
#> ---
#> Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
#> 
#> Residual standard error: 1.005 on 498 degrees of freedom
#> Multiple R-Squared: 0.6794,	Adjusted R-squared: 0.6787 
#> Wald test: 69.47 on 1 and 498 DF,  p-value: 7.628e-16

# Interpretation:
# - If the J-test p-value is large, do NOT conclude "valid instruments."
# - Check the first-stage F-stat or other measures of strength.
```

**Interpretation of Output**:

-   A small J-test statistic (with a large p-value) means you *do not* reject the hypothesis that $\mathbb{E}[Z'u] = 0$. It does *not* prove that all instruments are valid; it only suggests the sample does not provide evidence against validity.

-   Always pair this with theory-based justifications for $Z$.

**Worked Example: J-Test Rejects Even with Valid Instruments**

The following simulation illustrates point 6 above. Two binary instruments $Z_1$ and $Z_2$ each identify a distinct LATE on a different complier subpopulation. Each instrument, used alone, recovers its own true LATE. Used together in an overidentified specification, the J-test rejects, even though every instrument is exogenous.


``` r
library(AER)
set.seed(123)

n  <- 5000
Z1 <- rbinom(n, 1, 0.5)
Z2 <- rbinom(n, 1, 0.5)

# Half of the units respond only to Z1 and half only to Z2
group <- ifelse(rbinom(n, 1, 0.5) == 1, "Z1_responder", "Z2_responder")

# True effects differ between the two groups, so the two LATEs differ
beta_Z1 <- 1.0
beta_Z2 <- 2.0

# X is endogenous: the resistance to treatment v is correlated with u
u <- rnorm(n)
v <- pnorm(0.6 * u + 0.8 * rnorm(n))
X <- as.integer(v < 0.2 + 0.6 * ifelse(group == "Z1_responder", Z1, Z2))

# Outcome with heterogeneous effects. Neither instrument enters directly.
Y <- ifelse(group == "Z1_responder", beta_Z1, beta_Z2) * X + u

df <- data.frame(Y, X, Z1, Z2)

# IV using Z1 only
iv_Z1 <- ivreg(Y ~ X | Z1, data = df)
summary(iv_Z1, diagnostics = TRUE)
#> 
#> Call:
#> ivreg(formula = Y ~ X | Z1, data = df)
#> 
#> Residuals:
#>       Min        1Q    Median        3Q       Max 
#> -3.691552 -0.681272  0.008884  0.682085  3.631570 
#> 
#> Coefficients:
#>             Estimate Std. Error t value Pr(>|t|)    
#> (Intercept)  0.27026    0.04926   5.487  4.3e-08 ***
#> X            0.95380    0.09578   9.958  < 2e-16 ***
#> 
#> Diagnostic tests:
#>                   df1  df2 statistic p-value    
#> Weak instruments    1 4998   492.552  <2e-16 ***
#> Wu-Hausman          1 4997     1.198   0.274    
#> Sargan              0   NA        NA      NA    
#> ---
#> Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
#> 
#> Residual standard error: 1.014 on 4998 degrees of freedom
#> Multiple R-Squared: 0.1488,	Adjusted R-squared: 0.1486 
#> Wald test: 99.17 on 1 and 4998 DF,  p-value: < 2.2e-16

# IV using Z2 only
iv_Z2 <- ivreg(Y ~ X | Z2, data = df)
summary(iv_Z2, diagnostics = TRUE)
#> 
#> Call:
#> ivreg(formula = Y ~ X | Z2, data = df)
#> 
#> Residuals:
#>      Min       1Q   Median       3Q      Max 
#> -4.31442 -0.79287  0.03574  0.83251  4.18076 
#> 
#> Coefficients:
#>             Estimate Std. Error t value Pr(>|t|)    
#> (Intercept) -0.33299    0.06293  -5.291 1.27e-07 ***
#> X            2.17992    0.12308  17.711  < 2e-16 ***
#> 
#> Diagnostic tests:
#>                   df1  df2 statistic p-value    
#> Weak instruments    1 4998     419.4  <2e-16 ***
#> Wu-Hausman          1 4997     186.4  <2e-16 ***
#> Sargan              0   NA        NA      NA    
#> ---
#> Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
#> 
#> Residual standard error: 1.211 on 4998 degrees of freedom
#> Multiple R-Squared: -0.213,	Adjusted R-squared: -0.2132 
#> Wald test: 313.7 on 1 and 4998 DF,  p-value: < 2.2e-16

# Overidentified model (Z1 + Z2)
iv_both <- ivreg(Y ~ X | Z1 + Z2, data = df)
summary(iv_both, diagnostics = TRUE)
#> 
#> Call:
#> ivreg(formula = Y ~ X | Z1 + Z2, data = df)
#> 
#> Residuals:
#>      Min       1Q   Median       3Q      Max 
#> -3.98054 -0.67609  0.02783  0.72564  3.85739 
#> 
#> Coefficients:
#>             Estimate Std. Error t value Pr(>|t|)    
#> (Intercept) -0.00962    0.03898  -0.247    0.805    
#> X            1.52267    0.07305  20.844   <2e-16 ***
#> 
#> Diagnostic tests:
#>                   df1  df2 statistic  p-value    
#> Weak instruments    2 4997    513.98  < 2e-16 ***
#> Wu-Hausman          1 4997    114.62  < 2e-16 ***
#> Sargan              1   NA     67.27 2.37e-16 ***
#> ---
#> Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
#> 
#> Residual standard error: 1.067 on 4998 degrees of freedom
#> Multiple R-Squared: 0.05833,	Adjusted R-squared: 0.05814 
#> Wald test: 434.5 on 1 and 4998 DF,  p-value: < 2.2e-16
```

IV using $Z_1$ only gives 0.95 (standard error 0.10) and IV using $Z_2$ only gives 2.18 (standard error 0.12), both within sampling error of the true LATEs of 1 and 2. The overidentified model returns 1.52, a weighted average of the two. The Sargan test rejects decisively (67.3 with one degree of freedom, $p < 0.001$), not because either instrument fails the exclusion restriction, but because no single $\beta$ can make the residuals orthogonal to both instruments simultaneously. The practical takeaway: when multiple instruments target different complier groups, consider reporting separate IV estimates or methods that explicitly accommodate treatment-effect heterogeneity (e.g., the [Local Average Treatment Effect](#sec-local-average-treatment-effects) interpretation, or marginal-treatment-effect frameworks).

------------------------------------------------------------------------

### Sensitivity to Exclusion Violations {#sec-plausibly-exogenous}

Since the exclusion restriction cannot be tested, the productive question is not whether it holds exactly but how large a violation the conclusion can absorb before it changes. @conley2012plausibly formalize this by letting the instrument enter the structural equation directly,

$$
Y = X \beta + Z \gamma + \varepsilon
$$

where $\gamma = 0$ returns standard IV. Once $\gamma$ is allowed to be non-zero but confined to a region the analyst is willing to defend, $\beta$ is partially identified, and two reporting strategies follow.

The *union of confidence intervals* fixes a candidate $\gamma$, subtracts $Z\gamma$ from the outcome, runs IV on the adjusted outcome, and takes the union of the resulting intervals over the assumed support of $\gamma$. The *local-to-zero* approximation instead treats $\gamma$ as a draw from a prior with mean $\mu_\gamma$ and variance $\Omega_\gamma$, which shifts the IV estimator by $A\mu_\gamma$ and inflates its variance by $A \Omega_\gamma A'$, where $A = (X'P_Z X)^{-1} X' P_Z Z$. In the just-identified case with one instrument and one endogenous regressor, $A$ collapses to the scalar $Z'Z / Z'X$, so the whole exercise can be carried out by hand.


``` r
set.seed(2024)
n <- 5000

Z <- rnorm(n)
u <- rnorm(n)                            # the confounder
X <- 0.6 * Z + 0.8 * u + rnorm(n)        # endogenous regressor

beta_true  <- 1
gamma_true <- 0.1                        # small direct effect of Z on Y
Y <- beta_true * X + gamma_true * Z + 0.8 * u + rnorm(n)

demean <- function(v) v - mean(v)
Zc <- demean(Z)
Xc <- demean(X)
Yc <- demean(Y)

b_iv  <- sum(Zc * Yc) / sum(Zc * Xc)
resid <- Yc - b_iv * Xc
se_iv <- sqrt(sum(Zc^2 * resid^2)) / abs(sum(Zc * Xc))   # heteroskedasticity robust
A     <- sum(Zc^2) / sum(Zc * Xc)                        # how hard gamma moves the estimate

crit <- qnorm(0.975)

# union of 95% intervals over |gamma| <= delta
uci <- function(delta) {
  grid <- seq(-delta, delta, length.out = 201)
  centres <- b_iv - A * grid
  c(lower = min(centres) - crit * se_iv,
    upper = max(centres) + crit * se_iv)
}

# local-to-zero interval with gamma ~ N(0, sd_gamma^2)
ltz <- function(sd_gamma) {
  se <- sqrt(se_iv^2 + (A * sd_gamma)^2)
  c(lower = b_iv - crit * se, upper = b_iv + crit * se)
}

deltas <- c(0, 0.02, 0.05, 0.10, 0.20)
sensitivity <- data.frame(
  gamma_bound = deltas,
  uci_lower   = sapply(deltas, function(d) uci(d)["lower"]),
  uci_upper   = sapply(deltas, function(d) uci(d)["upper"]),
  ltz_lower   = sapply(deltas, function(d) ltz(d)["lower"]),
  ltz_upper   = sapply(deltas, function(d) ltz(d)["upper"])
)

round(sensitivity, 3)
#>   gamma_bound uci_lower uci_upper ltz_lower ltz_upper
#> 1        0.00     1.034     1.160     1.034     1.160
#> 2        0.02     0.998     1.196     1.002     1.192
#> 3        0.05     0.944     1.250     0.909     1.285
#> 4        0.10     0.853     1.341     0.737     1.457
#> 5        0.20     0.673     1.521     0.385     1.809

# smallest direct effect that pushes the interval onto zero
breakdown <- (b_iv - crit * se_iv) / abs(A)
round(c(iv_estimate = b_iv, robust_se = se_iv, A = A, breakdown_gamma = breakdown), 3)
#>     iv_estimate       robust_se               A breakdown_gamma 
#>           1.097           0.032           1.809           0.572
```

Three things are worth reading off this output. The naive IV estimate is centered on $\beta + \gamma A$ rather than on $\beta = 1$ (here $\gamma A = 0.18$, of which this sample shows 0.10 because sampling error happens to pull the other way), which is the sense in which a direct effect of the instrument on the outcome is amplified by a weak first stage: $A$ is inversely proportional to $\mathrm{Cov}(Z, X)$, so the same direct effect does more damage the weaker the instrument. The union interval widens linearly in the assumed bound on $\gamma$ and still covers the truth at the bounds a careful analyst would defend here. And the breakdown value answers the question a referee actually asks, which is not "is the instrument perfect" but "how imperfect would it have to be before I stop believing you".

The same logic scales to the literature review that @mellon2025rain runs over the weather-IV corpus: each cataloged direct effect of weather on an outcome implies a range for $\gamma$, and feeding that range through the sensitivity analysis is what turns an abstract worry about the exclusion restriction into a statement about whether a specific published estimate survives.

A complementary route drops the prior on $\gamma$ entirely. @nevo2012identification assume instead that the instrument is *less* endogenous than the regressor it instruments and correlated with the structural error in the same direction, which is often a defensible reading of institutional knowledge, and derive analytic bounds on $\beta$ from those two inequalities alone. Where the analyst can argue about relative endogeneity more comfortably than about the magnitude of a direct effect, that is the easier assumption to defend in a seminar.

#### An Omitted-Variable-Bias View of Instrument Validity

The Conley-Hansen-Rossi parameterization asks the analyst to name a plausible magnitude for $\gamma$, which is hard when the direct channel is an unmeasured confounder rather than a known pathway. @cinelli2025omitted reframe the same question in the language of omitted variable bias. Suppose an unobserved $W$ is what breaks the design, so that the instrument is valid only conditional on $W$. The bias in the Anderson-Rubin analysis is then governed by two partial $R^2$ quantities, the share of residual variation in the instrument that $W$ explains and the share of residual variation in the outcome that $W$ explains, and their product bounds how far the confidence interval can move. Two summaries follow. The robustness value is the strength a confounder would need on both margins to render the result statistically insignificant, and the extreme robustness value is the strength it would need on the instrument side alone if it explained all of the residual outcome variation. Both are reported on the familiar $R^2$ scale, and both can be benchmarked against observed covariates, which answers the question of how strong a confounder would have to be, compared with race or region, to overturn the finding.

The package accompanying the paper runs the whole analysis on Card's returns-to-schooling design.


``` r
library(iv.sensemakr)
data("card")

y <- card$lwage
d <- card$educ
z <- card$nearc4
x <- model.matrix(~ exper + expersq + black + south + smsa + reg661 + reg662 +
                    reg663 + reg664 + reg665 + reg666 + reg667 + reg668 + smsa66,
                  data = card)

card_fit <- iv_fit(y, d, z, x)
card_fit
#> 
#> Instrumental Variable Estimation
#> (Anderson-Rubin Approach)
#> =============================================
#> IV Estimates:
#>   Coef. Estimate: 0.132
#>   t-value: 2.33
#>   p-value: 0.02
#>   Conf. Interval: [0.025, 0.285]
#> Note: H0 = 0, alpha = 0.05, df = 2994.
#> =============================================
#> See summary for first stage and reduced form.

sensemakr(card_fit, benchmark_covariates = "black")
#> 
#> Sensitivity Analysis for Instrumental Variables
#> (Anderson-Rubin Approach)
#> =============================================================
#> IV Estimates:
#>   Coef. Estimate: 0.132
#>   t-value: 2.33
#>   p-value: 0.02
#>   Conf. Interval: [0.025, 0.285]
#> 
#> Sensitivity Statistics:
#>   Extreme Robustness Value: 0.000523
#>   Robustness Value: 0.00667
#> 
#> Bounds on Omitted Variable Bias:
#>  Bound Label  R2zw.x R2y0w.zx Lower CI Upper CI Crit. Thr.
#>     1x black 0.00221    0.075  -0.0212    0.402       2.59
#> 
#> Note: H0 = 0, q >= 1, alpha = 0.05, df = 2994.
#> =============================================================
#> See summary for first stage and reduced form.
```

The point estimate is a 13.2% return to a year of schooling with an Anderson-Rubin interval of roughly $[0.025, 0.285]$, so the design is significant but not comfortably so. The robustness value of about 0.7% says that a confounder explaining under one percent of the residual variation in both college proximity and wages would be enough to push the interval onto zero. The benchmark row makes that concrete: a confounder as strongly related to proximity and to wages as being Black in this sample would widen the interval to include zero. That is a fragility statement no first-stage $F$ or overidentification test would have produced, and it is the sort of evidence that belongs next to the estimate rather than in a referee's imagination.


``` r
ovb_contour_plot(card_fit, benchmark_covariates = "black",
                 lim = 0.006, lim.y = 0.12)
```

<div class="figure" style="text-align: center">
<img src="34-instrumental_var_files/figure-html/iv-cinelli-hazlett-contour-1.png" alt="Contour plot. The horizontal axis is the partial R squared of the omitted variable with the instrument and the vertical axis is its partial R squared with the outcome, from 0 to 0.006 and from 0 to 0.12. The contours fall from upper left to lower right. The value is 0.025 at the observed estimate in the corner and minus 0.021 at a benchmark confounder as strong as the race covariate, which lies beyond the dashed zero contour, so a confounder of that strength is enough to make the interval include zero." width="90%" />
<p class="caption">(\#fig:iv-cinelli-hazlett-contour)Anderson-Rubin sensitivity contours for the schooling coefficient as a function of how strongly an unobserved confounder is associated with college proximity and with wages, benchmarked against the observed race covariate.</p>
</div>

#### Estimating the Violation Instead of Assuming It

@kippersluis2018beyond push the plausibly exogenous framework one step further by refusing to treat $\gamma$ as a quantity the analyst must guess. Their observation is that many designs contain a subsample in which the first stage is zero by construction, the no-first-stage sample already described above. Within that subsample the reduced form identifies $\gamma$ directly, because there is no indirect channel left for the instrument to work through. Plugging the estimated $\gamma$, and its sampling uncertainty, back into the union-of-intervals or local-to-zero machinery converts an assumption into an estimate, and it usually tightens the bounds considerably relative to an analyst-chosen support. The requirement is a credible zero-first-stage group and the willingness to assume that the direct effect is the same in that group as in the rest of the sample, which is itself an assumption, but a more transparent one than a prior over $\gamma$.

------------------------------------------------------------------------

### When Instruments Disagree {#sec-instruments-disagree}

Nothing in IV practice generates more confusion than two instruments for the same treatment that return different numbers. The reflex is to treat the disagreement as evidence that one instrument is invalid, and to reach for the overidentification test to find out which. Both moves are too quick, and the reason is that the object each instrument identifies is not the same object.

#### The Same Question, Two Instruments, Two Answers

@card1995using's returns-to-schooling design is the canonical case. Proximity to a four-year college and proximity to a two-year college are both plausible shifters of educational attainment, and both are available in the same sample.


``` r
library(ivreg)
data(SchoolingReturns, package = "ivreg")

card_d <- within(SchoolingReturns, {
  lwage   <- log(wage)
  near4   <- as.integer(nearcollege4 != "none")
  near2   <- as.integer(nearcollege2 == "yes")
  black   <- as.integer(ethnicity == "afam")
  smsa_d  <- as.integer(smsa == "yes")
  south_d <- as.integer(south == "yes")
  exper2  <- experience^2
})

controls <- "experience + exper2 + black + south_d + smsa_d"
f_ols <- as.formula(paste("lwage ~ education +", controls))
f_iv  <- function(z) as.formula(paste("lwage ~ education +", controls,
                                      "| . - education +", z))

fits <- list(
  OLS          = lm(f_ols, data = card_d),
  `IV: 4-year` = ivreg(f_iv("near4"), data = card_d),
  `IV: 2-year` = ivreg(f_iv("near2"), data = card_d),
  `IV: both`   = ivreg(f_iv("near4 + near2"), data = card_d)
)

round(t(sapply(fits, function(m) {
  c(estimate = unname(coef(m)["education"]),
    se       = unname(sqrt(diag(vcov(m)))["education"]))
})), 4)
#>            estimate     se
#> OLS          0.0740 0.0035
#> IV: 4-year   0.1323 0.0492
#> IV: 2-year   0.3498 0.2008
#> IV: both     0.1608 0.0486
```

OLS returns a 7.4% return to a year of schooling. The four-year proximity instrument returns 13.2%, the two-year instrument returns 35.0%, and pooling them returns 16.1%. Taken at face value the two instruments disagree by a factor of nearly three about the same parameter in the same sample. Now look at what the standard diagnostics say about that disagreement.


``` r
round(summary(fits[["IV: both"]], diagnostics = TRUE)$diagnostics, 3)
#>                  df1  df2 statistic p-value
#> Weak instruments   2 3002     9.453   0.000
#> Wu-Hausman         1 3002     3.868   0.049
#> Sargan             1   NA     2.651   0.103

round(rbind(
  `4-year` = summary(fits[["IV: 4-year"]], diagnostics = TRUE)$diagnostics["Weak instruments", ],
  `2-year` = summary(fits[["IV: 2-year"]], diagnostics = TRUE)$diagnostics["Weak instruments", ]
), 3)
#>        df1  df2 statistic p-value
#> 4-year   1 3003    16.718   0.000
#> 2-year   1 3003     2.805   0.094
```

The Sargan statistic is 2.65 with a p-value of 0.10, so the overidentification test does not reject. A reader who stopped there would report that the instruments pass and that the pooled estimate of 16.1% is well identified. The first-stage statistics explain why that reading is unsafe. The two-year instrument has an $F$ of 2.8, nowhere near any usable threshold, so its point estimate of 35% carries a standard error of 0.20 and is statistically indistinguishable from almost anything, including 13.2%. The J-test did not vindicate the instruments. It failed to detect a difference that the data were never powerful enough to detect, which is the low-power failure mode set out in the J-test discussion above.

Even with a stronger second instrument, disagreement would not by itself indict either one. Each Wald ratio is a LATE for the compliers of its own instrument, and proximity to a two-year college moves a different group of men into schooling than proximity to a four-year college does. A crude look at whose schooling each instrument actually shifts makes the point.


``` r
card_d$low_father_educ <- ifelse(is.na(card_d$feducation), NA,
                                 as.integer(card_d$feducation <= 12))

round(sapply(split(card_d, card_d$low_father_educ), function(g) {
  c(near4 = unname(coef(lm(as.formula(paste("education ~ near4 +", controls)),
                           data = g))["near4"]),
    near2 = unname(coef(lm(as.formula(paste("education ~ near2 +", controls)),
                           data = g))["near2"]))
}), 3)
#>           0     1
#> near4 0.640 0.273
#> near2 0.277 0.044
```

The first stage of each instrument varies substantially across groups defined by father's education, and the two instruments vary differently. Whatever the two Wald ratios are estimating, they are averaging over different men with different returns. @card2001estimating built his reconciliation of the IV-above-OLS pattern in the schooling literature on exactly this observation, and @heckman2006understanding formalized it. With essential heterogeneity, meaning that people select into treatment partly on their own idiosyncratic gains, different instruments identify different weighted averages of the same underlying marginal treatment effect curve, and the weights are instrument-specific.

#### What a J-Test Rejection Actually Means

The simulation below makes the ambiguity precise. Two binary instruments, each moving a different half of the population into treatment, are run through four data-generating processes: effects homogeneous or heterogeneous, crossed with the second instrument being valid or having a direct effect on the outcome. In each cell the Sargan statistic is computed 400 times and the rejection rate at the 5% level is recorded.


``` r
set.seed(11)

sargan_p <- function(y, d, Z) {
  n    <- length(y)
  D    <- cbind(1, d)
  Zf   <- cbind(1, Z)
  Dhat <- Zf %*% qr.solve(Zf, D)
  b    <- qr.solve(Dhat, y)
  u    <- as.vector(y - D %*% b)
  stat <- n * summary(lm(u ~ Z))$r.squared
  pchisq(stat, df = ncol(Z) - 1, lower.tail = FALSE)
}

draw_iv <- function(n, heterogeneous, invalid) {
  Z1  <- rbinom(n, 1, 0.5)
  Z2  <- rbinom(n, 1, 0.5)
  grp <- rbinom(n, 1, 0.5)            # which instrument a unit responds to
  u   <- rnorm(n)                     # the confounder
  d   <- as.numeric(-0.4 + 1.4 * ifelse(grp == 1, Z1, Z2) + 0.8 * u + rnorm(n) > 0)
  beta <- if (heterogeneous) ifelse(grp == 1, 1, 3) else 2
  y <- beta * d + 0.8 * u + rnorm(n) + if (invalid) 0.35 * Z2 else 0
  list(y = y, d = d, Z = cbind(Z1, Z2))
}

cells <- expand.grid(heterogeneous = c(FALSE, TRUE), invalid = c(FALSE, TRUE))
cells$rejection_rate <- apply(cells, 1, function(cell) {
  p <- replicate(400, {
    s <- draw_iv(2000, as.logical(cell[["heterogeneous"]]), as.logical(cell[["invalid"]]))
    sargan_p(s$y, s$d, s$Z)
  })
  mean(p < 0.05)
})
cells
#>   heterogeneous invalid rejection_rate
#> 1         FALSE   FALSE         0.0325
#> 2          TRUE   FALSE         0.9875
#> 3         FALSE    TRUE         0.9925
#> 4          TRUE    TRUE         1.0000
```

The first row is the textbook case and the test behaves, rejecting about 3% of the time against a nominal 5%. The interesting rows are the second and third. When both instruments are perfectly valid but identify different LATEs, the test rejects about 99% of the time. When effects are homogeneous but one instrument has a direct effect on the outcome, the test also rejects about 99% of the time. The two rows are empirically indistinguishable from the J-statistic alone, which is the formal content of the warning in @parente2012cautionary and the reason @kiviet2020testing calls the exercise testing the impossible. A rejection tells you that no single parameter makes the residuals orthogonal to both instruments. It does not tell you whether that is because an instrument is invalid or because there is no single parameter to find.

#### A Testable Implication That Does Separate the Two Cases

The situation is not hopeless. Instrument validity combined with monotonicity has testable implications that heterogeneity alone does not violate. Under independence, exclusion, and monotonicity, the distribution of the outcome among the treated must shift in a restricted way when the instrument is switched on, because the extra treated units are compliers and they must arrive with a non-negative density. This is the instrumental inequality of @balke1997bounds, sharpened into a statistical test for continuous outcomes by @kitagawa2015test and developed in moment-inequality form by @huber2015testing and @mourifie2017testing.


``` r
set.seed(3)

draw_binary_iv <- function(n, heterogeneous, direct) {
  Z   <- rbinom(n, 1, 0.5)
  grp <- rbinom(n, 1, 0.5)
  u   <- rnorm(n)
  d   <- as.numeric(-0.3 + 0.8 * Z + 0.8 * u + rnorm(n) > 0)
  beta <- if (heterogeneous) ifelse(grp == 1, 0, 4) else 2
  y <- beta * d + 0.8 * u + rnorm(n) + direct * Z
  list(y = y, d = d, z = Z)
}

# under validity and monotonicity both gaps are non-negative in every bin
complier_density_gaps <- function(y, d, z, nbin = 6) {
  brks <- quantile(y, seq(0, 1, length.out = nbin + 1))
  brks[1] <- -Inf
  brks[nbin + 1] <- Inf
  bin <- cut(y, brks, labels = FALSE)
  n1 <- sum(z == 1)
  n0 <- sum(z == 0)
  share <- function(dv, zv) {
    tabulate(bin[d == dv & z == zv], nbins = nbin) / if (zv == 1) n1 else n0
  }
  c(min_treated_gap = min(share(1, 1) - share(1, 0)),
    min_control_gap = min(share(0, 0) - share(0, 1)),
    approx_se       = sqrt(1 / n1 + 1 / n0) * 0.5)
}

valid_het   <- draw_binary_iv(2e5, heterogeneous = TRUE,  direct = 0)
invalid_hom <- draw_binary_iv(2e5, heterogeneous = FALSE, direct = 1)

round(rbind(
  `valid, wildly heterogeneous` = complier_density_gaps(valid_het$y, valid_het$d, valid_het$z),
  `invalid, homogeneous`        = complier_density_gaps(invalid_hom$y, invalid_hom$d, invalid_hom$z)
), 4)
#>                             min_treated_gap min_control_gap approx_se
#> valid, wildly heterogeneous          0.0232          0.0001    0.0022
#> invalid, homogeneous                -0.0270         -0.0187    0.0022
```

Heterogeneity, no matter how extreme, leaves the implied complier densities non-negative. The direct effect drives them clearly negative, by an order of magnitude more than the sampling noise in a bin. Unlike the J-test, this diagnostic is available in just-identified designs, where there is nothing to overidentify, and it targets validity rather than parameter agreement. Its limitation is the reverse of the J-test's. It has no power against violations that leave the outcome distributions inside the bounds, and it maintains monotonicity, so a rejection indicts the pair of assumptions rather than exclusion alone.

#### Reconciling the Estimates with a Single MTE Curve

Suppose the instruments survive the validity checks and still disagree. The constructive move is to stop asking which estimate is right and start asking whether one marginal treatment effect curve can generate all of them. Each Wald ratio is an average of $\text{MTE}(u)$ over the interval of unobserved resistance $u$ that its instrument spans, so a handful of instruments, or one instrument evaluated in subsamples with different baseline take-up, trace out different pieces of the same curve [@heckman2005structural; @brinch2017beyond].


``` r
set.seed(5)
n  <- 60000
U  <- runif(n)                       # unobserved resistance to treatment
Z1 <- rbinom(n, 1, 0.5)
Z2 <- rbinom(n, 1, 0.5)
p_true <- 0.10 + 0.25 * Z1 + 0.45 * Z2
D <- as.numeric(U <= p_true)

a1 <- 2.0; b1 <- -1.0                # E[Y(1) | U = u] = a1 + b1 * u
a0 <- 0.2; b0 <-  2.0                # E[Y(0) | U = u] = a0 + b0 * u
Y  <- ifelse(D == 1, a1 + b1 * U, a0 + b0 * U) + rnorm(n, 0, 0.5)

wald <- function(keep, z) {
  (mean(Y[keep & z == 1]) - mean(Y[keep & z == 0])) /
    (mean(D[keep & z == 1]) - mean(D[keep & z == 0]))
}

observed <- c(
  `Z1 given Z2 = 0` = wald(Z2 == 0, Z1),
  `Z1 given Z2 = 1` = wald(Z2 == 1, Z1),
  `Z2 given Z1 = 0` = wald(Z1 == 0, Z2),
  `Z2 given Z1 = 1` = wald(Z1 == 1, Z2)
)

# nonparametric first stage, then the separate approach to the MTE curve
p_hat <- ave(D, Z1, Z2, FUN = mean)
m1 <- lm(Y ~ p_hat, subset = D == 1)
m0 <- lm(Y ~ p_hat, subset = D == 0)
a1_hat <- coef(m1)[1]
b1_hat <- 2 * coef(m1)[2]
a0_hat <- coef(m0)[1] - coef(m0)[2]
b0_hat <- 2 * coef(m0)[2]

mte_late <- function(pa, pb) (a1_hat - a0_hat) + (b1_hat - b0_hat) * (pa + pb) / 2

margins <- list(c(0.10, 0.35), c(0.55, 0.80), c(0.10, 0.55), c(0.35, 0.80))
data.frame(
  complier_margin = sapply(margins, function(m) paste0("(", m[1], ", ", m[2], "]")),
  wald            = round(as.numeric(observed), 3),
  mte_implied     = round(sapply(margins, function(m) mte_late(m[1], m[2])), 3),
  truth           = round(sapply(margins, function(m) (a1 - a0) + (b1 - b0) * (m[1] + m[2]) / 2), 3)
)
#>   complier_margin   wald mte_implied  truth
#> 1     (0.1, 0.35]  1.131       1.138  1.125
#> 2     (0.55, 0.8] -0.265      -0.250 -0.225
#> 3     (0.1, 0.55]  0.827       0.830  0.825
#> 4     (0.35, 0.8]  0.052       0.058  0.075
```

The four Wald ratios run from 1.13 down to $-0.27$, a sign reversal, and every one of them is correct. They differ because the men they move differ. The first instrument at a low baseline take-up shifts people with little resistance to treatment and large gains, while the same instrument at a high baseline take-up reaches people with high resistance to treatment, whom the treatment harms. Estimating one MTE curve from the propensity score and integrating it over each complier margin reproduces all four numbers. The disagreement was never a contradiction, it was four different questions.

This reconciliation is the practical payoff of the forward-engineering program. It also supplies the falsification test that the J-statistic cannot deliver. If no single MTE curve, subject to whatever shape restrictions the analyst is willing to defend, can rationalize the full set of estimates, then the model is rejected, and this time the rejection means something [@mogstad2018using; @mogstad2021causal]. When that happens the question becomes which assumption to relax, and @masten2021salvaging give a formal answer. They relax the exclusion or exogeneity assumption by degrees, find the smallest relaxations that the data no longer reject, and report the set of parameter values consistent with them, so that a rejected design delivers bounds rather than nothing. @angrist2013extrapolating take the complementary route of reweighting one instrument's compliers toward another's population under a conditional effect ignorability assumption, which turns a bare disagreement into a testable statement about the covariates that drive it.

A workable order of operations when two instruments disagree:

1.  Check whether they disagree at all in a statistical sense. Weak instruments produce spectacular point estimates with intervals wide enough to swallow every rival estimate, as the two-year proximity instrument does above.
2.  Compare first stages and complier composition across observable groups. Instruments that move different people should not be expected to agree.
3.  Run the validity checks that do not presume a common parameter: the instrumental inequalities, the no-first-stage placebo, covariate balance on the instrument.
4.  Try to rationalize the estimates with a single MTE curve. Report the curve and the weights, not just the point estimates.
5.  If the model is falsified, report what survives, which is bounds under partial validity or the estimate from the design whose exclusion argument is strongest, with a sensitivity analysis attached.
6.  Report all of the estimates. A table of instrument-specific LATEs with their complier shares is more informative than a pooled number that averages them with weights nobody chose.

------------------------------------------------------------------------

### A Range Check on the Estimate {#sec-late-range-check}

The simplest validity check uses no test statistic at all. When the outcome is bounded, the assumptions that deliver a LATE also bound it. For a binary outcome, independence, exclusion, and monotonicity identify each complier potential-outcome mean separately [@imbens1997estimating; @abadie2002instrumental],

$$
\begin{aligned}
E[Y_1 \mid C] &= \frac{E[YD \mid Z = 1] - E[YD \mid Z = 0]}{\pi_C}, \\
E[Y_0 \mid C] &= \frac{E[Y(1 - D) \mid Z = 0] - E[Y(1 - D) \mid Z = 1]}{\pi_C},
\end{aligned}
$$

with $\pi_C = E[D \mid Z = 1] - E[D \mid Z = 0]$ the complier share. Both must lie in $[0, 1]$. It follows that the LATE lies in $[-1, 1]$ and, equivalently, that the reduced form can be no larger in absolute value than the first stage: each complier can move a binary outcome by at most one, and no one else can move it at all. These are the binary-outcome case of the instrumental inequalities discussed in Section \@ref(sec-instruments-disagree). The same reasoning applies to any bounded outcome. A share must give complier means in $[0, 1]$, a count must give nonnegative complier means, and an outcome on $[a, b]$ must give a LATE inside $[a - b, b - a]$.

When the estimate is outside the range, the size of the excess is informative. The reduced form is $\rho = \pi_C \cdot \text{LATE} + \gamma$, where $\gamma$ is any direct effect of the instrument on the outcome. With a binary outcome $|\pi_C \cdot \text{LATE}| \le \pi_C$, so a reduced form above the first stage requires a direct effect of at least $|\rho| - \pi_C$. The range check therefore turns an impossible estimate into a lower bound on the exclusion violation, on the same scale as the [sensitivity analysis](#sec-plausibly-exogenous) above.

@lee2026bankruptcy reports exactly such an estimate. Instrumenting bankruptcy filing with exposure to bankruptcy lawyer ads among households at high risk of filing, the first stage is 0.009 per 1,000 ads (standard error 0.002, $F = 14.3$), and the second-stage coefficient for having a prime credit score three years later is 1.740 (0.435). A binary outcome cannot rise by 174 percentage points for each complier. The implied reduced form is about $1.74 \times 0.009 \approx 0.016$, almost twice the 0.009 complier share, so if the point estimates were exact at least 0.007 of the reduced form would have to come from households whose filing did not change. That is the channel the paper itself names when it doubts the exclusion restriction: households who see the ads, look into bankruptcy, and then renegotiate or consolidate their debts without filing.

Sampling error is the other explanation, and it cannot be dismissed. The conventional 95 percent interval, $1.74 \pm 1.96 \times 0.435$, runs from about 0.89 to 2.59 and so reaches back inside the feasible range, and with a first-stage $F$ of 14 that interval is too narrow anyway (Section \@ref(sec-tf-procedure)). The range check does not say which explanation is right. It says that the IV coefficient is not a credible estimate of the effect of filing on compliers, which is why the paper rests its conclusions on the reduced form. The coefficient for delinquency in the same table, $-0.74$, is inside the range and passes this check, though that is not evidence that its exclusion restriction holds.

The simulation below builds a design with a small complier share and a modest direct effect of the instrument on a binary outcome. The function `late_range_check()` reports the Wald estimate, the two implied complier means, and the minimum direct effect implied by the excess.


``` r
late_range_check <- function(y, d, z) {
  pi_c <- mean(d[z == 1]) - mean(d[z == 0])
  rho  <- mean(y[z == 1]) - mean(y[z == 0])
  c(first_stage = pi_c,
    reduced_form = rho,
    wald = rho / pi_c,
    complier_mean_y1 = (mean((y * d)[z == 1]) - mean((y * d)[z == 0])) / pi_c,
    complier_mean_y0 = (mean((y * (1 - d))[z == 0]) - mean((y * (1 - d))[z == 1])) / pi_c,
    min_direct_effect = max(0, abs(rho) - pi_c))
}

simulate_range <- function(n, direct) {
  z    <- rbinom(n, 1, 0.5)
  type <- sample(c("always", "complier", "never"), n, replace = TRUE,
                 prob = c(0.05, 0.01, 0.94))
  d    <- as.integer(type == "always" | (type == "complier" & z == 1))
  # Filing raises the chance of a prime score by 30 points; the instrument
  # also raises it directly for everyone by `direct` (debt renegotiation).
  p    <- 0.35 + 0.30 * d + direct * z
  y    <- rbinom(n, 1, p)
  late_range_check(y, d, z)
}

set.seed(34)
rbind(
  `valid instrument`              = simulate_range(4e6, direct = 0),
  `direct effect of 0.015`        = simulate_range(4e6, direct = 0.015)
) |> round(3)
#>                        first_stage reduced_form  wald complier_mean_y1
#> valid instrument              0.01        0.003 0.292            0.653
#> direct effect of 0.015        0.01        0.018 1.754            0.744
#>                        complier_mean_y0 min_direct_effect
#> valid instrument                  0.361             0.000
#> direct effect of 0.015           -1.010             0.008
```

With a valid instrument the Wald estimate is close to the true 0.30 and both complier means sit inside $[0, 1]$. A direct effect of 1.5 percentage points, small enough to escape notice in a balance table, is divided by a complier share of 0.01 and turns into a LATE of almost 1.8 and a complier mean without treatment below zero. The minimum direct effect the check reports is a lower bound, here about half of the true direct effect, because the check only sees the part of the violation that pushes the estimate outside the feasible range.

### Evidence on the Exclusion Restriction {#sec-exclusion-evidence}

The exclusion restriction cannot be tested, but that is not the same as saying nothing can be shown. What an analyst can do is assemble evidence that would be unlikely to look this way if the restriction failed in the ways most plausible for this design. @imbens2014instrumental frames the task exactly that way, as the accumulation of partial evidence rather than the search for a single decisive test. Table \@ref(tab:iv-exclusion-evidence) collects the pieces, what each can establish, and what it cannot.

| Evidence | What it can show | What it cannot show |
|--------------------|-----------------------------|------------------------|
| Institutional and design argument [@imbens2014instrumental; @angrist2009mostly] | That the assignment mechanism is understood and the plausible alternative channels have been named | Anything quantitative, and it is only as good as the analyst's knowledge of the setting |
| Covariate balance on the instrument | That the instrument looks as good as randomly assigned with respect to observables | Anything about unobservables, which is where the violation usually lives |
| No-first-stage samples [@kippersluis2018beyond] | A direct estimate of the reduced form where no indirect channel exists, which is an estimate of $\gamma$ itself | That the direct effect is the same in the rest of the sample |
| Placebo and negative-control outcomes [@lipsitch2010negative] | That the instrument does not move outcomes it has no business moving | That it fails to move the one outcome that matters through a back channel |
| Instrumental inequalities [@balke1997bounds; @kitagawa2015test; @huber2015testing; @mourifie2017testing] | Statistical rejection of validity plus monotonicity, available even when just identified | Validity when the test fails to reject, and it maintains monotonicity |
| Range check on a bounded outcome [@imbens1997estimating; @abadie2002instrumental] | That the estimate is impossible under the maintained assumptions, and a lower bound on the direct effect that would explain it | Anything when the estimate is inside the range, and on its own it cannot separate a violation from sampling noise |
| Overidentification tests [@sargan1958estimation; @hansen1982large] | Whether the data reject the hypothesis that two strong instruments identify the same parameter | Which instrument is invalid, or whether the rejection is heterogeneity [@parente2012cautionary; @kiviet2020testing] |
| Monotonicity tests in examiner designs [@frandsen2023judging] | Joint rejection of exclusion and monotonicity in leniency designs | Which of the two failed |
| Sensitivity analysis [@conley2012plausibly; @nevo2012identification; @cinelli2025omitted] | How large a violation the conclusion survives, on an interpretable scale | That the actual violation is smaller than that |
| Partial identification after falsification [@masten2021salvaging; @mogstad2018using] | What can still be learned once the model is rejected | A point estimate |

Table: (\#tab:iv-exclusion-evidence) Sources of evidence bearing on the exclusion restriction, with the claim each can support and the claim it cannot.

The practical standard that follows is modest and achievable. State the exclusion argument in institutional terms before showing any regression. Show balance. Show the placebo or no-first-stage evidence if the design admits it. Run the inequality test if the treatment is binary. Report a sensitivity analysis with a breakdown value, because a referee can argue with a prior over $\gamma$ but cannot argue with the arithmetic that turns a given $\gamma$ into a revised interval. And report instrument-specific estimates rather than a pooled number whose weights nobody chose.

::: {.rmdnote}
The fight over what IV is for

The disagreements in this chapter are not technical footnotes, they are the residue of a long argument about what applied economics is supposed to deliver. The credibility revolution made the instrument the unit of scientific merit: find a quirk of institutions that shuffles people into treatment, and the LATE it identifies is worth more than a structural parameter estimated from assumptions nobody can check. That program won the 2021 Nobel Prize, with @angrist1991does and the LATE framework of @imbens1994identification and @angrist1996identification at its center.

It did not win quietly. @heckman2010comparing argued that the parameter IV recovers is defined by the instrument rather than by the economic question, so that a policy maker asking about a specific intervention is handed an answer to a different question, and that with essential heterogeneity the standard IV estimand can even fall outside the range of the individual effects it is supposed to average [@heckman2006understanding]. @deaton2010instruments pressed a related complaint from development economics, that the search for exogenous variation lets the instrument choose the question and that the resulting estimates travel badly across settings. @imbens2010better answered that a credible local answer beats an incredible global one, and that the structural alternative buys generality with assumptions that are rarely defended and never tested. The exchange is worth reading in full, because each side is right about the other's weakness.

The empirical record has been unkind to the complacent middle. @bound1995problems showed that the quarter-of-birth design was weak enough that similar estimates could be produced from randomly generated instruments, and @buckles2013season later showed that season of birth is correlated with family background, so the exclusion restriction was doubtful as well. @mellon2025rain cataloged 194 distinct variables that the literature has linked to weather, which quietly invalidates weather instruments for one another. @young2022consistency re-ran published IV papers and found that their significance often rests on a handful of observations or on an optimistic clustering choice. In development economics the microcredit debate ran the same course. The original impact estimates were defended in part by appeal to specification tests, and @roodman2014impact argued that the identification rested on functional form rather than on a credible exclusion restriction, with the headline effects reversing under alternative specifications.

What survives the wreckage is not a verdict for either camp but a change in reporting norms. Name the compliers. Report weak-instrument-robust intervals. Say what the estimand is and for whom. Show how much exclusion violation the conclusion can absorb. The methods in this section exist because the profession argued itself into the position that an IV estimate is a claim about a specific subpopulation under an untestable assumption, and that both halves of that sentence belong in the paper.
:::

------------------------------------------------------------------------

## IV Versus Matching {#sec-iv-vs-matching}

IV (this chapter) and [matching](#sec-matching-methods) are the two remaining strategies when neither a cutoff nor panel structure is available. They rest on very different identifying assumptions, and they answer slightly different questions; Table \@ref(tab:iv-vs-matching) lays them side by side.

| **Feature**                     | **IV**                                                               | **Matching**                                                                   |
|------------------------|-----------------------|-------------------------|
| **What it solves**              | Endogeneity from unobserved confounding                              | Selection bias from observed confounding                                       |
| **Key assumption**              | Exclusion + relevance + independence (+ monotonicity for LATE)       | Unconfoundedness + overlap (a.k.a. selection on observables)                   |
| **Testable?**                   | Relevance is testable (first-stage F); exclusion is not testable     | Overlap is testable; unconfoundedness is not testable                          |
| **Estimand**                    | LATE for compliers                                                   | ATT or ATE, depending on the match target                                      |
| **When it shines**              | Clear exogenous shifter of treatment is available                    | Rich covariate set; no credible instrument or design-based alternative         |
| **When it fails quietly**       | Weak first stage; exclusion violated through a backdoor              | Unobserved confounder drives selection; poor overlap hidden in aggregate stats |
| **Relationship to each other**  | Often combined: match on observables, then use IV for residual endogeneity                  | Often used as preprocessing before IV, [DiD](#sec-difference-in-differences), or other designs |

Table: (\#tab:iv-vs-matching) Instrumental variables versus matching, contrasted on the bias they address, key assumptions, testability, and target estimand.

In practice the two are often stacked. Matching is used first to impose common support and strip out gross observable imbalances, and then IV is applied on the matched sample to address residual endogeneity. IV also combines naturally with [DiD](#sec-difference-in-differences) (difference-in-differences with an instrumented treatment), with [RD](#sec-regression-discontinuity) (where Fuzzy RD is itself a local IV), and with [event studies](#sec-event-studies) where the event serves as an instrument.

The methods are complements rather than rivals. They address different threats, unobserved confounding on the one hand and observed confounding on the other, and a credible empirical paper often uses both.

------------------------------------------------------------------------

