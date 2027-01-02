# Biases {#sec-biases}

::: {.chapter-abstract}
**Abstract.** Bias rarely announces itself. This chapter catalogues the recurring ways an estimate departs systematically from the quantity it is meant to measure, and pairs each with the design or estimator that addresses it. It opens with aggregation bias and Simpson's paradox, where a relationship computed on grouped data reverses the relationship holding within every group, then turns to contamination bias, which arises when several mutually exclusive treatments enter one specification alongside flexible controls. Survivorship, attrition, and recall bias are treated as variants of a single mechanism, conditioning on a selection variable that is itself a consequence of treatment or outcome, and regression to the mean is separated from genuine treatment response. The longest strand concerns the literature rather than the single study. Publication bias and p-hacking are developed through the distinct signatures each leaves in the distribution of reported test statistics, together with the detection methods built on those signatures, from caliper and excess significance tests through p-curve, p-uniform, z-curve, weight-function selection models, and robust Bayesian meta-analysis.

**Keywords:** Aggregation bias, Simpson's paradox, Survivorship bias, Attrition bias, Publication bias, P-hacking
:::

The previous chapter isolated a single mechanism, a regressor correlated with
the structural error, and worked through the channels that produce it. This one
takes the wider survey. Some of what follows reduces to endogeneity on
inspection, and where it does the text says so, because recognizing a named bias
as the familiar problem in unfamiliar dress is usually the fastest route to its
remedy. Other entries are genuinely distinct, arising from how the data were
aggregated, who survived into the sample, or which results a literature chose to
publish.

In econometrics, the main objective is often to uncover causal relationships. The biases that frustrate that objective come from at least three structurally distinct sources: how the data are generated (endogeneity, selection, measurement error), how they are collected (aggregation, survivorship, sample selection), and how the literature is curated (publication bias). Mixing these up makes a fix that helps in one setting useless in another, so it is worth keeping the categories straight even when the names overlap. This chapter focuses on biases that arise from the *design* of the study or the *measurement* of variables. Specification errors, multicollinearity, autocorrelation, and heteroskedasticity are properties of the *estimation* and are covered in the regression chapters in Part II. The list below organizes the biases this book has discussed alongside those treated here.

What we've covered so far (see [Linear Regression] and [Endogeneity]):

1.  [**Endogeneity Bias**](#sec-endogeneity) (Section \@ref(sec-endogeneity)): Occurs when an error term is correlated with an independent variable. This can be due to:

    -   [Simultaneity](#sec-simultaneity) (Section \@ref(sec-simultaneity)) (or Reverse Causality): When the dependent variable simultaneously affects an independent variable. Happens when the dependent variable causes changes in the independent variable, leading to a two-way causation.

    -   [Omitted variables](#sec-omitted-variable-bias) (Section \@ref(sec-omitted-variable-bias)). Arises when a variable that affects the dependent variable and is correlated with an independent variable is left out of the regression.

    -   [Measurement error](#sec-measurement-error) (Section \@ref(sec-measurement-error)) in the independent variable. Bias introduced when variables in a model are measured with error. If the error is in an independent variable and is classical (mean zero and uncorrelated with the true value), it typically biases the coefficient towards zero.

2.  [**Sample Selection Bias**](#sec-endogenous-sample-selection) (Section \@ref(sec-endogenous-sample-selection)): Arises when the sample is not randomly selected and the selection is related to the dependent variable. A classic example is the Heckman correction for labor market studies where participants self-select into the workforce.

3.  Multicollinearity: Not a bias in the strictest sense, but in the presence of high multicollinearity (when independent variables are highly correlated), coefficient estimates can become unstable and standard errors large. This makes it hard to determine the individual effect of predictors on the dependent variable.

4.  Specification Errors: Arise when the functional form of the model is incorrectly specified, e.g., omitting interaction terms or polynomial terms when they are needed.

5.  Autocorrelation (or Serial Correlation): Occurs in time-series data when the error terms are correlated over time. This doesn't cause bias in the coefficient estimates of OLS, but it can make standard errors biased, leading to incorrect inference.

6.  Heteroskedasticity: Occurs when the variance of the error term is not constant across observations. Like autocorrelation, heteroskedasticity doesn't bias the OLS estimates but can bias standard errors.

7.  [**Aggregation Bias**](#sec-aggregation-bias) (Section \@ref(sec-aggregation-bias)): Introduced when data are aggregated, and analysis is conducted at this aggregate level rather than the individual level.

8.  [**Survivorship Bias**](#sec-survivorship-bias) (Section \@ref(sec-survivorship-bias)) **(very much related to Sample Selection)**: Arises when the sample only includes "survivors" or those who "passed" a certain threshold. Common in finance where only funds or firms that "survive" are analyzed.

9.  [**Publication Bias**](#sec-publication-bias) (Section \@ref(sec-publication-bias)): Not a bias in econometric estimation per se, but relevant in the context of empirical studies. It refers to the tendency for journals to publish only significant or positive results, leading to an overrepresentation of such results in the literature.

## Aggregation Bias {#sec-aggregation-bias}

Aggregation bias, also known as ecological fallacy, refers to the error introduced when data are aggregated and an analysis is conducted at this aggregate level, rather than at the individual level. This can be especially problematic in econometrics, where analysts are often concerned with understanding individual behavior.

When the relationship between variables is different at the aggregate level than at the individual level, aggregation bias can result. The bias arises when inferences about individual behaviors are made based on aggregate data.

The mechanism behind aggregation bias is straightforward but easy to overlook: averaging discards information about within-group heterogeneity. If the slope of a relationship varies across subpopulations, then the slope estimated on group means is a weighted combination of within-group and between-group variation, and the weights need not equal those that recover the individual-level parameter. This is the same identification logic that motivates careful aggregation choices in panel and quasi-experimental work (see Section \@ref(sec-quasi-experimental)). Detection typically relies on comparing estimates across nested levels of aggregation, inspecting whether sign or magnitude flips when moving from individuals to groups, and checking whether group composition is itself correlated with the regressor of interest.

**Example**: Suppose we have data on individuals' incomes and their personal consumption. At the individual level, it's possible that as income rises, consumption also rises. However, when we aggregate the data to, say, a neighborhood level, neighborhoods with diverse income levels might all have similar average consumption due to other unobserved factors.

**Step 1**: Create individual level data


``` r
set.seed(123)

# Generate data for 1000 individuals
n <- 1000

income <- rnorm(n, mean = 50, sd = 10)
consumption <- 0.5 * income + rnorm(n, mean = 0, sd = 5)

# Individual level regression
individual_lm <- lm(consumption ~ income)
summary(individual_lm)
#> 
#> Call:
#> lm(formula = consumption ~ income)
#> 
#> Residuals:
#>      Min       1Q   Median       3Q      Max 
#> -15.1394  -3.4572   0.0213   3.5436  16.4557 
#> 
#> Coefficients:
#>             Estimate Std. Error t value Pr(>|t|)    
#> (Intercept) -1.99596    0.82085  -2.432   0.0152 *  
#> income       0.54402    0.01605  33.888   <2e-16 ***
#> ---
#> Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
#> 
#> Residual standard error: 5.032 on 998 degrees of freedom
#> Multiple R-squared:  0.535,	Adjusted R-squared:  0.5346 
#> F-statistic:  1148 on 1 and 998 DF,  p-value: < 2.2e-16
```

This would show a significant positive relationship between income and consumption.

**Step 2**: Aggregate data to 'neighborhood' level


``` r
# Assume 100 neighborhoods with 10 individuals each
n_neighborhoods <- 100

df <- data.frame(income, consumption)
df$neighborhood <- rep(1:n_neighborhoods, each = n / n_neighborhoods)

aggregate_data <- aggregate(. ~ neighborhood, data = df, FUN = mean)

# Aggregate level regression
aggregate_lm <- lm(consumption ~ income, data = aggregate_data)
summary(aggregate_lm)
#> 
#> Call:
#> lm(formula = consumption ~ income, data = aggregate_data)
#> 
#> Residuals:
#>     Min      1Q  Median      3Q     Max 
#> -4.4517 -0.9322 -0.0826  1.0556  3.5728 
#> 
#> Coefficients:
#>             Estimate Std. Error t value Pr(>|t|)    
#> (Intercept) -4.94338    2.60699  -1.896   0.0609 .  
#> income       0.60278    0.05188  11.618   <2e-16 ***
#> ---
#> Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
#> 
#> Residual standard error: 1.54 on 98 degrees of freedom
#> Multiple R-squared:  0.5794,	Adjusted R-squared:  0.5751 
#> F-statistic:   135 on 1 and 98 DF,  p-value: < 2.2e-16
```

If aggregation bias is present, the coefficient for income in the aggregate regression might be different from the coefficient in the individual regression, even if the individual relationship is significant and strong.

Figure \@ref(fig:bias-aggregation-individual-vs-neighborhood) compares the income-consumption relationship at the individual level against the same relationship after aggregating to the neighborhood mean.


``` r
library(ggplot2)

# Individual scatterplot
p1 <- ggplot(df, aes(x = income, y = consumption)) +
    geom_point(color = "grey50", alpha = 0.6) +
    scale_x_continuous(breaks = seq(20, 80, by = 20)) +
    geom_smooth(method = "lm",
                se = FALSE,
                color = "black") +
    labs(title = "Individuals", x = "Income", y = "Consumption") +
    causalverse::ama_theme() +
    theme(plot.margin = margin(5, 10, 5, 5),
          plot.title = element_text(size = 14))

# Aggregate scatterplot
p2 <- ggplot(aggregate_data, aes(x = income, y = consumption)) +
    geom_point(color = "grey30") +
    scale_x_continuous(breaks = seq(40, 60, by = 5)) +
    geom_smooth(method = "lm",
                se = FALSE,
                color = "black") +
    labs(title = "Neighborhood means", x = "Income", y = "Consumption") +
    causalverse::ama_theme() +
    theme(plot.margin = margin(5, 5, 5, 10),
          plot.title = element_text(size = 14))

patchwork::wrap_plots(p1, p2, ncol = 2)
```

<div class="figure" style="text-align: center">
<img src="37-biases_files/figure-html/bias-aggregation-individual-vs-neighborhood-1.png" alt="Two side-by-side scatter plots of consumption against income, each with a fitted line. The left panel shows 1000 individuals as grey points, and the right panel shows 100 neighborhood means. Both have a positive slope of similar steepness, and the neighborhood means cover a much narrower range of income and consumption." width="90%" />
<p class="caption">(\#fig:bias-aggregation-individual-vs-neighborhood)Income-consumption relationship for 1000 individuals (left) and for the means of their 100 neighborhoods (right). Because individuals are assigned to neighborhoods at random, aggregation preserves the slope here. It can shift when neighborhoods differ in ways that are related to income and also affect consumption.</p>
</div>

The first plot shows the relationship at the individual level. The second plot shows the aggregate data, where each point now represents a whole neighborhood. The two fitted slopes are close (about 0.54 and 0.60, with overlapping confidence intervals) because this simulation assigns individuals to neighborhoods at random, so the neighborhood means are just noisier samples of the same relationship. Aggregation bias appears when neighborhoods differ in ways that are related to income and also affect consumption, for example when richer households cluster in neighborhoods where living costs are higher.

**Direction of Bias**: The direction of the aggregation bias isn't predetermined. It depends on the underlying relationship and the data distribution. In some cases, aggregation might attenuate (reduce) a relationship, while in other cases, it might exaggerate it.

**Relation to Other Biases**: Aggregation bias is closely related to several other biases in econometrics:

1.  Specification bias: If you don't properly account for the hierarchical structure of your data (like individuals nested within neighborhoods), your model might be mis-specified, leading to biased estimates.

2.  Measurement error (Section \@ref(sec-measurement-error)): Aggregation can introduce or amplify measurement errors. For instance, if you aggregate noisy measures, the aggregate might not accurately represent any underlying signal.

3.  Omitted Variable Bias (see [Endogeneity]): When you aggregate data, you lose information. If the loss of this information results in omitting important predictors that are correlated with both the independent and dependent variables, it can introduce omitted variable bias.

### Simpson's Paradox

Simpson's Paradox, also known as the Yule-Simpson effect, is a phenomenon in probability and statistics where a trend that appears in different groups of data disappears or reverses when the groups are combined. It's a striking example of how aggregated data can sometimes provide a misleading representation of the actual situation.

#### Illustration of Simpson's Paradox

Consider a hypothetical scenario involving two hospitals: Hospital A and Hospital B. We want to analyze the success rates of treatments at both hospitals. When we break the data down by the severity of the cases (i.e., minor cases vs. major cases):

1.  Hospital A: 

    -   Minor cases: 95% success rate

    -   Major cases: 80% success rate

2.  Hospital B: 

    -   Minor cases: 90% success rate

    -   Major cases: 85% success rate

From this breakdown, Hospital A appears to be better in treating both minor and major cases since it has a higher success rate in both categories.

However, let's consider the overall success rates without considering case severity:

-   Hospital A: 83% overall success rate

-   Hospital B: 86% overall success rate

Suddenly, Hospital B seems better overall. This surprising reversal happens because the two hospitals might handle very different proportions of minor and major cases. For example, if Hospital A treats many more major cases (which have lower success rates) than Hospital B, it can drag down its overall success rate.

#### Causes

Simpson's Paradox can arise due to:

1.  A lurking or confounding variable that wasn't initially considered (in our example, the severity of the medical cases).

2.  Different group sizes, where one group might be much larger than the other, influencing the aggregate results.

#### Implications

Simpson's Paradox highlights the dangers of interpreting aggregated data without considering potential underlying sub-group structures. It underscores the importance of disaggregating data and being aware of the context in which it's analyzed.

#### Relation to Aggregation Bias

In the most extreme case, aggregation bias can reverse the coefficient sign of the relationship of interest (i.e., Simpson's Paradox).

**Example**: Suppose we are studying the effect of a new study technique on student grades. We have two groups of students: those who used the new technique (**`treatment = 1`**) and those who did not (**`treatment = 0`**). We want to see if using the new study technique is related to higher grades.

Let's assume grades are influenced by the starting ability of the students. Perhaps in our sample, many high-ability students didn't use the new technique (because they felt they didn't need it), while many low-ability students did.

Here's a setup:

1.  High-ability students tend to have high grades regardless of the technique.

2.  The new technique has a positive effect on grades, but this is masked by the fact that many low-ability students use it.


``` r
set.seed(123)

# Generate data for 1000 students
n <- 1000

# 500 students are of high ability, 500 of low ability
ability <- c(rep("high", 500), rep("low", 500))

# High ability students are less likely to use the technique
treatment <-
  ifelse(ability == "high", rbinom(500, 1, 0.2), rbinom(500, 1, 0.8))

# Grades are influenced by ability and treatment (new technique).
# The technique raises grades in both ability groups.
grades <-
  ifelse(
    ability == "high",
    rnorm(500, mean = 85, sd = 5) + treatment * 3,
    rnorm(500, mean = 60, sd = 5) + treatment * 5
  )

df <- data.frame(ability, treatment, grades)

# Regression without considering ability
overall_lm <- lm(grades ~ factor(treatment), data = df)
summary(overall_lm)
#> 
#> Call:
#> lm(formula = grades ~ factor(treatment), data = df)
#> 
#> Residuals:
#>     Min      1Q  Median      3Q     Max 
#> -33.490  -5.763   0.279   6.559  30.456 
#> 
#> Coefficients:
#>                    Estimate Std. Error t value Pr(>|t|)    
#> (Intercept)         80.0133     0.4747  168.55   <2e-16 ***
#> factor(treatment)1 -10.5951     0.6782  -15.62   <2e-16 ***
#> ---
#> Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
#> 
#> Residual standard error: 10.72 on 998 degrees of freedom
#> Multiple R-squared:  0.1965,	Adjusted R-squared:  0.1957 
#> F-statistic: 244.1 on 1 and 998 DF,  p-value: < 2.2e-16

# Regression within ability groups
high_ability_lm <-
  lm(grades ~ factor(treatment), data = df[df$ability == "high",])
low_ability_lm <-
  lm(grades ~ factor(treatment), data = df[df$ability == "low",])
summary(high_ability_lm)
#> 
#> Call:
#> lm(formula = grades ~ factor(treatment), data = df[df$ability == 
#>     "high", ])
#> 
#> Residuals:
#>      Min       1Q   Median       3Q      Max 
#> -14.2156  -3.4813   0.1186   3.4952  13.2919 
#> 
#> Coefficients:
#>                    Estimate Std. Error t value Pr(>|t|)    
#> (Intercept)         85.1667     0.2504 340.088  < 2e-16 ***
#> factor(treatment)1   2.0511     0.5776   3.551  0.00042 ***
#> ---
#> Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
#> 
#> Residual standard error: 5.046 on 498 degrees of freedom
#> Multiple R-squared:  0.0247,	Adjusted R-squared:  0.02274 
#> F-statistic: 12.61 on 1 and 498 DF,  p-value: 0.0004196
summary(low_ability_lm)
#> 
#> Call:
#> lm(formula = grades ~ factor(treatment), data = df[df$ability == 
#>     "low", ])
#> 
#> Residuals:
#>      Min       1Q   Median       3Q      Max 
#> -13.3717  -3.5413   0.1097   3.3531  17.0568 
#> 
#> Coefficients:
#>                    Estimate Std. Error t value Pr(>|t|)    
#> (Intercept)         59.8950     0.4871 122.956   <2e-16 ***
#> factor(treatment)1   5.2979     0.5474   9.679   <2e-16 ***
#> ---
#> Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
#> 
#> Residual standard error: 4.968 on 498 degrees of freedom
#> Multiple R-squared:  0.1583,	Adjusted R-squared:  0.1566 
#> F-statistic: 93.68 on 1 and 498 DF,  p-value: < 2.2e-16
```

From this simulation:

-   The **`overall_lm`** might show that the new study technique is associated with lower grades (negative coefficient), because many of the high-ability students (who naturally have high grades) did not use it.

-   The **`high_ability_lm`** will likely show that high-ability students who used the technique had somewhat higher grades than high-ability students who didn't.

-   The **`low_ability_lm`** will likely show that low-ability students who used the technique had much higher grades than low-ability students who didn't.

This is a classic example of Simpson's Paradox: within each ability group, the technique appears beneficial, but when data is aggregated, the effect seems negative because of the distribution of the technique across ability groups.

Figure \@ref(fig:bias-simpson-paradox-grades) shows the treatment-grade relationship pooled across the full sample alongside the same relationship within the high-ability and low-ability subgroups, illustrating Simpson's paradox.


``` r
library(ggplot2)

x_lab <- "Uses new technique (0 = no, 1 = yes)"

# Pooled sample: one box per treatment arm, points marked by ability
p1 <-
  ggplot(df, aes(x = factor(treatment), y = grades)) +
  geom_jitter(aes(color = ability, shape = ability),
              width = 0.2, height = 0, alpha = 0.6) +
  geom_boxplot(fill = NA, outlier.shape = NA, linewidth = 0.8) +
  scale_color_manual(name = "Ability",
                     values = c(high = "grey20", low = "grey60")) +
  scale_shape_manual(name = "Ability", values = c(high = 16, low = 2)) +
  labs(title = "Pooled sample", x = x_lab, y = "Grades")

# Within-group panels
plot_group <- function(grp, ttl, shp, col) {
  ggplot(df[df$ability == grp, ],
         aes(x = factor(treatment), y = grades)) +
    geom_jitter(width = 0.2, height = 0, alpha = 0.6,
                shape = shp, color = col) +
    geom_boxplot(fill = NA, outlier.shape = NA, linewidth = 0.8) +
    labs(title = ttl, x = x_lab, y = "Grades")
}
p2 <- plot_group("high", "High-ability students", 16, "grey20")
p3 <- plot_group("low", "Low-ability students", 2, "grey60")

patchwork::wrap_plots(p1, p2, p3, ncol = 1)
```

<div class="figure" style="text-align: center">
<img src="37-biases_files/figure-html/bias-simpson-paradox-grades-1.png" alt="Three stacked panels of jittered points with box plots of grades by use of the new technique. In the pooled top panel, users score lower because most users are low-ability students near 65 and most non-users are high-ability students near 85. The middle and bottom panels show grades a few points higher for users within each ability group." width="90%" />
<p class="caption">(\#fig:bias-simpson-paradox-grades)Simpson's paradox illustration: in the pooled sample (top) students who use the new technique have lower grades, yet the technique raises grades within both the high-ability (middle) and low-ability (bottom) subgroups. Box plots in the top panel pool both ability groups.</p>
</div>

## Contamination Bias {#sec-contamination-bias}

Contamination bias is a relatively recent label for an old problem in regression-based causal inference: when several mutually exclusive treatments enter the same specification alongside flexible controls, the coefficient on any one treatment is generally not a clean average of that treatment's own effect. Instead, it picks up weighted contrasts of the *other* treatments' effects, with weights that depend on the propensity-score geometry rather than on substantive theory. The problem is closely related to the negative-weighting concerns that motivate modern staggered estimators (Section \@ref(sec-modern-estimators-for-staggered-adoption)) discussed under [Difference-in-Differences](#sec-difference-in-differences), and it shares its root cause with the omitted-variable problem (Section \@ref(sec-omitted-variable-bias)) and with selection on observables (Section \@ref(sec-selection-on-observables)): the implicit comparison group is not what the analyst thinks it is.

The mechanism is easiest to see with a worked sketch. Suppose three mutually exclusive treatment arms $D_1, D_2, D_3$ are entered as dummies in a single regression with a rich set of controls $X$. The OLS coefficient on $D_1$ does not isolate the effect of arm 1 versus a clean baseline. It is a weighted average that includes negatively signed contributions from the heterogeneous effects of $D_2$ and $D_3$ in strata where those treatments are common. When effect heterogeneity lines up with the propensity score in the wrong direction, the resulting estimate can be attenuated, inflated, or even sign-flipped relative to the true average effect within arm 1. @goldsmith2022contamination formalize this: regressions with multiple treatments and flexible controls often fail to estimate convex averages of heterogeneous treatment effects, with the residualized treatment indicators inducing non-convex weights on the other arms' effects.

The structural parallel to staggered DiD is direct. In both cases, a single regression coefficient is implicitly aggregating across heterogeneous comparison contrasts using weights chosen by the regression machinery rather than by the analyst. In staggered DiD, the contaminating contrasts come from already-treated units serving as controls for later-treated units. In multi-arm regressions, they come from the other arms' treatment effects bleeding into the focal coefficient. The fix in both literatures has the same shape: target convex combinations of own-effect contrasts directly, rather than backing them out of a pooled OLS specification.

Detection is largely diagnostic. Practitioners can inspect the implied regression weights on each treatment-by-stratum cell and check whether they are everywhere positive, flag specifications where some weights are large and negative, and compare the linear specification to estimators that target convex averages directly, such as arm-by-arm matching, separate ATE estimators per arm, or explicitly weighted estimators. Observational designs with highly variable propensity scores tend to display larger contamination than experiments, because randomization stabilizes the weights and shrinks the residualized regressors toward orthogonality with the other arms.

The remedy is to abandon the pooled multi-arm OLS specification when the goal is an own-effect estimate. @goldsmith2022contamination propose three alternative estimators that recover convex combinations of own-treatment effects: a one-treatment-at-a-time approach, a stratification-based estimator, and an interacted regression that explicitly models the heterogeneity. They report substantial contamination in observational studies and a much smaller footprint in experimental ones, again because randomization disciplines the propensity-score variation that drives the bias.

The practical takeaway is conservative: when the design has multiple mutually exclusive treatment arms, do not read coefficients on the arm dummies in a pooled flexible-controls regression as own-effect averages. Estimate one arm at a time against a common baseline, or use a method that explicitly targets the convex average of interest.

## Survivorship Bias {#sec-survivorship-bias}

Survivorship bias refers to the logical error of concentrating on the entities that have made it past some selection process and overlooking those that didn't, typically because of a lack of visibility. This can skew results and lead to overly optimistic conclusions.

Mechanically, survivorship bias is a special case of conditioning on a post-treatment selection variable. When the probability of appearing in the analysis sample depends on the outcome itself, or on unobservables that drive the outcome, the conditional distribution observed in the data is a non-random slice of the population. This is the same structural problem flagged under the conditional ignorability assumption (Section \@ref(sec-conditional-ignorability-assumption)) and the overlap requirement (Section \@ref(sec-overlap-positivity-assumption)): the comparison set has been silently truncated. Detection typically begins with an explicit accounting of the selection process. How were units recruited into the dataset? What attrition or de-listing rules apply? Comparing summary statistics for the analysis sample to a reference population, when one is available, often reveals the gap. Sensitivity analyses that posit plausible distributions for the missing units, and bounding exercises that flip the worst-case assumption, are routine.

**Example**: If you were to analyze the success of companies based only on the ones that are still in business today, you'd miss out on the insights from all those that failed. This would give you a distorted view of what makes a successful company, as you wouldn't account for all those that had those same attributes but didn't succeed.

### Relation to Other Biases

1.  Sample Selection Bias: Survivorship bias is a specific form of sample selection bias. While survivorship bias focuses on entities that "survive", sample selection bias broadly deals with any non-random sample.

2.  Confirmation Bias: Survivorship bias can reinforce confirmation bias. By only looking at the "winners", we might confirm our existing beliefs about what leads to success, ignoring evidence to the contrary from those that didn't survive.


``` r
set.seed(42)

# Generating data for 100 companies
n <- 100

# Randomly generate earnings. True average earnings is 50
earnings <- rnorm(n, mean = 50, sd = 10)

# Threshold for bankruptcy
threshold <- 40

# Only companies with earnings above the threshold "survive"
survivor_earnings <- earnings[earnings > threshold]

# Average earnings for all companies vs. survivors
true_avg <- mean(earnings)
survivor_avg <- mean(survivor_earnings)

true_avg
#> [1] 50.32515
survivor_avg
#> [1] 53.3898
```

Using a histogram to visualize the distribution of earnings, highlighting the "survivors".

Figure \@ref(fig:bias-survivorship-earnings-histogram) shows the simulated earnings distribution across all firms with vertical lines at the population mean and the survivor-only mean, illustrating the upward shift induced by survivorship.


``` r
library(ggplot2)

df <- data.frame(earnings)

p <- ggplot(df, aes(x = earnings)) +
  geom_histogram(
    binwidth = 2,
    fill = "grey",
    color = "black",
    alpha = 0.7
  ) +
  geom_vline(xintercept = true_avg, linetype = "dashed", linewidth = 1) +
  geom_vline(xintercept = survivor_avg, linetype = "dotted", linewidth = 1) +
  # Label the two lines directly instead of through a legend
  annotate("text", x = true_avg, y = Inf, label = "True average",
           hjust = 1.05, vjust = 1.5, size = 3.5) +
  annotate("text", x = survivor_avg, y = Inf, label = "Survivor average",
           hjust = -0.05, vjust = 1.5, size = 3.5) +
  scale_y_continuous(breaks = function(l) seq(0, ceiling(l[2]), by = 2),
                     expand = expansion(mult = c(0, 0.18))) +
  labs(x = "Earnings", y = "Number of Companies") +
  causalverse::ama_theme()

print(p)
```

<div class="figure" style="text-align: center">
<img src="37-biases_files/figure-html/bias-survivorship-earnings-histogram-1.png" alt="Histogram of number of companies by earnings, spanning roughly 20 to 72. A dashed vertical line labelled True average sits near 50, and a dotted line labelled Survivor average sits near 53, just to its right." width="90%" />
<p class="caption">(\#fig:bias-survivorship-earnings-histogram)Histogram of simulated company earnings with vertical lines at the population mean (true average) and the survivor-only mean, illustrating the upward bias when only firms above the bankruptcy threshold are observed.</p>
</div>

In the plot, the true average (about 50) is lower than the survivor average (about 53), so looking only at the survivors overstates average earnings.

### Remedies

Survivorship bias is a missing data problem in which the probability of being
observed depends on the outcome, so the remedies fall into two groups: those
that recover the missing units, and those that reason about them without
recovering them. The first group is always preferable when it is feasible, and
the list below is ordered accordingly.

1.  Awareness: Recognizing the potential for survivorship bias is the first step.

2.  Inclusive Data Collection: Wherever possible, try to include data from entities that didn't "survive" in your sample.

3.  Statistical Techniques: In cases where the missing data is inherent, methods like Heckman's two-step procedure can be used to correct for sample selection bias.

4.  External Data Sources: Sometimes, complementary datasets can provide insights into the missing "non-survivors".

5.  Sensitivity Analysis: Test how sensitive your results are to assumptions about the non-survivors.

The distinction matters because the two groups make very different demands. The
data-based remedies, items 2 and 4, need no assumptions about the selection
process but require access that may simply not exist, since delisted firms,
failed products, and lapsed respondents are often not recorded anywhere. The
model-based remedies, items 3 and 5, need no additional data but replace it
with an assumption about why units disappeared, and the estimate is only as
good as that assumption. Item 3 attempts a point correction and therefore
commits to a specific selection model, while item 5 declines to commit and
reports instead how far the conclusion can be pushed before it breaks. When the
selection mechanism is genuinely unknown, the honest sequence is to attempt
recovery first, then bound the answer, and to treat a point-corrected estimate
as a claim about the selection model rather than a claim about the world.

## Attrition Bias {#sec-attrition-bias}

**Attrition bias** arises in longitudinal or panel studies when units drop out of the sample non-randomly, and in particular when dropout is correlated with the outcome or with treatment status. Even a randomized experiment with perfect baseline balance will yield biased treatment-effect estimates if, for example, sicker patients in the control arm are more likely to be lost to follow-up than sicker patients in the treatment arm.

The conceptual link to other selection-style problems is direct. Random assignment guarantees baseline ignorability, but it offers no protection once units begin selecting themselves out of follow-up. From that point forward the analyst is in the world of selection on unobservables (Section \@ref(sec-selection-on-unobservables)) and endogenous sample selection (Section \@ref(sec-endogenous-sample-selection)). Detection typically combines a comparison of baseline characteristics for completers versus dropouts, a test of differential attrition rates across treatment arms, and bounding exercises that ask how extreme the missing outcomes would have to be to overturn the headline estimate. When attrition is heavy or differential, results from quasi-experimental designs (Section \@ref(sec-quasi-experimental)) should be reported alongside their corresponding robustness checks (Section \@ref(sec-robustness-checks-quasi-exp)).

**Example**: In a multi-year clinical trial of a weight-loss drug, participants who fail to lose weight are more likely to disengage and drop out. If dropout is heavier in the placebo arm, the per-protocol estimate overstates the drug's effect because the remaining placebo subjects are atypically successful.

**Common settings**: longitudinal panel surveys (PSID, NLSY, HRS), randomized field experiments with multi-wave follow-ups, cohort studies in epidemiology, customer-retention analytics, and online-experiment platforms where users abandon the funnel before the outcome is recorded.

### Standard remediations

1.  Inverse-probability-of-attrition weighting (IPAW): Model the probability of remaining in the sample at each wave conditional on baseline covariates, then up-weight retained observations by the inverse of their estimated retention probability. Valid under the *missing-at-random given observables* assumption.
2.  **Lee bounds** [@lee2009training]: Construct sharp non-parametric bounds on the treatment effect for *always-responders* by trimming the upper or lower tail of the over-represented arm by the differential attrition rate. Robust to arbitrary selection on unobservables, at the cost of width.
3.  Selection / Heckman models: When a credible exclusion restriction is available, jointly model the dropout process and the outcome.
4.  Sensitivity analyses: Re-run primary estimates under best-case / worst-case imputation of dropouts (e.g., last-observation-carried-forward, or tipping-point analyses).

> **Key Takeaway**: Attrition bias is selection bias *induced post-randomization*. Pre-registered IPAW or Lee bounds, plus tabulated baseline characteristics of dropouts vs. completers, are the de facto reporting standard.

## Recall Bias {#sec-recall-bias}

**Recall bias** is a form of [measurement error](#sec-measurement-error) (Section \@ref(sec-measurement-error)) that arises when the accuracy or completeness of a respondent's memory is systematically related to their outcome or exposure status. Unlike classical, mean-zero measurement error, which generally attenuates regression coefficients, recall bias is *differential*, meaning it shifts coefficients in unpredictable directions and can manufacture spurious associations.

The departure from classical measurement error (Section \@ref(sec-measurement-error)) is what makes recall bias particularly hazardous. Classical error attaches noise that is independent of the truth and of group status, so the standard intuition that errors-in-variables attenuate slopes applies. Differential recall, by contrast, is correlated with the outcome itself, and this correlation can either inflate or deflate associations and can even reverse their sign. The same instrumental-variable and proxy-variable strategies used for handling endogeneity (Section \@ref(sec-instrumental-variables)) can sometimes be repurposed when an exogenous source of variation in reporting accuracy is available. Detection usually proceeds by comparing self-reported quantities to objective benchmarks on a calibration subsample, by stratifying error rates by case/control or treatment/control status, and by examining whether the implied error structure is plausibly mean-zero conditional on group.

**Example**: In a case-control study of diet and cancer, cancer patients (cases) may scrutinize their pre-diagnosis diet more carefully than healthy controls, recalling specific high-risk items that controls forget. The retrospective association between diet and cancer is then exaggerated, not because of true causation but because *recall is correlated with case status*.

**Common settings**: retrospective epidemiological case-control studies, customer-survey self-reports of past purchase behavior, retrospective wage and labor-history surveys, post-event evaluations of policy or marketing exposures, and any setting where a salient outcome makes prior events more "rememberable" for one group.

### Standard remediations

1.  Contemporaneous logging: Replace retrospective self-report with prospectively collected administrative records, transaction logs, or wearable-sensor data, removing the memory channel entirely.
2.  Biomarker or behavioral triangulation: Pair self-reports with an objective measure (e.g., serum nicotine for smoking, scanner data for purchases, server-side click logs for ad exposure) and treat the discrepancy as a measurement-error model.
3.  Blinded data collection: Where retrospective questions are unavoidable, blind interviewers (and ideally respondents) to the case/control status to remove differential probing.
4.  Validation substudies: Calibrate self-report instruments against a gold-standard subsample and apply regression calibration or simulation-extrapolation (SIMEX).

> **Key Takeaway**: Recall bias is most dangerous when it is *differential*, because it breaks the standard "attenuation" intuition for measurement error. Whenever feasible, prefer contemporaneous administrative or sensor-based records to retrospective self-report.

## Regression to the Mean {#sec-regression-to-the-mean}

**Regression to the mean** (RTM) describes the statistical phenomenon by which extreme observations on a noisy measurement tend, on re-measurement, to lie closer to the population mean. It is *not* a causal effect of any intervention. It is an artifact of selecting on a noisy realization. Mistaking RTM for a treatment effect is one of the most common applied-statistics errors in pre/post designs.

**Example**: A school district enrolls the *worst-performing 10%* of students from last year's standardized test in a tutoring program. Even with a *completely ineffective* tutor, those students will, on average, score higher this year, because their selection was driven partly by transient bad-day noise, which does not repeat. Naively comparing pre- to post-test scores credits the tutor for an effect that is mechanical.

**Common settings**: selection of units for an intervention based on extreme baseline values (e.g., highest-cost patients, lowest-revenue stores, highest-error regions), pre/post analyses without a comparison group, sports performance ("rookie of the year" sophomore slumps), and managerial evaluation systems that promote on the basis of one extreme review.

### Standard remediations

1.  Comparison-group designs: Include an untreated comparison group selected on the *same* extreme criterion. RTM operates equally on both groups, so the difference in changes (a [difference-in-differences](#sec-difference-in-differences) contrast) nets it out.
2.  Avoid selection on the pre-test: Where possible, randomize within the eligible pool rather than treating the extreme tail, or pre-specify entry on a *time-invariant* characteristic instead of a noisy realization.
3.  Use multiple baseline measurements: Average several pre-period observations to reduce the noise variance that fuels RTM, then condition on the average rather than a single realization.
4.  Model the measurement process explicitly: A simple errors-in-variables or random-effects model that separates true score from noise will recover an RTM-corrected expected post-period value.

> **Key Takeaway**: Whenever units are selected because they were extreme, expect movement toward the mean in the next period, whether or not anything was done to them. Always benchmark against a similarly-selected control group, and never report a pre/post change as a treatment effect when units were chosen on the pre-period value.

## Publication Bias {#sec-publication-bias}

Publication bias occurs when the results of studies influence the likelihood of their being published. Typically, studies with significant, positive, or sensational results are more likely to be published than those with non-significant or negative results. This can skew the perceived effectiveness or results when researchers conduct meta-analyses or literature reviews, leading them to draw inaccurate conclusions.

Publication bias sits at a different layer of the inference pipeline than the data-generating biases catalogued elsewhere in this chapter. It does not corrupt any single study's identification strategy. It corrupts the *evidence base* that downstream meta-analysts and policymakers rely on. The mechanism is a filter on top of an otherwise honest research process: studies whose realized z-statistic clears the conventional threshold are likelier to enter the published record, so the published distribution of effect sizes is right-shifted relative to the underlying truth. This is the same selection logic that creates survivorship bias (Section \@ref(sec-survivorship-bias)), with the published literature playing the role of "survivors" and the file drawer playing the role of the missing failures. Detection methods exploit predictable features of the unfiltered distribution, especially the relationship between effect size and standard error in a funnel plot, the shape of the p-value distribution near the significance threshold, and the rate of just-barely-significant z-statistics relative to what sampling theory implies. Several of these diagnostics are developed in detail in the section on p-Hacking that follows.

**Example**: Imagine pharmaceutical research. If 10 studies are done on a new drug, and only 2 show a positive effect while 8 show no effect, but only the 2 positive studies get published, a later review of the literature might erroneously conclude the drug is effective.

This section treats publication bias as a threat to inference. The companion book [*Meta-Analysis: A Practical and Modern Guide with R*](https://mikenguyen13.github.io/meta_analysis/) covers the full workflow of pooling studies, and its [chapter on publication bias and small-study effects](https://mikenguyen13.github.io/meta_analysis/sec-publication-bias.html) works through funnel plots, PET-PEESE, selection models, and robust Bayesian meta-analysis in R.

### Relation to Other Biases

1.  Selection Bias: Publication bias is a form of selection bias, where the selection (publication in this case) isn't random but based on the results of the study.

2.  Confirmation Bias: Like survivorship bias, publication bias can reinforce confirmation bias. Researchers might only find and cite studies that confirm their beliefs, overlooking the unpublished studies that might contradict them.

Let's simulate an experiment on a new treatment. We'll assume that the treatment has no effect, but due to random variation, some studies will show significant positive effects. Journals favor these positive findings, so only studies whose estimated effect clears a positive threshold get published.


``` r
set.seed(42)

# Number of studies
n <- 100

# Assuming no real effect (effect size = 0)
true_effect <- 0

# Random variation in results
results <- rnorm(n, mean = true_effect, sd = 1)

# Only significant positive results get published
# (arbitrarily defining significant as effect > 1.5)
published_results <- results[results > 1.5]

# Average effect for all studies vs. published studies
true_avg_effect <- mean(results)
published_avg_effect <- mean(published_results)

true_avg_effect
#> [1] 0.03251482
published_avg_effect
#> [1] 1.800037
```

Using a histogram to visualize the distribution of study results, highlighting the "published" studies.

Figure \@ref(fig:bias-publication-study-results) plots the simulated distribution of study results under no true effect, with vertical lines at the unrestricted mean and at the mean among only-the-significant published subset.


``` r
library(ggplot2)

df <- data.frame(results)
df$status <- ifelse(df$results > 1.5, "Published", "Unpublished")

p <- ggplot(df, aes(x = results)) +
  geom_histogram(
    aes(fill = status),
    binwidth = 0.2,
    boundary = 1.5,
    color = "black"
  ) +
  scale_fill_manual(
    values = c(Published = "grey25", Unpublished = "grey85"),
    name = "Study"
  ) +
  geom_vline(xintercept = true_avg_effect, linetype = "dashed",
             linewidth = 1) +
  geom_vline(xintercept = published_avg_effect, linetype = "dotted",
             linewidth = 1) +
  # Label the two lines directly instead of through a legend
  annotate("text", x = true_avg_effect, y = Inf,
           label = "Average of all studies",
           hjust = 1.05, vjust = 1.5, size = 3.5) +
  annotate("text", x = published_avg_effect, y = Inf,
           label = "Published\naverage",
           hjust = 1.08, vjust = 1.3, size = 3.5, lineheight = 0.9) +
  scale_y_continuous(breaks = function(l) seq(0, ceiling(l[2]), by = 2),
                     expand = expansion(mult = c(0, 0.15))) +
  labs(x = "Effect Size", y = "Number of Studies") +
  causalverse::ama_theme()

print(p)
```

<div class="figure" style="text-align: center">
<img src="37-biases_files/figure-html/bias-publication-study-results-1.png" alt="Histogram of number of studies by effect size, spanning roughly minus 3 to 2.3, with the few studies above 1.5 shaded dark as published. A dashed line labelled Average of all studies sits near 0, and a dotted line labelled Published average sits near 1.8, far to the right." width="90%" />
<p class="caption">(\#fig:bias-publication-study-results)Histogram of simulated study effect sizes under no true effect, with the published studies (effect above 1.5) shaded dark. Vertical lines mark the mean of all studies (true average) and the mean of the published subset.</p>
</div>

The plot shows the average of all studies close to zero, while the published average sits far to the right, because the filter keeps only studies that happened to draw a large positive estimate. A reader of the published record alone would conclude that the treatment works, even though every study was drawn from a distribution centered on no effect.

### Remedies

Publication bias is not a defect in any single study, so no single study can
repair it. The remedies below therefore operate at three different levels, and
confusing them is the main reason discussions of the problem go in circles.
Items 2, 3, and 5 are institutional: they change what enters the literature in
the first place, and they are the only remedies that address the cause rather
than its consequences. Items 4 and 6 are statistical: they take a distorted
body of evidence as given and try to recover what the undistorted body would
have shown. Item 1 governs how the other five get used.

1.  Awareness: Understand and accept that publication bias exists, especially when conducting literature reviews or meta-analyses.

2.  Study Registries: Encourage the use of study registries where researchers register their studies before they start. This way, one can see all initiated studies, not just the published ones.

3.  Publish All Results: Journals and researchers should make an effort to publish negative or null results. Some journals, known as "null result journals", specialize in this.

4.  Funnel Plots and Egger's Test: In meta-analyses, these are methods to visually and statistically detect publication bias.

5.  Use of Preprints: Promote the use of preprint servers where researchers can upload studies before they're peer-reviewed, ensuring that results are available regardless of eventual publication status.

6.  p-curve analysis: addresses publication bias and p-hacking by analyzing the distribution of p-values below 0.05 in research studies. It posits that a right-skewed distribution of these p-values indicates a true effect, whereas a left-skewed distribution suggests p-hacking and no true underlying effect. The method includes a "half-curve" test to counteract extensive p-hacking [@simonsohn2014p; @simonsohn2014pa; @simonsohn2015better].

The asymmetry between the two groups is worth stating plainly. The
institutional remedies work but are slow, because they only affect studies
begun after the reform, so a registry adopted today leaves twenty years of
existing literature exactly as distorted as it was. The statistical remedies
act on the existing literature immediately but are inferential rather than
corrective: each one recovers the unbiased effect only under an assumption
about how selection operated, and those assumptions are not testable from the
published studies alone, since the whole difficulty is that the unpublished
ones are missing. This is why the methods in Section
\@ref(sec-publication-bias-phacking) are best run several at a time. Agreement
among methods resting on different selection assumptions is genuine evidence
that the correction is not an artifact of any one of them, and disagreement is
itself a finding, indicating that the answer depends on which story about the
file drawer is believed.

## p-Hacking

> Any dataset, questioned persistently enough, will eventually agree with you.\
> The work of this section is noticing when that is what happened.

This chapter reviews the major statistical tools developed to diagnose, detect, and adjust for *p*-hacking and related selective-reporting practices. We focus on the mathematical foundations, assumptions, and inferential targets of each method, map the different "schools of thought", and summarize the simulation evidence and the spirited debates. This section also offers practical advice for applied researchers.

We separate three concepts that are often conflated:

-   p-hacking: data-dependent analysis choices (optional stopping, selective covariates, flexible transformations, subgrouping, selective outcomes/specifications) aimed at achieving $p \le \alpha$.
-   **publication bias** (a.k.a. *selective publication*): the file-drawer problem (journals, reviewers, or authors preferentially publish significant or "exciting" results).
-   **QRPs** (questionable research practices): a broader umbrella that includes *p*-hacking and HARKing (hypothesizing after results are known).

This section is about **detection** (diagnosis) and **adjustment** (bias correction) for these phenomena in literatures and meta-analyses. We aim for methods that either (i) test for their presence, (ii) quantify their magnitude, or (iii) produce bias-adjusted effect estimates and uncertainty statements.

### Theoretical Signatures of p-Hacking and Selection

#### p-values under the null and under alternatives

Let $Z \sim \mathcal{N}(\mu,1)$ denote a $z$-statistic for a one-sided test, where $\mu$ is the noncentrality: $\mu = \theta / \mathrm{SE}$ for true effect $\theta$ and known standard error $\mathrm{SE}$. The one-sided $p$-value is $P = 1 - \Phi(Z)$. A change of variables yields the density of $P$ under $\mu$:

$$
\begin{gathered}
f(p \mid \mu)
= \frac{\phi(\Phi^{-1}(1-p) - \mu)}{\phi(\Phi^{-1}(1-p))}
= \exp\big\{\mu  z - \tfrac{1}{2}\mu^2\big\}, \\
z = \Phi^{-1}(1-p), \quad p \in (0,1).
\end{gathered}
$$

Under the **null** ($\mu=0$), $f(p\mid 0) \equiv 1$ (Uniform$(0,1)$).

Under true effects ($\mu \ne 0$), the density **decreases** in $p$: small $p$'s are more likely.

For **two-sided** tests, $P = 2[1-\Phi(|Z|)]$, and the density becomes a mixture due to $|Z|$ [^37-biases-1]

[^37-biases-1]: Most methods below operate on $z$-scores (or on $p$ restricted to $p \le \alpha$), making one-sided exposition sufficient.

#### Selection on statistical significance

Let $S \in \{0,1\}$ indicate publication/reporting. Suppose selection depends on the *p*-value via a **selection function** $s(p) = \Pr(S=1\mid p)$. The observed $p$-density is

$$
f_{\mathrm{obs}}(p) \propto f(p \mid \mu)  s(p).
$$

where $f(p\mid \mu)$ is the theoretical distribution of $p$-values given a true effect $\mu$ and $s(p)$ is the probability that a result with $p$ is *reported or published*.[^37-biases-2]

[^37-biases-2]: A literature with heterogeneous true effects replaces $f(p\mid \mu)$ by $\int f(p\mid \mu) dG(\mu)$ for some mixing distribution $G$. This formulation treats each study's noncentrality $\mu_i$ as a random draw from $G$, capturing true-effect heterogeneity rather than assuming a common $\mu$. This formulation is the foundation of **random-effects meta-analysis** [@dersimonian1986meta; @hedges2014statistical; @borenstein2021introduction] and underlies **selection models** where the observed density becomes $f_{\text{obs}}(p)\propto s(p)\int f(p\mid \mu) dG(\mu)$ [@iyengar1988selection; @vevea1995general]. The same hierarchical idea appears in **empirical Bayes frameworks** for large-scale inference [@efron2010correlated; @storey2002direct; @stephens2017false], where the observed distribution of $z$-scores or $p$-values reflects a mixture of null and non-null effects. Modern extensions such as **z-curve** [@bartovs2022z] and **nonparametric selection models** [@andrews2019identification] estimate both $G$ and, when relevant, the selection function $s(p)$ directly from data, providing flexible tools to model publication bias and heterogeneity simultaneously.

This function results in two *related* phenomena (both distort what we see in the published literature), but they're **conceptually distinct** and represent **two polar mechanisms** of how the distortion arises. Mathematically, they correspond to *different shapes of the selection function* $s(p)$.

Two polar cases:

-   Pure publication bias: $s(p)=\mathbb{1}\{p\le \alpha\}$ (hard threshold).
-   p-hacking: $s(p)$ is smoother or has spikes (e.g., bunching just below $\alpha$, or data-dependent steps that inflate the mass in $(0,\alpha]$, especially near $\alpha$).

In the pure publication bias (the "hard threshold") case

-   **Mechanism:** Results are analyzed *honestly*, but only significant findings are published.

-   **Mathematically:** The selection function is a step function,

    $$ s(p) =  \begin{cases} 1, & p \le \alpha,\\[4pt] 0, & p > \alpha, \end{cases} $$

    or sometimes a monotone increasing function that jumps at $p=\alpha$.\
    Every result above the conventional significance threshold is suppressed, which is the infamous *file drawer problem* [@rosenthal1979file; @iyengar1988selection].

-   **Consequence:** The literature includes only those tests that crossed the line, but the *p*-values themselves were generated correctly under valid statistical procedures.\
    Thus, all distortion happens *after* data analysis.

In the p-hacking (the "smooth or spiked selection") case

-   **Mechanism:** The researcher **manipulates the analysis itself** (e.g., tries multiple specifications, adds/drops covariates, peeks at data, etc.) until a significant *p* emerges.\
    Every result is "eligible" for publication, but the *reported* $p$ has been manufactured by analytical flexibility.

-   **Mathematically:** The selection function $s(p)$ is not a hard cutoff but **smoothly increasing** or **spiky** near $\alpha$:

    $$ s(p) \text{ is large for } p \lesssim \alpha, \text{ small for } p > \alpha. $$

    Researchers disproportionately generate or select *p*-values just below .05, producing **bunching** in $(0.045, 0.05]$. It's a signature seen empirically in economics [@brodeur2016star] and psychology [@masicampo2012peculiar].

-   **Consequence:** The literature is distorted *within* the analysis process, even if all results are published.\
    It inflates the frequency of borderline significant *p*-values and biases estimated effects upward.

They represent **extreme ends** of a continuum of selective processes (Table \@ref(tab:p-hacking-bias-comparison))

| Dimension                 | Pure publication bias                   | Pure p-hacking                              |
|---------------------------|-----------------------------------------|---------------------------------------------|
| Timing of distortion      | *After* analysis (in publication)       | *During* analysis (in researcher's choices) |
| Selection function $s(p)$ | Hard threshold (step at $\alpha$)       | Smooth, often spiked near $\alpha$          |
| Who applies selection     | Editors, reviewers, publication process | Researchers themselves                      |
| What's hidden             | Nonsignificant studies                  | Nonsignificant analyses within studies      |
| Empirical pattern         | Missing mass for $p>\alpha$             | Excess mass just below $\alpha$             |

Table: (\#tab:p-hacking-bias-comparison) Differences between publication bias and $p$-hacking.

In practice, most literatures sit somewhere in between, where both the file drawer (publication bias) and data-contingent choices (p-hacking) operate simultaneously.\
That's why comprehensive models of bias (e.g., @andrews2019identification, @vevea1995general, @bartovs2022z) allow $s(p)$ to take flexible forms that include both extremes as special cases.

> Publication bias hides results *after* they're obtained.\
> p-hacking reshapes results *before* they're reported.\
> They both distort the observable distribution of $p$-values, but they do so through **opposite ends** of the research process.

At the surface level, both processes produce similar observable patterns of *published* $p$-values:

-   **Right-skew among significant** $p$'s because only (or mostly) small *p*'s appear: more mass near $0$ than near $\alpha$.
-   **Bunching just below** $\alpha$ (e.g., $z$ near $1.96$) suggests manipulation or selection thresholds. In both cases, you'll often see a cliff or spike just below the threshold.
-   Funnel plot asymmetry: small studies show larger effects (or higher $z$) than large ones. Small studies (with larger SEs) are more likely to pass the significance gate if they overestimate the effect, producing a one-sided funnel.
-   Excess significance: more significant results than expected given estimated power. The proportion of significant results exceeds what would be expected given the median power of published studies.

From a purely *descriptive* point of view (e.g., looking only at a histogram of published *p*-values), **you cannot tell them apart**.\
That's why analysts call them **observationally confounded mechanisms**: different generative processes, same marginal distributions.

The distinction lies in *where* the distortion occurs in the data-generation pipeline (Figures \@ref(fig:p-value-distribution-comparison) and \@ref(fig:p-hacking-pile-up-effect)).

1.  **Pure publication bias**

-   The underlying analysis is honest: each study reports one $p$ generated from the correct $f(p\mid \mu)$.

-   But the **publication process** truncates the distribution: only $p \le \alpha$ appear.

-   Mathematically, the observed density is

    $$
    f_{\mathrm{obs}}(p) = \frac{f(p\mid \mu) \mathbb{1}\{p \le \alpha\}}{\Pr(p \le \alpha\mid \mu)}.
    $$

-   Key signature: a *sharp truncation*, literally no data above $\alpha$. There's no spike *within* $(0,\alpha)$, just absence *beyond* it.

2.  **p-hacking**

-   The distortion happens **before** the "publication filter," during the analysis. Researchers keep sampling, transforming, or subgrouping until they find $p\le\alpha$.

-   Each study's reported $p$ is the *minimum* over multiple draws $p_1,\dots,p_m$ from the true $f(p\mid\mu)$:

    $$
    P_{\text{hack}} = \min(P_1, \dots, P_m).
    $$

-   The resulting distribution is

    $$
    f_{\text{hack}}(p) = m [1 - F(p)]^{m-1} f(p),
    $$

    which spikes near 0 when $m$ is large, or piles up near $\alpha$ if researchers stop only when reaching significance.

-   Key signature: not just truncation, but a smooth inflation near $\alpha$, sometimes with a local mode or "bump" just below it.


``` r
set.seed(123)
# True effect small: mu = 1 (z ~ N(1,1))
simulate_p <- function(mu = 1,
                       m = 1,
                       alpha = 0.05,
                       n = 10000) {
    z <- rnorm(n * m, mu, 1)
    p <- 2 * (1 - pnorm(abs(z)))
    if (m > 1) {
        p <- matrix(p, n, m)
        p <- apply(p, 1, min)  # pick the smallest = p-hacking
    }
    return(p)
}

# Generate full distributions (don't truncate yet)
p_orig <-
    simulate_p(mu = 1, m = 1)               # original distribution
p_pub <-
    p_orig[p_orig <= 0.05]               # truncate to sigs (publication bias)
p_hack <-
    simulate_p(mu = 1, m = 10)              # p-hacking: 10 tries, keep min

# Create a more interpretative comparison
library(ggplot2)
library(dplyr)

# Compare three scenarios
df <- rbind(
    data.frame(p = p_orig, type = "1. Original (no bias)"),
    data.frame(p = c(p_pub, rep(
        NA, length(p_orig) - length(p_pub)
    )),
    type = "2. Publication bias (truncated at p<0.05)"),
    data.frame(p = p_hack, type = "3. P-hacking (min of 10)")
) %>%
    filter(!is.na(p))
```


``` r
# Focus on the critical region (0 to 0.2)
ggplot(df, aes(p)) +
    geom_histogram(
        binwidth = 0.002,
        boundary = 0,
        fill = "grey45",
        color = "white",
        linewidth = 0.1
    ) +
    geom_vline(xintercept = 0.05, linetype = "dashed", linewidth = 0.8) +
    annotate(
        "text",
        x = 0.05,
        y = Inf,
        label = "alpha == 0.05",
        parse = TRUE,
        hjust = -0.1,
        vjust = 1.5,
        size = 3.5
    ) +
    scale_x_continuous(limits = c(0, 0.2), breaks = seq(0, 0.2, 0.05)) +
    scale_y_continuous(breaks = scales::breaks_pretty(n = 3)) +
    facet_wrap(~ type, ncol = 1, scales = "free_y") +
    labs(x = "p-value", y = "Frequency") +
    causalverse::ama_theme() +
    theme(strip.text = element_text(size = 11, face = "bold"),
          strip.background = element_blank())
```

<div class="figure" style="text-align: center">
<img src="37-biases_files/figure-html/p-value-distribution-comparison-1.png" alt="Three stacked grey histograms of p-value counts from 0 to 0.2, each with a dashed line at alpha 0.05. Original (no bias) declines gently and continues past 0.05. Publication bias has the same shape but stops at 0.05. P-hacking (min of 10) is concentrated near zero with counts about ten times higher and very little beyond 0.08." width="90%" />
<p class="caption">(\#fig:p-value-distribution-comparison)Distributions of $p$-values from 10,000 simulated two-sided tests whose $z$ statistic has mean 1, so that power at alpha 0.05 is only about 17 percent. Top, honest reporting. Middle, publication that keeps only $p$ below 0.05. Bottom, $p$-hacking that reports the minimum of 10 independent tests.</p>
</div>


``` r
# Specification search: up to 10 correlated re-analyses of the same
# data, stopping at the first with p <= alpha. If none succeeds, the
# original p-value is reported.
simulate_stop <- function(mu = 1, m = 10, rho = 0.9,
                          alpha = 0.05, n = 10000) {
    z0 <- rnorm(n, mu, 1)
    p_rep <- 2 * (1 - pnorm(abs(z0)))
    for (j in 2:m) {
        zj <- mu + sqrt(rho) * (z0 - mu) + sqrt(1 - rho) * rnorm(n)
        pj <- 2 * (1 - pnorm(abs(zj)))
        hit <- p_rep > alpha & pj <= alpha
        p_rep[hit] <- pj[hit]
    }
    p_rep
}

set.seed(123)
p_stop <- simulate_stop()

lvls <- c("No selection", "Minimum of 10 independent tests",
          "Specification search, stop at first p below 0.05")
df2 <- rbind(
    data.frame(p = p_orig, type = lvls[1]),
    data.frame(p = p_hack, type = lvls[2]),
    data.frame(p = p_stop, type = lvls[3])
)
df2$type <- factor(df2$type, levels = lvls)

ggplot(df2, aes(p)) +
    geom_histogram(
        aes(y = after_stat(density)),
        binwidth = 0.005,
        boundary = 0,
        fill = "grey45",
        color = "white"
    ) +
    geom_vline(xintercept = 0.05, linetype = "dashed", linewidth = 0.8) +
    annotate(
        "text",
        x = 0.05,
        y = Inf,
        label = "alpha == 0.05",
        parse = TRUE,
        hjust = -0.1,
        vjust = 1.5,
        size = 3.5
    ) +
    # A tick every 0.01 across this range prints as one run of digits.
    scale_x_continuous(limits = c(0, 0.15), breaks = seq(0, 0.15, 0.05)) +
    facet_wrap(~ type, ncol = 1, scales = "free_y") +
    labs(x = "p-value", y = "Density") +
    causalverse::ama_theme() +
    theme(strip.text = element_text(size = 11, face = "bold"),
          strip.background = element_blank())
```

<div class="figure" style="text-align: center">
<img src="37-biases_files/figure-html/p-hacking-pile-up-effect-1.png" alt="Three stacked density histograms of p-values from 0 to 0.15 with a dashed line at alpha 0.05. No selection declines gently past 0.05. Minimum of 10 tests is tallest near zero and falls steadily. Specification search dips after zero, rises to its peak just below 0.05, and is nearly empty from 0.05 to about 0.08." width="90%" />
<p class="caption">(\#fig:p-hacking-pile-up-effect)Two forms of p-hacking compared with honest reporting. Taking the minimum of 10 independent tests (middle) moves mass toward zero. Re-running correlated specifications of the same data and stopping at the first p below 0.05 (bottom) produces a pile-up just below 0.05 and a gap just above it.</p>
</div>

Read together, Figures \@ref(fig:p-value-distribution-comparison) and \@ref(fig:p-hacking-pile-up-effect) separate three signatures:

-   The *publication-bias* case keeps the honest shape below 0.05 and ends abruptly at 0.05 (a cliff).
-   *P-hacking by taking the minimum* of many independent tests does not bunch at the threshold. It shifts mass toward zero, so the histogram looks like a study with much higher power.
-   *P-hacking by specification search*, re-analyzing the same data until one version crosses 0.05, has a **bulge just below 0.05** and a hole just above it, the telltale "bunching" pattern seen in real literature [@brodeur2016star]. Because the re-analyses are highly correlated, only studies that started close to the threshold can be pushed over it, and they land just below it.

Only the last pattern is distinctive of manipulation near the threshold, which is why tests for bunching look at the narrow window around $\alpha$ rather than at the whole distribution.

Why this distinction matters

-   If the mechanism is pure truncation, the bias can be corrected with selection models that model $s(p)$ as a step function [@vevea1995general].
-   If the mechanism is smooth hacking, then the effective $s(p)$ is continuous or even non-monotone, which these models may miss. Hence, newer approaches such as z-curve, p-curve, and nonparametric selection models [@andrews2019identification; @bartovs2022z] are more appropriate.

In practice, literatures exhibit both: authors p-hack to cross $\alpha$, then journals favor those results, compounding bias. So although the observable patterns overlap, the mechanistic implications and statistical corrections differ (Table \@ref(tab:p-hacking-mech-comparison)).

| Mechanism        | When bias enters             | Typical $s(p)$             | Observable pattern      | Distinguishable feature                      |
|--------------|----------|---------------|-------------|-------------------|
| Publication bias | After analysis (file drawer) | Step function at $\alpha$  | Truncation at $\alpha$  | Sharp cutoff, missing nonsignificant results |
| p-hacking        | During analysis              | Smooth/spiky near $\alpha$ | Bunching below $\alpha$ | Local spike or inflation near threshold      |

Table: (\#tab:p-hacking-mech-comparison) Mechanism comparison between publication bias and $p$-hacking.

Both yield "too many small *p*-values," but p-hacking reshapes the distribution, while publication bias truncates it. That's why, theoretically, they are modeled as polar cases, distinct endpoints of the same general selection framework.

### Method Families

#### Descriptive diagnostics & caliper tests

**Targets**: patterns in $p$-histograms or $z$-densities suggesting manipulation.

-   **Caliper test around** $\alpha$: Compare counts just below vs. just above the significance threshold.

Let $T$ be a $z$-statistic and $c=1.96$ (two-sided $\alpha=0.05$). With a small bandwidth $h>0$, define

$$
N_+ = \#\{i: T_i \in (c, c+h]\}, \quad N_- = \#\{i: T_i \in (c-h, c]\}.
$$

Under continuity of the density at $c$ and no manipulation, $N_+$ and $N_-$ should be similar. A binomial test (or local polynomial density test) assesses $H_0: f_T(c^-) = f_T(c^+)$.

-   **Heaping near** $p=.05$: Excess in $(.045,.05]$ relative to $(.04,.045]$ (binning-based tests).

**Pros**: Simple, visual.

**Cons**: Sensitive to binning and heterogeneity, and can't separate publication bias from *p*-hacking.

#### Excess significance tests

@ioannidis2007exploratory -type logic: If study $i$ has power $\pi_i$ to detect a common effect $\hat\theta$ at its $\alpha_i$, then the expected number of significant results is $E=\sum_i \pi_i$. Compare the observed $O$ to $E$ via a binomial (or Poisson-binomial) tail: $$
O \sim \text{Poisson-Binomial}(\pi_1,\ldots,\pi_k), \quad \text{test } \Pr(O \ge O_{\text{obs}} \mid \boldsymbol{\pi}).
$$ **Pros**: Uses study-level power.

**Cons**: Depends on the (possibly biased) common-effect estimate. Heterogeneity complicates power computation.

#### Funnel asymmetry tests and meta-regression

Let $y_i$ be estimated effects and $s_i$ their standard errors.

-   Egger regression: $z_i = y_i/s_i$. Fit $$
    z_i = \beta_0 + \beta_1 \cdot \frac{1}{s_i} + \varepsilon_i, \quad \varepsilon_i \sim \mathcal{N}(0,\sigma^2).
    $$ A nonzero intercept $\beta_0$ indicates **small-study effects** (possibly selection).

-   **PET-PEESE** (precision-effect testing and precision-effect estimate with standard error): regress effect sizes on $s_i$ or $s_i^2$ (weighted by $1/s_i^2$), $$
    \text{PET: } y_i = \beta_0 + \beta_1 s_i + \varepsilon_i, \quad
    \text{PEESE: } y_i = \beta_0 + \beta_1 s_i^2 + \varepsilon_i.
    $$ The intercept $\beta_0$ estimates the effect "at infinite precision" (bias-adjusted). Use PET to decide whether to report PEESE (various decision rules exist).

**Pros**: Easy, interpretable, works with non-$p$ results.

**Cons**: Conflates genuine small-study heterogeneity with bias. Sensitive to model misspecification and between-study variance.

#### Weight-function selection models (classical likelihood)

Assume a common effect (or random effects) and a **stepwise** selection weight $w(p)$ by $p$-bins. With fixed effect $\theta$ and normal sampling,

$$
y_i \sim \mathcal{N}(\theta, s_i^2), \quad p_i = p(y_i).
$$

Observed likelihood with selection weights:

$$
L(\theta, \mathbf{w}) \propto \prod_{i=1}^k \frac{\phi\left(\frac{y_i-\theta}{s_i}\right)\frac{1}{s_i} w(p_i)}
{\int \phi\left(\frac{y-\theta}{s_i}\right)\frac{1}{s_i} w(p(y)) dy}.
$$

where typical $w(p)$: piecewise constants over $(0,.001],(.001,.01],(.01,.05],(.05,1]$ [@vevea1995general; @vevea2005publication]. Random-effects models integrate over $\theta_i \sim \mathcal{N}(\theta, \tau^2)$.

**Pros**: Directly models selection. Yields adjusted effects.

**Cons**: Partial identifiability. Sensitive to binning and $w(\cdot)$ parameterization. Requires careful computation.

#### p-curve (diagnosis and effect estimation)

Given only significant $p$-values (e.g., $p_i \le \alpha$), define the conditional density

$$
f_\alpha(p \mid \mu) = \frac{f(p \mid \mu)}{\Pr(P \le \alpha \mid \mu)}, \quad 0<p\le \alpha.
$$

**Diagnostics**:

-   Right-skew test: Under $H_0$ (no evidential value), conditional $p/\alpha \sim \text{Uniform}(0,1)$. Test whether mass is concentrated near $0$ (e.g., binomial test for $p < \alpha/2$, Stouffer's $z$ for $-\ln p$).

-   **Flat/left-skew** suggests no evidential value (or severe p-hacking).

**Effect estimation**: Maximize the conditional likelihood $\prod_i f_\alpha(p_i\mid \mu)$ over $\mu$ (or map $\mu$ to effect size $\theta$).

**Pros**: Works with published significant results. Robust to missing nonsignificant studies if selection is mostly on significance.

**Cons**: Sensitive to heterogeneity, $p$-dependence, and inclusion of $p$-values from *p*-hacked specifications. Uses only significant $p$'s.

#### p-uniform and p-uniform\*

Closely related to p-curve but formulated as an MLE for the effect based on the conditional distribution of $p$ given $p\le \alpha$. Original p-uniform assumes homogeneous effects [@van2015meta]. P-uniform\* relaxes this (improved bias properties under heterogeneity) [@van2018correcting].

-   Estimator: $\hat\theta$ maximizes $\prod_i f_\alpha(p_i \mid \theta)$, with $f_\alpha$ derived from the test family (e.g., $t$-tests). Variants provide CIs via profile likelihood.

**Pros**: Likelihood-based. Can be extended to random-effects.

**Cons**: Original p-uniform biased under heterogeneity and low power. P-uniform\* mitigates but requires care in practice (choice of $\alpha$, modeling of $t/z$ tests).

#### z-curve (mixtures on truncated z)

Model the distribution of **observed significant** $z$-scores via a finite mixture: $$
Z \mid S=1 \sim \sum_{k=1}^K \pi_k  \mathcal{N}(\mu_k, 1) \text{ truncated to } \{|Z|\ge z_{\alpha/2}\}.
$$ Estimate $(\pi_k, \mu_k)$ by EM (or Bayesian mixtures). Then compute:

-   **Expected Discovery Rate (EDR)** at level $\alpha$: $$
    \mathrm{EDR} = \int \Pr(|Z| \ge z_{\alpha/2} \mid \mu)  d\hat G(\mu).
    $$
-   **Expected Replication Rate (ERR)** for the subset already significant: $$
    \mathrm{ERR} = \mathbb{E}\big[\Pr(|Z^\star| \ge z_{\alpha/2} \mid \mu) \big| |Z|\ge z_{\alpha/2}\big].
    $$

**Pros**: Flexible heterogeneity modeling, with informative discovery and replication diagnostics.

**Cons**: Identification relies on truncation, and mixture choice ($K$) and regularization matter.

#### Nonparametric selection and deconvolution

Observed $z$-density factorizes as

$$
f_{\mathrm{obs}}(z) \propto s(z)  (g \star \varphi)(z), \quad \varphi=\mathcal{N}(0,1), \quad g(\mu)=\text{effect distribution}.
$$

With shape restrictions (e.g., monotone, stepwise $s$), both $s$ and $g$ are estimable via nonparametric MLE. Inference delivers an estimated selection function and a bias-corrected effect distribution [@andrews2019identification].

**Pros**: Minimal parametric assumptions, and estimates the selection mechanism itself.

**Cons**: Requires large samples of $z$'s, is sensitive to tuning and shape restrictions, and is computationally heavier.

#### Robust Bayesian meta-analysis (RoBMA and kin)

Construct a model-averaged posterior by mixing [@bartovs2020robma]:

-   Effect models: null vs. alternative, and fixed vs. random effects.

-   Bias models: none vs. PET-PEESE vs. selection (weight) models.

Posterior model probabilities: $$
p(M_j \mid \text{data}) \propto p(\text{data} \mid M_j) p(M_j),
$$ and a model-averaged effect: $$
p(\theta \mid \text{data}) = \sum_j p(\theta \mid \text{data}, M_j)  p(M_j \mid \text{data}).
$$ Bayes factors quantify evidence for bias models and for $\theta=0$.

**Pros**: Integrates over model uncertainty, and often achieves best-in-class calibration in simulations.

**Cons**: Requires priors and specialized software, and transparency requires careful reporting.

#### Statistical forensics (reporting integrity)

-   statcheck: recomputes $p$ from reported test statistics and flags inconsistencies.
-   **GRIM** (Granularity-Related Inconsistency of Means): checks whether reported means (with integer-count data) align with feasible fractions $k/n$ at reported $n$.
-   GRIMMER: analogous checks for standard deviations.

**Pros**: Catches reporting errors and some forms of fabrication.

**Cons**: Does not measure *p*-hacking directly, and depends on data granularity and reporting completeness.

### Mathematical Details and Assumptions

#### Conditional p-density and likelihoods for p-curve/p-uniform

For a one-sided $z$-test with noncentrality $\mu$, we derived

$$
f(p \mid \mu) = \exp\{\mu z - \tfrac{1}{2}\mu^2\}, \quad z=\Phi^{-1}(1-p).
$$

The power at level $\alpha$ is

$$
\pi(\mu,\alpha) = \Pr(P\le \alpha \mid \mu) = \Pr(Z \ge z_{1-\alpha} \mid \mu) = 1-\Phi(z_{1-\alpha} - \mu).
$$

Conditional on $P\le \alpha$,

$$
f_\alpha(p \mid \mu) = \frac{\exp\{\mu z - \tfrac{1}{2}\mu^2\}}{\pi(\mu,\alpha)}, \quad p\in(0,\alpha].
$$

**Likelihood** (p-curve/p-uniform):

$$
\ell(\mu) = \sum_{i=1}^k \Big[\mu z_i - \tfrac{1}{2}\mu^2 - \log \pi(\mu,\alpha)\Big], \quad z_i=\Phi^{-1}(1-p_i).
$$

Map $\mu$ to effect size, e.g., standardized mean difference $d = \mu \sqrt{2/n}$ if appropriate.

**Heterogeneity**: Replace $\mu$ by a mixture, and p-uniform\* introduces random effects. Identifiability is delicate with only significant $p$'s: priors or constraints regularize.

#### Weight-function likelihoods

Let $w(p)$ be piecewise-constant with parameters $\mathbf{w} = (w_1,\ldots,w_B)$ over bins $\mathcal{I}_b$. For fixed-effects:

$$
L(\theta,\mathbf{w}) \propto \prod_i \frac{\phi\left(\frac{y_i-\theta}{s_i}\right)\frac{1}{s_i} w_b \mathbb{1}\{p_i\in \mathcal{I}_b\}}
{\sum_{b=1}^B w_b \int_{p(y)\in \mathcal{I}_b} \phi\left(\frac{y-\theta}{s_i}\right)\frac{1}{s_i} dy}.
$$

Random-effects integrate over $\theta_i \sim \mathcal{N}(\theta,\tau^2)$ in numerator/denominator. Parameters $\mathbf{w}$ are identifiable up to scale (normalize by, e.g., $w_B=1$). Standard inference uses profile likelihood or the observed information.

#### Egger/PET-PEESE algebra

Assume $y_i = \theta + b_i + \varepsilon_i$, where $b_i$ captures small-study bias correlated with $s_i$ and $\varepsilon_i \sim \mathcal{N}(0,s_i^2)$. Regressions: $$
\text{PET: } y_i = \beta_0 + \beta_1 s_i + \varepsilon_i', \quad
\text{PEESE: } y_i = \beta_0 + \beta_1 s_i^2 + \varepsilon_i',
$$ with weights $1/s_i^2$. Under a linear bias-in-$s_i$ model, $\beta_0 \approx \theta$.

#### Andrews-Kasy identification

Let $f_{\mathrm{obs}}(z)$ be the observed density of $z$-scores. Write

$$
f_{\mathrm{obs}}(z) = \frac{s(z) \int \varphi(z-\mu)  dG(\mu)}{\int s(u) \int \varphi(u-\mu)  dG(\mu) du}.
$$

Impose $s(z)$ monotone non-decreasing (selection more likely for larger $|z|$ or for $z>0$ in one-sided literature), and $s$ stepwise on known cutpoints (e.g., $z$ corresponding to $\alpha=.10,.05,.01$). Estimate $s$ and $G$ by NPMLE over these classes (convex optimization over mixing measures and stepweights). Bias-corrected effect summaries are obtained by integrating w.r.t. $\hat G$.

#### z-curve EM

Observed $z_i$ with $|z_i|\ge z_{\alpha/2}$.

E-step:

$$
\gamma_{ik} = \frac{\pi_k  \varphi(z_i - \mu_k)}{\sum_{j=1}^K \pi_j  \varphi(z_i - \mu_j)}.
$$

M-step (before truncation correction):

$$
\hat\pi_k \leftarrow \frac{1}{n}\sum_i \gamma_{ik}, \quad
\hat\mu_k \leftarrow \frac{\sum_i \gamma_{ik} z_i}{\sum_i \gamma_{ik}}.
$$

Truncation is handled by normalizing component likelihoods over $\{|z|\ge z_{\alpha/2}\}$. Posterior across $\mu$ gives EDR/ERR.

### Schools of Thought and Notable Debates

1.  **Curve methods (p-curve, p-uniform) vs. selection models**

    -   *Curve camp*: Conditioning on $p\le\alpha$ is a feature, not a bug (i.e., model only what is observed). Robust when the publication threshold dominates selection.
    -   *Critiques*: Ignoring nonsignificant studies throws away information. Heterogeneity inflates bias (original p-uniform), and p-hacked $p$'s violate independence.
    -   *Responses*: p-curve's evidential-value tests are diagnostic, not estimators of the grand mean. P-uniform\* improves bias handling. Careful inclusion/exclusion rules mitigate hacking artifacts.

2.  **Selection models vs. PET-PEESE**

    -   *Selection camp*: Directly model the selection mechanism ($w(p)$). Theoretically principled for publication bias.
    -   *PET-PEESE camp*: Simple, transparent. Adjusts for small-study effects without committing to a (possibly wrong) $w(p)$.
    -   *Meta-simulations*: Often find PET-PEESE good at Type I control when the true effect is near zero but biased when heterogeneity is large. Selection models better recover effects when the selection form is approximately correct but can be unstable otherwise.

3.  **z-curve vs. others**

    -   *z-curve*: Flexible mixtures capture heterogeneity. Yields EDR/ERR and visually compelling diagnostics of "too few" discoveries relative to what the mixture implies.
    -   *Critiques*: Mixture choice and truncation estimation can be sensitive. Interpretability hinges on the mapping from $\mu$-mixture to power under selection.

4.  **Nonparametric selection (Andrews-Kasy) vs. parametric approaches**

    -   *Nonparametric*: Fewer parametric assumptions, can recover selection function shapes (e.g., spikes at $z=1.96$).
    -   *Critiques*: Data-hungry. Shape restrictions still assumptions. Computational complexity.

Several simulation comparisons (e.g., @carter2019correcting) report that **no single method dominates**. Model-averaged Bayesian approaches (RoBMA) often perform well by hedging across bias models. Selection models excel when selection is correctly specified. PET-PEESE is attractive for simple screening. P-curve/p-uniform are better as **diagnostics** (with cautious effect estimation).

The debate above is easier to hold in mind as a grid. Table
\@ref(tab:p-hacking-discourse) sets each method against the claim its
proponents make for it, the objection its critics raise, and what the
disagreement implies for an analyst who has to choose one.

| Method | Claim made for it | Objection raised | What to do |
|:---------------|:------------------|:-----------------|:-----------------|
| **p-curve** | Right-skew among significant p-values indicates evidential value, and an effect can be estimated from significant p-values alone [@simonsohn2014p] | Biased, and under-covering, with heterogeneity, non-iid p-values, or misspecified tests [@morey2025poor] | Use it to diagnose. For estimation prefer p-uniform\*, selection models, or RoBMA |
| **p-uniform** | p-uniform works under homogeneity, p-uniform\* under random effects [@van2015meta; @van2018correcting] | Still sensitive to the wrong test family and to dependence among p-values | Prefer p-uniform\*. Match test families. Report sensitivity analyses |
| **z-curve** | A mixture on truncated z gives EDR and ERR, and replicability diagnostics with them [@bartovs2022z] | Component choice and truncation make the results sensitive, and dependence remains a problem | Strong for heterogeneity diagnostics. Report EDR and ERR with a sensitivity analysis |
| **PET-PEESE** | Simple and transparent for small-study effects [@stanley2012meta; @stanley2014meta] | Over-corrects or under-corrects when small-study effects reflect real heterogeneity | Run PET-PEESE as a screen. Take the headline estimate from a selection model or RoBMA |
| **Trim-and-fill** | Imputes the missing studies that would symmetrize the funnel, and is fast [@duval2000trim] | Misbehaves under complex selection, and should not be the only method | Use it as a quick sensitivity check, never as the final estimator |
| **Excess significance** | A simple test of whether more results are significant than power implies [@ioannidis2007exploratory] | Computes power from the biased effect, and handles heterogeneity poorly | Treat a positive result as a red flag, not as proof |
| **Factor zoo** | Multiple testing inflates the count of published factors, so raise the threshold [@harvey2016and] | An arbitrary threshold does not fix a specification search | Control the false discovery rate, pre-specify, publish nulls, test out of sample |

Table: (\#tab:p-hacking-discourse) Discourse on $p$-hacking and publication bias in the literature.

#### Key takeaways

Each entry below pairs a method with the job it is actually good at, and the
pairing is the point. The recurring mistake in applied work is to take a method
that diagnoses whether a literature contains evidential value and read its
output as an estimate of how large the effect is.

-   p-curve: Great at diagnosing evidential value. Controversial as a meta-analytic estimator (especially under heterogeneity/dependence).
-   z-curve: Powerful heterogeneity-aware diagnostics (EDR/ERR). Interpret with sensitivity to mixture choices.
-   PET-PEESE: Simple screening. Avoid as the only correction.
-   Selection models and RoBMA: Strong for effect estimation. Assumptions must be transparent. Benefit from model averaging.

Read as a whole, the four split cleanly into diagnostics and estimators.
P-curve and z-curve answer the question of whether there is anything here at
all, and they answer it well. PET-PEESE and the selection models answer the
question of how big it is, and only the second of those pair does so with an
explicit model of the selection that caused the problem. A defensible workflow
runs a diagnostic first, because there is no point correcting the magnitude of
an effect whose existence the p-curve cannot support, and then estimates with a
selection model whose assumptions are stated in the text.

### Practical Guidance for Applied Analysts

-   Use multiple lenses: funnel asymmetry (Egger), PET-PEESE, at least one selection model, and at least one curve method. Convergence across methods is informative. Divergence is itself a result.
-   Prefer random-effects throughout. Heterogeneity is the rule in business and social science literature.
-   When only significant studies are available, p-curve/p-uniform\* provide diagnostic power, but seek gray literature to reduce selection.
-   For quantification and decision-making (e.g., whether to act on an effect), consider RoBMA or selection models with sensitivity analyses over $w(p)$ grids.
-   Always report assumptions, inclusion criteria, pre-specified analysis plans, and specification curves for your own analyses to preempt *p*-hacking concerns.

> The following code is illustrative (toy implementations). For production work, use vetted packages (e.g., `metafor`, `weightr`, `robumeta`, `RoBMA`, `puniform`, `zcurve`).


``` r
# Toy dataset: reported p-values and study-level results
set.seed(1)

# suspicious bump?
p_sig <- c(0.001, 0.004, 0.017, 0.021, 0.032, 0.041, 0.048, 0.049)  
n_sig <- length(p_sig)

# p-curve right-skew test (binomial below alpha/2)
alpha <- 0.05
below <- sum(p_sig < alpha/2)
p_binom <- binom.test(below, n_sig, 0.5, alternative = "greater")$p.value

list(
  n_sig = n_sig,
  count_below_alpha_over_2 = below,
  right_skew_pvalue = p_binom
)
#> $n_sig
#> [1] 8
#> 
#> $count_below_alpha_over_2
#> [1] 4
#> 
#> $right_skew_pvalue
#> [1] 0.6367187
```


``` r
# p-uniform-style MLE for one-sided z-test (toy)
# Conditional log-likelihood: l(mu) = sum( mu z_i - 0.5 mu^2 - log(pi(mu, alpha)) )
z <- qnorm(1 - p_sig)                    # one-sided z from p-values
pi_mu <- function(mu, alpha) { 1 - pnorm(qnorm(1 - alpha) - mu) }
loglik_mu <- function(mu, z, alpha) {
  sum(mu * z - 0.5 * mu^2 - log(pi_mu(mu, alpha)))
}
opt <- optimize(function(m) -loglik_mu(m, z, alpha), c(-5, 5))
mu_hat <- opt$minimum
list(mu_hat = mu_hat, se_mu_naive = NA_real_)  # (CI via profile LL or bootstrap)
#> $mu_hat
#> [1] 0.2568013
#> 
#> $se_mu_naive
#> [1] NA
```


``` r
# Egger and PET-PEESE on synthetic effect sizes
library(metafor)

set.seed(2)
k <- 1000
true_theta <- 0.2
s_i <- runif(k, 0.05, 0.3)
y_i <- rnorm(k, mean = true_theta, sd = s_i) + rnorm(k, sd = 0.05)  # add small-study bias

# Egger test
z_i <- y_i / s_i
egger_fit <- lm(z_i ~ I(1/s_i))
egger_intercept_p <- summary(egger_fit)$coef[1,4]

# PET
pet_fit <- lm(y_i ~ s_i, weights = 1/s_i^2)
pet_est <- coef(pet_fit)[1]

# PEESE
peese_fit <- lm(y_i ~ I(s_i^2), weights = 1/s_i^2)
peese_est <- coef(peese_fit)[1]

list(egger_intercept_p = egger_intercept_p, PET = pet_est, PEESE = peese_est)
#> $egger_intercept_p
#> [1] 0.1895973
#> 
#> $PET
#> (Intercept) 
#>    0.196547 
#> 
#> $PEESE
#> (Intercept) 
#>   0.2022462
```


``` r
# Caliper test (binomial near z = 1.96)
# Construct z from y/s and test mass just above vs. below 1.96
zvals <- y_i / s_i
c <- 1.96
h <- 0.1
N_plus <- sum(zvals > c & zvals <= c + h)
N_minus <- sum(zvals > c - h & zvals <= c)
p_caliper <- binom.test(N_plus, N_plus + N_minus, 0.5, alternative = "greater")$p.value
list(N_plus = N_plus, N_minus = N_minus, caliper_p = p_caliper)
#> $N_plus
#> [1] 23
#> 
#> $N_minus
#> [1] 33
#> 
#> $caliper_p
#> [1] 0.9295523
```


``` r
# Minimal weight-function selection model via profile likelihood (toy)
# Two-bin weights: w1 for p <= .05, w2 = 1 for p > .05
# Fixed-effect theta. Optimize over (theta, w1).
y <- y_i; s <- s_i
pval_two_sided <- 2*(1 - pnorm(abs(y/s)))

negloglik_sel <- function(par) {
  theta <- par[1]; w1 <- exp(par[2])  # enforce positivity
  # Numerator w.r.t. each study
  w_i <- ifelse(pval_two_sided <= 0.05, w1, 1)
  num <- dnorm((y - theta)/s) / s * w_i

  # Denominator: integrate over all y for each study (approx via normal CDF on p-threshold)
  # For two-sided z, the region p<=.05 is |z|>=1.96. We can integrate in z-space:
  mu_i <- (theta)/s
  prob_sig <- pnorm(-1.96 - mu_i) + (1 - pnorm(1.96 - mu_i))  # two tails
  denom <- w1 * prob_sig + (1 - prob_sig) * 1

  -sum(log(num) - log(denom))
}

fit <-
    optim(c(mean(y), 0),
          negloglik_sel,
          method = "BFGS",
          control = list(reltol = 1e-9))
theta_hat <- fit$par[1]
w1_hat <- exp(fit$par[2])
list(
    theta_hat = theta_hat,
    weight_sig_vs_nonsig = w1_hat,
    converged = fit$convergence == 0
)
#> $theta_hat
#> [1] 0.2077403
#> 
#> $weight_sig_vs_nonsig
#> [1] 0.9457644
#> 
#> $converged
#> [1] TRUE
```


``` r
# Specification curve
# Fit many reasonable models and plot effect vs. specification rank
library(dplyr)
library(ggplot2)

# Fake data and specifications
set.seed(2024)
n <- 500
X <- matrix(rnorm(n * 3), n, 3)
colnames(X) <- c("x1", "x2", "x3")
D <- rbinom(n, 1, 0.5)
Y <- 0.3 * D + X %*% c(0.2,-0.1, 0) + rnorm(n)

specs <- list(
    c("x1"),
    c("x2"),
    c("x3"),
    c("x1", "x2"),
    c("x1", "x3"),
    c("x2", "x3"),
    c("x1", "x2", "x3")
)

est <- lapply(specs, function(ctrls) {
    f <- as.formula(paste0("Y ~ D + ", paste(ctrls, collapse = "+")))
    m <- lm(f, data = data.frame(Y, D, X))
    co <- summary(m)$coef["D", ]
    data.frame(
        spec = paste(ctrls, collapse = "+"),
        beta = co["Estimate"],
        se = co["Std. Error"]
    )
}) |> bind_rows()
```

Figure \@ref(fig:spec-curve-toy) plots the resulting specification curve. All seven estimates lie between about 0.26 and 0.29. Their 95 percent intervals overlap almost completely and all cover the true effect of 0.3, so the conclusion does not depend on which controls are included. A full specification curve analysis adds a panel below the curve that marks which choices each specification makes, which matters once the number of specifications grows too large to read the labels.


``` r
ggplot(est, aes(x = reorder(spec, beta), y = beta)) +
    geom_hline(yintercept = 0.3, linetype = "dashed") +
    geom_point() +
    geom_errorbar(aes(ymin = beta - 1.96 * se, ymax = beta + 1.96 * se),
                  width = 0) +
    coord_flip() +
    labs(x = "Specification", y = "Effect of D") +
    causalverse::ama_theme()
```

<div class="figure" style="text-align: center">
<img src="37-biases_files/figure-html/spec-curve-toy-1.png" alt="Dot plot with horizontal 95 percent intervals of the effect of D under seven control specifications, ordered from x2+x3 at the bottom to x1 at the top, with a dashed vertical line at 0.3. All point estimates fall between about 0.26 and 0.29 with intervals from about 0.09 to 0.46, so the estimate barely changes." width="90%" />
<p class="caption">(\#fig:spec-curve-toy)Specification curve for a toy example. Estimated effect of D with 95 percent confidence intervals under seven sets of control variables, ordered by the size of the estimate. The dashed line marks the true effect of 0.3.</p>
</div>

### Limitations and Open Problems

-   Attribution: Distinguishing *p*-hacking from publication/editorial selection is intrinsically difficult without design-level information (pre-registration, registered reports).
-   Heterogeneity: All methods struggle when effects vary widely (typical in business and social science). Random-effects and mixture modeling help but do not magically identify selection.
-   **Dependent** $p$-values: Multiple specifications from the same dataset violate independent sampling. Many methods implicitly assume independence.
-   Model misspecification: PET-PEESE assumes linear bias-in-precision. Selection models assume binwise $w(p)$. Z-curve assumes parametric mixtures. Sensitivity analysis is essential.
-   Sequential practices: Optional stopping and data peeking induce complex $p$-distributions not captured by simple $s(p)$ models.
-   Power diagnostics: EDR/ERR and excess-significance tests rely on power computed under fitted models. Uncertainty in power should be propagated (often ignored).

The six limitations are not independent, and the first two generate most of the
rest. Attribution and heterogeneity together mean that a distorted distribution
of published results is compatible with several different stories about how it
came to be distorted, and every method listed in this section resolves that
ambiguity by assuming one of them. That is why the corrected estimates disagree:
they are not competing measurements of the same quantity but answers to
slightly different questions. The practical consequence is that a
publication-bias correction should be reported as a sensitivity analysis rather
than as the effect size, with the assumption it rests on named in the text, and
that the only durable fix is the design-level information mentioned in the first
item. Pre-registration and registered reports do not correct the existing
literature, but they make the next one estimable.

## Looking Ahead

The catalogue above is long, and read as a list it invites the wrong response,
which is to check each entry off in turn. These biases are not independent
hazards. Most are the same few structures seen from different vantage points:
conditioning on a common effect, conditioning on a consequence of treatment, or
omitting a common cause. That is an argument for a notation in which the
structures themselves are visible rather than their symptoms, which is what the
next chapter supplies.
