# Sensitivity Analysis and Robustness Checks {#sec-sensitivity-robustness}
::: {.chapter-abstract}
**Abstract.** A finding that survives only one specification is not a finding. This chapter organizes the robustness toolkit around the assumption each check interrogates, then works through the leading methods with runnable code. Specification curve and multiverse analysis come first, estimating a result across the full grid of defensible analytic choices rather than a hand-picked few, with implementations in starbility, specr, and rdfanalysis. Coefficient stability follows, developing the Oster approach that reads movement in a coefficient and in R-squared as observable evidence about the bias an unobserved confounder could produce. Formal omitted variable sensitivity analysis comes next, covering the konfound framework and the Cinelli and Hazlett robustness value with its contour plots, followed by Rosenbaum bounds for matched observational designs. A section on partial identification then reframes these tools as identified sets, building bounds on a treatment effect one assumption at a time, covering inference on a bounded parameter, and showing by simulation how a slightly invalid instrument can be precise and wrong where bounds are imprecise and right. Sensitivity to outliers and to measurement error close the technical material, and a section on reporting explains how to present these results so a reader can judge fragility without rerunning the analysis. Two extended sections cover placebo, falsification, and negative-control tests, and publication bias and p-hacking.

**Keywords:** Sensitivity analysis, Robustness checks, Specification curve, Multiverse analysis, Robustness value, Rosenbaum bounds, Partial identification
:::

Chapter \@ref(sec-reporting) sets out how to report an analysis so that a reader
can follow it. A reader who can follow it will immediately ask the obvious next
question, which is what would have happened under a different reasonable choice.
This chapter is about answering that question in advance, and about the
difference between a robustness check that could have failed and one that was
never at risk.

> "Do robustness checks until you believe the result."
>
> The author, having repeatedly experienced the brief joy of promising results only to watch them collapse under closer inspection, and now treating every finding as too good to be true until proven otherwise.

Sensitivity analysis and robustness checks are critical components of rigorous empirical research. They help researchers assess the stability of their findings across different model specifications, evaluate the potential impact of omitted variable bias, and provide evidence for or against causal interpretations. This chapter provides guidance on implementing various sensitivity analysis techniques, ranging from specification curve analysis to sophisticated methods for quantifying omitted variable bias.

## The Philosophy of Robustness

Before diving into specific techniques, it's worth understanding why robustness checks matter. In empirical research, we rarely have perfect certainty about the "correct" specification. Our choices about which controls to include, how to measure variables, which functional forms to use, and how to address endogeneity can all influence our results. Sensitivity analysis helps us understand whether our main conclusions depend critically on these choices, or whether they remain stable across reasonable alternatives.

A robust finding is one that persists across multiple plausible specifications. This doesn't necessarily mean the coefficient estimate must be identical across all specifications, some variation is expected and often informative. Rather, robustness means that the key substantive conclusion (e.g., the sign, statistical significance, or economic magnitude of an effect) remains consistent despite reasonable variation in modeling choices.

### A Map of Robustness Check Families

Robustness checks are not interchangeable: each family targets a distinct threat to a causal claim, and a persuasive paper draws at least one tool from each family that is relevant to its design. The table below organizes the landscape and points to where each family is treated in this book.

Table \@ref(tab:robustness-families) organizes the landscape.

| Family              | Threat addressed           | Representative methods                | Where treated |
|:---------------|:-------------|:---------------------------|:-------------|
| Unobserved confounding | Hidden bias remaining after adjustment for observables | Rosenbaum $\Gamma$ bounds, Oster's $\delta$, Cinelli-Hazlett robustness value, ITCV, E-value [@vanderweele2017sensitivity] | Section \@ref(sec-rosenbaum-bounds-sensitivity) |
| Partial identification | Point identification rests on unverifiable assumptions | Manski natural bounds, monotone instrumental variable bounds [@manski1989anatomy; @manskipepper2000monotone] | Section \@ref(sec-partial-identification) |
| Specification stability | Results hinge on discretionary modeling choices | Specification curve, multiverse analysis, coefficient stability | Sections \@ref(sec-specification-curve-analysis) and \@ref(sec-coefficient-stability) |
| Sample restriction and influence | A few units, clusters, or outliers drive the estimate | Leave-one-out, cluster dropping, winsorizing, influence diagnostics | This chapter, and Chapter \@ref(sec-clustered-inference) |
| Measurement error sensitivity | Mismeasured treatment, outcome, or covariates | SIMEX, regression calibration, validation subsamples | This chapter |
| Design falsification | The design manufactures effects where none can exist | Placebo outcomes, negative controls, in-time and in-space placebos | Section \@ref(sec-placebo-falsification) |
| Literature-level distortion | The published evidence base is itself selected | Caliper tests, p-curve, p-value distribution tests | Section \@ref(sec-publication-bias-phacking) |
| External validity | The effect may not transport to the target population | Reweighting to target populations, generalization frameworks | Generalization framework in the matching methods chapter (Chapter \@ref(sec-matching-methods)) |

Table: (\#tab:robustness-families) The families of robustness check, the threat each addresses, representative methods, and where the volume treats it.

A practical workflow that draws on this map: begin with design diagnostics (balance, pre-trends, placebos), quantify hidden-bias tolerance with at least one confounding-sensitivity statistic, display a specification curve for the headline outcome, report inference that is robust to the clustering and influence structure of the data, and close by stating how wide any partial-identification bounds are and whether the substantive conclusion survives them. The remainder of this chapter develops the families that concern a single study. The placebo and publication-bias chapters that follow take up design falsification and literature-level distortion.

## Specification Curve Analysis {#sec-specification-curve-analysis}

Specification curve analysis (also known as multiverse analysis or the specification robustness graph) provides a systematic way to examine how results vary across a large set of defensible specifications. Rather than reporting a single "preferred" specification, this approach acknowledges that multiple specifications may be equally justifiable and examines the distribution of estimates across all of them.

### Conceptual Foundation

The specification curve approach was formalized by @simonsohn2020specification, though similar ideas have appeared under various names in the literature. The key insight is that researchers make many decisions when specifying a model: which controls to include, which fixed effects to add, how to cluster standard errors, etc. And these decisions can be viewed as creating a "multiverse" of possible specifications. By systematically varying these choices and examining the resulting distribution of estimates, we can assess whether our main conclusion depends on arbitrary specification choices. The authors' own replication code, covering every figure and calculation in the paper and its supplement, is archived at [osf.io/9rvps](https://osf.io/9rvps/). The `specr` package used below is an independent, general-purpose implementation of the same method built by the same broader community, and is what we use for the worked examples that follow.

A specification curve typically consists of two panels:

1.  The coefficient panel: Shows the point estimate and confidence interval for the main variable of interest across all specifications, typically sorted by coefficient magnitude
2.  The specification panel: Shows which modeling choices were made in each specification (e.g., which controls were included, which fixed effects were used)

This visualization makes it easy to see whether results are driven by particular specification choices and whether the finding is robust across the specification space.

### Beyond Control Variables: The Multiverse of Design Choices

The worked examples below vary control variables, because that is the easiest dimension to illustrate. The idea is broader. @steegen2016increasing coined the term *multiverse analysis* for choices made while building the data set: which observations to exclude, how to transform a variable, how to code a category. They showed that a single processed data set can mislead and that running the analysis across every reasonable version reveals which choices the conclusion is fragile to.

In quasi-experimental work the consequential choices are often design choices rather than covariates, and they are the ones a control-variable grid never touches:

-   **Comparison group.** All untreated units, only units with no related policy change, or a donor pool screened on some criterion.
-   **Treatment date.** Announcement, enactment, or implementation. Anticipation moves the right answer earlier than the date the rule took effect.
-   **Horizon and estimand.** An average over all post-treatment periods, or the effect at a fixed one- or two-year horizon. When the outcome adjusts gradually these differ, and estimates of different estimands should not be compared as if they disagreed.
-   **Outcome measure and scale.** Which data source, and levels, logs, or per capita.
-   **Trend and seasonality handling.** Unit-specific trends, year-over-year comparisons of the same month or quarter, or explicit seasonal adjustment.
-   **Estimator and its tuning parameters.** DiD, synthetic control, or [synthetic DiD](#sec-synthetic-difference-in-differences), and for the synthetic methods the matching window, the predictors matched on, and the regularization penalties. An optimizer that chooses weights does not remove the analyst's discretion, it relocates it to these inputs [@ferman2020cherry].

Two practices follow. First, vary the choices *jointly*. A robustness table that changes one decision at a time around a preferred specification visits a thin slice of the space, and two changes that each look harmless alone can move the estimate a long way together. Enumerate the full grid of defensible combinations, estimate all of them, and report the distribution, as the packages below do. Where some combinations are not admissible (a convex-hull synthetic control cannot reproduce a treated unit that lies outside the range of the donors), drop them and say so. Second, anchor everything to the raw data. Show the unadjusted treated and comparison series first, then add each adjustment in turn, so that every estimate in the distribution can be traced back to something the reader has seen.

The reason to take this seriously is that the spread across reasonable analyses is real uncertainty that conventional standard errors leave out. @breznau2022observing gave 73 research teams the same data and the same hypothesis. The teams reached widely diverging numerical results and substantive conclusions, and more than 95 percent of the variance in their results remained unexplained even after coding every identifiable decision in each team's workflow. @menkveld2024nonstandard ran the same exercise with 164 teams in finance and found the resulting *nonstandard errors* sizable, smaller for more reproducible work, and underestimated by the participants themselves. @stevenson2026humans place this implementation variation, together with the incentives that shape which estimates get produced and published, at the center of the next stage of the credibility revolution. A specification curve over design choices is the single-study version of these many-analyst exercises: it cannot capture every path a different analyst might take, but it shows the reader how much of the conclusion rides on the paths this analyst did.

### The `starbility` Package

The `starbility` package provides a flexible and user-friendly implementation of specification curve analysis. It works seamlessly with various model types and allows for sophisticated customization.

#### Installation and Setup


``` r
# Install from GitHub
# devtools::install_github('https://github.com/AakaashRao/starbility')
library(starbility)

# Load other required packages
library(tidyverse)  # For data manipulation and visualization
library(lfe)        # For fixed effects models
library(broom)      # For tidying model output
library(cowplot)    # For combining plots
```

#### Basic Specification Curve with Multiple Controls

Let's start with an example using the diamonds dataset. This example demonstrates how to systematically vary control variables and visualize the resulting specification curve.


``` r
library(tidyverse)
library(starbility)
library(lfe)

# Load and prepare data
data("diamonds", package = "ggplot2", envir = environment())
set.seed(43)  # For reproducibility

# Create a subset for computational efficiency
# In practice, you'd use your full dataset
indices = sample(1:nrow(diamonds),
                 replace = FALSE,
                 size = round(nrow(diamonds) / 20))
diamonds = diamonds[indices, ]

# Create additional variables for demonstration
diamonds$high_clarity = diamonds$clarity %in% c('VS1','VVS2','VVS1','IF')
diamonds$log_price = log(diamonds$price)
diamonds$log_carat = log(diamonds$carat)
```

Now let's define our specification universe. The key is to think carefully about which specification choices are defensible and should be explored:


``` r
# Base controls: These are included in ALL specifications
# Use this for controls that you believe should always be included based on theory
base_controls = c(
  'Diamond dimensions' = 'x + y + z'  # Physical dimensions
)

# Permutable controls: These will be included in all possible combinations
# These are controls where theory doesn't give clear guidance on inclusion
perm_controls = c(
  'Depth' = 'depth',
  'Table width' = 'table'
)

# Permutable fixed effects: Different types of fixed effects to explore
# Useful when you have multiple ways to control for unobserved heterogeneity
perm_fe_controls = c(
  'Cut FE' = 'cut',
  'Color FE' = 'color'
)

# Non-permutable fixed effects: Alternative specifications (only one included at a time)
# Use this when you have mutually exclusive ways of controlling for something
nonperm_fe_controls = c(
  'Clarity FE (granular)' = 'clarity',
  'Clarity FE (binary)' = 'high_clarity'
)

# If you want to explore instrumental variables specifications
instruments = 'x + y + z'

# Add sample weights for robustness
diamonds$sample_weights = runif(n = nrow(diamonds))
```

#### Custom Model Functions

One of the most powerful features of `starbility` is the ability to use custom model functions. This allows you to implement your preferred estimation approach, including custom standard errors, specific inference procedures, or alternative confidence intervals.


``` r
# Custom function for felm models with robust standard errors
# This function must return a vector of: c(coefficient, p-value, upper CI, lower CI)
starb_felm_custom = function(spec, data, rhs, ...) {
  # Convert specification string to formula
  spec = as.formula(spec)
  
  # Estimate the model using lfe::felm
  # felm is particularly useful for models with multiple fixed effects
  model = lfe::felm(spec, data = data) %>% 
    broom::tidy()  # Convert to tidy format

  # Extract results for the variable of interest (rhs)
  row  = which(model$term == rhs)
  coef = model[row, 'estimate'] %>% as.numeric()
  se   = model[row, 'std.error'] %>% as.numeric()
  p    = model[row, 'p.value'] %>% as.numeric()
  
  # Calculate confidence intervals
  # Here we use 99% CI for more conservative inference
  z = qnorm(0.995)  # 99% confidence level
  upper_ci = coef + z * se
  lower_ci = coef - z * se
  
  # For one-tailed tests, divide p-value by 2
  # Remove this if you want two-tailed p-values
  p_onetailed = p / 2
  
  return(c(coef, p_onetailed, upper_ci, lower_ci))
}

# Alternative: Custom function with heteroskedasticity-robust SEs
starb_lm_robust = function(spec, data, rhs, ...) {
  spec = as.formula(spec)
  
  # Estimate with HC3 robust standard errors
  model = lm(spec, data = data)
  robust_se = sandwich::vcovHC(model, type = "HC3")
  
  # Use lmtest for robust inference
  coef_test = lmtest::coeftest(model, vcov = robust_se)
  
  row  = which(rownames(coef_test) == rhs)
  coef = coef_test[row, 'Estimate']
  se   = coef_test[row, 'Std. Error']
  p    = coef_test[row, 'Pr(>|t|)']
  
  z = qnorm(0.975)  # 95% confidence level
  return(c(coef, p, coef + z * se, coef - z * se))
}
```

#### Creating the Specification Curve

Now we can generate our specification curve with all the bells and whistles (Figure \@ref(fig:robustness-specification-curve)).


``` r
# Generate specification curve
# This will create plots showing how the coefficient varies across specifications
plots = stability_plot(
    data = diamonds,
    lhs = 'price',           # Dependent variable
    rhs = 'carat',           # Main independent variable of interest
    model = starb_felm_custom,  # Use our custom model function
    
    # Clustering and weights
    cluster = 'cut',            # Cluster standard errors by cut
    weights = 'sample_weights', # Use sample weights
    
    # Control variable specifications
    base = base_controls,       # Always included
    perm = perm_controls,       # All combinations
    perm_fe = perm_fe_controls, # All combinations of these FEs
    
    # Alternative: Use non-permutable FE (only one at a time)
    # nonperm_fe = nonperm_fe_controls,
    # fe_always = FALSE,  # Set to FALSE to include specs without any FEs
    
    # Instrumental variables (if needed)
    # iv = instruments,
    
    # Sorting and display options
    sort = "asc-by-fe",  # Options: "asc", "desc", "asc-by-fe", "desc-by-fe"
    
    # Visual customization
    error_geom = 'ribbon',  # Display error bands as ribbons (alternatives: 'linerange', 'none')
    # error_alpha = 0.2,    # Transparency of error bands
    # point_size = 1.5,     # Size of coefficient points
    # control_text_size = 10,  # Size of control labels
    
    # For datasets with fewer specifications, you might want:
    # control_geom = 'circle',  # Use circles instead of rectangles
    # point_size = 2,
    # control_spacing = 0.3,
    
    # Customize the y-axis range if needed
    # coef_ylim = c(-5000, 35000),
    
    # Adjust spacing between panels
    # trip_top = 3,

    # Stop after drawing the two panels, so they can be restyled
    run_to = 6
)
```

By default `starbility` marks the $p$-value band of each estimate by colour alone, which is lost in greyscale print. The two helpers below restyle the coefficient panel so that each band also gets its own point shape, add a legend, and then stack the two panels the way `stability_plot()` does. They are reused for every `starbility` figure in this chapter.


``` r
# One colour and one shape per p-value band. The viridis colours
# run from dark to light, so the bands also differ in grey level.
p_bands  = c("p<0.01", "p<0.05", "p<0.10", "p>0.10")
p_shapes = setNames(c(15, 17, 18, 19), p_bands)
p_cols   = setNames(viridis::viridis(4, end = 0.85), p_bands)

# Replace starbility's colour-only points with colour plus shape
band_panel = function(coef_panel) {
  is_point = vapply(coef_panel$layers,
                    function(x) inherits(x$geom, "GeomPoint"),
                    logical(1))
  pt_size = coef_panel$layers[is_point][[1]]$aes_params$size
  coef_panel$layers = coef_panel$layers[!is_point]
  coef_panel +
    geom_point(aes(col = p, shape = p), size = pt_size) +
    scale_colour_manual(values = p_cols, name = "P-value") +
    scale_shape_manual(values = p_shapes, name = "P-value") +
    guides(colour = "legend", shape = "legend") +
    theme(legend.position = "top", legend.justification = "left")
}

# Stack the restyled coefficient panel above the control panel
band_plot = function(panels, rel_height = 0.5) {
  cowplot::plot_grid(
    band_panel(panels[[1]]), panels[[2]],
    nrow = 2, align = "v", axis = "b",
    rel_heights = c(1, rel_height)
  )
}
```


``` r
# Display the plots
band_plot(plots, rel_height = 0.6)
```

<div class="figure" style="text-align: center">
<img src="42-sensitivity-robustness_files/figure-html/robustness-specification-curve-1.png" alt="Specification curve of 16 estimates of the carat coefficient on price, all drawn as squares for p below 0.01, sorted from about 10,400 to 11,600 inside a grey confidence ribbon from roughly 8,500 to 13,500. The grid below marks which of diamond dimensions, depth, table width, cut FE, and color FE each model includes." width="90%" />
<p class="caption">(\#fig:robustness-specification-curve)Specification curve for the effect of carat on price.</p>
</div>

The specification curve marks statistical significance by both point shape and colour, and the legend above the curve lists the bands that occur. Across the chapter's `starbility` figures, the four bands are encoded as follows:

-   Dark purple square: $p < 0.01$ (highly significant)
-   Blue triangle: $p < 0.05$ (significant)
-   Teal diamond: $p < 0.1$ (marginally significant)
-   Light green circle: $p > 0.1$ (not significant)

Because the shapes differ as well as the colours, it is easy to see at a glance, even in greyscale print, whether your finding is robust across specifications or whether significance depends on particular specification choices.

### Advanced Specification Curve Techniques

#### Step-by-Step Control of the Process

For maximum flexibility, `starbility` allows you to control each step of the specification curve generation process. This is useful when you want to modify the grid of specifications, use custom model functions, or create highly customized visualizations.


``` r
# Ensure high_clarity variable exists
diamonds$high_clarity = diamonds$clarity %in% c('VS1','VVS2','VVS1','IF')

# Redefine controls for this example
base_controls = c(
  'Diamond dimensions' = 'x + y + z'
)

perm_controls = c(
  'Depth' = 'depth',
  'Table width' = 'table'
)

perm_fe_controls = c(
  'Cut FE' = 'cut',
  'Color FE' = 'color'
)

nonperm_fe_controls = c(
  'Clarity FE (granular)' = 'clarity',
  'Clarity FE (binary)' = 'high_clarity'
)

# Step 1: Create the control grid
# This generates all possible combinations of controls
grid1 = stability_plot(
  data = diamonds, 
  lhs = 'price', 
  rhs = 'carat', 
  perm = perm_controls,
  base = base_controls, 
  perm_fe = perm_fe_controls, 
  nonperm_fe = nonperm_fe_controls, 
  run_to = 2  # Stop after creating the grid
)

# Examine the grid structure
head(grid1, 10)
#>    Diamond dimensions Depth Table width Cut FE Color FE np_fe
#> 1                   1     0           0      0        0      
#> 2                   1     1           0      0        0      
#> 3                   1     0           1      0        0      
#> 4                   1     1           1      0        0      
#> 5                   1     0           0      1        0      
#> 6                   1     1           0      1        0      
#> 7                   1     0           1      1        0      
#> 8                   1     1           1      1        0      
#> 9                   1     0           0      0        1      
#> 10                  1     1           0      0        1
# Each row represents a different specification
# Columns indicate which controls/FEs are included (1 = yes, 0 = no)

# Step 2: Generate model expressions
# This creates the actual formula for each specification
grid2 = stability_plot(
  grid = grid1,  # Use the grid from step 1
  data = diamonds, 
  lhs = 'price', 
  rhs = 'carat', 
  perm = perm_controls, 
  base = base_controls,
  run_from = 2,  # Start from step 2
  run_to = 3     # Stop after generating expressions
)

# View the formulas
head(grid2, 10)
#>    Diamond dimensions Depth Table width np_fe
#> 1                   1     0           0     0
#> 2                   1     1           0     0
#> 3                   1     0           1     0
#> 4                   1     1           1     0
#> 5                   1     0           0     0
#> 6                   1     1           0     0
#> 7                   1     0           1     0
#> 8                   1     1           1     0
#> 9                   1     0           0     0
#> 10                  1     1           0     0
#>                                   expr
#> 1              price~carat+x+y+z|0|0|0
#> 2        price~carat+x+y+z+depth|0|0|0
#> 3        price~carat+x+y+z+table|0|0|0
#> 4  price~carat+x+y+z+depth+table|0|0|0
#> 5              price~carat+x+y+z|0|0|0
#> 6        price~carat+x+y+z+depth|0|0|0
#> 7        price~carat+x+y+z+table|0|0|0
#> 8  price~carat+x+y+z+depth+table|0|0|0
#> 9              price~carat+x+y+z|0|0|0
#> 10       price~carat+x+y+z+depth|0|0|0
# Now each row has an 'expr' column with the full model formula

# Step 3: Estimate all models
# This runs the actual regressions
grid3 = stability_plot(
  grid = grid2,
  data = diamonds, 
  lhs = 'price', 
  rhs = 'carat', 
  perm = perm_controls, 
  base = base_controls,
  run_from = 3,
  run_to = 4
)

# View estimation results
head(grid3, 10)
#>    Diamond dimensions Depth Table width np_fe
#> 1                   1     0           0     0
#> 2                   1     1           0     0
#> 3                   1     0           1     0
#> 4                   1     1           1     0
#> 5                   1     0           0     0
#> 6                   1     1           0     0
#> 7                   1     0           1     0
#> 8                   1     1           1     0
#> 9                   1     0           0     0
#> 10                  1     1           0     0
#>                                   expr     coef      p error_high
#> 1              price~carat+x+y+z|0|0|0 10461.86 p<0.01   11031.84
#> 2        price~carat+x+y+z+depth|0|0|0 10808.25 p<0.01   11388.81
#> 3        price~carat+x+y+z+table|0|0|0 10423.42 p<0.01   10992.00
#> 4  price~carat+x+y+z+depth+table|0|0|0 10851.31 p<0.01   11428.58
#> 5              price~carat+x+y+z|0|0|0 10461.86 p<0.01   11031.84
#> 6        price~carat+x+y+z+depth|0|0|0 10808.25 p<0.01   11388.81
#> 7        price~carat+x+y+z+table|0|0|0 10423.42 p<0.01   10992.00
#> 8  price~carat+x+y+z+depth+table|0|0|0 10851.31 p<0.01   11428.58
#> 9              price~carat+x+y+z|0|0|0 10461.86 p<0.01   11031.84
#> 10       price~carat+x+y+z+depth|0|0|0 10808.25 p<0.01   11388.81
#>    error_low
#> 1   9891.876
#> 2  10227.683
#> 3   9854.849
#> 4  10274.037
#> 5   9891.876
#> 6  10227.683
#> 7   9854.849
#> 8  10274.037
#> 9   9891.876
#> 10 10227.683
# Now includes coefficient estimates, p-values, and confidence intervals

# Step 4: Prepare data for plotting
# This creates the two dataframes needed for visualization
dfs = stability_plot(
  grid = grid3,
  data = diamonds, 
  lhs = 'price', 
  rhs = 'carat', 
  perm = perm_controls, 
  base = base_controls,
  run_from = 4,
  run_to = 5
)

coef_grid = dfs[[1]]      # Data for coefficient panel
control_grid = dfs[[2]]   # Data for control specification panel

head(coef_grid, 10)
#>    Diamond dimensions Depth Table width np_fe
#> 1                   1     0           0     0
#> 2                   1     1           0     0
#> 3                   1     0           1     0
#> 4                   1     1           1     0
#> 5                   1     0           0     0
#> 6                   1     1           0     0
#> 7                   1     0           1     0
#> 8                   1     1           1     0
#> 9                   1     0           0     0
#> 10                  1     1           0     0
#>                                   expr     coef      p error_high
#> 1              price~carat+x+y+z|0|0|0 10461.86 p<0.01   11031.84
#> 2        price~carat+x+y+z+depth|0|0|0 10808.25 p<0.01   11388.81
#> 3        price~carat+x+y+z+table|0|0|0 10423.42 p<0.01   10992.00
#> 4  price~carat+x+y+z+depth+table|0|0|0 10851.31 p<0.01   11428.58
#> 5              price~carat+x+y+z|0|0|0 10461.86 p<0.01   11031.84
#> 6        price~carat+x+y+z+depth|0|0|0 10808.25 p<0.01   11388.81
#> 7        price~carat+x+y+z+table|0|0|0 10423.42 p<0.01   10992.00
#> 8  price~carat+x+y+z+depth+table|0|0|0 10851.31 p<0.01   11428.58
#> 9              price~carat+x+y+z|0|0|0 10461.86 p<0.01   11031.84
#> 10       price~carat+x+y+z+depth|0|0|0 10808.25 p<0.01   11388.81
#>    error_low model
#> 1   9891.876     1
#> 2  10227.683     2
#> 3   9854.849     3
#> 4  10274.037     4
#> 5   9891.876     5
#> 6  10227.683     6
#> 7   9854.849     7
#> 8  10274.037     8
#> 9   9891.876     9
#> 10 10227.683    10

# Step 5: Create the plot panels
# This generates the two ggplot objects
panels = stability_plot(
  data = diamonds, 
  lhs = 'price', 
  rhs = 'carat', 
  coef_grid = coef_grid,
  control_grid = control_grid,
  run_from = 5,
  run_to = 6
)

# Step 6: Combine and display
# Final step to create the complete visualization
final_plot = stability_plot(
  data = diamonds,
  lhs = 'price', 
  rhs = 'carat', 
  coef_panel = panels[[1]],
  control_panel = panels[[2]],
  run_from = 6,
  run_to = 7
)
```

#### Specification Curves for Non-Linear Models

Specification curve analysis is not limited to linear models. Here's how to implement it with logistic regression (Figure \@ref(fig:robustness-logit-curve)).


``` r
# Create binary outcome variable
diamonds$above_med_price = as.numeric(diamonds$price > median(diamonds$price))

# Add sample weights for logit model
diamonds$weight = runif(nrow(diamonds))

# Define controls
base_controls = c('Diamond dimensions' = 'x + y + z')

perm_controls = c(
  'Depth' = 'depth',
  'Table width' = 'table',
  'Clarity' = 'clarity'
)

lhs_var = 'above_med_price'
rhs_var = 'carat'

# Step 1: Create initial grid
grid1 = stability_plot(
    data = diamonds,
    lhs = lhs_var,
    rhs = rhs_var,
    perm = perm_controls,
    base = base_controls,
    fe_always = FALSE,  # Include specifications without FEs
    run_to = 2
)

# Step 2: Manually create formulas for logit model
# The starbility package creates expressions for lm/felm by default
# For glm, we need to create our own formula structure
base_perm = c(base_controls, perm_controls)

# Create control part of formula
grid1$expr = apply(
  grid1[, 1:length(base_perm)], 
  1,
  function(x) {
    paste(
      base_perm[names(base_perm)[which(x == 1)]], 
      collapse = '+'
    )
  }
)

# Complete formula with LHS and RHS variables
grid1$expr = paste(lhs_var, '~', rhs_var, '+', grid1$expr, sep = '')

head(grid1, 10)
#>   Diamond dimensions Depth Table width Clarity np_fe
#> 1                  1     0           0       0      
#> 2                  1     1           0       0      
#> 3                  1     0           1       0      
#> 4                  1     1           1       0      
#> 5                  1     0           0       1      
#> 6                  1     1           0       1      
#> 7                  1     0           1       1      
#> 8                  1     1           1       1      
#>                                                  expr
#> 1                     above_med_price~carat+x + y + z
#> 2               above_med_price~carat+x + y + z+depth
#> 3               above_med_price~carat+x + y + z+table
#> 4         above_med_price~carat+x + y + z+depth+table
#> 5             above_med_price~carat+x + y + z+clarity
#> 6       above_med_price~carat+x + y + z+depth+clarity
#> 7       above_med_price~carat+x + y + z+table+clarity
#> 8 above_med_price~carat+x + y + z+depth+table+clarity

# Step 3: Create custom logit estimation function
# This function estimates a logistic regression and extracts results
starb_logit = function(spec, data, rhs, ...) {
  spec = as.formula(spec)
  
  # Estimate logit model with weights, suppressing separation warning
  model = suppressWarnings(
    glm(
      spec, 
      data = data, 
      family = 'binomial',
      weights = data$weight
    )
  ) %>%
    broom::tidy()
  
  # Extract coefficient for variable of interest
  row  = which(model$term == rhs)
  coef = model[row, 'estimate'] %>% as.numeric()
  se   = model[row, 'std.error'] %>% as.numeric()
  p    = model[row, 'p.value'] %>% as.numeric()

  # Return coefficient, p-value, and 95% CI bounds
  return(c(coef, p, coef + 1.96*se, coef - 1.96*se))
}

# Generate specification curve for logit model
logit_curve = stability_plot(
  grid = grid1,
  data = diamonds, 
  lhs = lhs_var, 
  rhs = rhs_var,
  model = starb_logit,  # Use our custom logit function
  perm = perm_controls,
  base = base_controls,
  fe_always = FALSE,
  run_from = 3,  # Start from estimation step
  run_to = 6     # Return the panels for restyling
)
```


``` r
band_plot(logit_curve)
```

<div class="figure" style="text-align: center">
<img src="42-sensitivity-robustness_files/figure-html/robustness-logit-curve-1.png" alt="Specification curve of the logit coefficient on carat for eight models with 95 percent confidence intervals, marker shape showing the p-value band. Estimates range from about 6 to 28 and are all positive, but three intervals reach below zero. The grid below shows which of depth, table width, and clarity join diamond dimensions." width="90%" />
<p class="caption">(\#fig:robustness-logit-curve)Specification curve (logit specifications).</p>
</div>

#### Marginal Effects for Non-Linear Models

For non-linear models like logit or probit, we often want to report marginal effects (average marginal effects, AME) rather than raw coefficients, as they're more interpretable. Here's how to incorporate marginal effects into specification curves (Figure \@ref(fig:robustness-ame-curve)).


``` r
library(margins)  # For calculating marginal effects

# Enhanced logit function with marginal effects option
starb_logit_enhanced = function(spec, data, rhs, ...) {
  # Extract additional arguments
  l = list(...)
  get_mfx = ifelse(is.null(l$get_mfx), FALSE, TRUE)  # Default to FALSE
  
  spec = as.formula(spec)
  
  if (get_mfx) {
    # Calculate average marginal effects
    model = suppressWarnings(
      glm(
        spec, 
        data = data, 
        family = 'binomial',
        weights = data$weight
      )
    ) %>%
      margins() %>%  # Calculate marginal effects
      summary()
    
    # Extract AME results
    row = which(model$factor == rhs)
    coef = model[row, 'AME'] %>% as.numeric()  # Average Marginal Effect
    se   = model[row, 'SE'] %>% as.numeric()
    p    = model[row, 'p'] %>% as.numeric()
  } else {
    # Return raw coefficients (log-odds)
    model = suppressWarnings(
      glm(
        spec, 
        data = data, 
        family = 'binomial',
        weights = data$weight
      )
    ) %>%
      broom::tidy()
    
    row = which(model$term == rhs)
    coef = model[row, 'estimate'] %>% as.numeric()
    se   = model[row, 'std.error'] %>% as.numeric()
    p    = model[row, 'p.value'] %>% as.numeric()
  }

  # Use 99% confidence intervals for more conservative inference
  z = qnorm(0.995)
  return(c(coef, p, coef + z*se, coef - z*se))
}

# Generate specification curve with marginal effects
ame_curve = stability_plot(
  grid = grid1,
  data = diamonds, 
  lhs = lhs_var, 
  rhs = rhs_var,
  model = starb_logit_enhanced,
  get_mfx = TRUE,  # Request marginal effects
  perm = perm_controls,
  base = base_controls,
  fe_always = FALSE,
  run_from = 3,
  run_to = 6  # Return the panels for restyling
)
```


``` r
band_plot(ame_curve)
```

<div class="figure" style="text-align: center">
<img src="42-sensitivity-robustness_files/figure-html/robustness-ame-curve-1.png" alt="Specification curve for the same eight logit models, with 99 percent intervals, marker shape showing the p-value band, and grey bars below marking the controls. Estimates range from about 0.2 to 0.8. Only two intervals stay above zero: diamond dimensions plus clarity, and the full model." width="90%" />
<p class="caption">(\#fig:robustness-ame-curve)Specification curve of the average marginal effect of carat on the probability of an above-median price.</p>
</div>

#### Fully Customized Specification Curve Visualizations

When you need complete control over the appearance of your specification curve, you can extract the underlying data and create custom ggplot visualizations (Figure \@ref(fig:fully-customized-spec-curve)).


``` r
# Extract data for custom plotting
dfs = stability_plot(
  grid = grid1,
  data = diamonds, 
  lhs = lhs_var, 
  rhs = rhs_var,
  model = starb_logit_enhanced,
  get_mfx = TRUE,
  perm = perm_controls,
  base = base_controls,
  fe_always = FALSE,
  run_from = 3,
  run_to = 5  # Stop before plotting
)

coef_grid_logit = dfs[[1]]
control_grid_logit = dfs[[2]]

# Define plot parameters
min_space = 0.5  # Space at edges of plot

# Create highly customized coefficient plot
coef_plot = ggplot2::ggplot(
  coef_grid_logit, 
  aes(
    x = model,
    y = coef,
    shape = p,
    group = p
  )
) +
  # Add confidence interval ribbons
  geom_linerange(
    aes(ymin = error_low, ymax = error_high),
    alpha = 0.75,
    linewidth = 0.8
  ) +
  
  # Add coefficient points with color and shape by significance
  geom_point(
    size = 5,
    aes(col = p, fill = p),
    alpha = 1
  ) +
  
  # Use viridis color palette (colorblind-friendly)
  viridis::scale_color_viridis(
    discrete = TRUE,
    option = "D",
    end = 0.85,  # Keep the lightest band visible on white
    name = "P-value"
  ) +

  # Different shapes for different significance levels. Colour and shape
  # share one name, so ggplot merges them into a single legend.
  scale_shape_manual(
    values = c(15, 17, 18, 19),
    name = "P-value"
  ) +

  # Reference line at zero
  geom_hline(
    yintercept = 0,
    linetype = 'dotted',
    color = 'red',
    linewidth = 0.5
  ) +

  # Styling. The legend goes on top so that both panels keep the same
  # width and the specifications stay aligned with the control grid.
  theme_classic() +
  theme(
    axis.text.x = element_blank(),
    axis.title = element_blank(),
    axis.ticks.x = element_blank(),
    plot.title = element_text(size = 13, face = "bold"),
    plot.subtitle = element_text(size = 10),
    legend.position = "top",
    legend.justification = "left"
  ) +

  # Set the x limits only, so that every interval is drawn in full
  coord_cartesian(
    xlim = c(1 - min_space, max(coef_grid_logit$model) + min_space)
  ) +

  # Fill is not used by these point shapes, so drop its legend
  guides(fill = "none") +

  # Add titles
  labs(
    title = 'Effect of carat on above-median price',
    subtitle = paste(
      "Error bars are 99% confidence intervals",
      "for average marginal effects"
    )
  )

# Create customized control specification plot
control_plot = ggplot(control_grid_logit) +
  # Use diamond shapes for controls
  geom_point(
    aes(x = model, y = y, fill = value),
    shape = 23,  # Diamond shape
    size = 4
  ) +
  
  # Black for included, white for excluded
  scale_fill_manual(values = c('#FFFFFF', '#000000')) +
  guides(fill = "none") +
  
  # Custom y-axis labels showing control names
  scale_y_continuous(
    breaks = unique(control_grid_logit$y), 
    labels = unique(control_grid_logit$key),
    limits = c(
      min(control_grid_logit$y) - 1,
      max(control_grid_logit$y) + 1
    )
  ) +
  
  # X-axis shows specification number
  scale_x_continuous(
    breaks = c(1:max(control_grid_logit$model))
  ) +
  
  coord_cartesian(
    xlim = c(1 - min_space, max(control_grid_logit$model) + min_space)
  ) +
  
  # Minimal theme for control panel
  theme_classic() +
  theme(
    panel.grid.major.y = element_blank(),
    panel.grid.minor.y = element_blank(),
    axis.title = element_blank(),
    axis.text.y = element_text(size = 10),
    axis.ticks = element_blank(),
    axis.line = element_blank()
  )

# Combine plots vertically
cowplot::plot_grid(
  coef_plot,
  control_plot,
  rel_heights = c(1, 0.5),  # Coefficient plot gets more space
  align = 'v',
  ncol = 1,
  axis = 'b'  # Align bottom axes
)
```

<div class="figure" style="text-align: center">
<img src="42-sensitivity-robustness_files/figure-html/fully-customized-spec-curve-1.png" alt="Specification curve of the average marginal effect of carat for eight numbered models, with vertical error bars, several of which cross the dotted zero line, the lowest ending near minus 0.4. Estimates run from about 0.2 to 0.8, and a legend maps marker shape to p-value band, with squares for the two strongest models. Below, filled diamonds mark which controls each model includes." width="90%" />
<p class="caption">(\#fig:fully-customized-spec-curve)Specification curve for the effect of carat on above-median diamond price.</p>
</div>

#### Comparing Multiple Model Types

A powerful extension is to compare results across different model types (e.g., logit vs. probit) in the same specification curve (Figure \@ref(fig:robustness-cowplot-plotgrid)). This helps assess whether your findings are specific to a particular functional form assumption:


``` r
# Create custom probit estimation function
starb_probit = function(spec, data, rhs, ...) {
    # Extract additional arguments
    l = list(...)
    get_mfx = ifelse(is.null(l$get_mfx), FALSE, TRUE)
    
    spec = as.formula(spec)
    
    if (get_mfx) {
        # Calculate average marginal effects for probit
        model = suppressWarnings(
            glm(
                spec,
                data = data,
                family = binomial(link = 'probit'),  # Probit link
                weights = data$weight
            )
        ) %>%
            margins() %>%
            summary()
        
        row = which(model$factor == rhs)
        coef = model[row, 'AME'] %>% as.numeric()
        se   = model[row, 'SE'] %>% as.numeric()
        p    = model[row, 'p'] %>% as.numeric()
    } else {
        # Return raw probit coefficients
        model = suppressWarnings(
            glm(
                spec,
                data = data,
                family = binomial(link = 'probit'),
                weights = data$weight
            )
        ) %>%
            broom::tidy()
        
        row = which(model$term == rhs)
        coef = model[row, 'estimate'] %>% as.numeric()
        se   = model[row, 'std.error'] %>% as.numeric()
        p    = model[row, 'p.value'] %>% as.numeric()
    }
    
    # 99% confidence intervals
    z = qnorm(0.995)
    return(c(coef, p, coef + z * se, coef - z * se))
}

# Generate probit specification curve
probit_dfs = stability_plot(
    grid = grid1,
    data = diamonds,
    lhs = lhs_var,
    rhs = rhs_var,
    model = starb_probit,
    get_mfx = TRUE,
    perm = perm_controls,
    base = base_controls,
    fe_always = FALSE,
    run_from = 3,
    run_to = 5
)

# Adjust model numbers for probit to plot side-by-side with logit
coef_grid_probit = probit_dfs[[1]] %>% 
    mutate(model = model + max(coef_grid_logit$model))

control_grid_probit = probit_dfs[[2]] %>% 
    mutate(model = model + max(control_grid_logit$model))

# Combine logit and probit results
coef_grid_combined = bind_rows(coef_grid_logit, coef_grid_probit)
control_grid_combined = bind_rows(control_grid_logit, control_grid_probit)

# Generate combined plots
panels = stability_plot(
    coef_grid = coef_grid_combined,
    control_grid = control_grid_combined,
    data = diamonds,
    lhs = lhs_var,
    rhs = rhs_var,
    perm = perm_controls,
    base = base_controls,
    fe_always = FALSE,
    run_from = 5,
    run_to = 6
)

# Add annotations to distinguish model types
# band_panel() adds the p-value shapes and legend, as in earlier figures
coef_plot_combined = band_panel(panels[[1]]) +
  # Vertical line separating logit and probit
  geom_vline(
    xintercept = max(coef_grid_logit$model) + 0.5,
    linetype = 'dashed',
    alpha = 0.8,
    linewidth = 1
  ) +

  # Label for logit models, centred over models 1 to 8
  annotate(
    geom = 'label',
    x = mean(range(coef_grid_logit$model)),
    y = 1.8,
    label = 'Logit models',
    size = 5,
    fill = '#D3D3D3',
    alpha = 0.7
  ) +

  # Label for probit models, centred over models 9 to 16. The probit
  # model numbers were already shifted, so their range is used directly.
  annotate(
    geom = 'label',
    x = mean(range(coef_grid_probit$model)),
    y = 1.8,
    label = 'Probit models',
    size = 5,
    fill = '#D3D3D3',
    alpha = 0.7
  ) +
  
  coord_cartesian(ylim = c(-0.5, 1.9))

control_plot_combined = panels[[2]] +
  geom_vline(
    xintercept = max(control_grid_logit$model) + 0.5,
    linetype = 'dashed',
    alpha = 0.8,
    linewidth = 1
  )
```


``` r
# Display combined plot
cowplot::plot_grid(
    coef_plot_combined,
    control_plot_combined,
    rel_heights = c(1, 0.5),
    align = 'v',
    ncol = 1,
    axis = 'b'
)
```

<div class="figure" style="text-align: center">
<img src="42-sensitivity-robustness_files/figure-html/robustness-cowplot-plotgrid-1.png" alt="Two specification curves side by side, eight logit models left and eight probit models right, labelled and split by a dashed line, each showing the average marginal effect of carat with its interval and a p-value shape. The two sets nearly coincide, from about 0.2 to 0.8, with matching shapes, over the same eight control combinations." width="90%" />
<p class="caption">(\#fig:robustness-cowplot-plotgrid)Comparison of average marginal effects across logit and probit model specifications.</p>
</div>

### The `specr` Package

The `specr` package provides an alternative implementation of specification curve analysis that focuses on concise specifications of the model space. Instead of defining a custom estimation function, the analyst specifies the sets of possible outcomes, focal predictors, controls, and sample restrictions. The package then enumerates all admissible specifications, estimates them, and offers summary and plotting methods.

In contrast to `starbility`, which is designed around user-supplied estimation functions and highly customized plotting, `specr` aims for a compact workflow that covers a broad range of standard models.


``` r
# Load packages
library(specr)
library(tidyverse)   # Data manipulation and plotting
```

#### Preparing the Diamonds Example

To keep the exposition comparable to the `starbility` example, the same `diamonds` data are used. A subsample is created for speed, and log transformed variables are added to illustrate how `specr` can handle multiple outcomes and focal predictors.


``` r
library(tidyverse)
library(specr)

# Load data
data("diamonds", package = "ggplot2")

set.seed(43)

# Subsample for computational convenience
indices = sample(
  x       = seq_len(nrow(diamonds)),
  size    = round(nrow(diamonds) / 20),
  replace = FALSE
)

diamonds_specr = diamonds[indices, ] |>
  mutate(
    high_clarity = clarity %in% c("VS1", "VVS2", "VVS1", "IF"),
    log_price    = log(price),
    log_carat    = log(carat)
  )
```

The key idea is now to describe the *specification universe* in terms of:

-   possible outcome variables,
-   possible focal predictors,
-   a set of optional controls that may or may not enter the model, and
-   optional sample restrictions.

`specr` will then traverse this design and estimate all corresponding models.

#### Defining and Running the Specification Curve

The central function in the package is typically called via

``` r
specr::specr(
  data,
  y,
  x,
  model,
  controls,
  subsets,
  ...
)
```

where

-   `y` is a vector of outcome variable names,
-   `x` is a vector of focal predictor names,
-   `model` specifies the estimation method (for example `"lm"` for linear regression),
-   `controls` is a vector of candidate control variables, and
-   `subsets` is an optional list that encodes sample restrictions.

The example below sets up a relatively rich specification universe:

-   outcomes: either `price` or `log_price`,
-   focal predictor: either `carat` or `log_carat`,
-   controls: any subset of five potential covariates, the three dimensions `x`, `y`, and `z` plus `cut` and `color`, which gives 32 control sets.

With two outcomes, two focal predictors, and 32 control sets, the design holds $2 \times 2 \times 32 = 128$ specifications. That is already a sizable number, and it illustrates how quickly the design space expands.


``` r
specs_diamonds <- specr::setup(
  data     = diamonds_specr,
  y        = c("price", "log_price"),
  x        = c("carat", "log_carat"),
  model    = "lm",
  controls = c("x", "y", "z", "cut", "color")
) |> 
  specr::specr()

# Inspect the resulting object
summary(specs_diamonds)
#> Results of the specification curve analysis
#> -------------------
#> Technical details:
#> 
#>   Class:                          specr.object -- version: 1.0.0 
#>   Cores used:                     1 
#>   Duration of fitting process:    2.533 sec elapsed 
#>   Number of specifications:       128 
#> 
#> Descriptive summary of the specification curve:
#> 
#>  median    mad       min      max   q25     q75
#>    1.49 171.55 -15162.63 11362.39 -0.91 6432.23
#> 
#> Descriptive summary of sample sizes: 
#> 
#>  median  min  max
#>    2697 2697 2697
#> 
#> Head of the specification results (first 6 rows): 
#> 
#> # A tibble: 6 × 24
#>   x     y     model controls      subsets formula     estimate std.error
#>   <chr> <chr> <chr> <chr>         <chr>   <glue>         <dbl>     <dbl>
#> 1 carat price lm    no covariates all     price ~ ca…    7710.      62.3
#> 2 carat price lm    x             all     price ~ ca…   10340.     286. 
#> 3 carat price lm    y             all     price ~ ca…    9815.     282. 
#> 4 carat price lm    z             all     price ~ ca…    9345.     230. 
#> 5 carat price lm    cut           all     price ~ ca…    7816.      62.7
#> 6 carat price lm    color         all     price ~ ca…    8018.      63.2
#> # ℹ 16 more variables: statistic <dbl>, p.value <dbl>, conf.low <dbl>,
#> #   conf.high <dbl>, fit_r.squared <dbl>, fit_adj.r.squared <dbl>,
#> #   fit_sigma <dbl>, fit_statistic <dbl>, fit_p.value <dbl>,
#> #   fit_df <dbl>, fit_logLik <dbl>, fit_AIC <dbl>, fit_BIC <dbl>,
#> #   fit_deviance <dbl>, fit_df.residual <dbl>, fit_nobs <dbl>
```

The `specs_diamonds` object stores one row per estimated specification, including the estimated coefficient for the focal predictor, its standard error, confidence interval, and associated $p$ value, plus a record of which modeling choices generated that estimate.

#### Visualizing the Specification Curve

`specr` provides a plot method that produces a specification curve directly from the results object. The exact appearance depends on the package version and plotting options, but the default is typically a curve where each point corresponds to one specification, the vertical axis shows the estimated coefficient, and uncertainty intervals are plotted around each point. The method can also return the two panels separately (`type = "curve"` and `type = "choices"`), which makes them easy to restyle. Figure \@ref(fig:diamonds-specr-specification-curve) uses that route to mark the sign of each estimate by shape as well as colour, so the plot still reads when printed in greyscale.


``` r
library(patchwork)

# specr colours each specification by whether its confidence interval
# lies above zero, below zero, or covers zero. Map those classes to
# colours of clearly different lightness, plus a shape, so the sign
# survives greyscale printing.
sign_lab = c(
  "#e41a1c"  = "Negative (CI below 0)",
  "#377eb8"  = "Positive (CI above 0)",
  "darkgrey" = "CI covers 0"
)
sign_col   = c("#e41a1c" = "#99000D", "#377eb8" = "#6BAED6",
               "darkgrey" = "grey80")
sign_shape = c("#e41a1c" = 25, "#377eb8" = 24, "darkgrey" = 21)

# Panel A: rebuild the curve from the data specr sorts for its plot
curve_df = plot(specs_diamonds, type = "curve")$data
panel_a = ggplot(curve_df, aes(x = specifications, y = estimate)) +
  geom_hline(yintercept = 0, linetype = "dashed") +
  geom_linerange(aes(ymin = conf.low, ymax = conf.high),
                 colour = "grey60") +
  geom_point(aes(shape = color, fill = color), size = 1.6,
             stroke = 0.3) +
  scale_shape_manual(values = sign_shape, labels = sign_lab,
                     breaks = names(sign_lab), name = NULL) +
  scale_fill_manual(values = sign_col, labels = sign_lab,
                    breaks = names(sign_lab), name = NULL) +
  labs(x = NULL, y = "Estimate") +
  theme_minimal() +
  theme(legend.position = "top", axis.line = element_line("black"))

# Panel B: specr's choice panel, recoloured, with horizontal strip labels
panel_b = plot(specs_diamonds, type = "choices") +
  scale_colour_manual(values = sign_col, guide = "none") +
  theme(strip.text.y = element_text(angle = 0, hjust = 0),
        axis.text.y = element_text(size = 8, colour = "black"))

# patchwork aligns the two panels even though only B has strips
panel_a / panel_b +
  plot_layout(heights = c(1.3, 3)) +
  plot_annotation(tag_levels = "A")
```

<div class="figure" style="text-align: center">
<img src="42-sensitivity-robustness_files/figure-html/diamonds-specr-specification-curve-1.png" alt="Two-panel specification curve for 128 linear models. Panel A plots sorted estimates, with down triangles for negative and up triangles for positive intervals: about minus 15,000 to minus 12,000, a long run near zero with a few grey circles where the interval covers zero, then 6,000 to 11,000. Panel B marks each model's choices." width="90%" />
<p class="caption">(\#fig:diamonds-specr-specification-curve)Specification-curve analysis of diamond price effects across model choices.</p>
</div>

In this visualization (Figure \@ref(fig:diamonds-specr-specification-curve)), the user can typically read off:

-   the range of estimates across all admissible specifications,
-   how often the effect is statistically significant (for example, $p < 0.05$),
-   whether sign changes occur as controls are added or removed, and
-   how sensitive the effect size is to modeling choices.

Additional plotting options in `specr` generally allow the user to:

-   show separate panels for different outcomes or focal predictors,
-   display heatmaps of significance patterns,
-   or summarize the distribution of coefficients.

The exact arguments are version dependent, so it is good practice to consult `?plot` for the `specr` object to see the current capabilities and defaults.

#### Relation to the `starbility` Workflow

Both `starbility` and `specr` implement the same methodological idea: documenting the full set of defensible specifications and showing how the estimated effect of interest behaves across that universe.

From a practical perspective:

-   `specr` is convenient when:

    -   the relevant models are standard (for example linear regression, generalized linear models),
    -   the specification universe is naturally described in terms of outcome, focal predictor, controls, and simple subsets, and
    -   a concise, high level interface is preferred.

-   `starbility` is preferable when:

    -   fully custom estimation routines are needed,
    -   specialist estimators or complex clustering and weighting schemes are central to the analysis,
    -   or the user wants complete control over how coefficients, $p$ values, and confidence intervals are computed.

In empirical work, it is entirely reasonable to begin with `specr` to get a quick overview of robustness patterns, then move to `starbility` when the analysis requires more specialized modeling choices than `specr` natively supports.

### The `rdfanalysis` Package

While `starbility` is recommended for most applications, the `rdfanalysis` package by Joachim Gassen offers an alternative implementation with some unique features, particularly for research that follows a researcher degrees of freedom (RDF) framework.

#### Installation and Basic Usage


``` r
# Install from GitHub
devtools::install_github("joachim-gassen/rdfanalysis")
```

The `rdfanalysis` package focuses on documenting and visualizing researcher degrees of freedom throughout the research process (Figure \@ref(fig:robustness-rdf-spec-curve)), from data collection to model specification:


``` r
library(rdfanalysis)

# Load example estimates from the package documentation
load(url("https://joachim-gassen.github.io/data/rdf_ests.RData"))
```


``` r
# The choice rows are labelled "column: value", so give the columns and
# the coded values plain names first. Renaming keeps the attribute that
# marks the choice columns.
ests_lab = ests
ests_lab$idvs = dplyr::recode(
  ests$idvs,
  gdp_only = "GDP only", gdp_school = "GDP and schooling",
  gdp_ue = "GDP and unemployment", full = "full set"
)
ests_lab$outlier_tment_style = dplyr::recode(
  ests$outlier_tment_style, win = "winsorize", trunc = "truncate"
)
ests_lab$feffect = sub("ctryyear", "country and year", ests$feffect)
ests_lab$cluster = sub("ctryyear", "country and year", ests$cluster)
names(ests_lab)[1:7] = c(
  "Omit missing values", "Regressors", "Outlier treatment",
  "Outlier cutoff", "Model", "Fixed effects", "Clustering"
)

# Generate specification curve
# The package expects a dataframe with estimates and confidence bounds
plot_rdf_spec_curve(
  ests_lab,  # Dataframe with estimates
  "est",     # Column name for point estimates
  "lb",      # Column name for lower confidence bound
  "ub",      # Column name for upper confidence bound
  est_label = "Estimate",
  # Significant negative, insignificant, and significant positive
  # estimates get clearly different grey levels, and a zero line
  # shows the sign, so the curve reads in greyscale print
  est_color_signeg = "#67000D",
  est_color = "grey70",
  est_color_sigpos = "#2171B5",
  pt_size = 0.4,
  addon_sc = geom_hline(yintercept = 0, linetype = "dashed"),
  # Smaller choice labels, so the 32 rows do not overprint
  addon_dc = theme(axis.text.y = element_text(size = 8)),
  lower_to_upper = 3.5
)
```

<div class="figure" style="text-align: center">
<img src="42-sensitivity-robustness_files/figure-html/robustness-rdf-spec-curve-1.png" alt="Specification curve for about 11,000 protocols. Sorted estimates rise from about minus 0.2 to 0.75 in a grey band, and only the lowest fifth sit below or near the dashed zero line. The panel below marks each protocol's choices: missing data, regressors, outlier style and cutoff, model type, fixed effects, and clustering." width="90%" />
<p class="caption">(\#fig:robustness-rdf-spec-curve)Specification curve from a multiverse analysis across analytical protocols.</p>
</div>

In the top panel of Figure \@ref(fig:robustness-rdf-spec-curve), the darkest stretch at the left marks protocols whose confidence interval lies wholly below the dashed zero line, the short light grey stretch marks protocols whose interval covers zero, and the long mid-blue stretch marks protocols with a significantly positive estimate. Each row of the lower panel is one option of one choice, and a dot in a column means that the protocol in that column used the option. This level of transparency is particularly valuable for addressing concerns about p-hacking and researcher degrees of freedom.

## Coefficient Stability {#sec-coefficient-stability}

Beyond specification curve analysis, another crucial aspect of sensitivity analysis is assessing whether your estimates are robust to potential omitted variable bias [@altonji2005selection]. Even with comprehensive controls, unobserved confounders may threaten causal inference.

### Theoretical Foundation: The Oster (2019) Approach

Oster's [-@oster2019unobservable] influential paper provides a formal framework for assessing omitted variable bias. The key insight is that coefficient stability alone is insufficient, we need to consider both coefficient stability and $R^2$ movement to evaluate the likely impact of unobservables.

The intuition is as follows:

1.  Coefficient stability: How much does the coefficient on your treatment variable change when you add controls?
2.  $R^2$ **movement**: How much does the model's explanatory power increase when you add controls?

If adding observed controls moves the $R^2$ substantially but barely affects the coefficient, this suggests that unobservables (which might also affect $R^2$) are unlikely to overturn your result. Conversely, if the coefficient is very sensitive to the controls you add, unobservables might also have large effects.

Oster formalizes this by computing a parameter $\delta$ (delta), which represents how strong the relationship between unobservables and the outcome would need to be (relative to the observables) to explain away the entire treatment effect. Higher values of $\delta$ suggest more robust results.

The formula for calculating the bias-adjusted treatment effect is:

$$
\beta^* = \tilde{\beta} - \delta \times [\dot{\beta} - \tilde{\beta}] \times \frac{R_{max} - \tilde{R}^2}{\tilde{R}^2 - \dot{R}^2}
$$

Where:

-   $\beta^*$ = bias-adjusted treatment effect
-   $\dot{\beta}$ = coefficient from short regression (without controls)
-   $\tilde{\beta}$ = coefficient from full regression (with controls)
-   $\dot{R}^2$ = $R^2$ from short regression
-   $\tilde{R}^2$ = $R^2$ from full regression
-   $R_{max}$ = hypothetical maximum $R^2$ (often set to 1 or a realistic upper bound)
-   $\delta$ = proportional selection on unobservables (assumed relationship)

### The `robomit` Package

The `robomit` package provides a straightforward implementation of Oster's method:


``` r
library(robomit)

# Calculate bias-adjusted treatment effect using Oster's method
# This function estimates beta* under different assumptions about delta

o_beta_results = o_beta(
  y     = "mpg",        # Dependent variable
  x     = "wt",         # Treatment variable of interest
  con   = "hp + qsec",  # Control variables (covariates)
  delta = 1,            # Proportional selection assumption
                        # delta = 1 means unobservables are as important as observables
                        # delta = 0 means no omitted variable bias
                        # delta > 1 means unobservables are more important than observables
  R2max = 0.9,          # Maximum R-squared achievable
                        # Common choices: 1.0 (theoretical max), 
                        # 1.3*R2_full (30% improvement over full model),
                        # or domain-specific reasonable maximum
  type  = "lm",         # Model type: "lm" for OLS, "logit" for logistic
  data  = mtcars        # Dataset
)
```

The function returns:

-   Coefficient from short model (without controls)

-   Coefficient from full model (with controls)

-   Bias-adjusted coefficient under delta and $R^2$ max assumptions, labelled `beta*`, together with any alternative root of the same equation

-   The $R^2$ of both models and the delta and $R^2$ max that were assumed

The value of delta that would drive the coefficient to zero is a separate calculation, made by `o_delta()`, which takes the same arguments with `beta = 0` in place of `delta`.


``` r
print(o_beta_results)
#> # A tibble: 10 × 2
#>    Name                           Value
#>    <chr>                          <dbl>
#>  1 beta*                         -2.00 
#>  2 (beta*-beta controlled)^2      5.56 
#>  3 Alternative Solution 1        -7.01 
#>  4 (beta[AS1]-beta controlled)^2  7.05 
#>  5 Uncontrolled Coefficient      -5.34 
#>  6 Controlled Coefficient        -4.36 
#>  7 Uncontrolled R-square          0.753
#>  8 Controlled R-square            0.835
#>  9 Max R-square                   0.9  
#> 10 delta                          1
```

Interpretation:

-   If bias-adjusted beta is still large and significant, this suggests robustness to omitted variable bias

-   If the delta needed to explain away the effect is large (\>1), this suggests you'd need very strong unobservables to overturn the result

For a more comprehensive analysis, you can explore coefficient stability across a range of delta values:


``` r
# Create a sequence of delta values to explore. A fine grid shows
# where beta* crosses zero and where the solution switches roots.
delta_values = seq(0, 2, by = 0.01)

beta_results = sapply(delta_values, function(d) {
  result = suppressWarnings(
    o_beta(
      y = "mpg",
      x = "wt",
      con = "hp + qsec",
      delta = d,
      R2max = 0.9,
      type = "lm",
      data = mtcars
    )
  )
  # Extract beta* (first row)
  result$Value[result$Name == "beta*"]
})

# Create visualization
stability_df = data.frame(
  delta = delta_values,
  beta_adjusted = beta_results
)
```

Interpretation guidelines:

-   $|\delta| < 1$: Unobservables would need to be less related to treatment/outcome than observables to overturn the result (less robust)

-   $|\delta| \approx 1$: Unobservables would need to be about as related as observables (moderate robustness)

-   $|\delta| > 1$: Unobservables would need to be MORE related than observables (more robust)

-   $|\delta| >> 1$: Very robust to omitted variable bias

Figure \@ref(fig:robustness-ovb-stability) shows bias-adjusted coefficients against $\delta$.


``` r
library(ggplot2)

# o_beta() returns the root of a cubic nearest the controlled estimate.
# Where that root disappears, beta* falls by several units in one step,
# so start a new line segment there instead of joining the two roots.
stability_df$branch = factor(
  cumsum(c(0, diff(stability_df$beta_adjusted) < -1)),
  levels = 0:1,
  labels = c("Root nearest the controlled estimate",
             "Only real root left")
)

ggplot(stability_df,
       aes(x = delta, y = beta_adjusted, linetype = branch)) +
  geom_hline(yintercept = 0, linetype = "dotted", color = "red") +
  geom_line(linewidth = 1) +
  scale_linetype_manual(values = c("solid", "dashed")) +
  labs(
    x = expression(delta ~ "(strength of confounding)"),
    y = expression("Bias-adjusted coefficient" ~ beta^"*"),
    linetype = NULL,
    title = "Coefficient stability under omitted variable bias"
  ) +
  theme_minimal() +
  theme(legend.position = "bottom")
```

<div class="figure" style="text-align: center">
<img src="42-sensitivity-robustness_files/figure-html/robustness-ovb-stability-1.png" alt="Line chart of the bias-adjusted coefficient against delta from 0 to 2. A solid curve rises from about minus 4.4 at delta 0, steepens, crosses the dotted zero line near delta 1.15, and stops just above zero. A separate dashed segment, the only real root beyond that point, runs from about minus 6.8 to minus 6.4." width="90%" />
<p class="caption">(\#fig:robustness-ovb-stability)Coefficient stability under omitted-variable bias.</p>
</div>

The break in the curve is a property of Oster's estimator, not a plotting fault. For $\delta \neq 1$, $\beta^*$ solves a cubic equation, and `o_beta()` returns the root closest to the controlled estimate among those that continue the shift seen when the controls were added. As $\delta$ grows past 1 that root climbs steeply, crosses zero at about $\delta = 1.15$ (the value `o_delta()` reports for $\beta^* = 0$), and near $\delta = 1.16$ merges with a second root, after which both are complex. From there on the only real root is about $-6.8$, and the function returns it without comment. The dashed segment is therefore a different solution, and the line is broken at the switch rather than drawn across it. The cubic also has a pole at $\delta = 1$, where one of its roots runs off to infinity, but that root is never the one returned, so the solid curve passes through $\delta = 1$ smoothly. For this regression the zero crossing near $\delta = 1.15$, not the value at $\delta = 2$, is the number to report.

For more sophisticated applications with multiple treatments or different model types:


``` r
# Example with multiple treatment variables
# Useful when you have several key independent variables of interest

results_multi = lapply(c("wt", "hp"), function(treat) {
  o_beta(
    y = "mpg",
    x = treat,
    con = "qsec + gear + carb",  # More extensive controls
    delta = 1,
    R2max = 1.0,  # Theoretical maximum
    type = "lm",
    data = mtcars
  )
})

names(results_multi) = c("wt", "hp")
print(results_multi)
#> $wt
#> # A tibble: 10 × 2
#>    Name                           Value
#>    <chr>                          <dbl>
#>  1 beta*                          4.56 
#>  2 (beta*-beta controlled)^2     68.3  
#>  3 Alternative Solution 1        -6.29 
#>  4 (beta[AS1]-beta controlled)^2  6.70 
#>  5 Uncontrolled Coefficient      -5.34 
#>  6 Controlled Coefficient        -3.70 
#>  7 Uncontrolled R-square          0.753
#>  8 Controlled R-square            0.845
#>  9 Max R-square                   1    
#> 10 delta                          1    
#> 
#> $hp
#> # A tibble: 10 × 2
#>    Name                             Value
#>    <chr>                            <dbl>
#>  1 beta*                          0.118  
#>  2 (beta*-beta controlled)^2      0.0250 
#>  3 Alternative Solution 1        -0.0848 
#>  4 (beta[AS1]-beta controlled)^2  0.00195
#>  5 Uncontrolled Coefficient      -0.0682 
#>  6 Controlled Coefficient        -0.0406 
#>  7 Uncontrolled R-square          0.602  
#>  8 Controlled R-square            0.794  
#>  9 Max R-square                   1      
#> 10 delta                          1
```

Comparing robustness across treatment variables helps identify which relationships are most stable.

### The `mplot` Package for Graphical Model Stability

The `mplot` package provides complementary tools for visualizing model stability and variable selection:


``` r
# Install if needed
# install.packages("mplot")
library(mplot)

# Visualize variable importance across models
mplot::vis(
  lm(mpg ~ wt + hp + qsec + gear + carb, data = mtcars),
  B = 100  # Number of bootstrap samples
)
#>                    name prob logLikelihood
#>                   mpg~1 1.00       -102.38
#>                  mpg~wt 0.98        -80.01
#>               mpg~wt+hp 0.52        -74.33
#>             mpg~wt+qsec 0.39        -74.36
#>          mpg~wt+qsec+RV 0.39        -72.72
#>     mpg~wt+qsec+gear+RV 0.37        -71.26
#>  mpg~wt+hp+qsec+gear+RV 0.45        -70.19
```

This creates plots showing:

1.  Which variables are selected across bootstrap samples
2.  Coefficient stability for each variable
3.  Model fit across different variable combinations

Particularly useful for:

-   Assessing variable importance

-   Understanding multicollinearity effects

-   Evaluating model selection stability

## Quantifying Omitted Variable Bias

While Oster's approach focuses on bias-adjusted coefficients, the Konfound framework [@narvaiz2024konfound] takes a complementary approach by asking: "How much bias would be needed to invalidate our inference?"

### The `konfound` Package

The `konfound` package implements sensitivity analysis for causal inferences by calculating how much unmeasured confounding would be needed to change your substantive conclusion.


``` r
library(konfound)

# Basic konfound analysis
# This calculates the amount of bias needed to invalidate your inference
pkonfound(
    est_eff = 5,         # Your estimated effect
    std_err = 2,         # Standard error of the estimate
    n_obs = 1000,        # Number of observations
    n_covariates = 5,    # Number of covariates in your model
    alpha = 0.05,        # Significance level
    tails = 2            # Two-tailed test
)
#> Robustness of Inference to Replacement (RIR):
#> RIR = 215
#> 
#> To nullify the inference of an effect using the threshold of 3.925 for
#> statistical significance (with null hypothesis = 0 and alpha = 0.05), 21.506%
#> of the estimate of 5 would have to be due to bias. This implies that to
#> nullify the inference one would expect to have to replace 215 (21.506%)
#> observations with data points for which the effect is 0 (RIR = 215).
#> 
#> See Frank et al. (2013) for a description of the method.
#> 
#> Citation: Frank, K.A., Maroulis, S., Duong, M., and Kelcey, B. (2013).
#> What would it take to change an inference?
#> Using Rubin's causal model to interpret the robustness of causal inferences.
#> Education, Evaluation and Policy Analysis, 35 437-460.
#> 
#> Accuracy of results increases with the number of decimals reported.
```

The output provides several key metrics:

1.  Robustness of Inference (RIR): The number of observations that would need to be replaced with observations having null effects to invalidate the inference

2.  Percentage of sample that would need to be replaced: RIR / n_obs \* 100

3.  Impact threshold: The correlation between an omitted variable and both the treatment and outcome needed to invalidate the inference

Interpretation:

-   Higher RIR = more robust inference

-   RIR should be compared to n_obs to assess practical robustness

-   Impact threshold shows how strong confounding needs to be

### Visualizing Sensitivity: The Threshold Plot

The threshold plot in Figure \@ref(fig:robustness-threshold-plot) turns the percent bias calculation into a single bar. The bar's full height is the absolute value of the estimated effect, here 5. The horizontal line inside it is the threshold, the smallest effect that would still be statistically significant given the standard error and degrees of freedom, here 3.925 (the critical $t$ value times the standard error of 2):


``` r
# Create threshold plot
# Shows how much of the estimate lies above the significance threshold
pkonfound(
    est_eff = 5,
    std_err = 2,
    n_obs = 1000,
    n_covariates = 5,
    to_return = "thresh_plot"  # Request threshold plot
)
```

<div class="figure" style="text-align: center">
<img src="42-sensitivity-robustness_files/figure-html/robustness-threshold-plot-1.png" alt="Single stacked bar of the absolute effect on a scale from 0 to 5. The dark lower segment rises to a threshold line at about 3.9, and the light upper segment runs from there to the estimated effect of 5, the part of the estimate that bias would have to remove to overturn the inference." width="90%" />
<p class="caption">(\#fig:robustness-threshold-plot)Estimated effect size relative to the robustness threshold.</p>
</div>

The plot is read from the threshold line upward. Its two segments carry the following meaning:

-   The dark segment, from zero up to the threshold, is the region in which an estimate would no longer be statistically significant. Once bias has pulled the estimate down into it, the inference is overturned.

-   The light segment above the threshold, from 3.925 to 5, is the part that bias would have to remove to overturn the inference. Any bias smaller than this leaves the estimate significant. As a share of the whole bar it is the percent bias to invalidate, $1 - 3.925/5$, or about 21.5 percent.

-   The same share translates into the RIR: replacing about 21.5 percent of the 1,000 observations, 215 cases, with cases that have no effect would push the estimate down to the threshold.

A tall light segment therefore signals a robust inference, while a sliver just above the threshold means that modest bias would be enough to erase statistical significance. Whether 21.5 percent is a lot is a substantive judgement, and it is best made by asking whether any plausible omitted variable or unrepresentative subsample could account for that much of the estimate.

### The Correlation Plot

The correlation plot in Figure \@ref(fig:robustness-correlation-plot) gives the omitted-variable view of the same result, the impact threshold for a confounding variable (ITCV). Instead of a share of the estimate, it asks how strongly an unmeasured confounder would have to be correlated with the predictor and with the outcome, after conditioning on the observed covariates $Z$, to nullify the inference:


``` r
# Create correlation plot
corr_plot = pkonfound(
    est_eff = 5,
    std_err = 2,
    n_obs = 1000,
    n_covariates = 5,
    to_return = "corr_plot"  # Request correlation plot
)

# The centre label runs into the right-hand curved arrow, so break it
# after the product sign. Layers are references, so this edits the plot.
is_prod = vapply(corr_plot$layers, function(l)
  grepl("*", l$aes_params$label %||% "", fixed = TRUE), logical(1))
prod_layer = corr_plot$layers[[which(is_prod)]]
prod_layer$aes_params$label = sub(" * ", " *\n",
  prod_layer$aes_params$label, fixed = TRUE)
corr_plot
```

<div class="figure" style="text-align: center">
<img src="42-sensitivity-robustness_files/figure-html/robustness-correlation-plot-1.png" alt="Path diagram with three nodes: predictor of interest, outcome, and confounding variable. Arrows run from predictor to outcome, from confounder to predictor, labelled Rx.cv given Z equals 0.134, and from confounder to outcome, labelled Ry.cv given Z equals 0.134. Two curved arrows join the two confounder paths onto a short arrow toward the predictor to outcome arrow, labelled with their product, 0.018." width="90%" />
<p class="caption">(\#fig:robustness-correlation-plot)Sensitivity analysis showing conditions required to invalidate a causal inference.</p>
</div>

The diagram is a path diagram with the confounding variable in the lower left, the predictor of interest above it, and the outcome to the right. Its labelled paths read as follows:

-   The vertical arrow from the confounder to the predictor carries $r_{x \cdot cv \mid Z} = 0.134$, the partial correlation the confounder would need with the predictor.

-   The diagonal arrow from the confounder to the outcome carries $r_{y \cdot cv \mid Z} = 0.134$, the partial correlation it would need with the outcome.

-   The two curved arrows that meet on the predictor to outcome path carry the product of those correlations, $0.134 \times 0.134 = 0.018$. This product is the ITCV, the impact the confounder must have on the estimated relationship to pull it below the significance threshold.

Because only the product matters, the two correlations can trade off against each other. A confounder correlated 0.134 with both variables, or for example 0.09 with the predictor and 0.2 with the outcome, would be just strong enough, and konfound reports the balanced case where the two are equal. The practical use is benchmarking: if the strongest observed covariate has partial correlations with the predictor and the outcome whose product is well below 0.018, an omitted variable would have to be more important than anything measured to overturn the result, whereas if observed covariates routinely exceed 0.018 the inference is fragile.

### Konfound for Model Objects

You can also apply konfound directly to model objects, which is more convenient for real analyses:


``` r
# Fit your model
model = lm(mpg ~ wt + hp + qsec, data = mtcars)

# Apply konfound to the model
# This automatically extracts the necessary statistics
konfound(model, wt)  # Assess robustness for the 'wt' coefficient
```

## Cinelli-Hazlett Robustness Value (`sensemakr`) {#sec-robustness-value}

While Oster's $\delta$ summarizes selection on unobservables relative to observables, and `konfound` rephrases the question in terms of the share of cases that would need to be replaced, @cinelli2020making provide a complementary and now widely adopted answer. They ask: *how strong would an unobserved confounder need to be, in terms of partial $R^2$ with both the treatment and the outcome, before the estimated effect would lose statistical significance, or be reduced to zero?* Their `sensemakr` package operationalizes this question with two interpretable summaries that can be reported alongside any regression-based effect estimate.

### Motivation and the Two Key Statistics

The framework is built around partial $R^2$ values rather than abstract selection ratios. For a hypothesized confounder $Z$, two quantities matter:

-   $R^2_{Y \sim Z \mid D, \mathbf{X}}$, the partial $R^2$ of the confounder with the outcome, given treatment and observed covariates, and
-   $R^2_{D \sim Z \mid \mathbf{X}}$, the partial $R^2$ of the confounder with the treatment, given observed covariates.

A confounder is dangerous only if it is reasonably well associated with *both*. From these two ingredients, @cinelli2020making derive two headline summaries:

1.  Robustness Value (RV). The smallest value $\mathrm{RV}_q$ such that a confounder with partial $R^2$ at least $\mathrm{RV}_q$ on *both* the treatment and the outcome would be sufficient to reduce the estimated coefficient by a fraction $q$. With $q = 1$ this is the strength needed to drive the point estimate to zero. With $q = q^\star$ chosen so that the bound coincides with the conventional $t$-statistic threshold (typically $1.96$), the RV is the strength needed to make the estimate statistically insignificant.
2.  Partial $R^2$ of treatment with outcome. This is the worst-case bound: even a confounder that explains *all* residual variation in the treatment can only bias the estimate by an amount governed by $R^2_{Y \sim D \mid \mathbf{X}}$. If this number is small, no plausible confounder, however strong, can flip the sign.

A useful rule of thumb is that an RV in the $0.1$ to $0.2$ range already represents a fairly demanding bar: an unobserved confounder would need to explain at least 10% to 20% of the residual variation in *both* the treatment and the outcome, after netting out everything in the model.

### The Extreme-Scenario Interpretation

A common objection to sensitivity analysis is that the bounds feel abstract: *what does $R^2 = 0.15$ on the treatment actually mean?* `sensemakr` provides two natural answers.

-   Benchmarking against an observed covariate. The analyst picks a covariate (or set of covariates) already in the model and asks what would happen if the unobserved confounder were $kd \times$ as strong as that covariate, where $kd \in \{1, 2, 3\}$ is a multiplier. This converts an abstract partial $R^2$ into the concrete statement *"a confounder $3\times$ as predictive as gender"*.
-   Extreme-confounding scenario. The procedure also reports what the estimate becomes under a worst-case confounder that explains *all* residual variation in the outcome, varying only its association with treatment. If the estimate survives this stress test, the result is essentially impervious to omitted variable bias of that variety.

### Worked Example: The `darfur` Study

The canonical illustration in @cinelli2020making uses the `darfur` data shipped with `sensemakr`, drawn from a study of attitudes toward peace among survivors of violence in Darfur. The treatment `directlyharmed` indicates whether the respondent was directly attacked, and the outcome `peacefactor` is a measure of pro-peace attitudes.


``` r
library(sensemakr)

data(darfur)

# Fit the regression
darfur_model <- lm(
  peacefactor ~ directlyharmed + village + female + age +
                farmer_dar + herder_dar + pastvoted + hhsize_darfur,
  data = darfur
)

# Run the sensitivity analysis, benchmarking against `female`
darfur_sens <- sensemakr(
  model                = darfur_model,
  treatment            = "directlyharmed",
  benchmark_covariates = "female",
  kd                   = 1:3
)

summary(darfur_sens)
#> Sensitivity Analysis to Unobserved Confounding
#> 
#> Model Formula: peacefactor ~ directlyharmed + village + female + age + farmer_dar + 
#>     herder_dar + pastvoted + hhsize_darfur
#> 
#> Null hypothesis: q = 1 and reduce = TRUE 
#> -- This means we are considering biases that reduce the absolute value of the current estimate.
#> -- The null hypothesis deemed problematic is H0:tau = 0 
#> 
#> Unadjusted Estimates of 'directlyharmed': 
#>   Coef. estimate: 0.0973 
#>   Standard Error: 0.0233 
#>   t-value (H0:tau = 0): 4.1844 
#> 
#> Sensitivity Statistics:
#>   Partial R2 of treatment with outcome: 0.0219 
#>   Robustness Value, q = 1: 0.1388 
#>   Robustness Value, q = 1, alpha = 0.05: 0.0763 
#> 
#> Verbal interpretation of sensitivity statistics:
#> 
#> -- Partial R2 of the treatment with the outcome: an extreme confounder (orthogonal to the covariates) that explains 100% of the residual variance of the outcome, would need to explain at least 2.19% of the residual variance of the treatment to fully account for the observed estimated effect.
#> 
#> -- Robustness Value, q = 1: unobserved confounders (orthogonal to the covariates) that explain more than 13.88% of the residual variance of both the treatment and the outcome are strong enough to bring the point estimate to 0 (a bias of 100% of the original estimate). Conversely, unobserved confounders that do not explain more than 13.88% of the residual variance of both the treatment and the outcome are not strong enough to bring the point estimate to 0.
#> 
#> -- Robustness Value, q = 1, alpha = 0.05: unobserved confounders (orthogonal to the covariates) that explain more than 7.63% of the residual variance of both the treatment and the outcome are strong enough to bring the estimate to a range where it is no longer 'statistically different' from 0 (a bias of 100% of the original estimate), at the significance level of alpha = 0.05. Conversely, unobserved confounders that do not explain more than 7.63% of the residual variance of both the treatment and the outcome are not strong enough to bring the estimate to a range where it is no longer 'statistically different' from 0, at the significance level of alpha = 0.05.
#> 
#> Bounds on omitted variable bias:
#> 
#> --The table below shows the maximum strength of unobserved confounders with association with the treatment and the outcome bounded by a multiple of the observed explanatory power of the chosen benchmark covariate(s).
#> 
#>  Bound Label R2dz.x R2yz.dx      Treatment Adjusted Estimate
#>    1x female 0.0092  0.1246 directlyharmed            0.0752
#>    2x female 0.0183  0.2493 directlyharmed            0.0529
#>    3x female 0.0275  0.3741 directlyharmed            0.0304
#>  Adjusted Se Adjusted T Adjusted Lower CI Adjusted Upper CI
#>       0.0219     3.4389            0.0323            0.1182
#>       0.0204     2.6002            0.0130            0.0929
#>       0.0187     1.6281           -0.0063            0.0670
```

The summary output reports the unadjusted point estimate and standard error, the robustness value to bring the estimate to zero, the robustness value to bring the $t$-statistic below the conventional significance threshold, and the partial $R^2$ of treatment with outcome. It then tabulates the bias-adjusted estimate, $t$-statistic, and lower confidence bound under hypothetical confounders that are $1\times$, $2\times$, and $3\times$ as strong as the chosen benchmark covariate (`female` in this example).

For the Darfur data, the RV is on the order of $0.14$, meaning that a confounder would need a partial $R^2$ of about 14% with both treatment and outcome to drive the estimate to zero. That is substantially stronger than the role played by `female` in this regression, which lends credibility to the original conclusion.

### The Sensitivity Contour Plot

The most informative output of `sensemakr` is a contour plot in the partial-$R^2$ plane (Figure \@ref(fig:robustness-sensemakr-contour)). The horizontal axis represents the partial $R^2$ of the confounder with the treatment, and the vertical axis represents the partial $R^2$ of the confounder with the outcome. Contour lines show the bias-adjusted estimate for every combination of the two. Points labeled $1\times$, $2\times$, $3\times$ indicate where confounders of the corresponding multiples of the benchmark covariate would land in this plane. If those points sit far from the red dashed contour, where the adjusted estimate reaches zero, the estimate is robust to confounders of that strength. This plot speaks to the size of the estimate, not its significance, and the $t$-value version described below answers that second question.


``` r
plot(darfur_sens)
```

<div class="figure" style="text-align: center">
<img src="42-sensitivity-robustness_files/figure-html/robustness-sensemakr-contour-1.png" alt="Contour plot of the bias-adjusted estimate over the partial R squared of a confounder with the treatment, horizontal, and with the outcome, vertical, both 0 to 0.4. The unadjusted estimate is 0.097 and a dashed contour marks zero. Confounders one, two, and three times as strong as female give 0.075, 0.053, and 0.03, all short of the zero contour." width="90%" />
<p class="caption">(\#fig:robustness-sensemakr-contour)Cinelli and Hazlett sensitivity contour plot for the darfur regression.</p>
</div>

The same machinery can be used to plot the bias-adjusted $t$-statistic instead of the point estimate, by passing `sensitivity.of = "t-value"` to `plot`. This is convenient when the practical question is whether a confounder of a given strength would cause the result to lose statistical significance.

### Practical Recommendations

A few practical points are worth keeping in mind:

1.  Pick benchmarks that are substantively informative. Choose covariates that are strong predictors of both treatment and outcome and whose role in the system is well understood, so that the $kd$-multiplier statements are meaningful.
2.  Report RV alongside the point estimate. A coefficient of `0.10` with `RV = 0.20` and `RV (alpha = 0.05) = 0.13` tells the reader much more than a coefficient and a $p$-value alone.
3.  Combine with other tools. RV/`sensemakr` is complementary to Oster's $\delta$ (which gives a single scalar), `konfound` (which expresses the threshold as a share of biased cases), and the matching-based Rosenbaum bounds described next.

## Rosenbaum Bounds {#sec-rosenbaum-bounds-sensitivity}

The methods discussed so far are designed for regression-based estimators. In matched observational studies, where the analyst has explicitly paired treated units with similar controls on observed covariates, a different and arguably even more natural sensitivity tool is available: the @rosenbaum2002overt sensitivity bound. It asks how much the matched pairs would have to differ on an *unobserved* covariate before the conclusions would be overturned.

### Motivation and the $\Gamma$ Parameter

After matching, two units in the same matched set look identical on observed covariates $\mathbf{X}$. If the matching were perfect and treatment assignment were ignorable given $\mathbf{X}$, then within each matched set treatment would be assigned by a coin flip. Rosenbaum's framework asks: *what if the coin is biased, and the bias comes from an unobserved covariate $U$ that we did not match on?*

Formally, for two units $i$ and $j$ in the same matched set with treatment probabilities $\pi_i$ and $\pi_j$, the odds ratio is bounded by

$$
\frac{1}{\Gamma} \;\le\; \frac{\pi_i / (1 - \pi_i)}{\pi_j / (1 - \pi_j)} \;\le\; \Gamma.
$$

The parameter $\Gamma \ge 1$ measures the maximum departure from random assignment that an unobserved confounder could induce.

-   $\Gamma = 1$ corresponds to a randomized experiment: matched units are equally likely to be treated.
-   $\Gamma = 2$ means that, within a matched pair, one unit could be up to twice as likely as its partner to be treated, on the basis of some unobserved difference.
-   $\Gamma = 5$ would mean the unobserved confounder has *enormous* leverage over treatment assignment.

The sensitivity analysis proceeds by computing, at each value of $\Gamma$, an upper bound on the $p$-value (or a lower bound on the test statistic) for the treatment effect under the worst-case allocation of $U$ across pairs. The *critical $\Gamma$* is the value at which the bound first crosses the chosen significance threshold.

A widely cited rule of thumb is that critical $\Gamma$ values above about $2$ generally indicate a robust finding for a binary treatment in social-science contexts: an unobserved confounder would need to roughly double the odds of treatment to overturn the result. Examples of $\Gamma$ thresholds in published studies are tabulated in the [matching-methods chapter](#sec-matching-methods) (Table \@ref(tab:rosenbaum-gamma-marketing)).

### Worked Example: Lalonde Job-Training Data

The `lalonde` dataset packaged with `MatchIt` is a standard testbed for matching methods. The treatment is participation in a job-training program, and the outcome `re78` is real earnings in 1978. We construct a nearest-neighbor match on a small set of pre-treatment covariates and then compute Rosenbaum bounds on the matched pairs.


``` r
library(MatchIt)
library(rbounds)

data("lalonde", package = "MatchIt")

# 1:1 nearest-neighbor matching on observed covariates
m_out <- matchit(
  treat ~ age + educ + race + married + nodegree + re74 + re75,
  data    = lalonde,
  method  = "nearest"
)

matched <- match.data(m_out)

# Wilcoxon signed-rank Rosenbaum bounds
psens(
  matched$re78[matched$treat == 1],
  matched$re78[matched$treat == 0],
  Gamma    = 2,
  GammaInc = 0.1
)
#> 
#>  Rosenbaum Sensitivity Test for Wilcoxon Signed Rank P-Value 
#>  
#> Unconfounded estimate ....  0.1928 
#> 
#>  Gamma Lower bound Upper bound
#>    1.0      0.1928      0.1928
#>    1.1      0.0796      0.3709
#>    1.2      0.0285      0.5640
#>    1.3      0.0091      0.7300
#>    1.4      0.0026      0.8489
#>    1.5      0.0007      0.9226
#>    1.6      0.0002      0.9633
#>    1.7      0.0000      0.9837
#>    1.8      0.0000      0.9932
#>    1.9      0.0000      0.9973
#>    2.0      0.0000      0.9990
#> 
#>  Note: Gamma is Odds of Differential Assignment To
#>  Treatment Due to Unobserved Factors 
#> 
```

The `psens()` function returns, for each value of $\Gamma$ between $1$ and the supplied upper limit, a lower and upper $p$-value bound for the Wilcoxon signed-rank test under the worst-case unobserved confounder. The critical $\Gamma$ is the smallest value at which the upper $p$-value bound exceeds the chosen significance level (often $0.05$).

For Hodges-Lehmann point and interval estimates of the treatment effect under the same family of bounds, `rbounds::hlsens()` provides the analogous sensitivity table:


``` r
hlsens(
  matched$re78[matched$treat == 1],
  matched$re78[matched$treat == 0],
  Gamma    = 2,
  GammaInc = 0.1
)
#> 
#>  Rosenbaum Sensitivity Test for Hodges-Lehmann Point Estimate 
#>  
#> Unconfounded estimate ....  686.1615 
#> 
#>  Gamma Lower bound Upper bound
#>    1.0     686.160      686.16
#>    1.1     165.060      932.06
#>    1.2     -50.038     1308.00
#>    1.3    -407.340     1581.90
#>    1.4    -680.640     1853.70
#>    1.5    -938.240     2039.30
#>    1.6   -1219.100     2268.00
#>    1.7   -1452.600     2514.10
#>    1.8   -1716.700     2756.70
#>    1.9   -1960.600     3070.00
#>    2.0   -2185.800     3282.40
#> 
#>  Note: Gamma is Odds of Differential Assignment To
#>  Treatment Due to Unobserved Factors 
#> 
```

### Interpreting and Reporting

When reporting Rosenbaum bounds, three numbers are typically of interest:

-   the *unadjusted* test statistic and $p$-value (corresponding to $\Gamma = 1$),
-   the *critical $\Gamma$* at which the upper $p$-value bound reaches the chosen significance threshold, and
-   the bias-adjusted point and interval estimates from `hlsens()` at one or two interpretable values of $\Gamma$ (for example $\Gamma = 1.5$ and $\Gamma = 2$).

It is good practice to interpret the critical $\Gamma$ in domain-specific language: *"to overturn this conclusion, an unobserved confounder would need to make program participants up to $\Gamma$ times more likely to be matched into the treatment group than their observably similar controls, even after conditioning on age, education, race, marital status, schooling, and prior earnings."* Whether such a confounder is plausible is a substantive judgment that the bound itself cannot settle.

### Extensions

The basic Rosenbaum bound has been extended in several directions that are increasingly relevant in modern observational work:

-   **Clustered Rosenbaum bounds** [@hansen2014clustered] adapt the framework to settings where treatment is assigned at a higher level than the unit of analysis (for example, treatment at the school level with student outcomes), so that biases need to be evaluated at the cluster level rather than pair by pair.
-   **Amplification and the $(\Lambda, \Delta)$ parameterization**, due to @rosenbaum2009amplification, decomposes the single sensitivity parameter $\Gamma$ into two more interpretable pieces: $\Lambda$, the maximum impact of $U$ on treatment, and $\Delta$, the maximum impact of $U$ on the outcome. A given $\Gamma$ corresponds to a one-dimensional curve in the $(\Lambda, \Delta)$ plane, which can be plotted alongside the Cinelli-Hazlett contour from the previous section.
-   **Sensitivity for matched comparative studies with multiple control groups, instruments, or regression discontinuity-style designs** is implemented in `sensitivitymv`, `sensitivitymw`, and related packages, which generalize `rbounds` to weighted M-estimators and to studies with more than one matched control per treated unit.

In practice, the Rosenbaum framework and the Cinelli-Hazlett RV framework are usually run side by side. They probe overlapping but distinct aspects of unmeasured confounding: $\Gamma$ speaks the language of treatment-assignment odds within matched sets, while RV speaks the language of partial $R^2$ in the regression that produced the point estimate. Reporting both gives the reader a much more complete picture of how fragile or robust a causal claim really is.

## Partial Identification {#sec-partial-identification}

Every method in this chapter so far starts from a point estimate and asks how far it moves when an assumption is relaxed. Partial identification turns that question around. Instead of asking which assumptions are needed to pin the effect down to a single number, it asks which assumptions the analyst actually believes, and reports the full set of effects consistent with the data under those assumptions alone [@tamer2010partial; @molinari2020microeconometrics]. That set is the *identified set*. When the assumptions are strong enough, it collapses to a point and the familiar estimator is recovered. When they are weaker, the set is an interval, and its width is an honest measure of how much the data cannot say.

The idea is already scattered across this book. Bounds that relax parallel trends appear in Section \@ref(sec-partial-identification-did), bounds that allow an instrument to enter the outcome equation appear in Section \@ref(sec-plausibly-exogenous), and trimming bounds for selected samples appear in the experiments chapter. This section collects the common logic in one place.

### From a Point to a Set

Write the target parameter as something the data reveal plus something they do not,

$$
\theta = \mu + \delta,
$$

where $\mu$ is identified (a population mean, a regression coefficient, a difference in means) and $\delta$ is the part that depends on unobservables (the outcome that treated units would have had without treatment, the bias from an omitted confounder, the post-treatment deviation from parallel trends). Point identification sets $\delta$ to a known value, almost always zero. Partial identification only restricts it to a set $\mathcal{D}$ that the analyst is willing to defend, and the identified set for $\theta$ is

$$
\Theta_I = \{\mu + \delta : \delta \in \mathcal{D}\}.
$$

If $\mathcal{D} = \{0\}$, $\Theta_I = \{\mu\}$. If $\mathcal{D} = [0, 3]$, then $\Theta_I = [\mu, \mu + 3]$. Every assumption added shrinks $\mathcal{D}$, and so shrinks $\Theta_I$. The analyst's job is to choose the assumptions on credibility, not on whether they deliver a point.

### Worst-Case Bounds

The starting point is to assume nothing about the unobservables beyond the range of the outcome [@manski1989anatomy]. With a binary treatment $D$, an outcome bounded in $[y_L, y_U]$, $p = P(D = 1)$, and $m_d = E[Y \mid D = d]$, the mean potential outcome under treatment splits into an observed piece and an unobserved one,

$$
E[Y(1)] = m_1 \, p + E[Y(1) \mid D = 0] \, (1 - p).
$$

The data say nothing about $E[Y(1) \mid D = 0]$, the treated outcome of the untreated, except that it lies in $[y_L, y_U]$. Doing the same for $E[Y(0)]$ and subtracting gives the worst-case bounds on the average treatment effect,

$$
\begin{aligned}
\mathrm{ATE} \in \Big[\,& m_1 p + y_L (1-p) - m_0 (1-p) - y_U\, p, \\
& m_1 p + y_U (1-p) - m_0 (1-p) - y_L\, p \,\Big].
\end{aligned}
$$

The width of this interval is always $y_U - y_L$, whatever the data look like. For a binary outcome it is exactly 1, and the interval always contains zero. The worst-case bounds therefore never sign an effect on their own. Their role is to show what the data alone deliver, so that the contribution of each later assumption is visible.

### Adding Assumptions One at a Time

Two assumptions that applied researchers often find credible tighten the worst-case bounds in opposite directions.

-   *Monotone treatment response* (MTR) says that treatment never hurts anyone: $Y_i(1) \ge Y_i(0)$ for every unit [@manski1997monotone]. It raises the lower bound on the ATE to zero and leaves the upper bound unchanged.
-   *Monotone treatment selection* (MTS) says that units who select into treatment would have done at least as well under either treatment as those who do not: $E[Y(d) \mid D = 1] \ge E[Y(d) \mid D = 0]$ for $d \in \{0, 1\}$ [@manskipepper2000monotone]. This is positive selection, the usual story of ability bias. It lowers the upper bound to the naive difference $m_1 - m_0$, which under positive selection can only overstate the effect.

Together they give $\mathrm{ATE} \in [0, m_1 - m_0]$. Neither assumption is testable, but each is far weaker than the exogeneity assumption $E[Y(d) \mid D = 1] = E[Y(d) \mid D = 0]$, which collapses the set to the point $m_1 - m_0$. A monotone instrumental variable, which only requires mean potential outcomes to move weakly in one direction with an observed variable, tightens the bounds further [@manskipepper2000monotone].

The simulation below makes the ladder concrete. Each unit has an unobserved ability $U$ that raises both the chance of treatment and the outcome, so selection is positive, and the treatment raises every unit's latent outcome index, so MTR holds.


``` r
set.seed(42)
n <- 5000

U  <- rnorm(n)                                # unobserved ability
e  <- rnorm(n)
D  <- as.integer(U + rnorm(n) > 0)            # positive selection on U
Y0 <- as.integer(U + e > 0.5)                 # potential outcomes share U and e,
Y1 <- as.integer(0.4 + U + e > 0.5)           # so Y1 >= Y0 for every unit
Y  <- ifelse(D == 1, Y1, Y0)

true_ate <- mean(Y1 - Y0)

# Bounds on the ATE for an outcome in [yL, yU] under four sets of assumptions
manski_bounds <- function(y, d, yL = 0, yU = 1) {
  p  <- mean(d)
  m1 <- mean(y[d == 1])
  m0 <- mean(y[d == 0])
  naive <- m1 - m0
  wc_lo <- m1 * p + yL * (1 - p) - (m0 * (1 - p) + yU * p)
  wc_hi <- m1 * p + yU * (1 - p) - (m0 * (1 - p) + yL * p)
  rbind(
    "No assumptions" = c(wc_lo, wc_hi),
    "MTR"            = c(0,     wc_hi),
    "MTS"            = c(wc_lo, naive),
    "MTR + MTS"      = c(0,     naive),
    "Exogeneity"     = c(naive, naive)
  )
}

bounds <- manski_bounds(Y, D)
colnames(bounds) <- c("lower", "upper")
round(cbind(bounds, width = bounds[, "upper"] - bounds[, "lower"]), 3)
#>                 lower upper width
#> No assumptions -0.285 0.715 1.000
#> MTR             0.000 0.715 0.715
#> MTS            -0.285 0.430 0.715
#> MTR + MTS       0.000 0.430 0.430
#> Exogeneity      0.430 0.430 0.000
```

The true ATE is 0.108. The worst-case interval has width exactly 1, as the formula promises. MTR alone removes every negative value, MTS alone removes every value above the naive difference, and together they bound the effect between zero and 0.43, an interval that contains the truth. The exogeneity row is the point estimate that ignores selection, and it sits at the top of that interval, overstating the effect.

#### Inference on a Bounded Parameter

The bounds above are estimates, so they need confidence statements. Two different objects can be covered. A confidence region for the identified set must contain the whole interval with 95% probability, which a union of one-sided intervals at each endpoint delivers. A confidence interval for the parameter $\theta$ itself only needs to contain the single true value, which lies somewhere inside the set. Because $\theta$ cannot be near both endpoints at once, each endpoint needs only one-sided coverage once the interval is wide relative to sampling noise. @imbens2004confidence show that the interval

$$
\Big[\, \hat\theta_L - c\, \hat\sigma_L, \;\; \hat\theta_U + c\, \hat\sigma_U \,\Big],
\qquad
\Phi\!\left(c + \frac{\hat\theta_U - \hat\theta_L}{\max(\hat\sigma_L, \hat\sigma_U)}\right) - \Phi(-c) = 1 - \alpha,
$$

covers $\theta$ with probability $1 - \alpha$. The critical value $c$ moves from $1.96$ when the set is a point to $1.645$ when it is wide. Their interval can undercover when the true set is close to a point, and @stoye2009more gives a version that stays valid uniformly in the width of the set.


``` r
# Bootstrap standard errors for each endpoint
B <- 500
boot <- replicate(B, {
  i <- sample.int(n, n, replace = TRUE)
  as.vector(manski_bounds(Y[i], D[i]))
})
se <- matrix(apply(boot, 1, sd), ncol = 2)

# Imbens-Manski critical value for a parameter in [lo, hi]
im_crit <- function(width, sd_max, alpha = 0.05) {
  if (sd_max == 0) return(qnorm(1 - alpha / 2))
  uniroot(function(c) pnorm(c + width / sd_max) - pnorm(-c) - (1 - alpha),
          interval = c(0, 5))$root
}

im <- t(sapply(seq_len(nrow(bounds)), function(k) {
  lo <- bounds[k, 1]; hi <- bounds[k, 2]
  c_im <- im_crit(hi - lo, max(se[k, ]))
  c(c_im, lo - c_im * se[k, 1], hi + c_im * se[k, 2])
}))
dimnames(im) <- list(rownames(bounds), c("crit", "ci_lower", "ci_upper"))
round(im, 3)
#>                 crit ci_lower ci_upper
#> No assumptions 1.645   -0.296    0.725
#> MTR            1.645    0.000    0.725
#> MTS            1.645   -0.296    0.451
#> MTR + MTS      1.645    0.000    0.451
#> Exogeneity     1.960    0.406    0.454
```

For the wide sets the critical value is essentially $1.645$, and for the exogeneity row, which is a point, it returns to $1.96$. Reporting the estimated set together with this interval separates the two sources of uncertainty: the width of the set is ignorance that more data cannot remove, and the extra margin of the confidence interval is sampling noise that more data would.


``` r
library(ggplot2)

ladder <- data.frame(
  assumption = factor(rownames(bounds), levels = rev(rownames(bounds))),
  lower = bounds[, 1], upper = bounds[, 2],
  ci_lower = im[, "ci_lower"], ci_upper = im[, "ci_upper"]
)

ggplot(ladder, aes(y = assumption)) +
  geom_vline(xintercept = 0, colour = "grey70") +
  geom_vline(xintercept = true_ate, linetype = "dashed") +
  geom_errorbar(aes(xmin = ci_lower, xmax = ci_upper), width = 0.25,
                orientation = "y") +
  geom_linerange(aes(xmin = lower, xmax = upper), linewidth = 4,
                 colour = "#1f4e79") +
  geom_point(aes(x = upper), data = subset(ladder, lower == upper),
             size = 3, colour = "#1f4e79") +
  annotate("text", x = true_ate, y = 5.45, label = "true ATE",
           hjust = -0.1, size = 3.5) +
  labs(x = "Average treatment effect", y = NULL) +
  theme_minimal(base_size = 12)
```

<div class="figure" style="text-align: center">
<img src="42-sensitivity-robustness_files/figure-html/partial-id-ladder-1.png" alt="Horizontal interval chart with five rows. The no-assumption interval runs from about minus 0.3 to 0.7, a width of exactly 1. Monotone treatment response keeps the upper end and moves the lower end to zero. Monotone treatment selection keeps the lower end and moves the upper end down to the naive difference in means. Combining both leaves an interval from zero to the naive difference, which contains the dashed true-effect line. Exogeneity is a single point at the naive difference, to the right of the true effect." width="90%" />
<p class="caption">(\#fig:partial-id-ladder)Identified sets for the average treatment effect under successively stronger assumptions. Thick bars are the estimated bounds, thin bars the Imbens-Manski 95 percent confidence intervals, and the dashed line the true effect.</p>
</div>

### Bounded Confounding Is Partial Identification

The sensitivity tools earlier in the chapter are partial identification in a different parameterization. The Cinelli-Hazlett framework of Section \@ref(sec-robustness-value) writes the omitted variable bias of an OLS coefficient as a function of two partial $R^2$ values. Stating that an omitted confounder is no stronger than a benchmark covariate restricts those two values, which bounds the bias $|\delta| \le b$ and yields the identified set $[\hat\beta - b, \hat\beta + b]$ [@cinelli2020making]. Adding a sign restriction, that confounding pushes the estimate up, halves the set to $[\hat\beta - b, \hat\beta]$. Oster's $\delta$ and its breakdown points [@masten2022effect] play the same role under a different restriction, the Conley bounds for instruments in Section \@ref(sec-plausibly-exogenous) restrict the direct effect of the instrument [@conley2012plausibly], and the HonestDiD bounds restrict post-treatment violations of parallel trends relative to pre-treatment ones [@rambachan2023more].

What changes is the reporting stance. A sensitivity analysis is usually presented as a defense of a point estimate. Partial identification presents the set as the result, and the point estimate as the special case that requires the extra assumption $\delta = 0$.

### Precise and Wrong Versus Imprecise and Right

The case for partial identification is sharpest when a point-identifying assumption is almost, but not exactly, true. Consider an instrument that is strong but slightly invalid. Its bias, $\operatorname{Cov}(Z, \varepsilon) / \operatorname{Cov}(Z, X)$, does not shrink with the sample size, while its standard error does. As $n$ grows the confidence interval tightens around the wrong value, and coverage of the true effect falls toward zero. The same logic makes weak-instrument bias immune to sample size, as noted in Chapter \@ref(sec-instrumental-variables).

The simulation below sets up such a case. The true effect of $X$ on $Y$ is 1. Six confounders, $A$ through $F$, raise both; only $A$, $B$, and $C$ are observed. An instrument $Z$ has a strong first stage but is mildly correlated with the unobserved $F$. Each replication estimates the effect two ways, with $A$, $B$, and $C$ as controls in both:

1.  Two-stage least squares with $Z$ as the instrument.
2.  OLS, followed by the Cinelli-Hazlett bounds under the assumption that the omitted confounders together are no stronger than $A$, $B$, and $C$ together. The reported interval runs from the lower confidence limit of the downward-adjusted estimate to the upper limit of the upward-adjusted one.

By construction the benchmark assumption holds in this design, since the omitted confounders enter with smaller coefficients than the observed ones and are independent of them.


``` r
library(sensemakr)
library(fixest)

sim_once <- function(n) {
  A <- rnorm(n); B <- rnorm(n); C <- rnorm(n)   # observed confounders
  D <- rnorm(n); E <- rnorm(n); F <- rnorm(n)   # unobserved confounders
  Z <- 0.15 * F + rnorm(n)                      # strong but slightly invalid
  X <- Z + 0.5 * (A + B + C) + 0.4 * (D + E + F) + rnorm(n)
  Y <- 1 * X + 0.5 * (A + B + C) + 0.4 * (D + E + F) + rnorm(n)
  dat <- data.frame(Y, X, Z, A, B, C)

  iv    <- feols(Y ~ A + B + C | X ~ Z, data = dat)
  iv_ci <- confint(iv)["fit_X", ]

  ols   <- lm(Y ~ X + A + B + C, data = dat)
  bench <- list(ABC = c("A", "B", "C"))
  down  <- ovb_bounds(ols, treatment = "X", benchmark_covariates = bench,
                      kd = 1, ky = 1, reduce = TRUE)
  up    <- ovb_bounds(ols, treatment = "X", benchmark_covariates = bench,
                      kd = 1, ky = 1, reduce = FALSE)

  c(n = n,
    iv_lo = iv_ci[[1]], iv_hi = iv_ci[[2]],
    ols = unname(coef(ols)["X"]),
    set_lo = down$adjusted_estimate, set_hi = up$adjusted_estimate,
    pi_lo = down$adjusted_lower_CI, pi_hi = up$adjusted_upper_CI)
}

set.seed(2026)
sims <- do.call(rbind, lapply(c(500, 2000, 8000), function(n)
  as.data.frame(t(replicate(200, sim_once(n))))))

coverage <- do.call(rbind, lapply(split(sims, sims$n), function(s) data.frame(
  n          = s$n[1],
  iv_covers  = mean(s$iv_lo <= 1 & s$iv_hi >= 1),
  iv_width   = mean(s$iv_hi - s$iv_lo),
  pid_covers = mean(s$pi_lo <= 1 & s$pi_hi >= 1),
  pid_width  = mean(s$pi_hi - s$pi_lo),
  set_width  = mean(s$set_hi - s$set_lo)
)))
rownames(coverage) <- NULL
round(coverage, 3)
#>      n iv_covers iv_width pid_covers pid_width set_width
#> 1  500      0.82    0.198      0.995     0.765     0.661
#> 2 2000      0.41    0.099      1.000     0.703     0.650
#> 3 8000      0.00    0.049      1.000     0.664     0.637
```



The instrumental-variable interval is the narrow one, and it is wrong more often as the sample grows: its coverage of the true effect falls from 0.82 at $n = 500$ to 0 at $n = 8000$, as the interval tightens around a value slightly above 1. The bounded-confounding interval covers the truth in at least 0.995 of replications at every sample size. The price is width. The identified set alone is about 0.64 wide at $n = 8000$, and that part does not shrink with more data, because it reflects what the assumption leaves unknown rather than sampling noise.

Three cautions keep this comparison honest.

-   The simulation is built so that the benchmark assumption is true. In real data, the claim that omitted confounders are no stronger than the observed ones is exactly as unverifiable as the exclusion restriction it replaces. It is weaker, which is the point, but it is still an assumption, and @cinelli2020making stress that benchmarks calibrate judgment rather than test it.
-   Coverage that comes from width is not accuracy. An interval that covers the truth because it also covers values twice as large has told the reader less, and that should be said plainly rather than presented as a win.
-   The fair comparison for an imperfect instrument is not OLS with bounds but the instrument with bounds. The Conley union-of-intervals approach in Section \@ref(sec-plausibly-exogenous) and the one-sided bounds of @nevo2012identification keep the instrument's strength while admitting its imperfection, and they will usually beat both estimators above.

### When Bounds Are Worth Reporting

Partial identification is underused partly for good reasons. Worst-case bounds are rarely informative, readers and decision makers want a number, and a set that contains zero can look like a null result even when the data are informative about magnitude. Some practices make bounds more useful:

1.  *State the assumptions in substantive terms before estimating.* "Treatment does not lower anyone's earnings" or "no omitted confounder explains more variation than parental education" can be argued about. A restriction chosen after seeing which one excludes zero cannot.
2.  *Show the ladder.* Report the set under each assumption, from none to point identification, as in Figure \@ref(fig:partial-id-ladder). Readers who reject one rung can stop at the one below.
3.  *Report the breakdown point.* The weakest restriction under which the set excludes zero (the robustness value, the critical $\bar{M}$ in HonestDiD, the largest $\gamma$ in the Conley analysis) is a single number that summarizes the whole ladder.
4.  *Separate identification from inference.* Report the estimated set and a confidence interval for the parameter [@imbens2004confidence; @stoye2009more], so readers can see which part of the uncertainty more data would remove.
5.  *Keep the point estimate.* It remains the right summary under the stronger assumption. Partial identification adds what follows from weaker ones; it does not replace the point estimate.

## Advanced Topics in Sensitivity Analysis

### Sensitivity to Outliers and Influential Observations

Outliers can drive results, so it's important to assess robustness to their inclusion:


``` r
# Identify influential observations
model = lm(mpg ~ wt + hp + qsec, data = mtcars)

# Calculate influence measures
influence_measures = influence.measures(model)

# Cook's Distance
cooks_d = cooks.distance(model)
influential = cooks_d > 4 / nrow(mtcars)  # Common threshold

# DFBETAS (change in coefficient when observation removed)
dfbetas_vals = dfbetas(model)

# Compare models with/without influential observations
model_full = lm(mpg ~ wt + hp + qsec, data = mtcars)
model_no_influential = lm(
  mpg ~ wt + hp + qsec,
  data = mtcars[!influential, ]
)

# Compare coefficients
compare_df = data.frame(
  Variable = names(coef(model_full)),
  Full_Sample = coef(model_full),
  Excl_Influential = c(
    coef(model_no_influential),
    rep(NA, length(coef(model_full)) - length(coef(model_no_influential)))
  )
)

# Winsorization approach
library(DescTools)
mtcars_winsor = mtcars
mtcars_winsor$wt = DescTools::Winsorize(mtcars$wt, val = c(0.01, 0.99))
mtcars_winsor$hp = DescTools::Winsorize(mtcars$hp, val = c(0.01, 0.99))

model_winsor = lm(mpg ~ wt + hp + qsec, data = mtcars_winsor)

# Compare original vs. winsorized
```

Winsorization of the kind shown above is the default treatment of outliers in much of archival accounting and finance research, and it is worth being clear about what it does and does not buy. @gassen2026estimation take up estimation precision rather than bias. Their starting observation is that ordinary least squares becomes imprecise when the distributional assumptions about the regression errors are not strictly met, and that this situation arises constantly in applied work because dependent variables in archival settings have heavy tails. The consequence is not a biased coefficient but a noisy one, which shows up as more variable point estimates, larger standard errors, wider confidence intervals, and tests with less power to detect effects that are genuinely there.

Using both simulated data and replications of published studies, they show that robust regression estimation increases precision, improves test power, and tightens confidence intervals relative to the conventional approach. The contrast with winsorization is in how each handles an extreme observation: winsorization truncates the data at fixed percentiles chosen in advance, while a robust estimator downweights observations continuously according to how far they sit from the fitted relationship. The gain is worth attention because it is obtained without weakening the identification argument, since the design is unchanged and only the estimator differs. The practical obstacle had been computational, in that robust regression routines could not accommodate the high-dimensional fixed effects that panel work requires. The authors supply an R package, `ferols`, that combines Huber M-estimation with high-dimensional fixed effects, together with guidance on pairing robust estimators with clustered standard errors, which connects this material to Chapter \@ref(sec-clustered-inference).

The point most worth carrying away concerns the weights themselves. Observations that a robust estimator downweights are not a random subset of the sample, and the authors argue that inspecting the pattern in the weights is informative rather than merely mechanical, since it can reveal heterogeneity in a treatment effect or in the relation being estimated. This reframes outlier handling. Instead of a nuisance step performed before the real analysis begins, it becomes a source of evidence about where the estimated relationship does and does not hold.

The caution to carry forward is that robustness of this kind is a statement about the estimator, not about the design. A precise estimate of a poorly identified parameter is still a poorly identified parameter, and reporting both the OLS and the robust fit remains the honest practice, since a large divergence between them is itself diagnostic information about how much a handful of observations is driving the result.

### Sensitivity to Measurement Error

If key variables are measured with error, results may be biased:


``` r
# Simulate measurement error
# This helps understand potential attenuation bias

library(simex)

# SIMEX (Simulation-Extrapolation) for measurement error correction
# Assumes classical measurement error in covariates

# Fit model with x = TRUE
naive_model <- lm(mpg ~ wt + hp, data = mtcars, x = TRUE)

# Apply SIMEX
# lambda is the factor by which measurement error variance increases
set.seed(123)  # SIMEX adds simulated error, so fix the draws
simex_model <- simex(
  naive_model,
  SIMEXvariable = "wt",  # Variable with measurement error
  measurement.error = 0.1,  # Assumed ME variance (proportion of var)
  lambda = seq(0.1, 2, 0.1),  # Extrapolation sequence
  B = 100  # Number of simulations
)

# View results
summary(simex_model)
#> Call:
#> simex(model = naive_model, SIMEXvariable = "wt", measurement.error = 0.1, 
#>     lambda = seq(0.1, 2, 0.1), B = 100)
#> 
#> Naive model: 
#> lm(formula = mpg ~ wt + hp, data = mtcars, x = TRUE)
#> 
#> Simex variable :
#>                      wt
#> Measurement error : 0.1
#> 
#> 
#> Number of iterations:  100 
#> 
#> Residuals: 
#>      Min.   1st Qu.    Median      Mean   3rd Qu.      Max. 
#> -3.939070 -1.603116 -0.203793 -0.008165  1.072713  5.831139 
#> 
#> Coefficients: 
#> 
#> Asymptotic variance: 
#>              Estimate Std. Error t value Pr(>|t|)    
#> (Intercept) 37.304577   1.971354  18.923  < 2e-16 ***
#> wt          -3.936499   0.644202  -6.111 1.18e-06 ***
#> hp          -0.030958   0.006776  -4.569 8.39e-05 ***
#> ---
#> Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
#> 
#> Jackknife variance: 
#>              Estimate Std. Error t value Pr(>|t|)    
#> (Intercept) 37.304577   1.584032  23.550  < 2e-16 ***
#> wt          -3.936499   0.630000  -6.248 8.08e-07 ***
#> hp          -0.030958   0.009031  -3.428  0.00184 ** 
#> ---
#> Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1

# Compare naive vs corrected coefficients
data.frame(
  Coefficient = names(coef(naive_model)),
  Naive = coef(naive_model),
  SIMEX_Corrected = coef(simex_model)
)
#>             Coefficient       Naive SIMEX_Corrected
#> (Intercept) (Intercept) 37.22727012     37.30457746
#> wt                   wt -3.87783074     -3.93649868
#> hp                   hp -0.03177295     -0.03095756

# SIMEX extrapolates back to zero ME, giving corrected estimate
```

Figure \@ref(fig:robustness-simex) plots SIMEX extrapolation.


``` r
# Plot SIMEX extrapolation, with readable names for the coefficients
par(mfrow = c(1, 3))
plot(simex_model,
     ylab = c("Intercept", "Weight (wt)", "Horsepower (hp)"))
```

<div class="figure" style="text-align: center">
<img src="42-sensitivity-robustness_files/figure-html/robustness-simex-1.png" alt="Three panels of SIMEX extrapolation for the intercept, weight, and horsepower coefficients, each against 1 plus lambda from 0 to 3. Filled points are estimates at added error levels, a solid curve is fitted through them, and a dashed extension ends at an open circle at 0, the corrected value: about 37.30, minus 3.94, and minus 0.0310." width="90%" />
<p class="caption">(\#fig:robustness-simex)SIMEX extrapolation plots for measurement-error correction.</p>
</div>

``` r
par(mfrow = c(1, 1))
```

## Reporting Sensitivity Analysis Results

### Best Practices for Presentation

When presenting sensitivity analyses in your paper:

1.  Main Text: Present your primary specification and 1-2 key robustness checks that directly address the most plausible threats to identification

2.  Tables: Create comprehensive tables showing:

    -   Coefficient estimates across specifications
    -   Standard errors (in parentheses)
    -   $R^2$ and other fit statistics
    -   Number of observations
    -   Clear column headers describing each specification

3.  Figures: Use specification curves for visual impact when you have many specifications

4.  Appendix: Place exhaustive robustness checks in appendices with clear organization
