# Directed Acyclic Graphs {#sec-directed-acyclic-graphs}

::: {.chapter-abstract}
**Abstract.** A directed acyclic graph turns assumptions about a data generating process into an object that can be reasoned about formally. This chapter develops the graphical vocabulary needed to decide what to adjust for and what to leave alone. It introduces chains, forks, and colliders as the three elementary structures, defines d-separation, and derives the back-door and front-door criteria that license identification from observational data. A worked example compares competing adjustment sets for one graph and shows that valid sets are not interchangeable once finite-sample precision is considered. The chapter then works through the cases where graphical intuition most often fails: M-bias, where adjusting for a pre-treatment variable opens a path rather than closing one, then Berkson's paradox and selection on a collider, and finally conditioning on a collider's descendant. A front-door application to smoking, tar, and cancer illustrates identification without exposure ignorability. Causal discovery, structure learning, and a workflow for moving from a drawn graph to an estimation strategy close the chapter.

**Keywords:** Directed acyclic graphs, D-separation, Back-door criterion, Front-door criterion, Collider bias, Causal discovery
:::

The two preceding chapters named a series of failures and paired each with a
remedy. The difficulty with proceeding that way is that the same variable can be
a confounder in one study and a collider in another, so no rule stated in terms
of variables can be right in general. What is needed is a way of writing down
the structure a study assumes, from which the correct adjustment follows.
Directed acyclic graphs are that notation.

Directed acyclic graphs (DAGs) provide a formal and visual framework for representing assumptions about causal structures. In modern data analysis, they are essential tools for understanding, identifying, and validating causal effects [@Pearl_2018; @pearl2014graphical].

A DAG is a graph composed of nodes (representing variables) and directed edges (arrows) showing the direction of causality. *Acyclic* means that the graph contains no feedback loops, so one cannot return to the same node by following the direction of the arrows. The arrows encode *structural* assumptions: an arrow from $X$ to $Y$ states that, holding all other parents of $Y$ fixed, intervening on $X$ can change $Y$.

DAGs sit at the center of the design choices made elsewhere in the book. The selection-on-observables strategies (Section \@ref(sec-selection-on-observables)) presume that a finite set of measured covariates closes every back-door path, while the selection-on-unobservables tools (Section \@ref(sec-selection-on-unobservables)) acknowledge that no such set exists and seek leverage from instruments, panels, or natural experiments. The conditional-ignorability assumption (Section \@ref(sec-conditional-ignorability-assumption)) and the overlap requirement (Section \@ref(sec-overlap-positivity-assumption)) both have transparent graphical readings on a DAG, as do violations of [SUTVA](#sec-sutva) when interference adds new edges between units. The chapter therefore complements the [quasi-experimental](#sec-quasi-experimental) toolkit by giving analysts a language for stating which design assumptions are credible before any estimator is chosen.

Understanding DAGs helps analysts reason about:

-   Which variables to control for in a regression model.
-   How to avoid collider bias and confounding.
-   What types of data are needed to estimate causal effects.
-   Where causal identification fails due to unobserved variables.

These R packages facilitate DAG creation, visualization, and causal analysis:

-   `dagitty`: Powerful syntax for defining DAGs, checking d-separation, and performing adjustment-set analysis.
-   `ggdag`: A `ggplot2`-based visualization tool for DAGs, compatible with `dagitty`, providing publication-ready DAGs.
-   `dagR`: Focuses on applied epidemiological use of DAGs, particularly for teaching.
-   `r-causal`: Developed by the [Center for Causal Discovery](https://www.ccd.pitt.edu/data-science/). Offers methods for causal discovery from data (also in Python).

Web tools:

-   Publication-ready DAG editor: [shinyDAG](https://www.gerkelab.com/project/shinydag/), an R-based Shiny app for creating DAGs interactively.
-   Standalone DAG tool: [DAG program](https://hsz.dife.de/dag/) by Sven Knüppel, suited to beginners needing an intuitive graphical interface.


``` r
library(dagitty)
library(ggdag)
library(ggplot2)
```

## Basic notation and graph structures

Directed acyclic graphs are composed of three elementary building blocks: chains, forks, and inverted forks. Every path in any DAG decomposes into a sequence of these primitives, so the rules below generalize to graphs of arbitrary size.

### Mediators (chains)

$$
X \to Z \to Y
$$

-   Variable $Z$ mediates the effect of $X$ on $Y$.
-   Conditioning on $Z$ blocks the *indirect* effect of $X$ on $Y$ that flows through $Z$.
-   Marketing example: an email promotion ($X$) raises customer interest ($Z$), which raises purchase probability ($Y$). Controlling for interest removes the indirect path and isolates any remaining direct impact of the email.

The practical lesson is that conditioning on a mediator is neither right nor
wrong in itself, it simply changes the estimand. Leaving $Z$ alone estimates
the total effect of the promotion, which is what a manager deciding whether to
send it needs. Conditioning on $Z$ estimates the direct effect, which is what a
researcher asking whether the promotion works through any channel other than
interest needs. The error to avoid is not conditioning on a mediator but doing
so without noticing, and then describing the resulting number as the effect of
the promotion.

### Common causes (forks)

$$
X \leftarrow Z \to Y
$$

-   $Z$ is a *confounder* and induces a non-causal association between $X$ and $Y$.
-   To estimate the causal effect of $X$ on $Y$, the path through $Z$ must be blocked, typically by conditioning on $Z$.
-   Finance example: a macroeconomic indicator ($Z$) shifts both investment decisions ($X$) and market returns ($Y$).

> If $Z$ is left uncontrolled, $X$ and $Y$ will appear correlated through their shared cause rather than through any causal link.

### Common effects (colliders)

$$
X \to Z \leftarrow Y
$$

-   $Z$ is a *collider* on the path $X \to Z \leftarrow Y$. The path is blocked by default.
-   Conditioning on $Z$, or on any descendant of $Z$, *opens* the path and induces a spurious association between $X$ and $Y$.
-   HR analytics example: education ($X$) and experience ($Y$) are independent in the applicant pool but both raise the probability of being hired ($Z$). Among hires only, education and experience become negatively associated even though no causal link exists.

Colliders reverse the intuition built up from the previous two structures, and
that reversal is the single most common source of error in applied adjustment
decisions. For chains and forks, conditioning removes association. For
colliders, conditioning creates it. The mechanism in the hiring example is easy
to state: once it is known that a candidate was hired, learning that they have
little experience implies they must have compensated somewhere, so their
education is probably high. The negative association is manufactured entirely
by the act of looking only at hires, and it will appear in any analysis run on
an already-selected sample. Because selection into a dataset is itself a
collider in this sense, the danger is not limited to variables the analyst
deliberately controls for. It extends to every restriction that determined who
is in the data at all, which is the theme taken up in Section
\@ref(sec-berkson-selection).

### Other key concepts

-   **Descendants.** A descendant of a node $V$ is any variable reachable by following arrows out of $V$. Conditioning on a descendant of a *collider* is almost as bad as conditioning on the collider itself: it partially opens the same non-causal path, because the descendant carries information about the collider. Conditioning on a descendant of a *confounder*, by contrast, can serve as a proxy adjustment, though usually with residual bias.
-   **d-separation.** A graphical criterion for conditional independence. A path is *blocked* by a conditioning set $\mathbf{S}$ when (i) it contains a chain or fork whose middle node is in $\mathbf{S}$, or (ii) it contains a collider such that neither the collider nor any of its descendants is in $\mathbf{S}$. Two nodes $X$ and $Y$ are *d-separated given* $\mathbf{S}$ when every path between them is blocked, which implies $X \perp\!\!\!\perp Y \mid \mathbf{S}$ in any distribution compatible with the graph.

## Identification: back-door and front-door criteria

Knowing how chains, forks, and colliders behave is half the battle. The other half is turning that knowledge into a recipe that picks out the *right* set of variables to condition on. Pearl's two classical criteria do exactly that. The back-door criterion handles the common case in which all confounders are observable. The front-door criterion rescues identification when they are not, provided a fully mediated pathway is observed instead.

To validly estimate the causal effect of $X$ on $Y$ in a DAG, we need a set $\mathbf{S}$ of measured variables that satisfies one of two classical identification criteria.

### The back-door criterion

A set $\mathbf{S}$ satisfies the **back-door criterion** relative to $(X, Y)$ when:

1.  no node in $\mathbf{S}$ is a descendant of $X$, and
2.  $\mathbf{S}$ blocks every path between $X$ and $Y$ that begins with an arrow into $X$ ("back-door paths").

When such an $\mathbf{S}$ exists,
$$
P(Y \mid \operatorname{do}(X = x)) = \sum_{s} P(Y \mid X = x, \mathbf{S} = s)\, P(\mathbf{S} = s),
$$
the familiar covariate-adjustment formula. The back-door criterion is the workhorse behind regression adjustment, propensity-score methods, and the [matching methods](#sec-matching-methods) developed for observational data. It is also the graphical counterpart of the [omitted-variable bias](#sec-omitted-variable-bias) (Section \@ref(sec-omitted-variable-bias)) intuition: an unblocked back-door path is exactly what a missing regressor produces in linear models [@Pearl_2018].

### The front-door criterion

When every back-door adjustment set contains an *unmeasured* variable, back-door adjustment fails. This is the graphical face of [endogeneity](#sec-endogeneity) (Section \@ref(sec-endogeneity)): the regression of $Y$ on $X$ with the available controls is no longer interpretable as a structural effect. The **front-door criterion** offers a second route to identification through a fully mediated pathway. Suppose all of the effect of $X$ on $Y$ flows through an observed mediator $M$, and there is no unblocked back-door path from $X$ to $M$ or from $M$ to $Y$ (other than through $X$). Then
$$
P(Y \mid \operatorname{do}(X)) = \sum_m P(M = m \mid X) \sum_{x'} P(Y \mid M = m, X = x')\, P(X = x'),
$$
which is identifiable from observed data even when $X$ and $Y$ share an unmeasured confounder. The canonical illustration is given in Section \@ref(sec-frontdoor) below. When neither criterion applies, analysts often turn to the [instrumental-variables](#sec-instrumental-variables) machinery, which exploits an exogenous source of variation in $X$ rather than attempting to block the back-door path.

## Choosing among competing adjustment sets {#sec-adjustment-sets-worked-example}

The back-door criterion typically admits more than one valid adjustment set, and `dagitty::adjustmentSets()` returns the *minimal* ones, that is, the sets from which no variable can be removed without reopening a back-door path. The following worked example shows how the function picks among competing minimal sets in a DAG with several back-door paths, a mediator, and a collider, and how the analyst chooses between the candidates that the function reports.

Consider the DAG in Figure \@ref(fig:dag-multiple-paths). The exposure $X$ has several common causes with the outcome $Y$: $V$ and $W$ each enter $X$ and $Y$ directly, while $U$ enters $X$ and reaches $Y$ only through an intermediate variable $Z$. In addition, $X$ acts on $Y$ both directly and through a mediator $M$, and the variable $K$ is a common effect (collider) of $X$ and $Y$, perhaps a downstream record-keeping flag generated after both treatment and outcome are realised.


``` r
multipath <- dagitty("dag {
  U -> X
  U -> Z
  Z -> Y
  V -> X
  V -> Y
  W -> X
  W -> Y
  X -> M
  M -> Y
  X -> Y
  X -> K
  Y -> K
}")

# M sits below the X to Y line so the direct arrow stays visible.
coordinates(multipath) <- list(
  x = c(U = 0, Z = 4, V = 1.5, W = 2.5, X = 1, M = 2, Y = 3, K = 2),
  y = c(U = 3, Z = 3, V = 2.2, W = 2.2, X = 1, M = 0.2, Y = 1, K = -0.8)
)

ggdag(multipath) + theme_dag()
```

<div class="figure" style="text-align: center">
<img src="38-dag_files/figure-html/dag-multiple-paths-1.png" alt="Directed acyclic graph with eight nodes. U points to X and to Z, and Z points to Y. V and W each point to both X and Y. A straight arrow runs from X to Y, while M sits below it on a separate route from X to Y. X and Y both point to K at the bottom." width="90%" />
<p class="caption">(\#fig:dag-multiple-paths)A DAG with several back-door paths from X to Y, a mediator M, and a downstream collider K. The variables U, V, W, and Z together generate three distinct back-door paths and two competing minimal adjustment sets.</p>
</div>

The three back-door paths are:

1.  $X \leftarrow U \to Z \to Y$, which a chain through $Z$ closes either by conditioning on $U$ or on $Z$.
2.  $X \leftarrow V \to Y$, blocked only by conditioning on $V$.
3.  $X \leftarrow W \to Y$, blocked only by conditioning on $W$.

The forward paths $X \to Y$ and $X \to M \to Y$ carry the causal effect we want to estimate, and the path $X \to K \leftarrow Y$ is blocked by default because $K$ is a collider. We now ask `dagitty` for the minimal back-door adjustment sets and, separately, for *all* admissible sets:


``` r
adjustmentSets(multipath, exposure = "X", outcome = "Y")
#> { V, W, Z }
#> { U, V, W }
adjustmentSets(multipath, exposure = "X", outcome = "Y", type = "all")
#> { U, V, W }
#> { V, W, Z }
#> { U, V, W, Z }
```

The first call returns the two minimal back-door sets, $\{V, W, U\}$ and $\{V, W, Z\}$. Both close all three back-door paths: each contains $V$ and $W$ to handle paths (2) and (3), and each picks one of the two valid blockers, $U$ or $Z$, for path (1). The second call enumerates every admissible super-set, including $\{V, W, U, Z\}$, which is valid but not minimal because dropping either $U$ or $Z$ would still leave path (1) blocked.

Several non-listed sets would be incorrect, and it is instructive to see why:

-   **Conditioning on the collider $K$** would open the path $X \to K \leftarrow Y$, inducing a spurious association between $X$ and $Y$ that no other adjustment can repair. This is why $K$ never appears in any set returned by `adjustmentSets()`.
-   **Conditioning on the mediator $M$** would block the indirect path $X \to M \to Y$ and so identify a controlled direct effect rather than the total effect $X \to Y$. The function does not return $M$ for the default `effect = "total"`. Requesting `effect = "direct"` would change the answer.
-   **Dropping $V$ or $W$** from either minimal set leaves a back-door path unblocked. For instance, $\{U, W\}$ omits $V$ and so leaves $X \leftarrow V \to Y$ open. `isAdjustmentSet(multipath, c("U", "W"), exposure = "X", outcome = "Y")` returns `FALSE`.

Because both $\{V, W, U\}$ and $\{V, W, Z\}$ identify the same total effect under the assumed DAG, the choice between them is not a question of identification but of statistical and measurement practice. Three considerations typically settle it.

-   **Measurement quality.** If $U$ is a noisy proxy for an underlying latent trait while $Z$ is recorded cleanly, conditioning on $Z$ will block path (1) more reliably, and the reverse holds when $Z$ is the noisier variable. The [measurement-error](#sec-measurement-error) (Section \@ref(sec-measurement-error)) discussion explains why a noisy adjustment variable leaves a residual open path proportional to the noise variance.
-   **Sample-size and overlap considerations.** The set whose joint distribution overlaps better between treated and control units yields more stable [propensity scores](#sec-propensity-scores) and better finite-sample behavior for [matching methods](#sec-matching-methods). When $U$ is high-dimensional or sparsely supported, the lower-dimensional set $\{V, W, Z\}$ may be preferable on overlap grounds even if both are theoretically valid.
-   **Robustness to DAG misspecification.** If the analyst suspects an additional unobserved arrow into $Z$ that the drawn DAG omits, conditioning on $Z$ would itself open a new back-door path and bias the estimate, while conditioning on $U$ would not. Reporting estimates under both minimal sets is a cheap and informative sensitivity check, and large discrepancies are a warning that the DAG is wrong.

The same logic generalizes: when `adjustmentSets()` returns several minimal candidates, the function has done its identification job, and the analyst's remaining decision is an empirical trade-off about which observed surrogate is best measured, best supported, and least vulnerable to plausible departures from the assumed graph.

## Confounders, mediators, and colliders side by side

The three primitive structures look superficially similar but call for opposite analytic decisions: condition on a confounder, leave a collider alone, and condition on a mediator only when total effects are not the target. Figure \@ref(fig:dag-three-roles) places them next to one another.


``` r
fork <- dagitty("dag { X <- Z -> Y }")
coordinates(fork) <- list(x = c(X = 1, Z = 2, Y = 3), y = c(X = 1, Z = 2, Y = 1))

chain <- dagitty("dag { X -> Z -> Y }")
coordinates(chain) <- list(x = c(X = 1, Z = 2, Y = 3), y = c(X = 1, Z = 1, Y = 1))

collider <- dagitty("dag { X -> Z; Y -> Z }")
coordinates(collider) <- list(x = c(X = 1, Z = 2, Y = 3), y = c(X = 1, Z = 0, Y = 1))

# Pad each panel so the outer nodes are not cut off at its edge.
pad <- expand_plot(expand_x = expansion(c(0.2, 0.2)),
                   expand_y = expansion(c(0.15, 0.15)))
p1 <- ggdag(fork) + theme_dag() + pad + ggtitle("Fork (confounder)")
p2 <- ggdag(chain) + theme_dag() + pad + ggtitle("Chain (mediator)")
p3 <- ggdag(collider) + theme_dag() + pad +
  ggtitle("Inverted fork (collider)")

# Combine into a single figure so the chunk label resolves to one image
# rather than three separate sub-figures.
gridExtra::grid.arrange(p1, p2, p3, ncol = 3)
```

<div class="figure" style="text-align: center">
<img src="38-dag_files/figure-html/dag-three-roles-1.png" alt="Three directed acyclic graphs, each with nodes X, Z, and Y. In the fork, Z points to X and to Y. In the chain, X points to Z and Z points to Y. In the inverted fork, X and Y both point to Z." width="90%" />
<p class="caption">(\#fig:dag-three-roles)Three elementary DAG structures: a confounder (fork), a mediator (chain), and a collider (inverted fork).</p>
</div>

The decision rule is summarized in Table \@ref(tab:dag-roles).

<table class="table" style="margin-left: auto; margin-right: auto;">
<caption>(\#tab:dag-roles)(\#tab:dag-roles)Three roles of a third variable Z and the consequence of conditioning on it.</caption>
 <thead>
  <tr>
   <th style="text-align:left;"> Role </th>
   <th style="text-align:left;"> Structure </th>
   <th style="text-align:left;"> Default state </th>
   <th style="text-align:left;"> Effect of conditioning on Z </th>
  </tr>
 </thead>
<tbody>
  <tr>
   <td style="text-align:left;"> Confounder </td>
   <td style="text-align:left;"> X &lt;- Z -&gt; Y </td>
   <td style="text-align:left;"> Path open </td>
   <td style="text-align:left;"> Closes the back-door path and removes confounding bias. </td>
  </tr>
  <tr>
   <td style="text-align:left;"> Mediator </td>
   <td style="text-align:left;"> X -&gt; Z -&gt; Y </td>
   <td style="text-align:left;"> Path open </td>
   <td style="text-align:left;"> Blocks the indirect effect, isolating the direct effect. </td>
  </tr>
  <tr>
   <td style="text-align:left;"> Collider </td>
   <td style="text-align:left;"> X -&gt; Z &lt;- Y </td>
   <td style="text-align:left;"> Path blocked </td>
   <td style="text-align:left;"> Opens the path and induces a spurious X to Y association. </td>
  </tr>
</tbody>
</table>



Reading Table \@ref(tab:dag-roles) row by row clarifies why a single covariate cannot be classified in isolation: the same variable can be a confounder in one DAG, a mediator in another, and a collider in a third, depending on the surrounding edges. The graphical perspective also underwrites the [mediation analysis](#sec-mediation-analysis-explaining-the-causal-pathway) framework, which decomposes total effects along chain paths, and the [moderation analysis](#sec-moderation-analysis-for-whom-or-under-what-conditions) framework, which examines how effects vary across subgroups defined by additional covariates.

## A confounded mediator example

We now build a small DAG that contains *both* a mediator and a true confounder. The exposure $X$ affects $Y$ through a mediator $Z$, and an unobserved variable $U$ confounds the $X \to Y$ relationship by acting as a common cause of $X$ and $Y$. Figure \@ref(fig:dag-mediator-confounder) shows the structure.


``` r
dag <- dagitty("dag {
  X -> Z -> Y
  X -> Y
  U -> X
  U -> Y
  U [unobserved]
}")

coordinates(dag) <- list(
  x = c(X = 1, Z = 2, Y = 3, U = 2),
  y = c(X = 1, Z = 0, Y = 1, U = 2)
)

ggdag(dag) + theme_dag()
```

<div class="figure" style="text-align: center">
<img src="38-dag_files/figure-html/dag-mediator-confounder-1.png" alt="Directed acyclic graph with four nodes. U points to X and to Y. X points directly to Y, and X also points to Z, which points to Y, so X reaches Y both directly and through Z." width="90%" />
<p class="caption">(\#fig:dag-mediator-confounder)Confounded mediator: X affects Y both directly and through the mediator Z, while U is an unobserved common cause of X and Y.</p>
</div>

This DAG has:

-   A direct causal path $X \to Y$.
-   A mediated causal path $X \to Z \to Y$.
-   A back-door path through an unobserved confounder: $X \leftarrow U \to Y$.

Because $U$ is unobserved, regressing $Y$ on $X$ and $Z$ alone will not identify the total causal effect of $X$ on $Y$. `dagitty` confirms there is no admissible adjustment set built from observed variables:


``` r
adjustmentSets(dag, exposure = "X", outcome = "Y", type = "all")
#> { U }
```

If $U$ were observed, the singleton $\{U\}$ would close the back-door path and identify the total effect of $X$ on $Y$. Conditioning *also* on the mediator $Z$ would instead identify the controlled direct effect of $X$ on $Y$ holding $Z$ fixed, a different estimand whose interpretation is much more delicate [@vanderweele2015explanation]. Inadvertently conditioning on a mediator is one of the canonical examples of [overcontrol bias](#sec-overcontrol-bias) (Section \@ref(sec-overcontrol-bias)), and the good and bad controls checklist in Chapter \@ref(sec-controls) treats this case at length. When $U$ is genuinely unobserved but a clean proxy is available, the [proxy-variable methods](#sec-proxy-variables) become the natural fallback. When $U$ is measured with error, the [measurement-error](#sec-measurement-error) (Section \@ref(sec-measurement-error)) discussion governs how much of the back-door path the noisy proxy actually closes.

## M-bias and pre-treatment variables

A common misconception is that adjusting for any pre-treatment covariate can only reduce bias. The M-bias structure shows this is false. Consider Figure \@ref(fig:dag-mbias): two unobserved variables $U_1$ and $U_2$ each cause an observed pre-treatment variable $Z$, and they also separately cause $X$ and $Y$. The graph contains no confounding of $X$ on $Y$. The only path from $X$ to $Y$ that does not go through $X$'s causal descendants is $X \leftarrow U_1 \to Z \leftarrow U_2 \to Y$, which is blocked at the collider $Z$.


``` r
mbias <- dagitty("dag {
  U1 -> X
  U1 -> Z
  U2 -> Z
  U2 -> Y
  X  -> Y
  U1 [unobserved]
  U2 [unobserved]
}")

coordinates(mbias) <- list(
  x = c(U1 = 1, U2 = 3, Z = 2, X = 1, Y = 3),
  y = c(U1 = 2, U2 = 2, Z = 1.5, X = 1, Y = 1)
)

ggdag(mbias) + theme_dag()
```

<div class="figure" style="text-align: center">
<img src="38-dag_files/figure-html/dag-mbias-1.png" alt="Directed acyclic graph with five nodes. U1 points to X and to Z, U2 points to Z and to Y, and X points to Y. Z therefore has two incoming arrows and none outgoing." width="90%" />
<p class="caption">(\#fig:dag-mbias)M-bias structure: Z is a pre-treatment collider on the path $X \leftarrow U_1 \to Z \leftarrow U_2 \to Y$, so conditioning on Z opens a non-causal path between X and Y.</p>
</div>

If we leave $Z$ alone, no adjustment is needed: the marginal regression of $Y$ on $X$ recovers the causal effect because the only back-door path is already blocked by the collider $Z$. If, however, an analyst routinely "controls for everything pre-treatment" and includes $Z$, conditioning *opens* the path $X \leftarrow U_1 \to Z \leftarrow U_2 \to Y$, and the estimate of $X \to Y$ becomes biased.


``` r
# No conditioning needed: Z is a pre-treatment collider.
adjustmentSets(mbias, exposure = "X", outcome = "Y")
#>  {}

# But if we naively condition on Z, paths reopen.
isAdjustmentSet(mbias, "Z", exposure = "X", outcome = "Y")
#> [1] FALSE
```

A short simulation makes the bias concrete:


``` r
set.seed(42)
n  <- 5000
U1 <- rnorm(n); U2 <- rnorm(n)
X  <- 0.8 * U1 + rnorm(n)
Z  <- 0.8 * U1 + 0.8 * U2 + rnorm(n)
Y  <- 1.0 * X + 0.8 * U2 + rnorm(n)

coef(lm(Y ~ X))["X"]      # close to the true effect (1.0)
#>        X 
#> 1.016547
coef(lm(Y ~ X + Z))["X"]  # biased away from 1.0 because Z is a collider
#>         X 
#> 0.8903033
```

The "control for everything" heuristic fails here. M-bias is the prototypical reason that pre-treatment covariates cannot be adjusted for indiscriminately [@cinelli2022crash]. The same warning is delivered, in a different vocabulary, by the good and bad controls discussion in Chapter \@ref(sec-controls), where M-bias appears as a textbook case of well-intentioned [overcontrol bias](#sec-overcontrol-bias) (Section \@ref(sec-overcontrol-bias)).

## Berkson's paradox and selection on a collider {#sec-berkson-selection}

A close cousin of M-bias arises through *sample selection*. Whenever the data we analyze are restricted to units satisfying some condition $S$, and $S$ is a descendant of a collider, the analysis effectively conditions on that collider. The result is **Berkson's paradox**: variables that are independent in the population become correlated in the selected sample.

Suppose we want to study whether acting talent ($X$) affects beauty ($Y$) among Hollywood celebrities. In the general population the two are plausibly independent. Both, however, raise the probability of becoming famous ($S$), and our sample contains only the famous. Figure \@ref(fig:dag-berkson) encodes this story.


``` r
berkson <- dagitty("dag {
  Talent -> Selection
  Beauty -> Selection
  Selection [adjusted]
}")

coordinates(berkson) <- list(
  x = c(Talent = 1, Beauty = 3, Selection = 2),
  y = c(Talent = 2, Beauty = 2, Selection = 1)
)

# Large nodes fit the names. The edges stop at the node rim (11 mm from
# the centre) so that the arrowheads stay visible.
rim <- ggraph::circle(11, "mm")
berkson_labels <- c(Talent = "Talent\n(X)", Beauty = "Beauty\n(Y)",
                    Selection = "Selection\n(S)")
tidy_dagitty(berkson) |>
  dplyr::mutate(label = berkson_labels[name]) |>
  ggplot(aes(x = x, y = y, xend = xend, yend = yend)) +
  geom_dag_edges(start_cap = rim, end_cap = rim) +
  geom_dag_point(size = 24) +
  geom_dag_text(aes(label = label), size = 3.2) +
  theme_dag() +
  expand_plot(expand_x = expansion(c(0.15, 0.15)),
              expand_y = expansion(c(0.2, 0.2)))
```

<div class="figure" style="text-align: center">
<img src="38-dag_files/figure-html/dag-berkson-1.png" alt="Directed acyclic graph with three nodes, Talent (X) and Beauty (Y) at the top and Selection (S) below them. Arrows run from Talent and from Beauty into Selection, and there is no arrow between Talent and Beauty." width="90%" />
<p class="caption">(\#fig:dag-berkson)Berkson selection: talent (X) and beauty (Y) are independent in the population but both raise the probability of selection (S), so restricting to S = 1 induces a spurious negative association.</p>
</div>

A simulation confirms the paradox:


``` r
set.seed(7)
n      <- 20000
talent <- rnorm(n)
beauty <- rnorm(n)
# Famous if combined score is high enough.
famous <- (talent + beauty + rnorm(n)) > 1.5

cor(talent, beauty)                             # near 0
#> [1] -0.002157
cor(talent[famous], beauty[famous])             # spuriously negative
#> [1] -0.3646489
```

The lesson generalizes: any analysis that filters cases on an outcome-related criterion (hospital records, survey respondents who replied, customers retained for at least 90 days) is implicitly conditioning on a collider, and "obvious" associations among the survivors may be entirely artefactual. The same logic underlies the discussion of [survivorship bias](#sec-survivorship-bias) (Section \@ref(sec-survivorship-bias)), which gives several finance and management examples in which the conditioning event is not even acknowledged as such by the analyst.

## The front-door criterion: smoking, tar, and cancer {#sec-frontdoor}

Suppose we wish to estimate the effect of smoking ($X$) on lung cancer ($Y$), but suspect an unobserved genetic factor ($U$) affects both. Direct back-door adjustment is impossible because $U$ is unmeasured. If, however, smoking causes cancer *only* through tar deposition in the lungs ($M$), and the genetic factor does not affect tar except through smoking, the front-door criterion identifies the causal effect from $(X, M, Y)$ alone. Figure \@ref(fig:dag-frontdoor) illustrates.


``` r
frontdoor <- dagitty("dag {
  Smoking -> Tar -> Cancer
  U -> Smoking
  U -> Cancer
  U [unobserved]
}")

coordinates(frontdoor) <- list(
  x = c(Smoking = 1, Tar = 2, Cancer = 3, U = 2),
  y = c(Smoking = 1, Tar = 1, Cancer = 1, U = 2)
)

# As in the Berkson DAG, the edges stop at the rim of the enlarged nodes.
frontdoor_labels <- c(Smoking = "Smoking\n(X)", Tar = "Tar\n(M)",
                      Cancer = "Cancer\n(Y)", U = "U")
tidy_dagitty(frontdoor) |>
  dplyr::mutate(label = frontdoor_labels[name]) |>
  ggplot(aes(x = x, y = y, xend = xend, yend = yend)) +
  geom_dag_edges(start_cap = rim, end_cap = rim) +
  geom_dag_point(size = 24) +
  geom_dag_text(aes(label = label), size = 3.2) +
  theme_dag() +
  expand_plot(expand_x = expansion(c(0.15, 0.15)),
              expand_y = expansion(c(0.2, 0.2)))
```

<div class="figure" style="text-align: center">
<img src="38-dag_files/figure-html/dag-frontdoor-1.png" alt="Directed acyclic graph with four nodes, Smoking (X), Tar (M), and Cancer (Y) in a row and U above. U points to Smoking and to Cancer, Smoking points to Tar, and Tar points to Cancer. No arrow runs from U to Tar or straight from Smoking to Cancer." width="90%" />
<p class="caption">(\#fig:dag-frontdoor)Front-door identification: smoking affects lung cancer only via tar, and the unobserved genotype U confounds smoking and cancer but does not affect tar directly.</p>
</div>

`dagitty` knows the front-door logic: it returns no back-door adjustment set built from observed variables, but recognizes the front-door identification when asked.


``` r
adjustmentSets(frontdoor, exposure = "Smoking", outcome = "Cancer", type = "all")
#> { U }
adjustmentSets(frontdoor, exposure = "Smoking", outcome = "Cancer",
               effect = "direct")
```

The mediator $M$ (tar) plays a dual role: it is part of the causal pathway, *and* it is itself unconfounded with the outcome conditional on $X$. The front-door criterion is the historically important demonstration that causal effects can be identified from observational data even in the presence of unmeasured confounders, provided the mediation structure is credible [@Pearl_2018]. When such a mediator is unavailable, the design-based alternatives in the [instrumental-variables](#sec-instrumental-variables) chapter, the [regression-discontinuity](#sec-regression-discontinuity) chapter, the [difference-in-differences](#sec-difference-in-differences) chapter, the [event-study](#sec-event-studies) chapter, and the [synthetic-control](#sec-synthetic-control) chapter offer complementary routes to identification, each underwritten by its own DAG-readable assumptions.

## Conditioning on a descendant of a collider

A subtle but practically common error is to condition not on a collider itself but on one of its *descendants*. This still partially opens the non-causal path, because the descendant carries probabilistic information about the collider. Figure \@ref(fig:dag-collider-descendant) shows the canonical case: $X \to Z \leftarrow Y$, with $Z$ generating an observable downstream variable $W$ (for instance, a survey response or an automated flag).


``` r
descendant <- dagitty("dag {
  X -> Z
  Y -> Z
  Z -> W
  W [adjusted]
}")

coordinates(descendant) <- list(
  x = c(X = 1, Y = 3, Z = 2, W = 2),
  y = c(X = 2, Y = 2, Z = 1, W = 0)
)

ggdag(descendant) + theme_dag()
```

<div class="figure" style="text-align: center">
<img src="38-dag_files/figure-html/dag-collider-descendant-1.png" alt="Directed acyclic graph with four nodes. X and Y each point to Z, and Z points to W. There is no arrow between X and Y." width="90%" />
<p class="caption">(\#fig:dag-collider-descendant)Conditioning on W, a descendant of the collider Z, reopens the non-causal path $X \to Z \leftarrow Y$ and biases the estimated X to Y association.</p>
</div>

A short simulation shows that the bias from adjusting for $W$ is qualitatively the same as from adjusting for $Z$, only attenuated by the strength of the $Z \to W$ link.


``` r
set.seed(1)
n <- 5000
X <- rnorm(n); Y <- rnorm(n)         # truly independent
Z <- X + Y + rnorm(n)
W <- Z + rnorm(n)                    # noisy descendant of Z

cor(X, Y)                            # ~ 0
#> [1] -0.001628649
coef(lm(Y ~ X + Z))["X"]             # spurious negative
#>          X 
#> -0.5210101
coef(lm(Y ~ X + W))["X"]             # also spurious, smaller magnitude
#>          X 
#> -0.3404655
```

The takeaway is that the d-separation rule for colliders extends to all descendants: a collider blocks a path only when it *and all of its descendants* are absent from the conditioning set. With this rule in hand, we are ready to translate the chain-fork-collider-descendant taxonomy into a practical decision rule for which covariates to include in a regression specification.

## Good and bad controls: a checklist

Cinelli, Forney, and Pearl's "crash course in good and bad controls" works through eighteen canonical DAG configurations and groups them into a small number of decision rules about which variables to adjust for [@cinelli2022crash]. The headline rules, restated graphically, are:

-   **Good controls.** Variables on a back-door path, whether or not they are direct causes of $X$, block confounding when conditioned on. Proxies for unobserved confounders generally help, though residual bias remains.
-   **Neutral controls.** Variables that are causes of $Y$ but not of $X$, and not on any back-door path, do not bias the effect estimate but can improve precision.
-   **Bad controls.** Mediators (when total effects are the target), colliders, descendants of colliders, and "M-bias" pre-treatment colliders should *not* be adjusted for. Adjusting for an instrument of $X$ amplifies bias from any remaining unobserved confounders.

The practical workflow is therefore: draw the DAG first, then ask `dagitty::adjustmentSets()`, not the other way around. The longer version of this checklist, with worked regression-table consequences, lives in Chapter \@ref(sec-controls).

## Causal discovery

Causal discovery involves algorithmically identifying causal relationships from data under structural assumptions such as faithfulness and causal sufficiency. Key algorithms include:

-   PC algorithm: Constraint-based, uses conditional-independence testing.
-   GES (Greedy Equivalence Search): Score-based method.
-   FCI (Fast Causal Inference): Extends PC to handle latent confounders.

> See [@eberhardt2024discovering] for a comprehensive discussion of the assumptions and limitations of discovery algorithms in practice.

In applied work, causal discovery is best treated as a hypothesis-generation tool rather than a substitute for substantive theory: the algorithms recover a graph that is consistent with the conditional-independence structure of the data, but several DAGs typically share that structure. Conditional independence alone cannot distinguish them; either domain knowledge or additional distributional assumptions, developed in Section \@ref(sec-dag-equivalence) onward, must do that work.

### Structure Learning with bnlearn

The PC, GES, and FCI algorithms above are named rather than implemented in the discussion so far. The `bnlearn` package [@scutari2010learning] implements a full suite of structure-learning algorithms for discrete, Gaussian, and mixed (conditional Gaussian) data, split into three families: constraint-based algorithms that test conditional independence directly (PC-Stable, Grow-Shrink, IAMB and its variants), score-based algorithms that search the space of DAGs to maximize a penalized likelihood (hill-climbing, tabu search), and hybrid algorithms that use constraint-based tests to restrict the search space before a score-based search (Max-Min Hill-Climbing).


``` r
library(bnlearn)

# constraint-based: PC-stable
dag_pc <- pc.stable(learning.test)

# score-based: hill-climbing with the BIC score
dag_hc <- hc(learning.test, score = "bic")

# hybrid: Max-Min Hill-Climbing
dag_mmhc <- mmhc(learning.test)

plot(dag_hc)
```

Score-based search requires a scoring function. The default BIC penalizes model complexity, while a Bayesian Dirichlet equivalent (BDe) score is preferred for small discrete samples where BIC's asymptotic justification is weakest. Whichever family is used, the output is a completed partially directed acyclic graph (CPDAG), not a single DAG: edges that are compelled by the data's independence structure are directed, and edges whose direction cannot be determined from observational data alone are left undirected, exactly the identifiability limit that motivates treating discovery as hypothesis generation rather than a final answer.


``` r
# arc strength via bootstrap resampling, a standard robustness check
boot_strength <- boot.strength(learning.test, R = 200, algorithm = "hc")
plot(boot_strength)

# whitelist/blacklist arcs from domain knowledge before learning
dag_constrained <- hc(learning.test, whitelist = data.frame(from = "A", to = "B"))
```

Domain knowledge enters `bnlearn` the same way it enters `dagitty`, through whitelisted arcs that must appear and blacklisted arcs that must not, which is the practical bridge between the algorithmic output and the substantive DAG the analyst is prepared to defend.

### What Conditional Independence Can and Cannot Orient {#sec-dag-equivalence}

The question that motivates most applied interest in discovery is a narrow one. A researcher has a treatment $X$, an outcome $Y$, and a third variable $Z$, and wants to know whether $Z$ is a mediator ($X \to Z \to Y$), a confounder ($X \leftarrow Z \to Y$), or a collider ($X \to Z \leftarrow Y$). The three structures are the chain, fork, and collider of Section \@ref(sec-directed-acyclic-graphs), and they answer the question of whether $Z$ belongs in the adjustment set in three different ways.

Conditional independence can separate exactly one of the three from the other two. The chain and the fork both imply that $X$ and $Y$ are dependent marginally and independent given $Z$. A third structure, the reversed chain $X \leftarrow Z \leftarrow Y$, implies the same thing. Graphs that imply the same set of conditional independencies are **Markov equivalent**, and the classical result is that two DAGs are Markov equivalent if and only if they have the same skeleton and the same v-structures, that is, the same unshielded colliders [@andersson1997characterization; @spirtes2000causation]. The collider is the only v-structure among the three, and it implies the opposite pattern: $X$ and $Y$ independent marginally, dependent once $Z$ is conditioned on. So a constraint-based algorithm such as PC can orient a collider but must leave the chain and the fork undirected.

The simulation below draws 2,000 observations from each structure and runs PC with a Gaussian conditional-independence test.


``` r
library(pcalg)

set.seed(38)
n <- 2000
skewed <- function(n) (rchisq(n, 3) - 3) / sqrt(6)   # mean 0, variance 1, skewed

gen <- function(type, e = skewed) {
    a <- e(n); b <- e(n); c <- e(n)
    switch(type,
        chain    = { X <- a; Z <- 0.7 * X + b; Y <- 0.7 * Z + c },
        fork     = { Z <- a; X <- 0.7 * Z + b; Y <- 0.7 * Z + c },
        collider = { X <- a; Y <- c; Z <- 0.7 * X + 0.7 * Y + b })
    data.frame(X, Z, Y)
}

# Report the edges of a 3 x 3 adjacency matrix; m[i, j] = 1 means i -> j
edges <- function(m, v) {
    out <- character(0)
    for (i in 1:2) for (j in (i + 1):3) {
        if (m[i, j] && m[j, i]) out <- c(out, paste(v[i], "--", v[j]))
        else if (m[i, j])       out <- c(out, paste(v[i], "->", v[j]))
        else if (m[j, i])       out <- c(out, paste(v[j], "->", v[i]))
    }
    paste(out, collapse = ",  ")
}
pc_edges <- function(d) {
    fit <- pc(list(C = cor(d), n = nrow(d)), indepTest = gaussCItest,
              alpha = 0.01, labels = names(d))
    edges(as(fit@graph, "matrix"), names(d))
}
# pcalg::lingam returns B with B[i, j] != 0 meaning j -> i
lingam_edges <- function(d) {
    B <- lingam(as.matrix(d))$Bpruned
    edges(t(abs(B) > 0.1), names(d))
}

discovery <- t(sapply(c("chain", "fork", "collider"), function(type) {
    d_skew  <- gen(type)
    d_gauss <- gen(type, rnorm)
    c(PC = pc_edges(d_skew),
      `LiNGAM, skewed errors` = lingam_edges(d_skew),
      `LiNGAM, Gaussian errors` = lingam_edges(d_gauss))
}))
knitr::kable(discovery, caption = "What each method recovers from 2,000 draws of three-variable structures. A double dash is an edge left unoriented.")
```



Table: (\#tab:dag-equivalence-demo)What each method recovers from 2,000 draws of three-variable structures. A double dash is an edge left unoriented.

|         |PC              |LiNGAM, skewed errors |LiNGAM, Gaussian errors |
|:--------|:---------------|:---------------------|:-----------------------|
|chain    |X -- Z,  Z -- Y |X -> Z,  Z -> Y       |Z -> X,  Z -> Y         |
|fork     |X -- Z,  Z -- Y |Z -> X,  Z -> Y       |Z -> X,  Z -> Y         |
|collider |X -> Z,  Y -> Z |X -> Z,  Y -> Z       |X -> Z,  Y -> Z         |



The first column is the identification limit made visible. PC finds the right skeleton for every structure and orients the collider correctly, but the chain and the fork come back as the same undirected graph, because nothing in their conditional-independence structure distinguishes them. A researcher who hoped to learn from PC whether $Z$ mediates or confounds the effect of $X$ learns nothing; the data are equally consistent with both answers. The remaining two columns show what it takes to do better.

### Breaking the Tie With Non-Gaussianity: LiNGAM {#sec-dag-lingam}

The equivalence class is the limit of what conditional independence can deliver, not the limit of what the joint distribution contains. @shimizu2006linear showed that if the structural equations are linear, the graph is acyclic, there are no unobserved common causes, and the disturbances are independent and non-Gaussian, then the full DAG is identified, not just its equivalence class. The model is called LiNGAM, for linear non-Gaussian acyclic model, and the original estimator uses independent component analysis to recover the mixing matrix.

The intuition is easiest to see for two variables. If $Y = bX + e$ with $X$ and $e$ independent, then regressing $Y$ on $X$ leaves a residual that is independent of $X$. Regressing $X$ on $Y$ also leaves a residual that is uncorrelated with $Y$, because least squares guarantees that, but with non-Gaussian variables it is not *independent* of $Y$: the reverse residual is a mixture of $X$ and $e$, and the Darmois-Skitovich theorem says two linear combinations of independent non-Gaussian variables can be independent only in degenerate cases. Independence of the residual from the regressor is therefore a fingerprint of the causal direction. With Gaussian variables, uncorrelated means independent, the fingerprint disappears in both directions, and the method has nothing to work with. DirectLiNGAM turns this residual-independence logic into a sequential algorithm that finds the most exogenous variable, regresses it out, and repeats, with no tuning parameters and guaranteed convergence [@shimizu2011directlingam]. The `pcalg` package [@kalisch2012causal] implements the ICA version as `lingam()`, and the `lingamr` package implements DirectLiNGAM with bootstrap edge probabilities.

The second and third columns of the table above show both halves of the argument. With skewed disturbances LiNGAM orients the chain as a chain and the fork as a fork, which PC could not do. With Gaussian disturbances and the same coefficients it gets the chain wrong: it returns a fork, an arbitrary member of the equivalence class, because no member is distinguishable from any other.

Nonlinearity is a second route out of the equivalence class. In an additive noise model $Y = f(X) + e$ with $e$ independent of $X$, a nonlinear $f$ generically makes the reverse model $X = g(Y) + \tilde e$ impossible to fit with independent noise, so the direction is identified even when the noise is Gaussian [@hoyer2008nonlinear]. @peters2014causal extend the result to multivariate graphs and give the RESIT algorithm, which regresses each candidate effect on its candidate parents with a flexible learner and tests the residuals for independence with HSIC [@pfister2018kernel].

The theory is clean; the empirical record is sobering. @mooij2016distinguishing assembled a benchmark of 100 real cause-effect pairs whose direction is known from domain knowledge, from climate, biology, economics, and engineering. The best additive noise method identified the correct direction in about 63 percent of pairs, with an uncertainty of roughly ten percentage points; the benchmark also evaluates information-geometric alternatives [@janzing2012information]. That is better than a coin flip and much worse than the simulations suggest. The reasons are the assumptions: real variables are often close to Gaussian, discretized, measured with error, or confounded, and each of these erodes the asymmetry the methods exploit.

### Direction Dependence Analysis {#sec-dag-dda}

Quantitative psychology developed the same ideas under the name **direction dependence analysis** (DDA), packaged as a confirmatory test of a directional theory rather than an exploratory search [@wiedermann2015direction; @wiedermann2018direction]. DDA compares a target model ($X \to Y$) with its reverse ($Y \to X$) on three families of evidence, all of which rest on the non-Gaussianity assumptions of LiNGAM:

1. **Observed distributions.** Under the target model, the outcome is a convolution of a non-Gaussian cause and an error, so it should be closer to Gaussian than the cause, and higher-order correlations such as $\mathrm{cor}(X^2, Y) - \mathrm{cor}(X, Y^2)$ should have a known sign.
2. **Residual distributions.** The residual of the correctly specified model should be closer to Gaussian than the residual of the reverse model.
3. **Independence.** The residual of the correct model should be independent of its predictor; the residual of the reverse model should not. When both residuals are dependent on their predictors, DDA reads it as evidence of unobserved confounding.

The framework has been extended to the mediator-outcome path in randomized intervention studies, where the treatment is randomized but the direction between a cross-sectionally measured mediator and outcome is not [@wiedermann2019testing]; to models with interaction terms, where the causal direction is evaluated conditional on a moderator [@li2020conditional]; and to the third-variable problem of this section, with a two-step HSIC procedure that labels $Z$ a mediator, confounder, or collider [@shi2026one]. A book-length treatment is @wiedermann2025direction.

The critiques are as important as the methods. @thoemmes2015empirical evaluated DDA tests on real data sets with a known causal ordering and found that tests that perform well in simulations perform poorly on real data; @thoemmes2020assumptions argues that the distributional assumptions on the errors are strong and rarely checkable, and constructs an example in which DDA reaches the wrong conclusion. @wiedermann2020sensitivity respond with sensitivity analyses and distribution-free extensions. The fair summary is that DDA is a principled way to extract directional evidence from higher moments when a theory makes a directional claim, and that its conclusions are only as good as the non-Gaussianity and no-confounding assumptions behind them.

The `dda` package implements all three components. Applied to the chain from the simulation above, the independence component looks like this:


``` r
library(dda)
set.seed(381)
d_chain <- gen("chain")

# Target model X -> Z against the reverse Z -> X; HSIC tests whether each
# model's residual is independent of its predictor.
dda.indep(Z ~ X, pred = "X", data = d_chain, B = 200)
#> 
#> DIRECTION DEPENDENCE ANALYSIS: Independence Properties 
#>  
#> Target Model: X -> Z 
#>  
#> Omnibus Independence Tests: 
#> HSIC = 0.1966, p-value = 0.8422
#> dCor = 0.0264, p-value = 0.9851
#>  
#> Alternative Model: Z -> X 
#>  
#> Omnibus Independence Tests: 
#> HSIC = 25.2334, p-value = 0
#> dCor = 0.3341, p-value = 0.005
#> 
```

The target model's residual is independent of $X$, and the reverse model's residual is strongly dependent on $Z$, which is the pattern DDA requires before it endorses $X \to Z$.

### Classifying a Third Variable, and What Moderation Does to It {#sec-dag-third-variable-roles}

The third-variable classifier is where discovery meets the mediator-versus-moderator question of Section \@ref(sec-cpa-role). Its logic is two direction decisions. First orient the $X$ and $Z$ edge marginally. Then orient the $Z$ and $Y$ edge conditional on $X$. Mediator, confounder, and collider correspond to three of the four combinations.

None of the published classifiers include a fourth role: a moderator, a $Z$ that changes the size of the effect of $X$ on $Y$. That omission matters, because a moderator puts a product term $XZ$ into the outcome equation, and a regression that omits the product leaves a residual whose variance depends on $Z$. A residual-independence test reads that heteroskedasticity as dependence, in *both* directions, which is exactly the pattern these methods interpret as "undetermined" or "confounded."

The simulation below, written for this book, makes the point. It re-implements the two-step HSIC logic in the spirit of @shi2026one, without using their code, and runs it on six structures with skewed errors and $n = 500$: the three additive structures, a pure moderator independent of $X$, a confounder that also moderates, and a mediator whose effect on $Y$ interacts with $X$. It then runs an interaction-aware version that lets each candidate regression in the second step include the product of its predictor with $X$, and appends a moderation label when that product is significant.


``` r
library(sandwich)

hsic_p <- function(x, y, B = 100) {          # permutation HSIC, Gaussian kernels
    n <- length(x)
    kern <- function(v) {
        D <- as.matrix(dist(v)); s <- median(D[D > 0]); exp(-D^2 / (2 * s^2))
    }
    K <- kern(x); L <- kern(y); H <- diag(n) - 1 / n; Kc <- H %*% K %*% H
    stat <- sum(Kc * L)
    perm <- replicate(B, { p <- sample.int(n); sum(Kc * L[p, p]) })
    (1 + sum(perm >= stat)) / (B + 1)
}
# Orient (A, B) given covariate W; interact = TRUE adds the predictor-by-W product
direction <- function(A, B, W = NULL, interact = FALSE, alpha = 0.05) {
    if (is.null(W))  { fB <- lm(B ~ A);     fA <- lm(A ~ B) }
    else if (!interact) { fB <- lm(B ~ A + W); fA <- lm(A ~ B + W) }
    else             { fB <- lm(B ~ A * W); fA <- lm(A ~ B * W) }
    p1 <- hsic_p(A, resid(fB)); p2 <- hsic_p(B, resid(fA))
    pc <- summary(fB)$coefficients["A", 4]
    if (p1 >= alpha && p2 < alpha) "A->B" else if (p1 < alpha && p2 >= alpha) "B->A" else
        if (p1 >= alpha && p2 >= alpha && pc >= alpha) "none" else "undecided"
}
role <- function(xz, zy) {
    if (xz == "A->B" && zy == "A->B") "mediator" else
    if (xz == "B->A" && zy == "A->B") "confounder" else
    if (xz == "A->B" && zy == "B->A") "collider" else
    if (xz == "none" && zy == "A->B") "independent cause" else "undetermined"
}
src <- function(n) (rchisq(n, 4) - 4) / sqrt(8)

one_rep <- function(scen, n = 500, d = 0.4) {
    s1 <- src(n); s2 <- src(n); s3 <- src(n)
    switch(scen,
        mediator   = { X <- s1; Z <- 0.6 * X + s2; Y <- 0.3 * X + 0.6 * Z + s3 },
        confounder = { Z <- s1; X <- 0.6 * Z + s2; Y <- 0.3 * X + 0.6 * Z + s3 },
        collider   = { X <- s1; Y <- 0.5 * X + s3; Z <- 0.5 * X + 0.6 * Y + s2 },
        pure_moderator = { X <- s1; Z <- s2; Y <- 0.3 * X + 0.3 * Z + d * X * Z + s3 },
        confounding_moderator = { Z <- s1; X <- 0.6 * Z + s2
                                  Y <- 0.3 * X + 0.6 * Z + d * X * Z + s3 },
        mediator_xm_interaction = { X <- s1; Z <- 0.6 * X + s2
                                    Y <- 0.3 * X + 0.6 * Z + d * X * Z + s3 })
    xz <- direction(X, Z)
    additive <- role(xz, direction(Z, Y, W = X))
    base <- role(xz, direction(Z, Y, W = X, interact = TRUE))
    fit <- lm(Y ~ Z * X); V <- vcovHC(fit, type = "HC2")
    mod <- 2 * pnorm(-abs(coef(fit)["Z:X"] / sqrt(V["Z:X", "Z:X"]))) < 0.05
    aware <- if (base == "undetermined") base else paste0(base, if (mod) " + moderation" else "")
    c(additive = additive, aware = aware)
}
# 300 replications per structure, run in parallel; results saved to
# data/role_pilot_discovery.rds
```



Table: (\#tab:dag-role-sim-results)Percent of 300 replications classified correctly by an additive DDA-style classifier and by its interaction-aware extension. For the additive classifier, a moderator scenario counts as right if the structural role is right, ignoring moderation, which it cannot label.

|True structure                 | Additive: structure right| Additive: undetermined| Interaction-aware: fully right| Interaction-aware: undetermined|
|:------------------------------|-------------------------:|----------------------:|------------------------------:|-------------------------------:|
|Mediator                       |                        92|                      8|                             88|                               6|
|Confounder                     |                        95|                      5|                             90|                               6|
|Collider                       |                        92|                      8|                             85|                               8|
|Moderator, independent of X    |                        61|                     37|                             73|                              25|
|Confounder that also moderates |                         0|                    100|                             93|                               7|
|Mediator interacting with X    |                         0|                    100|                             92|                               8|



The additive classifier recovers the three structures it was designed for about nine times in ten, which matches the published simulation evidence. The moment a product term enters the outcome equation it stops working: for a confounder that also moderates and for a mediator that interacts with treatment it returns "undetermined" in essentially every replication. It does not mislabel the variable, which is the safe failure, but it says nothing about the most common structure in applied work, where the variable that confounds a treatment also changes the size of its effect. The interaction-aware version recovers both the structural role and the moderation in more than nine replications in ten for those structures, at the cost of a small rate of spurious moderation labels when there is none. The extension is this book's, not a published method, and inherits every assumption of DDA; its purpose here is to show where the published classifiers stop and why.

### Real Data: Pairs With a Known Direction {#sec-dag-known-direction}

Simulations are built to satisfy the assumptions. The honest test is real data in which the direction is known from timing. The pairs below have that property: an eruption of the Old Faithful geyser comes before the wait for the next one, age and potential experience come before current wages, and completed schooling comes before wages measured in the 1970s survey extract of young men distributed with the `ivmodel` package.


``` r
library(MASS); library(AER); library(ivmodel)
data(geyser, package = "MASS")
data(CPS1985, package = "AER")
data(card.data, package = "ivmodel")

g <- nrow(geyser)   # waiting[t] is the wait *before* eruption t
pairs <- list(
    "Geyser: eruption length -> next wait" =
        data.frame(x = geyser$duration[-g], y = geyser$waiting[-1]),
    "CPS 1985: age -> log wage"        = data.frame(x = CPS1985$age, y = log(CPS1985$wage)),
    "CPS 1985: experience -> log wage" = data.frame(x = CPS1985$experience, y = log(CPS1985$wage)),
    "NLSYM: schooling -> log wage"     = data.frame(x = card.data$educ, y = card.data$lwage),
    "NLSYM: age -> log wage"           = data.frame(x = card.data$age, y = card.data$lwage))

skew <- function(v) mean((v - mean(v))^3) / sd(v)^3
set.seed(382)
known <- do.call(rbind, lapply(names(pairs), function(nm) {
    d <- na.omit(pairs[[nm]])
    B <- lingam(as.matrix(d))$Bpruned          # B[2, 1] != 0 means x -> y
    ind <- dda.indep(y ~ x, pred = "x", data = d, B = 100)
    data.frame(Pair = nm, n = nrow(d),
               `Skew x` = round(skew(d$x), 2), `Skew y` = round(skew(d$y), 2),
               `LiNGAM direction` = ifelse(abs(B[2, 1]) > abs(B[1, 2]), "right", "wrong"),
               `HSIC p, true model` = signif(ind$hsic.yx$p.value, 2),
               `HSIC p, reverse model` = signif(ind$hsic.xy$p.value, 2),
               check.names = FALSE)
}))
knitr::kable(known, caption = "LiNGAM and DDA independence tests on real pairs whose causal direction is known from timing.")
```



Table: (\#tab:dag-known-direction)LiNGAM and DDA independence tests on real pairs whose causal direction is known from timing.

|Pair                                 |    n| Skew x| Skew y|LiNGAM direction | HSIC p, true model| HSIC p, reverse model|
|:------------------------------------|----:|------:|------:|:----------------|------------------:|---------------------:|
|Geyser: eruption length -> next wait |  298|  -0.46|  -0.33|right            |            8.0e-03|               0.00000|
|CPS 1985: age -> log wage            |  534|   0.55|   0.10|wrong            |            0.0e+00|               0.00043|
|CPS 1985: experience -> log wage     |  534|   0.68|   0.10|wrong            |            1.0e-07|               0.00073|
|NLSYM: schooling -> log wage         | 3010|  -0.23|  -0.16|wrong            |            2.5e-04|               0.00000|
|NLSYM: age -> log wage               | 3010|   0.42|  -0.16|wrong            |            5.0e-03|               0.00000|



The result is the benchmark finding of @mooij2016distinguishing in miniature. LiNGAM orients the geyser pair correctly and gets every wage pair backwards. The DDA independence test rejects independence for the residuals of *both* models in every pair, which in DDA's own terms is the signature of confounding or misspecification rather than a directional verdict; the true model's residual is merely less dependent in three of the five pairs. None of this is surprising once the assumptions are checked. The skewness of log wages is close to zero, schooling is an integer with a heap at twelve years, and wages and schooling share unobserved causes such as ability and family background, which is the reason the IV literature exists. The lesson for the third-variable question is direct: on typical business and economics data, a higher-moment method can supplement a design but cannot replace one.

### Applications in Business and Economics {#sec-dag-discovery-applications}

The most mature use of non-Gaussian identification in economics is not in cross sections but in structural vector autoregressions. A reduced-form VAR identifies the covariance of the innovations, and the traditional route to structural shocks imposes a recursive ordering. If the structural shocks are independent and non-Gaussian, the contemporaneous structure is identified without imposing an ordering. @moneta2013causal introduce this VAR-LiNGAM approach to economists and apply it to firm growth and to monetary policy; @lanne2017identification and @gourieroux2017statistical develop maximum likelihood and ICA-based inference for non-Gaussian SVARs. @coad2017growth use SVAR-LiNGAM on firm-level data to argue that the typical firm's growth runs from employment to sales to profits to assets, while profit growth leads in high-growth firms, a causal ordering that a recursive VAR would have to assume.

Constraint-based discovery has a longer business-school history. @lee1997discovery introduced the TETRAD framework to MIS research and argued that factor-analytic structural equation models routinely hide violations of the causal assumptions they impose. @zheng2010toward develop a Bayesian network method for structural models with latent constructs in information systems research. @haigh2004causality apply PC to the innovations of an error-correction model of grain and barge freight prices to determine which markets lead price discovery. Most recently, @eberhardt2025discovering formulate discovery as an integer optimization problem that admits latent confounders and cycles, and use it to ask which causal pathways would invalidate the classic returns-to-schooling instruments, which turns discovery into a falsification device for an IV design rather than a substitute for one.

In marketing, the same identifying idea arrives through the instrument-free endogeneity corrections of Section \@ref(sec-copula-correction). The Gaussian copula approach identifies an endogenous regressor's effect from its non-normality; @haschka2026correcting replace the copula with an ICA-based correction, which is LiNGAM's identifying assumption applied to omitted-variable bias. The link is worth making explicit, because the failure modes are shared: near-Gaussian regressors, discreteness, and confounding by more than one latent factor undermine both.

We found no application of LiNGAM or DDA to a mediator, moderator, or confounder classification problem in a marketing, management, or information systems journal at the level of the UTD24. For readers who want a single introduction written for economists, @huber2024introduction is a good starting point, and @glymour2019review surveys the constraint-based, score-based, and functional-causal-model families together.

In consulting and expert work, the defensible use of discovery mirrors the advice of this chapter's workflow. A discovered graph is a hypothesis about which variables belong in the adjustment set, to be confronted with the institutional facts and with the testable implications of Step 3 below. A discovered direction is never, by itself, evidence that a variable is a mediator rather than a confounder; the simulations and the known-direction pairs above show how easily that inference fails when the assumptions do.

### Simulating from a Structural Causal Model with simcausal

Once a DAG and adjustment set are fixed, a natural robustness check is to simulate data from a structural causal model consistent with the DAG and confirm that the chosen estimator recovers the known, simulation-truth treatment effect. The `simcausal` package [@sofrygin2017simcausal] builds a structural causal model node by node, each node's distribution specified as a function of its parents, and evaluates counterfactual (intervened) distributions directly rather than only observational ones.


``` r
library(simcausal)

D <- DAG.empty() +
    node("W1", distr = "rbern", prob = plogis(-0.5)) +
    node("W2", distr = "rbern", prob = plogis(-0.5 + 0.5 * W1)) +
    node("A",  distr = "rbern", prob = plogis(-0.5 - 0.3 * W1 - 0.3 * W2)) +
    node("Y",  distr = "rbern", prob = plogis(-0.1 + 1.2 * A + 0.3 * W1 + 0.3 * W2))

D_set <- set.DAG(D)

# define two interventions: treat none, treat all
D_set <- D_set +
    action("A0", nodes = node("A", distr = "rbern", prob = 0)) +
    action("A1", nodes = node("A", distr = "rbern", prob = 1))

# simulate under each regime and compute the true ATE by construction
obs_data   <- sim(D_set, n = 5000)
true_effect <- eval.target(D_set, n = 50000, target = "A1-A0")$res
true_effect
```

Because the data-generating process is fully known by construction, `eval.target()` returns the exact treatment-specific means and average treatment effect implied by the DAG, which is the ground truth against which any adjustment-set-based estimator applied to `obs_data` can be checked. This closes the loop opened at the start of this chapter: a DAG is not just a device for choosing what to adjust for, it is also, when combined with `simcausal`, a device for verifying that the chosen estimator actually recovers the effect the DAG implies before that estimator is trusted on real data.

## Practical workflow

A defensible DAG-based analysis proceeds in four steps.

1.  **Draw the DAG** from substantive knowledge, including any unobserved variables that domain experts insist on. This step is unavoidable: no statistical procedure can recover what the analyst is unwilling to commit to on paper.
2.  **Check identification.** Use `dagitty::adjustmentSets()` (or the equivalent in `ggdag`) to ask whether the target effect is identifiable from observed data, and if so, with which adjustment sets.
3.  **Check the DAG against data** through testable implications, the conditional independencies the DAG predicts. These are listed by
    `impliedConditionalIndependencies()` in `dagitty`, and rejecting them in data is evidence the DAG is misspecified.
4.  **Estimate**, using a method (regression, matching, propensity scores, doubly robust estimators) that is faithful to the chosen adjustment set. The DAG only tells us *what* to adjust for, and estimation choices still matter for finite-sample performance.

Following these steps does not guarantee a correct answer, since assumptions can be wrong, but it makes those assumptions explicit, falsifiable, and reviewable, which is the minimum a publication-grade causal analysis should offer. Once the adjustment set is fixed, the choice of estimator typically reduces to the trade-offs already discussed in the [matching methods](#sec-matching-methods), [instrumental-variables](#sec-instrumental-variables), [difference-in-differences](#sec-difference-in-differences), and [synthetic-control](#sec-synthetic-control) chapters, depending on whether the credible identification strategy is selection-on-observables or one of its design-based alternatives.

The case for writing domain knowledge down extends beyond causal estimation. @castellanos2026model argue that machine learning practice optimizes data-model fit, performance on held-out data, whereas a deployed model succeeds or fails on model-world fit, the extent to which it corresponds to the view of reality that its stakeholders have agreed on. Their remedy, grounded in the representation theory of information systems, is to externalize domain knowledge into explicit, inspectable representations, such as conceptual data models, process models, ontologies, and causal diagrams, and to carry that knowledge through every stage of model development instead of leaving it implicit in whatever the learner extracts from the data. A DAG drawn in step 1 is exactly such a representation for the causal, or know-why, part of domain knowledge, which is why drawing it is worthwhile even when the eventual estimator is a flexible learner. Their illustration, which predicts placement instability from 31,542 foster care placement episodes of 9,160 children, shows that the payoff can be large. Six features derived with a child welfare expert from an entity-relationship diagram, a case-management process model, and agency policy raised the macro-F1 of a gradient boosting model from 0.643 to 0.719, whereas a tabular transformer did worse than gradient boosting with either feature set, reaching 0.611 on the baseline features and 0.658 with the expert-derived ones. Representational grounding, in other words, bought more than architectural complexity did.

## Looking Ahead

A graph settles which variables to adjust for, but says nothing about what
adjustment costs. Two adjustment sets that identify the same effect can differ
sharply in precision, and a variable that is harmless for bias can still be
expensive for the standard error. The next chapter takes the criteria developed
here and works out the consequences of each choice in simulation, one control at
a time.
