# Event Studies {#sec-event-studies}

::: {.chapter-abstract}
**Abstract.** Event studies measure how security prices respond to news. This chapter covers the full workflow, from identifying the event and choosing windows to modeling normal returns, cumulating abnormal returns and testing them. It gives particular attention to test statistics, showing which problems a valid test must survive and what the wrong test costs. It then takes up issues that decide whether an estimate can be trusted, including confounding events, market closing times, cross-sectional dependence, sample selection, and the difference between voluntary and involuntary events. Two replications anchor the discussion. One asks whether announcement returns measure value creation in mergers, and the other reproduces a published study of environmental news and extends it. Further sections cover long-run returns, aggregation, heterogeneity, leverage adjustments in marketing applications, and models of expected returns. The chapter closes by distinguishing the finance event study from the panel event-study regression used with difference-in-differences. Code in R accompanies the analyses.

**Keywords:** Event study, Abnormal returns, Efficient markets, Test statistics, Mergers and acquisitions, Long-run returns
:::

The event study methodology is widely used in finance, marketing, and management to measure the impact of specific events on stock prices. The foundation of this methodology is the **Efficient Markets Hypothesis** proposed by @fama1970efficient, which asserts that asset prices reflect all available information. Under this assumption, stock prices should immediately react to new, unexpected information, making [event studies](#sec-event-studies) a useful tool for assessing the economic impact of firm- and non-firm-initiated activities.

::: {.rmdnote}
A note on descriptive vs. causal interpretation. In its classical finance form, an event study produces a series of *abnormal returns*: deviations of observed returns from the return predicted by a market (or factor) model. Abnormal returns are a descriptive object. They tell us how prices moved relative to a statistical benchmark around the event window.

Interpreting them as a causal effect of the event on firm value requires additional design-level assumptions:

1.  The event date is known precisely and was not anticipated. Otherwise the market has priced it in before the window opens.
2.  No other news or events overlap the event window, so that the price movement is attributable to the focal event and not a confounder.
3.  The expected-return model is correctly specified during the estimation window.

When these conditions are not met, the event study documents a correlation between a period and a price movement, not a causal effect. In modern empirical practice, event studies are often layered on top of an explicit quasi-experimental design ([DiD](#sec-difference-in-differences), [RD](#sec-regression-discontinuity), or [IV](#sec-instrumental-variables)): the event-study plot then serves as a *visualization* of dynamic treatment effects, and the causal identification comes from the underlying design rather than from the event study itself.

A separate and harder question, even granting all three conditions, is whether abnormal returns track the *ex-post value* created by the event. Section \@ref(sec-car-value-creation-gap) reviews the @bendavid2026missing evidence that for corporate acquisitions the answer is essentially no: announcement CAR is uncorrelated with ex-post value-creation measures, and is in fact dominated by news about the standalone acquirer rather than news about the deal. The implication for the rest of this chapter is that "abnormal returns describe a price reaction" and "abnormal returns measure value creation" are two separate empirical claims, and the second requires more than the four foundational assumptions.
:::

This chapter covers the method and the assumptions behind it: what each design identifies, why a test statistic fails, and how to tell from the data which failure a sample has. For implementation it relies on the [`eventstudyfin`](https://mikenguyen13.github.io/eventstudyfin/) package, which computes abnormal returns, CARs and BHARs under a range of expected-return models, with test statistics validated against their published formulas and against other implementations. The [quick start](https://mikenguyen13.github.io/eventstudyfin/articles/eventstudyfin.html) runs a first event study in a few lines, and the [complete guide](https://mikenguyen13.github.io/eventstudyfin/articles/complete-guide.html) works through a full study from design to publication tables.

The first event study was conducted by @dolley1933characteristics, while @campbell1998econometrics formalized the methodology for modern applications. Later, @dubow2006measuring developed a metric to assess market transparency (i.e., a way to gauge how "clean" a market is) by tracking unusual stock price movements before major regulatory announcements. Their study found that abnormal price shifts before announcements could indicate insider trading, as prices reacted to leaked information before official disclosures.

**Advantages of [Event Studies](#sec-event-studies)**

-   **More Reliable than Accounting-Based Measures:** Unlike financial metrics (e.g., profits), which managers can manipulate, stock prices are harder to alter and reflect real-time investor sentiment [@benston1985validity].

-   **Easy to Conduct:** Event studies require only stock price data and simple econometric models, making them widely accessible for researchers.

**Types of Events in Event Studies**

Table \@ref(tab:event-study-event-types) groups the events typically analyzed by event studies into firm-internal and firm-external categories.

| **Event Type**      | **Examples**                                                 |
|---------------------|--------------------------------------------------------------|
| **Internal Events** | Stock repurchase, earnings announcements, leadership changes |
| **External Events** | Macroeconomic shocks, regulatory changes, media reports      |

Table: (\#tab:event-study-event-types) Internal versus external event categories analyzed in event studies, with representative examples.

## A Brief Tour of How the Method Traveled

It is worth pausing on how the event study became a workhorse in three quite different fields, because the migration from finance into management and then marketing tells you something about what the method actually buys you and what it cannot.

The technique was born in finance. @fama1969adjustment used the announcement of stock splits to ask a deceptively simple question: do prices adjust to new information immediately, or does adjustment take place over days or weeks? The answer mattered for the efficient-markets hypothesis, but the *machinery*, pick an event, define a window, compute a normal return, attribute the gap to the event, was general. Once the machinery existed, every field with a clean event and a market response found a use for it.

Management researchers were the next adopters. By the late 1990s the question had shifted from market efficiency to managerial decision-making: do the choices managers make actually create shareholder value, and which ones? @mcwilliams1997event surveyed how the method had been imported into management research and laid out the methodological cautions, short windows, careful event definition, attention to confounding events, that have shaped practice ever since. Their review remains the standard starting point for anyone applying event studies outside finance.

Marketing scholars adopted the same machinery to defend marketing decisions in the language that boards and CFOs already spoke: stock price. If a brand acquisition, a celebrity endorsement, or a new product launch is supposed to create value, the event study lets us check whether the market thought so on the day the news broke. Two strands of marketing event studies emerged. The first asks about *firm-initiated* events: things the firm chose to do. The second asks about *non-firm-initiated* events: things that happened to the firm, often outside its control.

Tables \@ref(tab:event-study-firm-initiated) and \@ref(tab:event-study-non-firm) collect representative work in each strand, organized by event type so that the table doubles as a reading list for a particular research question. The point is not to memorize these citations but to see the breadth of what an event study can address, from corporate name changes to data breaches, once you accept that "value created" is being proxied by "market reaction".

| **Event Type**                             | **Studies**                                                                                                                                                                                                                                                                           |
|--------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Corporate Changes**                      | [@horsky1987does] (name change), [@kalaignanam2013corporate] (corporate brand change)                                                                                                                                                                                                 |
| **New Product Strategies**                 | [@chaney1991impact] (new product announcements), [@raassens2012market] (outsourcing product development), [@sood2009innovations] (innovation payoff), [@borah2014make] (make, buy or ally for innovations), [@fang2015timing] (co-development agreements)                             |
| **Brand & Marketing Strategies**           | [@lane1995stock] (brand extensions), [@wiles2012effect] (brand acquisition)                                                                                                                                                                                                           |
| **Advertising & Promotions**               | [@wiles2010stock] (deceptive advertising), [@cornwell2005relationship] (sponsorship announcements)                                                                                                                                                                                    |
| **Strategic Alliances**                    | [@houston2000buyer] (joint ventures), [@fang2015timing] (co-development agreements), [@sorescu2007some] (M&A), [@homburg2014firm] (channel expansions)                                                                                                                                |
| **Entertainment & Celebrity Endorsements** | [@agrawal1995economic] (celebrity endorsements), [@elberse2007power] (casting announcements), [@wiles2009worth] (product placement in movies), [@joshi2009movie] (movie releases), [@karniouchina2011marketing] (product placement), [@mazodier2013sponsorship] (sports announcements) |

Table: (\#tab:event-study-firm-initiated) Marketing event studies of firm-initiated activities, grouped by event category.

Two further marketing studies sit slightly outside that grid but illustrate the same logic: @geyskens2002market examined newspapers' decisions to launch internet channels, and @boyd2010chief looked at the market's reaction to new CMO appointments. Both treat a strategic choice as the event and ask whether shareholders rewarded or punished it.

The non-firm-initiated literature is structurally similar but methodologically more demanding. Because the firm did not choose the event, the researcher has fewer levers to manipulate: there is no internal documentation of the announcement timing, leakage is harder to rule out, and selection into "events that journalists write about" is itself a research question. The studies in Table \@ref(tab:event-study-non-firm) tackle this in different ways, some focus on regulator-announced events with a clean publication date, others on negative shocks where the firm's response is partly endogenous to the event itself. Section \@ref(sec-voluntary-involuntary-events) returns to this split and shows how it changes what the abnormal return estimates.

| **Event Type**                          | **Studies**                                                                                                                                                      |
|-----------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Regulatory Decisions**                | [@sorescu2003] (FDA approvals), [@rao2008fruits] (FDA approvals), [@tipton2009regulatory] (deceptive advertising regulation)                                     |
| **Media Coverage & Consumer Reactions** | [@jacobson2009financial] (customer satisfaction score release), [@chen2012third] (third-party movie reviews), [@tellis2007] (quality reviews by Walter Mossberg) |
| **Economic & Market Shocks**            | [@gielens2008dancing] (Walmart's entry into the UK), [@xiong2013asymmetric] (asymmetric news impact), [@pandey2005relationship] (diversity elite list)           |
| **Consumer & Industry Recognitions**    | [@balasubramanian2005impact] (high-quality achievements), [@fornell2006customer] (customer satisfaction), [@ittner2009commentary] (customer satisfaction)        |
| **Financial & Market Reactions**        | [@boyd2008market] (indirect ties), [@karniouchina2009impact] (*Mad Money* with Jim Cramer), [@bhagat1998shareholder] (litigation)                                |
| **Product & Service Failures**          | [@chen2009does] (product recalls), [@gao2015should] (product recalls), [@malhotra2011evaluating] (data breach)                                                   |

Table: (\#tab:event-study-non-firm) Marketing event studies of non-firm-initiated activities, grouped by external event category.

The space of plausible event studies is far from exhausted. Major advertising campaigns, market entries, product recalls, and patent announcements are all candidate events whose informational content arrives with a clean timestamp and whose effect on firm value is in principle measurable. Whenever you encounter a setting where (a) the event is dated precisely, (b) market participants could plausibly update on it, and (c) you can construct a defensible counterfactual from the estimation window, the apparatus that follows in this chapter is in scope.

## Key Assumptions {#sec-key-assumptions}

The interpretation of an event study, whether descriptive or causal, rests on a small set of assumptions about how prices, information, and the firm's stakeholders interact. None of these are testable in the strong sense that randomization is, and each fails in identifiable ways. Reading the four assumptions below as licensing claims, each one buying you a specific interpretation, is more useful than reading them as a checklist.

The **Efficient Market Hypothesis** [@fama1970efficient] is the assumption the method rests on. It says that stock prices fully and instantly reflect publicly available information, so a measurable price reaction in the days surrounding an event is interpretable as the market's revaluation of the firm in light of the event's news content. When prices are semi-strong efficient and the news was not known before, the event window is exactly where the news shows up. When information leaks before the announcement or prices drift in the days after, the analyst must widen the window or accept that the estimated abnormal return is contaminated. EMH is not all-or-nothing in practice, and most modern event studies assume a semi-strong form (prices reflect public information) rather than a strong form (prices reflect all information including private signals).

The **stock market as a proxy for firm value** assumption says that the price of equity is a meaningful summary of the firm's value to its primary stakeholders. This is uncontroversial in finance applications where shareholders are the relevant audience. It is more contested in marketing or management applications, where the relevant audience is sometimes customers, employees, or regulators, and where firm value to those stakeholders is not perfectly tracked by share prices. The closer the research question is to "what did this event do to shareholder wealth?", the better this assumption holds; the further it is from that question, the more the analyst should report alternative outcome measures alongside abnormal returns.

The **sharp event-effect assumption** requires that the event causes an immediate and concentrated price reaction. If the market reacts gradually over several months, no plausible event window will isolate the effect; if the market anticipates the event, the price has already moved before the window opens. The assumption is most credible for events with precise timestamps that the market could not have anticipated (regulatory rulings on a fixed announcement date, court verdicts, corporate disclosures with mandated reporting calendars). It is least credible for events whose probability of occurrence was already partially priced in, in which case the abnormal return measures the surprise component, not the full effect of the event.

The **proper calculation of expected returns** is what gives the abnormal return a benchmark. The mechanics matter: a market model with the wrong factor specification, an estimation window that includes a structural break, or a beta estimated on a thin sample will all produce expected returns that misstate the counterfactual price path. The downstream consequence is that the abnormal return is only as clean as the expected-return model. We return to this point in the [expected return calculation section](#sec-expected-return-calculation) and the [econometric event-study designs section](#sec-econometric-event-study-designs).

These four assumptions together support a *descriptive* claim, that the abnormal return measures the price reaction to the event window. Promoting that descriptive claim to a *causal* claim, that the event itself caused the price reaction, requires the additional design-level assumptions discussed at the start of this chapter: no contemporaneous confounding events, no anticipation, and a benchmark model that is correctly specified throughout the estimation window. Modern empirical practice typically pairs the event-study machinery with an explicit quasi-experimental design ([Regression Discontinuity](#sec-regression-discontinuity), [examiner IV](#sec-examiner-design), or [Difference-in-Differences](#sec-difference-in-differences)) so that the causal claim does not rest on the four assumptions above alone.

## Steps for Conducting an Event Study

### Step 1: Event Identification

An event study examines how a particular event affects a firm's stock price, assuming that stock markets incorporate new information efficiently. The event must influence either the firm's expected cash flows or discount rate [@sorescu2017, p. 191].

**Common Types of Events Analyzed**

Table \@ref(tab:event-study-event-categories) lists the broad event categories most often analyzed and gives concrete examples of each.

| **Event Category**           | **Examples**                                                                                                                                   |
|------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------|
| **Corporate Actions**        | Dividends, mergers & acquisitions (M&A), stock buybacks, name changes, brand extensions, sponsorships, product launches, advertising campaigns |
| **Regulatory Changes**       | New laws, taxation policies, financial deregulation, trade agreements                                                                          |
| **Market Events**            | Privatization, nationalization, entry/exit from major indices                                                                                  |
| **Marketing-Related Events** | Celebrity endorsements, new product announcements, media reviews                                                                               |
| **Crisis & Negative Shocks** | Product recalls, data breaches, lawsuits, financial fraud scandals                                                                             |

Table: (\#tab:event-study-event-categories) Broad categories of events analyzed in event studies and representative examples of each.

To systematically identify events, researchers use **WRDS S&P Capital IQ Key Developments**, which tracks U.S. and international corporate events.

------------------------------------------------------------------------

### Step 2: Define the Event and Estimation Windows

#### (A) Estimation Window ($T_0 \to T_1$)

The estimation window is used to compute normal (expected) returns before the event. Table \@ref(tab:event-study-estimation-window) summarizes common choices in the literature.

| **Study**              | **Estimation Window**                                                |
|------------------------|----------------------------------------------------------------------|
| [@johnston2007review]  | 250 days before the event, with a 45-day gap before the event window |
| [@wiles2012effect]     | 90-trading-day estimation window ending 6 days before the event      |
| [@sorescu2017, p. 194] | 100 days before the event                                            |

Table: (\#tab:event-study-estimation-window) Estimation-window choices used in representative event-study papers.

> **Leakage Concern**: To avoid biases from information leaking before the event, researchers should check broad news sources (e.g., LexisNexis, Factiva, RavenPack) for pre-event rumors.

------------------------------------------------------------------------

#### (B) Event Window ($T_1 \to T_2$)

The event window captures the market's reaction to the event. The selection of an appropriate window length depends on event type and information speed; Table \@ref(tab:event-study-event-window) reports choices used in the literature.

| **Study**                                                          | **Event Window**  |
|--------------------------------------------------------------------|-------------------|
| [@balasubramanian2005impact; @boyd2010chief; @fornell2006customer] | **1-day window**  |
| [@raassens2012market; @sood2009innovations]                        | **2-day window**  |
| [@cornwell2005relationship; @sorescu2007some]                      | **Up to 10 days** |

Table: (\#tab:event-study-event-window) Event-window lengths used in representative event-study papers.

------------------------------------------------------------------------

#### (C) Post-Event Window ($T_2 \to T_3$)

Used to assess long-term effects on stock prices.

------------------------------------------------------------------------

### Step 3: Compute Normal vs. Abnormal Returns

The abnormal return measures how much the stock price deviates from its expected return:

$$
\text{AR}_{it} = R_{it} - E(R_{it} \mid X_t)
$$

where:

-   $\text{AR}_{it}$ = abnormal return for firm $i$ at time $t$

-   $R_{it}$ = realized (dividend-adjusted) return

-   $E(R_{it} \mid X_t)$ = expected return given the conditioning information $X_t$ (typically the market or factor returns over the estimation window)

------------------------------------------------------------------------

#### (A) Statistical Models for Expected Returns

These models assume jointly normal and independently distributed returns.

1.  **Constant Mean Return Model**\
    $$ E(R_{it}) = \frac{1}{T} \sum_{t=T_0}^{T_1} R_{it} $$
2.  **Market Model**\
    $$ R_{it} = \alpha_i + \beta_i R_{mt} + \epsilon_{it} $$
3.  **Adjusted Market Return Model**\
    $$ E(R_{it}) = R_{mt} $$

------------------------------------------------------------------------

#### (B) Economic Models for Expected Returns

1.  **Capital Asset Pricing Model (CAPM)**\
    $$ E(R_{it}) = R_f + \beta (R_m - R_f) $$
2.  **Arbitrage Pricing Theory (APT)**\
    $$ E(R_{it}) = \lambda_0 + b_{i1} \lambda_1 + b_{i2} \lambda_2 + \dots + b_{in} \lambda_n $$
    where $b_{ik}$ is the loading of stock $i$ on factor $k$ and $\lambda_k$ is the premium of that factor.

------------------------------------------------------------------------

### Step 4: Compute Cumulative Abnormal Returns

Once abnormal returns are computed, we aggregate them over the event window:

$$
CAR_{i} = \sum_{t=T_{\text{event, start}}}^{T_{\text{event, end}}} AR_{it}
$$

For multiple firms, compute the Average Cumulative Abnormal Return (ACAR):

$$
ACAR = \frac{1}{N} \sum_{i=1}^{N} CAR_{i}
$$

------------------------------------------------------------------------

### Step 5: Statistical Tests for Significance

To determine if abnormal returns are statistically significant, use:

1.  T-Test for Abnormal Returns $$ t = \frac{\overline{CAR}}{\sigma(CAR)/\sqrt{N}} $$
2.  Bootstrap & Monte Carlo Simulations
    -   Used when returns are non-normally distributed.

------------------------------------------------------------------------

## Event Studies in Marketing

A key challenge in marketing-related event studies is determining the appropriate dependent variable [@skiera2017should]. Traditional event studies in finance use cumulative abnormal returns (CAR) on shareholder value ($CAR^{SHV}$). However, marketing events primarily affect a firm's operating business, rather than its total shareholder value, leading to potential distortions if financial leverage is ignored.

According to valuation theory, a firm's shareholder value ($SHV$) consists of three components [@schulze2012linking]:

$$
SHV = \text{Operating Business Value} + \text{Non-Operating Assets} - \text{Debt}
$$

Many marketing-related events primarily impact operating business value (e.g., brand perception, customer satisfaction, advertising efficiency), while non-operating assets and debt remain largely unaffected.

Ignoring firm-specific leverage effects in event studies can cause:

-   Inflated impact for firms with high debt.
-   Deflated impact for firms with large non-operating assets.

Thus, it is recommended that both $CAR^{OB}$ and $CAR^{SHV}$ be reported, with justification for which is most appropriate.

Few marketing event studies bring financial structure into the analysis. @gielens2008dancing are an exception. They study Walmart's entry into the United Kingdom, measure leverage as the ratio of debt to total assets, and find that the entry hurt more leveraged retailers more. When leverage is left out, the implicit assumption is that it is uncorrelated with the event of interest, which is rarely defended.

------------------------------------------------------------------------

### Definition

1.  **Cumulative Abnormal Return on Shareholder Value** ($CAR^{SHV}$)

$$
CAR^{SHV} = \sum_t AR_{t} \approx \frac{\text{Abnormal change in shareholder value}}{SHV}
$$

-   Shareholder Value ($SHV$): Market capitalization, defined as:

    $$
    SHV = \text{Share Price} \times \text{Shares Outstanding}
    $$

2.  **Cumulative Abnormal Return on Operating Business** ($CAR^{OB}$)

To correct for leverage effects, $CAR^{OB}$ is calculated as:

$$
CAR^{OB} = \frac{CAR^{SHV}}{\text{Leverage Effect}}
$$

where:

$$
\text{Leverage Effect} = \frac{\text{Operating Business Value}}{\text{Shareholder Value}}
$$

Key Relationships:

-   Operating Business Value = $SHV -$ Non-Operating Assets $+$ Debt.
-   Leverage Effect ($LE$) measures how a 1% change in operating business value translates into shareholder value movement.

3.  **Leverage Effect vs. Leverage Ratio**

Leverage Effect ($LE$) is not the same as the leverage ratio, which is typically:

$$
\text{Leverage Ratio} = \frac{\text{Debt}}{\text{Firm Size}}
$$

where firm size can be:

-   Book value of equity

-   Market capitalization

-   Total assets

-   Debt + Equity

------------------------------------------------------------------------

### When Can Marketing Events Affect Non-Operating Assets or Debt?

While most marketing events impact operating business value, in rare cases they also influence non-operating assets and debt (Table \@ref(tab:event-study-financial-structure)).

| Marketing Event                                       | Impact on Financial Structure       |
|-------------------------------------------------------|-------------------------------------|
| Excess Pre-ordering [@hall2004determinants]           | Affects short-term debt             |
| CMO Turnover [@berger1997managerial]                  | Higher debt due to manager turnover |
| Unique Product Development [@bhaduri2002determinants] | Alters debt levels                  |

Table: (\#tab:event-study-financial-structure) Marketing events that can affect a firm's non-operating assets or debt rather than operating value.

These exceptions highlight why controlling for financial structure is crucial in event studies.

------------------------------------------------------------------------

### Calculating the Leverage Effect

We can express leverage effect ($LE$) as:

$$
\begin{aligned}
LE &= \frac{\text{Operating Business Value}}{\text{Shareholder Value}} \\
&= \frac{(\text{SHV} - \text{Non-Operating Assets} + \text{Debt})}{\text{SHV}} \\
&= \frac{prcc_f \times csho - ivst + dd1 + dltt + pstk}{prcc_f \times csho}
\end{aligned}
$$

where:

-   $prcc_f$ = Share price

-   $csho$ = Common shares outstanding

-   $ivst$ = Short-term investments (Non-Operating Assets)

-   $dd1$ = Long-term debt due in one year

-   $dltt$ = Long-term debt

-   $pstk$ = Preferred stock

------------------------------------------------------------------------

### Computing Leverage Effect from Compustat Data

Figure \@ref(fig:es-leverage-effect-distribution-1) shows the distribution of the leverage effect across Compustat firms and years, up to its 99th percentile. A few observations with a very small market value reach values above 250,000, so the full range would hide the shape of the distribution. Figure \@ref(fig:es-leverage-effect-distribution-2) shows its within-firm coefficient of variation across years.


``` r
# Load required libraries
library(tidyverse)


# Load dataset
df_leverage_effect <- read.csv("data/leverage_effect.csv.gz") %>%
    
    # Filter active firms
    filter(costat == "A") %>%
    
    # Drop missing values
    drop_na() %>%
    
    # Compute Shareholder Value (SHV)
    mutate(shv = prcc_f * csho) %>%
    
    # Compute Operating Business Value (OBV)
    mutate(obv = shv - ivst + dd1 + dltt + pstk) %>%
    
    # Compute Leverage Effect
    mutate(leverage_effect = obv / shv) %>%
    
    # Remove infinite values and non-positive leverage effects
    filter(is.finite(leverage_effect), leverage_effect > 0) %>%
    
    # Compute within-firm statistics
    group_by(gvkey) %>%
    mutate(
        within_mean_le = mean(leverage_effect, na.rm = TRUE),
        within_sd_le = sd(leverage_effect, na.rm = TRUE)
    ) %>%
    ungroup()

# Summary statistics
mean_le <- mean(df_leverage_effect$leverage_effect, na.rm = TRUE)
max_le <- max(df_leverage_effect$leverage_effect, na.rm = TRUE)

# Plot histogram of leverage effect, up to the 99th percentile
le_cap <- quantile(df_leverage_effect$leverage_effect, 0.99)
hist(
    df_leverage_effect$leverage_effect[df_leverage_effect$leverage_effect <= le_cap],
    main = "Distribution of Leverage Effect",
    xlab = "Leverage Effect",
    col = "blue",
    breaks = 50
)
```

<div class="figure" style="text-align: center">
<img src="33-event-study_files/figure-html/es-leverage-effect-distribution-1.png" alt="Histogram of the leverage effect from 0 to about 11, strongly skewed to the right. The tallest bars lie just around 1, where debt net of investments is small relative to market value, and counts fall quickly beyond 2." width="90%" />
<p class="caption">(\#fig:es-leverage-effect-distribution-1)Distribution of the leverage effect across Compustat firms and years, up to the 99th percentile.</p>
</div>

``` r

# Compute coefficient of variation (CV)
cv_le <-
    sd(df_leverage_effect$leverage_effect, na.rm = TRUE) / mean_le * 100

# Plot within-firm coefficient of variation histogram
df_leverage_effect %>%
    group_by(gvkey) %>%
    slice(1) %>%
    ungroup() %>%
    mutate(cv = within_sd_le / within_mean_le) %>%
    pull(cv) %>%
    hist(
        main = "Within-Firm Coefficient of Variation",
        xlab = "CV",
        col = "red",
        breaks = 30
    )
```

<div class="figure" style="text-align: center">
<img src="33-event-study_files/figure-html/es-leverage-effect-distribution-2.png" alt="Histogram that is strongly skewed to the right. About 4,300 firms have a coefficient of variation below 0.2 and about 1,900 lie between 0.2 and 0.4. Counts then fall quickly, with a thin tail that reaches about 7." width="90%" />
<p class="caption">(\#fig:es-leverage-effect-distribution-2)Within-firm coefficient of variation of the leverage effect across years, over Compustat firms. The spread is what makes a single pooled leverage adjustment inadequate: the quantity varies enough within a firm over time that using one firm-level number imports error into every abnormal return computed from it.</p>
</div>

## Economic Significance

The total wealth gain (or loss) resulting from a marketing event is given by:

$$
\Delta W_t = CAR_t \times MKTVAL_0
$$

where:

-   $\Delta W_t$ = Change in firm value (gain or loss).
-   $CAR_t$ = Cumulative abnormal return up to date $t$.
-   $MKTVAL_0$ = Market value of the firm before the event window.

**Interpretation:**

-   If $\Delta W_t > 0$: The event increased firm value.
-   If $\Delta W_t < 0$: The event decreased firm value.
-   The magnitude of $\Delta W_t$ reflects the economic impact of the marketing event in dollar terms.

By computing $\Delta W_t$, researchers can translate stock market reactions into tangible financial implications, helping assess the real-world significance of marketing decisions.

------------------------------------------------------------------------

Figure \@ref(fig:es-wealth-change-distribution) shows the simulated distribution of dollar wealth change $\Delta W_t$ across 100 firms drawn from a normal CAR distribution and a uniform pre-event market value.


``` r
set.seed(123)
# Load necessary libraries
library(tidyverse)

# Simulated dataset of event study results
df_event_study <- tibble(
    firm_id = 1:100,
    # 100 firms
    CAR_t = rnorm(100, mean = 0.02, sd = 0.05),
    # Simulated CAR values
    MKTVAL_0 = runif(100, min = 1e8, max = 5e9)  # Market value in dollars
)

# Compute total wealth gain/loss
df_event_study <- df_event_study %>%
    mutate(wealth_change = CAR_t * MKTVAL_0)

# Summary statistics of economic impact
summary(df_event_study$wealth_change)
#>       Min.    1st Qu.     Median       Mean    3rd Qu.       Max. 
#> -164794463  -10764447   36471232   64477244   90816265  635512092

# Histogram of total wealth gain/loss
hist(
    df_event_study$wealth_change,
    main = "Distribution of Wealth Change from Event",
    xlab = "Wealth Change ($)",
    col = "blue",
    breaks = 30
)
```

<div class="figure" style="text-align: center">
<img src="33-event-study_files/figure-html/es-wealth-change-distribution-1.png" alt="Histogram of wealth changes from about minus 165 million to 635 million dollars. Most firms fall between about minus 60 million and 140 million dollars. The tallest bar, with 13 firms, sits just above zero, near 50 million dollars. The right tail is longer and thinner than the left, with one firm above 600 million dollars." width="90%" />
<p class="caption">(\#fig:es-wealth-change-distribution)Distribution of simulated dollar wealth change from a marketing event across 100 firms, computed as CAR times pre-event market value.</p>
</div>

------------------------------------------------------------------------

## Testing in Event Studies {#sec-testing-in-event-studies}

### Statistical Power in Event Studies

Statistical power refers to the ability to detect a true effect (i.e., identify significant abnormal returns) when one exists.

Power increases with:

-   More firms in the sample → reduces variance and increases reliability.
-   Fewer days in the event window → avoids contamination from other confounding factors.

Trade-Off:

-   A longer event window captures delayed market reactions but risks contamination from unrelated events.
-   A shorter event window reduces noise but may miss slow adjustments in stock prices.

Thus, an optimal event window balances precision (avoiding confounds) and completeness (capturing true market reaction).

### Three Problems a Test Must Survive {#sec-es-three-problems}

Every test in this section compares an average abnormal return with an estimate of its sampling variation. The tests differ in where they get that estimate, and each source fails under a different condition. Three conditions settle most choices.

1.  **Event-induced variance.** Events often make returns more volatile, so the variance measured in the estimation window understates the variance of event-window returns. A test that scales by the estimation-window variance rejects a true null too often. Tests that re-estimate the variance from the cross-section of event-window CARs, the cross-sectional $t$ and BMP, are immune to this [@boehmer1991eventstudy].
2.  **Cross-sectional correlation.** Events that share calendar dates share industry and other common shocks that the expected-return model does not remove, so their abnormal returns are correlated and the sample carries less information than its $N$ suggests. If the $N$ abnormal returns have average pairwise correlation $\bar r$, a test that assumes independence understates the variance of the mean CAR by the factor $(1 + (N - 1)\bar r)/(1 - \bar r)$ [@kolari2010event]. The factor grows with $N$, so a larger sample makes the problem worse, not better.
3.  **Non-normality.** Daily abnormal returns are fat-tailed and skewed, and long-horizon BHARs are strongly right-skewed. Mean-based tests lean on the central limit theorem, and skewness slows its arrival. Rank and generalized sign tests do not need normality [@corrado1989nonparametric; @cowan1992nonparametric; @kolari2011nonparametric], and the skewness-adjusted $t$ corrects the mean-based test for BHARs [@lyon1999improved].

Table \@ref(tab:es-test-robustness) maps the common tests onto the three problems. Each test name links to its help page in `eventstudyfin`.

| Test | Robust to | Breaks when |
|------|-----------|-------------|
| [`t`](https://mikenguyen13.github.io/eventstudyfin/reference/es_test_t.html) | Event-induced variance | Events share dates, CARs are skewed |
| [`patell`](https://mikenguyen13.github.io/eventstudyfin/reference/es_test_patell.html) | Unequal variance across firms | The event raises volatility, events share dates |
| [`bmp`](https://mikenguyen13.github.io/eventstudyfin/reference/es_test_bmp.html) | Event-induced variance, unequal variance across firms | Events share dates |
| [`kp`](https://mikenguyen13.github.io/eventstudyfin/reference/es_test_kp.html) | Event-induced variance, correlation of same-date events | Residuals are correlated but events fall on different dates (it over-corrects) |
| [`crude`](https://mikenguyen13.github.io/eventstudyfin/reference/es_test_crude.html) | Correlation of same-date events | The event raises volatility |
| [`cluster`](https://mikenguyen13.github.io/eventstudyfin/reference/es_test_cluster.html) | Correlation of same-date events, event-induced variance | There are fewer than about 20 distinct event dates |
| [`corrado`](https://mikenguyen13.github.io/eventstudyfin/reference/es_test_corrado.html) | Non-normality, correlation of same-date events | The event raises volatility |
| [`sign`](https://mikenguyen13.github.io/eventstudyfin/reference/es_test_sign.html) | Non-normality | Abnormal returns are skewed, events share dates |
| [`gen_sign`](https://mikenguyen13.github.io/eventstudyfin/reference/es_test_gen_sign.html) | Non-normality, skewness, event-induced variance | Events share dates |
| [`grank`](https://mikenguyen13.github.io/eventstudyfin/reference/es_test_grank.html) | Non-normality, event-induced variance, correlation of same-date events | None of the three. It tests CARs only, not BHARs |
| [`wilcoxon`](https://mikenguyen13.github.io/eventstudyfin/reference/es_test_wilcoxon.html) | Non-normality, if symmetric | Abnormal returns are skewed, events share dates |
| [`skew_adj_t`](https://mikenguyen13.github.io/eventstudyfin/reference/es_test_skew_adj_t.html) | Skewness, the main problem of BHARs | Tails are fat, events share dates |

Table: (\#tab:es-test-robustness) Event-study test statistics by the problems they survive and the conditions that break them. Names are the `test` arguments of `eventstudyfin::es_test()`.

The subsections below explain the tests. Section \@ref(sec-es-running-tests) runs them and checks the three problems on a sample, Section \@ref(sec-es-wrong-test-cost) measures what each test costs when its problem is present, and Section \@ref(sec-es-common-mistakes) collects the mistakes that follow from ignoring them.

### Parametric Tests

@brown1985using provide evidence that parametric tests perform well even under non-normality, as long as the sample includes at least five securities. This is because the distribution of the average abnormal return converges to normality as the sample size increases.

#### Power of Parametric Tests

The power to detect significant abnormal returns depends on three features of the sample [@mackinlay1997event]:

-   Sample size: More firms improve statistical power.
-   Magnitude of abnormal returns: Larger effects are easier to detect.
-   Variance of abnormal returns across firms: Lower variance increases power.

#### T-Test for Abnormal Returns

By applying the [Central Limit Theorem], we can use the t-test for abnormal returns:

$$
\begin{aligned}
t_{CAR} &= \frac{\overline{CAR_{it}}}{\sigma (CAR_{it})/\sqrt{n}} \\
t_{BHAR} &= \frac{\overline{BHAR_{it}}}{\sigma (BHAR_{it})/\sqrt{n}}
\end{aligned}
$$

**Assumptions:**

-   Abnormal returns follow a normal distribution.

-   Variance is equal across firms.

-   No cross-sectional correlation in abnormal returns.

If these assumptions do not hold, the t-test will be misspecified, leading to unreliable inference.

Misspecification may occur due to:

-   **Heteroskedasticity** (unequal variance across firms).

-   **Cross-sectional dependence** (correlation in abnormal returns across firms).

-   **Non-normality** of abnormal returns (though event study design often forces normality).

Because it takes its variance from the cross-section of event-window CARs, the cross-sectional $t$ survives event-induced variance but not cross-sectional dependence. [Patell Standardized Residuals](#patell-standardized-residual-psr) address a different problem, unequal variance across firms, and do so with the estimation-window variance, which makes them vulnerable to event-induced variance (Section \@ref(sec-bmp-test)).

------------------------------------------------------------------------

#### Patell Standardized Residual {#patell-standardized-residual-psr}

@patell1976corporate developed the [Patell Standardized Residuals](#patell-standardized-residual-psr) (PSR), which standardizes abnormal returns to correct for estimation errors.

Since the market model relies on observations outside the event window, it introduces prediction errors beyond true residuals. PSR corrects for this:

$$
SAR_{it} = \frac{\hat{u}_{it}}{s_i \sqrt{C_{it}}}
$$

where:

-   $\hat{u}_{it}$ = estimated residual from the market model.
-   $s_i$ = standard deviation of residuals from the estimation period.
-   $C_{it}$ = correction factor accounting for estimation period variation.

The correction factor ($C_{it}$) is:

$$
C_{it} = 1 + \frac{1}{T} + \frac{(R_{mt} - \bar{R}_m)^2}{\sum_t (R_{mt} - \bar{R}_m)^2}
$$

where:

-   $T$ = number of observations in the estimation period.
-   $R_{mt}$ = market return at time $t$.
-   $\bar{R}_m$ = mean market return.

This correction ensures abnormal returns are properly scaled, reducing bias from estimation errors.

------------------------------------------------------------------------

#### Boehmer-Musumeci-Poulsen Standardized Cross-Sectional Test {#sec-bmp-test}

The Patell test corrects for prediction error in the estimation window but assumes the event-window variance equals the estimation-window variance. That assumption fails whenever the event itself perturbs return volatility, which is the norm rather than the exception: corporate-action announcements, regulatory shocks, and major news releases all tend to widen the cross-section of returns on the announcement date relative to ordinary trading days. @boehmer1991eventstudy show that ignoring this *event-induced variance* causes the Patell test to reject the null too often, sometimes dramatically so, and propose a standardized cross-sectional statistic that absorbs the shift. The BMP test divides the mean of the Patell-standardized abnormal returns by its standard error, estimated from the cross-section of those standardized returns within the event window, so any common increase in variance is scaled out. In simulation studies and empirical comparisons it has displaced Patell as the default short-window test for any sample where the event might plausibly shift variance, which is almost all of them.

@harrington2007all extend the logic one step further by showing analytically that *any* cross-sectional heterogeneity in event effects, not just an aggregate variance shift, mechanically inflates event-window variance relative to the estimation window. Their recommendation, which is now standard, is to use BMP-style tests as the default even when no aggregate variance shift is suspected, because firm-level heterogeneity in the underlying effect is virtually unavoidable in real samples.

#### Kolari-Pynnonen Adjusted Tests for Cross-Sectional Correlation {#sec-kolari-pynnonen-test}

BMP corrects for event-induced variance but still treats abnormal returns as independent across firms. When events cluster in calendar time, as they routinely do for sector regulations, market-wide announcements, or industry shocks, abnormal returns across firms share a common factor that the independence assumption ignores. @kolari2010event show that this cross-sectional correlation biases the BMP statistic upward and propose a one-line correction: multiply the BMP statistic by $\sqrt{(1 - \bar{r}) / (1 + (n-1) \bar{r})}$, where $\bar{r}$ is the average pairwise correlation of estimation-window residuals across the $n$ sample firms. The adjusted statistic, often labeled ADJ-BMP or the Kolari-Pynnonen test, restores correct rejection rates in clustered-event samples and reduces to BMP exactly when residuals are uncorrelated.

@kolari2011nonparametric provide a companion generalized rank test (GRANK) that is simultaneously robust to event-induced volatility, cross-sectional correlation, and non-normality, making it the most defensible nonparametric default for short-window studies. The progression Patell to BMP to ADJ-BMP/GRANK now defines best-practice inference: pick the test whose robustness profile matches the threats present in the sample, and report results across multiple tests when they disagree.

#### Contaminated Estimation Windows {#sec-contaminated-estimation}

A subtler inferential problem arises when the estimation window itself is dirty. Serial acquirers, repeat issuers, or firms in industries with frequent news flow violate the implicit assumption that the estimation window contains only "normal" return generation. @aktas2007event study the problem, which mainly inflates the residual variance and distorts the test, and propose a two-state market-model adjustment that downweights estimation-window observations contaminated by other firm-specific news. The fix is most consequential for samples of serial acquirers and for firms in M&A-active industries, where the convention of fitting the market model on the most recent 250 days routinely overlaps other event windows.

------------------------------------------------------------------------

### Non-Parametric Tests

Non-parametric tests do not assume a specific return distribution, making them robust to non-normality and heteroskedasticity. They are not robust to the other two problems by default. A rank test that takes its scale from the estimation window inherits the event-induced variance problem, and a test on the cross-section of CARs, such as the sign test, still treats events as independent (Table \@ref(tab:es-test-robustness)).

#### Sign Test

The Sign Test assumes symmetric abnormal returns around zero.

-   Null hypothesis ($H_0$): Equal probability of positive and negative abnormal returns.
-   Alternative hypothesis ($H_A$): More positive (or negative) abnormal returns than expected.

#### Wilcoxon Signed-Rank Test

The Wilcoxon Signed-Rank Test uses the size of each abnormal return as well as its sign. Under the null it assumes the abnormal returns are symmetric around zero, so skewness breaks it just as it breaks the sign test.

-   Use case: Detects shifts in the distribution of abnormal returns.

-   More powerful than the sign test when return magnitudes matter.

#### Generalized Sign Test

A more advanced sign test, comparing the proportion of positive abnormal returns to historical norms, proposed by @cowan1992nonparametric. Instead of assuming that half of all abnormal returns are positive, it uses each firm's own share of positive abnormal returns in the estimation window as the null proportion, which corrects the skewness that makes the plain sign test misspecified for daily returns. Section \@ref(sec-csr-materiality-replication) gives the formula and reproduces the statistic for every published cell of a recent replication from nothing but the authors' deposit.

#### Corrado Rank Test

The Corrado Rank Test [@corrado1989nonparametric] is a rank-based test for abnormal returns.

-   Advantage: Accounts for cross-sectional dependence.

-   More robust than the t-test under non-normality.

-   Weakness: Ranks each day against the event's estimation window, so it over-rejects when the event raises volatility.

### Running the Tests {#sec-es-running-tests}

`eventstudyfin` runs every test in Table \@ref(tab:es-test-robustness) from one fitted model in three steps. `es_data()` aligns returns and event dates on a trading calendar and sets the windows, by default an estimation window of trading days $(-250, -11)$ and an event window of $(-10, 10)$. `es_fit()` estimates the expected-return model on each event's estimation window. `es_test()` computes the statistics over a test window, by default the three days $(-1, 1)$. The bundled data `sim_returns` and `sim_events` hold 40 firms with one event each, spread over a year, simulated with normal shocks, constant volatility and a 1.5 percent abnormal return on day 0.




``` r
# pak::pak("mikenguyen13/eventstudyfin")
library(eventstudyfin)

d <- es_data(sim_returns, sim_events, market = "mkt")
fit <- es_fit(d, model = "market")
es_test(fit, test = c("t", "patell", "bmp", "kp", "corrado", "gen_sign", "grank"),
        window = c(-1, 1))[c("test", "estimate", "statistic", "p_value")]
#> # A tibble: 7 × 4
#>   test     estimate statistic  p_value
#>   <chr>       <dbl>     <dbl>    <dbl>
#> 1 t          0.0186      3.14 0.00322 
#> 2 patell     0.0186      3.73 0.000190
#> 3 bmp        0.0186      3.46 0.00133 
#> 4 kp         0.0186      3.45 0.00137 
#> 5 corrado    0.0186      3.28 0.00105 
#> 6 gen_sign   0.0186      2.82 0.00483 
#> 7 grank      0.0186      3.12 0.00204
```

These seven tests are the default battery of `es_test()`: the cross-sectional $t$, Patell, BMP and KP, which correct Patell for event-induced variance and then for cross-sectional correlation, and three nonparametric tests. The estimate is the same mean CAR in every row, because the tests differ only in how they judge it. Here all seven reject. Whether they deserve trust is a separate question, which `es_diagnose()` answers by measuring each problem on the sample.


``` r
es_diagnose(fit)
#> <es_diagnose> Market model, CAR (-1,1), 40 events, checked for 5% tests
#>   ok correlation      variance inflation                 1.001  size 5.0%
#>   ok kp_calibration   KP / actual variance factor        1.005  size 4.9%
#>   ok event_variance   SCAR variance ratio                1.164  size 6.9%
#>   ok autocorrelation  residual lag-1 autocorrelation    -0.010  size 4.9%
#>   ok skewness         skewness                          -0.133
#>   ok tails            excess kurtosis                    0.345
#>   ok sample_size      events                                40
#>   ok event_dates      distinct event dates                  34
#>   ok thin_trading     share of zero returns              0.000
#> Tests robust to every flagged problem: t, crude, patell, cluster, bmp, kp, adj_patell, corrado, cz_sign, sign, gen_sign, grank, wilcoxon, skew_adj_t, hall, permutation, dutta, date_portfolio, kp_overlap, pw, sq, grank_z, egls, egls_z, lamb, crs, pooled, fama_macbeth
#> Rules of thumb, not guarantees: es_placebo() measures each test's size on your data.
```

Where a problem inflates the variance of the mean CAR, `es_diagnose()` converts it into the rejection rate a nominal 5 percent test would have if it ignored the problem, and flags the check when that rate exceeds 10 percent. It lists the tests each flagged problem invalidates and ends with the tests that survive all of them. Nothing is flagged here, as expected from independent firms, normal shocks and constant volatility, so the seven tests agree for good reason. The skewness and tail checks are rules of thumb rather than size calculations. [`es_placebo()`](https://mikenguyen13.github.io/eventstudyfin/reference/es_placebo.html) measures the size of each test directly, on placebo event dates drawn from the sample's own returns.

### What the Wrong Test Costs {#sec-es-wrong-test-cost}

@brown1985using measured the specification of event-study tests by simulation: draw many samples in which the null is true, run each test, and count rejections. A correctly specified 5 percent test rejects in about 5 percent of samples. `eventstudyfin` ships the results of such an experiment as `bw_results`, with returns simulated from a known model rather than drawn from CRSP: 500 samples of 50 events each, a market model and a one-day test window, in a baseline scenario and two scenarios that switch on the problems of Section \@ref(sec-es-three-problems). Table \@ref(tab:es-bw-size) shows the rejection rates when the true abnormal return is zero.


``` r
bw_results |>
  filter(abnormal == 0) |>
  select(test, scenario, rejection_rate) |>
  pivot_wider(names_from = scenario, values_from = rejection_rate) |>
  knitr::kable(
    digits = 3,
    col.names = c("Test", "Normal", "Fat tails, 2x event variance", "Same date, correlation 0.2"),
    caption = "Size of event-study tests: the share of 500 simulated samples of 50 events in which a nominal 5 percent test rejects a true null of zero abnormal return. Market model, one-day test window. Given the simulation error, rates between about 3 and 7 percent are consistent with correct size. Source: the Brown-Warner simulation stored in eventstudyfin."
  )
```



Table: (\#tab:es-bw-size)Size of event-study tests: the share of 500 simulated samples of 50 events in which a nominal 5 percent test rejects a true null of zero abnormal return. Market model, one-day test window. Given the simulation error, rates between about 3 and 7 percent are consistent with correct size. Source: the Brown-Warner simulation stored in eventstudyfin.

|Test       | Normal| Fat tails, 2x event variance| Same date, correlation 0.2|
|:----------|------:|----------------------------:|--------------------------:|
|t          |  0.040|                        0.042|                      0.576|
|patell     |  0.046|                        0.194|                      0.540|
|bmp        |  0.042|                        0.050|                      0.574|
|kp         |  0.044|                        0.046|                      0.054|
|corrado    |  0.042|                        0.102|                      0.044|
|gen_sign   |  0.042|                        0.060|                      0.504|
|grank      |  0.038|                        0.062|                      0.068|
|crude      |  0.046|                        0.178|                      0.046|
|sign       |  0.058|                        0.074|                      0.528|
|skew_adj_t |  0.048|                        0.080|                      0.590|



The first column is the baseline. With normal shocks, dispersed event dates and constant volatility, every test holds its size. The second column adds fat tails and doubles the variance on the event day. Patell and the crude dependence adjustment, which take their variance from the estimation window, now reject a true null 19.4 and 17.8 percent of the time, and the Corrado rank test, whose ranks are scaled by the same window, 10.2 percent. BMP, KP and the cross-sectional $t$ stay at 5 percent. The third column puts all 50 events on one date with a residual correlation of 0.2. Every test that treats events as independent now rejects more than half the time. BMP rejects in 57.4 percent of samples, close to the 59 percent implied by the variance factor of Section \@ref(sec-es-three-problems), $(1 + 49 \times 0.2)/(1 - 0.2) = 13.5$. KP, crude, Corrado and GRANK stay between 4 and 7 percent.

Only KP and GRANK hold their size in all three columns, and in this simulation robustness costs them little power. With a 0.5 percent abnormal return in the baseline scenario, KP and GRANK detect it in 47 and 46 percent of samples, against 47 percent for BMP (the rows of `bw_results` with a nonzero abnormal return).

### Common Mistakes {#sec-es-common-mistakes}

Each mistake below is an analysis that looks reasonable, followed by what reveals it and the fix.

1.  **Reporting Patell's Z for events that raise volatility.** Earnings announcements, mergers and regulatory rulings often widen the spread of returns on the event day, but Patell's Z [@patell1976corporate] still divides by the quieter estimation-window variance. The `event_variance` check of `es_diagnose()` reveals the problem by comparing the cross-sectional variance of standardized CARs with its null value, and Table \@ref(tab:es-bw-size) shows its cost: 19.4 percent rejections of a true null from a nominal 5 percent test. Report BMP or GRANK instead, or next to Patell when a replication has to reproduce it (Section \@ref(sec-csr-materiality-replication)).

2.  **Treating events that share a date as independent.** A regulation, court ruling or macroeconomic announcement that hits 50 firms on one day yields 50 correlated abnormal returns, not 50 independent ones. The `correlation` check of `es_diagnose()` estimates the residual correlation on the days the event windows share and converts it into the size of a test that ignores it. With a correlation of only 0.2, the $t$, BMP and sign tests reject a true null more than half the time (Table \@ref(tab:es-bw-size)). Use KP, GRANK or the crude adjustment instead, or the date-clustered `cluster` test when there are many event dates. KP is not a universal fix, though. It corrects with the average correlation over all pairs of events, so when events fall on different dates but their residuals still move together, it over-corrects and almost never rejects. The `kp_calibration` check flags that case, and the overlap-weighted `kp_overlap` test of @kolari2018event, which counts only the days two windows share, fixes it. Section \@ref(sec-cross-sectional-dependence) works through an example.

3.  **Treating "nonparametric" as "assumption-free".** Moving to a sign or rank test because returns are fat-tailed solves one problem and can leave the other two in place. The plain sign test assumes half of all abnormal returns are positive under the null, but right-skewed daily returns put fewer than half above zero even when the mean is zero [@cowan1992nonparametric]. The Corrado rank test ranks against the estimation window, so it over-rejects when the event raises volatility (10.2 percent in Table \@ref(tab:es-bw-size)). Both sign tests treat events as independent and reject more than half the time with same-date events. The `event_variance` and `correlation` checks name the tests each problem invalidates, and the share of positive abnormal returns in the estimation window shows how far the sign test's one half is off. The generalized sign test replaces one half with that share, and GRANK survives all three problems in the simulation.

4.  **Testing BHARs with the plain $t$.** Over a year or more, compounding makes BHARs right-skewed, and the mean-based $t$ then misstates significance [@barber1997firm; @lyon1999improved]. The `skewness` check of `es_diagnose()` with `measure = "bhar"` reveals it, as the example after this list shows. Use the skewness-adjusted $t$, which `es_test()` runs by default for BHARs, or its bootstrap version, `es_bootstrap(method = "skew_adj")` [@lyon1999improved]. Two limits remain. The adjustment over-rejects when tails are fat (8.0 percent in Table \@ref(tab:es-bw-size)), which the `tails` check flags. It also does nothing for correlation (59.0 percent with same-date events), a bigger threat at long horizons because holding periods overlap in calendar time. [Calendar-time portfolios](#sec-calendar-time-portfolio-abnormal-returns) absorb that overlap.

5.  **Letting a firm's other events into its estimation window.** For serial acquirers or quarterly earnings announcers, a 250-day estimation window that ends just before one event contains the firm's earlier events, whose large returns inflate the residual variance and can bias the market model [@aktas2007event]. `es_data()` reveals the overlap by marking each affected event as `"contaminated_estimation"` in `$events$overlap` and reporting how many estimation-window days it masked. Its default, `overlap = "mask"`, removes those days from the estimation window and keeps the event. Dropping the affected events instead costs power and, with periodic events, keeps only each firm's first one, which changes the estimand (Section \@ref(sec-es-exclusion-sim)).

The fourth mistake is easy to reproduce. Below, 80 events with no abnormal return are each held for a year against the market index.


``` r
lsim <- es_simulate(n_events = 80, pre_days = 260, post_days = 260, seed = 4)
fit_long <- es_fit(es_data(lsim$returns, lsim$events, market = "mkt",
                           estimation_window = c(-260, -21),
                           event_window = c(-20, 250), quiet = TRUE))
es_diagnose(fit_long, window = c(1, 250), measure = "bhar", benchmark = "market")
#> <es_diagnose> Market model, BHAR (1,250), 80 events, checked for 5% tests
#>   ok correlation      variance inflation                 0.994  size 4.9%
#>   !! skewness         skewness                           1.192
#>       BHARs are right-skewed (skewness 1.19). Mean-based tests and the plain sign test
#>       are biased. Use skew_adj_t, the generalized sign or rank tests (CARs), or
#>       es_bootstrap(method = "skew_adj").
#>       Unreliable: t, crude, patell, adj_patell, bmp, kp, kp_overlap, cluster, dutta, wilcoxon, date_portfolio, permutation, pw, crs, egls, egls_z, lamb, pooled, fama_macbeth, sign
#>   ok tails            excess kurtosis                    1.891
#>   ok sample_size      events                                80
#>   ok event_dates      distinct event dates                  72
#>   ok thin_trading     share of zero returns              0.000
#> Tests robust to every flagged problem: skew_adj_t, hall
#> Rules of thumb, not guarantees: es_placebo() measures each test's size on your data.
```

The BHARs are right-skewed even though no event moved prices, so the check flags every mean-based test, the plain $t$ among them, and keeps the skewness-adjusted $t$ among the survivors.

------------------------------------------------------------------------

## Sample in Event Studies

A practical question that often surprises newcomers to event studies is how few observations are typically involved. Marketing and finance applications routinely run on samples that would look anemic in other empirical traditions, and yet they regularly yield publishable, interpretable results. A glance at the published record gives a sense of the range. @markovitch2008findings work with 71 events at the small end of the distribution; @wiles2012effect have a more typical setup with 572 acquisition announcements and 308 disposal announcements; @borah2014make sit at the upper end with 3,552 events. The lesson is not that sample size doesn't matter, larger samples buy more power and tighter inference, but that the *signal* in an event study comes from the sharpness of the event window relative to normal-return variation, not from raw $N$. With clean events and a well-specified normal-return model, a few dozen carefully curated cases can yield results that would survive in a much larger study with noisier identification.

------------------------------------------------------------------------

## Confounders in Event Studies {#sec-confounders-event-studies}

A major challenge in event studies is controlling for confounding events, which could bias the estimation of abnormal returns.

### Types of Confounding Events

@mcwilliams1997event suggest excluding firms that experience other major events within a two-day window around the focal event. These include:

-   Financial announcements: Earnings reports, stock buybacks, dividend changes, IPOs.
-   Corporate actions: Mergers, acquisitions, spin-offs, stock splits, debt defaults.
-   Executive changes: CEO/CFO resignations or appointments.
-   Operational changes: Layoffs, restructurings, lawsuits, joint ventures.

@fornell2006customer recommend:

-   One-day event period: The date when Wall Street Journal publishes the ACSI announcement.
-   Five-day window (before and after the event) to rule out other news (from PR Newswires, Dow Jones, Business Wires).

Events controlled for include:

-   M&A, spin-offs, stock splits.

-   CEO or CFO changes.

-   Layoffs, restructurings, lawsuits.

A useful data source for identifying confounding events is **Capital IQ's Key Developments**, which captures almost all important corporate events. For U.S. firms, event-driven Form 8-K items, dated by the underlying event as well as by the filing, give a free, rule-based screen (Section \@ref(sec-8k-events)).

------------------------------------------------------------------------

### Should We Exclude Confounded Observations?

@sorescu2017 investigated confounding events in short-term event windows using:

-   RavenPack dataset (2000-2013).

-   3-day event windows for 3,982 US publicly traded firms.

**Key Findings:**

-   The difference between the full sample and the sample without confounded events was statistically insignificant.
-   **Conclusion:** Excluding confounded observations **may not be necessary** in short-term event studies.

**Why?**

-   Selection bias risk: Researchers may selectively exclude events, introducing bias.
-   Increasing exclusions over time: As time progresses, more events need to be excluded, reducing statistical power.
-   Short-term windows minimize confounder effects. 

------------------------------------------------------------------------

### Simulation Study: Should We Exclude Correlated and Uncorrelated Events? {#sec-es-exclusion-sim}

Whether to drop focal events that share their window with other news is a question about bias, not only about power. Dropping them helps when the other news moves prices on average. It hurts when the confounded events would have reacted differently to the focal news itself, because the remaining sample then answers a different question. A simulation makes the trade-off concrete.

Each simulated sample has 1,000 focal events. A focal event's measured CAR is its own effect, plus the return to any other news released in the same window, plus noise with a standard deviation of 2%. Thirty percent of focal events carry **correlated** news that co-occurs with them, such as an earnings release timed with a product launch. Scenario D instead adds **uncorrelated** news categories, each of which touches an event independently with probability 2%, as a long screen of Key Developments categories would. For each scenario we draw 300 samples and compare the mean CAR under each exclusion rule with the true average effect of all focal events.


``` r
library(dplyr)
library(ggplot2)

set.seed(42)
n_events <- 1000 # focal events per sample
n_sims   <- 300  # simulated samples per scenario
p_conf   <- 0.3  # share of focal events that share their window with other news
sigma    <- 2    # sd of the CAR noise, in percent

# One sample. Each focal event's measured CAR is its own effect, plus the
# return to any other news in the same window, plus noise. `conf` marks the
# correlated news; `k` uncorrelated categories each touch an event
# independently with probability `q`.
draw_sample <- function(tau_clean, tau_conf, news_mean, k = 0, q = 0.02) {
  conf <- runif(n_events) < p_conf
  tau <- ifelse(conf, tau_conf, tau_clean)
  hit <- matrix(runif(n_events * k) < q, n_events)
  uncorrelated <- rowSums(hit * rnorm(n_events * k, 0, 2))
  car <- tau + conf * rnorm(n_events, news_mean, 2) + uncorrelated + rnorm(n_events, 0, sigma)
  list(car = car, conf = conf, screened = rowSums(hit) > 0, truth = mean(tau))
}

# Mean CAR under each exclusion rule, over many samples
run_scenario <- function(scenario, rules, ...) {
  bind_rows(lapply(seq_len(n_sims), function(s) {
    d <- draw_sample(...)
    bind_rows(lapply(names(rules), function(r) {
      x <- d$car[rules[[r]](d)]
      tibble(scenario, rule = r, truth = d$truth, est = mean(x),
             se = sd(x) / sqrt(length(x)), kept = length(x))
    }))
  }))
}

keep_all <- function(d) rep(TRUE, n_events)
rules <- list("Keep all" = keep_all, "Exclude confounded" = function(d) !d$conf)
screens <- c(20, 50, 150)

sims <- bind_rows(
  run_scenario("A. Other news is pure noise", rules,
               tau_clean = 1, tau_conf = 1, news_mean = 0),
  run_scenario("B. Other news moves prices (+1%)", rules,
               tau_clean = 1, tau_conf = 1, news_mean = 1),
  run_scenario("C. Confounded events have no effect", rules,
               tau_clean = 1.5, tau_conf = 0, news_mean = 0),
  run_scenario("D. Screening uncorrelated news", list("Keep all" = keep_all),
               tau_clean = 1, tau_conf = 1, news_mean = 0),
  bind_rows(lapply(screens, function(k) {
    rule <- setNames(list(function(d) !d$screened), paste("Exclude", k, "categories"))
    run_scenario("D. Screening uncorrelated news", rule,
                 tau_clean = 1, tau_conf = 1, news_mean = 0, k = k)
  }))
)

rule_order <- c("Keep all", "Exclude confounded", paste("Exclude", screens, "categories"))
exclusion_summary <- sims |>
  group_by(scenario, rule = factor(rule, levels = rule_order)) |>
  summarise(
    truth = mean(truth), mean_est = mean(est), bias = mean(est - truth),
    rmse = sqrt(mean((est - truth)^2)),
    coverage = mean(abs(est - truth) <= 1.96 * se),
    kept = mean(kept), lo = quantile(est, 0.025), hi = quantile(est, 0.975),
    .groups = "drop"
  )

truth_line <- exclusion_summary |> group_by(scenario) |> summarise(truth = mean(truth))

ggplot(exclusion_summary,
       aes(x = mean_est, y = factor(rule, levels = rev(rule_order)), xmin = lo, xmax = hi)) +
  geom_vline(data = truth_line, aes(xintercept = truth), linetype = "dashed", color = "red") +
  geom_pointrange() +
  facet_wrap(~scenario, ncol = 1, scales = "free_y") +
  labs(x = "Estimated mean CAR (%)", y = NULL)
```

<div class="figure" style="text-align: center">
<img src="33-event-study_files/figure-html/es-correlated-uncorrelated-sim-1.png" alt="Four stacked panels of point estimates with intervals. In panel A, where other news is noise, keeping or excluding confounded events both give about 1.0. In panel B, where other news adds 1 percent, keeping all events gives about 1.3 and excluding confounded events recovers 1.0. In panel C, where confounded events have no effect, keeping all events matches the truth near 1.05 and excluding them gives about 1.5. In panel D every screening rule averages about 1.0, but the interval widens as more categories are excluded and runs from about 0.3 to 1.6 when 150 are." width="90%" />
<p class="caption">(\#fig:es-correlated-uncorrelated-sim)Mean CAR under each exclusion rule, with the middle 95% of estimates across 300 simulated samples. The dashed red line is the true average effect of all focal events.</p>
</div>


``` r
exclusion_summary |>
  select(scenario, rule, truth, mean_est, bias, rmse, coverage, kept) |>
  knitr::kable(
    digits = c(0, 0, 2, 2, 2, 3, 2, 0),
    col.names = c("Scenario", "Rule", "Truth", "Mean estimate", "Bias", "RMSE",
                  "95% CI coverage", "Events kept"),
    caption = "Bias, root mean squared error, coverage of the nominal 95 percent confidence interval and average sample size of each exclusion rule, over 300 simulated samples of 1,000 focal events."
  )
```



Table: (\#tab:es-exclusion-sim-table)Bias, root mean squared error, coverage of the nominal 95 percent confidence interval and average sample size of each exclusion rule, over 300 simulated samples of 1,000 focal events.

|Scenario                            |Rule                   | Truth| Mean estimate|  Bias|  RMSE| 95% CI coverage| Events kept|
|:-----------------------------------|:----------------------|-----:|-------------:|-----:|-----:|---------------:|-----------:|
|A. Other news is pure noise         |Keep all               |  1.00|          1.00|  0.00| 0.073|            0.94|        1000|
|A. Other news is pure noise         |Exclude confounded     |  1.00|          1.00|  0.00| 0.080|            0.94|         701|
|B. Other news moves prices (+1%)    |Keep all               |  1.00|          1.30|  0.30| 0.307|            0.02|        1000|
|B. Other news moves prices (+1%)    |Exclude confounded     |  1.00|          1.00|  0.00| 0.075|            0.96|         700|
|C. Confounded events have no effect |Keep all               |  1.05|          1.05|  0.01| 0.073|            0.94|        1000|
|C. Confounded events have no effect |Exclude confounded     |  1.05|          1.50|  0.45| 0.457|            0.00|         699|
|D. Screening uncorrelated news      |Keep all               |  1.00|          1.00|  0.00| 0.071|            0.96|        1000|
|D. Screening uncorrelated news      |Exclude 20 categories  |  1.00|          1.00|  0.00| 0.092|            0.94|         667|
|D. Screening uncorrelated news      |Exclude 50 categories  |  1.00|          1.00|  0.00| 0.124|            0.96|         364|
|D. Screening uncorrelated news      |Exclude 150 categories |  1.00|          0.99| -0.01| 0.340|            0.94|          49|



Figure \@ref(fig:es-correlated-uncorrelated-sim) and Table \@ref(tab:es-exclusion-sim-table) show four results.

-   **A. Other news is pure noise.** When the other news has a mean return of zero, both rules are unbiased and their confidence intervals keep nominal coverage. Excluding confounded events only discards observations.
-   **B. Other news moves prices.** When the co-occurring news returns +1% on average, keeping confounded events adds about 0.3 percentage points (30% of events times 1%) to the estimate, and the nominal 95% interval almost never covers the truth. Excluding them removes the bias.
-   **C. Confounded events have no effect.** Suppose firms pair weak announcements with other news, so the focal effect is zero for confounded events and 1.5% for the rest. Excluding confounded events then estimates the effect among unconfounded events (1.5%) rather than the average over all events (1.05%), and it is now the biased rule. Keeping them is unbiased.
-   **D. Screening uncorrelated news.** Excluding events touched by news unrelated to the focal event leaves the estimate unbiased, but every category removes events. With 150 categories that each touch 2% of events, only about 5% of the sample survives ($0.98^{150}$), and the RMSE is nearly five times that of the full sample.

Neither rule is right in general. Keeping confounded events is unbiased only if the other news has a zero mean return; excluding them is unbiased only if confounded and unconfounded events have the same focal effect. The data cannot separate the two, because the difference between the two estimates mixes the return to the news with any difference in focal effects. In practice:

1.  Exclude for a reason. Screen only news that plausibly moves the price within the event window, chosen before seeing the results, rather than every Key Developments category.
2.  Report both estimates. A small difference between them, as @sorescu2017 find, is consistent with scenario A but does not prove it, because a news return and a difference in focal effects of opposite signs can cancel.
3.  State which assumption the headline estimate needs, and argue for it from the setting, for example why the co-occurring news should have no average price effect.

A related choice, dropping events whose estimation window contains an earlier event of the same firm, is better handled by removing the contaminated days from the estimation window than by dropping the event, which costs power [@aktas2007event]. Dropping can also change the estimand when a firm's returns differ from one event to the next, as they do across the deals of frequent acquirers [@fuller2002what]. A sample that keeps only each firm's first event then estimates the first-event effect rather than the average.

The simulation above draws CARs directly. The [`eventstudyfin`](https://mikenguyen13.github.io/eventstudyfin/) package runs the same comparison on simulated daily returns with [`es_exclusion_sim()`](https://mikenguyen13.github.io/eventstudyfin/reference/es_exclusion_sim.html), so each estimate also carries the error from fitting the market model, and the output adds each test's size and power. For each rule it reports the true average effect over all events (`truth`), the average effect over the events the rule keeps (`truth_kept`), the mean estimate, bias, RMSE and rejection rate. A rule whose mean estimate sits near `truth_kept` but away from `truth` has changed which events it describes, not only how precisely it measures them.


``` r
# pak::pak("mikenguyen13/eventstudyfin")
library(eventstudyfin)

# Scenario B: other news on 30% of events moves the price by +1% on average
es_exclusion_sim(n_sims = 100, n_events = 200, abnormal = 0.01,
                 confounded = 0.3, confound_return = 0.01, test = "t", seed = 1)

# Scenario C: confounded events have no effect of their own
es_exclusion_sim(n_sims = 100, n_events = 200, abnormal = 0.015,
                 confounded = 0.3, confound_abnormal = 0, test = "t", seed = 1)

# Four events per firm, a quarter apart, with an effect that fades after the first
es_exclusion_sim(n_sims = 100, n_events = 200, abnormal = c(0.02, 0.005),
                 events_per_firm = 4, test = "t", seed = 1)
```

Each call takes a few minutes. The first two reproduce scenarios B and C. When the other news moves prices, keeping confounded events puts the mean estimate at 1.31% against a true effect of 1.00%, and excluding them recovers it. When confounded events have no effect of their own, excluding them gives 1.51%, the effect among the events kept (`truth_kept` of 1.50%), against an average of 1.05% over all events. The third call compares the three ways `es_data()` can treat a firm's other events. Masking their days out of the estimation window (`overlap = "mask"`, the default) and keeping them with a flag (`"flag"`) both recover the average effect of 0.875%. Dropping (`"drop"`) keeps only each firm's first event, 50 of 200, and estimates 2.01%, the first-event effect.

------------------------------------------------------------------------

## Biases in Event Studies

Event studies are subject to several biases that can affect the estimation of abnormal returns, the validity of test statistics, and the interpretation of results. The biases below are not exhaustive, and additional concerns specific to particular event types or markets may arise; the discussion focuses on the ones that recur often enough to warrant routine attention.

------------------------------------------------------------------------

### Timing Bias: Different Market Closing Times

When firms in the sample trade on exchanges in different time zones, the very notion of "the day of the event" becomes ambiguous. @campbell1998econometrics flag this issue: a closing price recorded at 4 p.m. New York time and another at 4 p.m. Tokyo time correspond to substantially different information sets, and aggregating them as if they were contemporaneous obscures the true price reaction. The bias is especially acute for firms cross-listed on multiple exchanges or for events that release news during a specific time zone's trading hours, after some markets have closed and before others open.

The standard fixes line up directly with the source of the problem. Use synchronized closing prices wherever possible, drawing on a single reference exchange or on intraday quotes recorded at a uniform timestamp. When that is not feasible, define the event window relative to the firm's *primary* trading exchange and accept that the resulting estimate is conditional on that choice. In multi-exchange settings, reporting results separately by primary listing is a useful robustness exercise: substantial divergence is a flag that timing alignment is doing real work.

------------------------------------------------------------------------

### Intraday and High-Frequency Event Studies {#sec-intraday-event-studies}

The conventional event study works with daily returns because, until the early 2000s, daily was the finest granularity at which clean panel data on returns and corporate events was widely available. Two developments since then have made intraday and tick-level event studies a parallel methodological track rather than a niche variant: the standardization of high-frequency exchange data (TAQ in the US, equivalent feeds elsewhere) and the routine timestamping of news events at the minute or second level in commercial data feeds (Bloomberg, Reuters, RavenPack, Capital IQ Key Developments). The payoff is that the *event window* contracts from days to minutes, which buys two things at once: dramatically lower contamination from coincident news, and the ability to identify the precise channel through which information enters prices.

The canonical reference is @andersen2003micro, who use five-minute exchange-rate returns sampled from high-frequency tick data to identify the price impact of macroeconomic announcements. Their key results, that announcement surprises induce conditional-mean jumps within minutes of release, that the price response is asymmetric in good versus bad news, and that volatility persists for hours after the announcement, established the template that subsequent intraday event studies have largely followed. In US equities, @lucca2015prefomc document a large equity excess return in the 24-hour window before scheduled FOMC announcements (measured from 2 p.m. the previous day to 2 p.m. the announcement day), the *pre-FOMC drift*, a result whose timing daily data blur, because close-to-close returns mix the hours before and after the 2 p.m. announcement. @boehmer2021tracking provide a method for tagging marketable retail trades in TAQ data and show that stocks with net retail buying outperform those with net retail selling by about 10 basis points over the following week, which gives event studies a way to ask who trades on which information.

A second class of high-frequency studies attacks the *signal extraction* problem rather than the timing problem. @boudoukh2019information use textual analysis of firm-specific news to identify the news content underlying price moves and to separate news-driven moves from microstructural noise, finding that identified news accounts for roughly half of overnight idiosyncratic return variance. The methodology generalizes directly to firm-specific event studies in samples where multiple news items can arrive on the same day: instead of dropping contaminated firm-days, the analyst attributes the price move to the textually identified news content and proceeds. This approach is increasingly the norm in studies that need to disentangle the contribution of overlapping announcements, regulatory disclosures, earnings, M&A news, and analyst reports.

Three practical guidelines follow from the intraday literature. First, when the event has a precise public timestamp (a press-release time, a regulatory filing timestamp, an exchange-disseminated news flag), shrink the event window to the smallest interval that contains the news. The price reaction is concentrated in the minutes around the announcement, and wider windows mostly add noise. Second, when multiple events plausibly arrive on the same day, textual attribution via NLP is the most defensible way to isolate the focal event's contribution. Third, the standard parametric tests carry over to intraday data with the obvious caveat that intraday return distributions are heavier-tailed than daily ones, so the BMP and Kolari-Pynnonen adjustments (Section \@ref(sec-bmp-test) and Section \@ref(sec-kolari-pynnonen-test)) and the nonparametric GRANK test are all the more important.

------------------------------------------------------------------------

### Upward Bias in Cumulative Abnormal Returns

A subtler bias arises in the *aggregation* of daily abnormal returns into cumulative returns. The mechanism is microstructural rather than statistical: transaction prices recorded at the bid or the ask, rather than at the midpoint, introduce small jumps that the abnormal-return calculation reads as price movement. Liquidity constraints amplify the effect, because thinly traded stocks tend to bounce between bid and ask prices in patterns that look like genuine return innovations. When these microstructural jumps are aggregated over a multi-day event window, the cumulative abnormal return inherits a small but systematic upward bias.

The fixes operate either at the input or at the inference stage. At the input stage, replace raw transaction prices with volume-weighted average prices (VWAP) or with bid-ask midpoints, both of which average out the microstructural noise. At the inference stage, apply heteroskedasticity-robust or microstructure-corrected standard errors, which account for the extra noise in returns but leave the bias in the point estimate. The input-stage fix matters more as the window grows, because the bias in each daily return adds up in the sum. No standard error repairs a biased estimate, so for long windows use midpoint returns or buy-and-hold returns.

------------------------------------------------------------------------

### Cross-Sectional Dependence Bias {#sec-cross-sectional-dependence}

Cross-sectional dependence in returns biases standard-deviation estimates downward, which in turn inflates test statistics whenever multiple firms experience the event on the same date. @mackinlay1997event points out that the usual variance formula treats abnormal returns as uncorrelated across firms, which is justified when event windows do not overlap in calendar time and fails when they do. The problem is worst when firms in the same industry or market share an event date, because they also share common shocks. @wiles2012effect raise the same concern for events confined to relatively few industries, where the dependence can inflate test statistics, and control for it with the time-series correction described next.

Two corrections are standard in the literature, and they target the bias from different angles. The **Calendar-Time Portfolio Abnormal Returns (CTAR)** approach [@jaffe1974special] reorganizes the data into calendar-time portfolios so that all firms experiencing the event on the same day enter as a single portfolio observation rather than as multiple correlated observations. The dependence problem disappears by construction because there is no longer cross-firm variation within a portfolio. The **time-series standard-error correction** of @brown1980measuring takes the opposite route: keep the firm-level structure but estimate the variance from the time-series of the cross-sectional aggregate, capturing the dependence in the variance estimate rather than averaging it away. Both approaches are well-tested in the literature; the choice between them often comes down to whether the analyst wants firm-level attribution (Brown-Warner) or pooled portfolio-level inference (Jaffe).

The extreme case is a single market-wide event that every firm experiences on the same day, where the question is not whether firms reacted but which firms reacted more. @eisfeldt2026generative face exactly this with the release of ChatGPT on 30 November 2022. Their treatment is continuous: each firm's workforce exposure to generative AI, built before the release from language-model scores of occupational tasks and the firm's occupation mix. They handle the common-date problem the Jaffe way. Stocks are sorted into exposure quintiles with NYSE breakpoints, each quintile is a value-weighted portfolio, and inference rests on the daily time series of the long-short "Artificial Minus Human" portfolio over a ten-trading-day window, with market-model and five-factor alphas. That design differences out the market-wide component that would otherwise sit in every firm's abnormal return, and it reads as a difference in differences across exposure levels. A firm-level cumulative abnormal return regression on exposure with controls then supplies the attribution. Two choices in the paper generalize. The window is long enough for a complex, cross-sectional shock to be priced (about 0.45% per day, roughly 5% over two weeks) but short enough to avoid the next related event, and the paper reports one- and three-week windows as checks. And the exposure measure is fixed before the event, so the treatment intensity cannot respond to the returns it is meant to explain.

The tests of Section \@ref(sec-es-three-problems) build these corrections into the test statistic. In `eventstudyfin` the Brown-Warner correction is the `crude` test, `es_portfolio()` forms Jaffe's portfolios, one per event date by default, and the Kolari-Pynnonen and date-clustered tests are two further answers. The simulation below has ten firms in one industry, each hit by the same 30 announcements a quarter apart, no true effect, and a residual correlation of 0.3 between firms on the same day.


``` r
sim <- es_simulate(n_events = 300, events_per_firm = 30, clustered = TRUE,
                   cross_correlation = 0.3, seed = 1)
fit_same <- es_fit(es_data(sim$returns, sim$events, market = "mkt", quiet = TRUE))
es_diagnose(fit_same)
#> <es_diagnose> Market model, CAR (-1,1), 300 events, checked for 5% tests
#>   !! correlation      variance inflation                 3.663  size 30.6%
#>       Event windows share calendar days and their residuals are correlated (mean 0.009
#>       over shared days); tests that treat events as independent reject a true null 31% of
#>       the time.
#>       Unreliable: t, patell, bmp, sign, gen_sign, skew_adj_t, wilcoxon, hall, permutation, pw, egls, egls_z
#>   !! kp_calibration   KP / actual variance factor        7.074  size 0.0%
#>       KP corrects for a mean correlation of 0.077 across all pairs, against 0.009 on the
#>       days windows actually share; the KP test rejects a true null 0% of the time
#>       ("kp_overlap" uses the latter).
#>       Unreliable: kp
#>   ok event_variance   SCAR variance ratio                0.855  size 3.4%
#>   ok autocorrelation  residual lag-1 autocorrelation     0.015  size 5.2%
#>   ok skewness         skewness                           0.109
#>   ok tails            excess kurtosis                    0.600
#>   ok sample_size      events                               300
#>   ok event_dates      distinct event dates                  30
#>   ok thin_trading     share of zero returns              0.000
#> Tests robust to every flagged problem: crude, cluster, adj_patell, corrado, cz_sign, grank, dutta, date_portfolio, kp_overlap, sq, grank_z, lamb, crs, pooled, fama_macbeth
#> Rules of thumb, not guarantees: es_placebo() measures each test's size on your data.
es_test(fit_same, test = c("t", "bmp", "kp", "kp_overlap", "cluster"))[
  c("test", "statistic", "p_value")]
#> # A tibble: 5 × 3
#>   test       statistic p_value
#>   <chr>          <dbl>   <dbl>
#> 1 t              2.31   0.0214
#> 2 bmp            2.17   0.0306
#> 3 kp             0.427  0.670 
#> 4 kp_overlap     1.14   0.257 
#> 5 cluster        1.23   0.230
```

`es_diagnose()` flags two problems. Events on the same date share shocks, so a test that treats the 300 events as independent would reject a true null about 31 percent of the time. KP would over-correct, because the average correlation over all pairs of events is several times the correlation on the days their windows actually share, as most pairs fall on different dates. In this draw the $t$ and BMP tests call the nonexistent effect significant at 5 percent, and the other three do not. Each test fits a different sample.

-   `bmp` when events fall on different dates, so no two event windows share a day.
-   `kp` when all events share one date, the full clustering it was built for.
-   `kp_overlap` when event windows overlap only in part, as here, because it weights each pair's correlation by the days the two windows share [@kolari2018event].
-   `cluster` when there are many event dates with several events on each, because it clusters standard errors by event date, as @goldsmith2025causal recommend. `es_diagnose()` warns when there are fewer than 20 dates.

### Sample Selection Bias {#sec-sample-selection-bias}

Event studies often suffer from self-selection bias because firms choose to undertake the events they undertake (issuing equity, announcing an acquisition, recalling a product) on the basis of private information that the analyst does not observe. The firm's choice is, in effect, a treatment-assignment mechanism that depends on unobservables, and the resulting comparison between event firms and non-event firms reads partly as a treatment effect and partly as the difference in the unobservables that drove the decision. This is the canonical [omitted-variable bias](#sec-omitted-variable-bias) problem, with the omitted variable being whatever private information the firm acted on. Section \@ref(sec-voluntary-estimand) states what the average abnormal return still identifies under self-selection.

### Corrections for Sample Selection Bias

Several corrections are available, and the right one depends on the institutional details of the event and on what auxiliary information is available.

The **Heckman two-stage model** [@acharya1993value] is the parametric approach. A first-stage probit predicts the probability of experiencing the event from observable firm characteristics, and the resulting inverse-Mills ratio enters the second-stage regression of abnormal returns as a control for the unobserved selection mechanism. The strength of the approach is that it has a clear identification logic and a familiar implementation; the weakness is that it requires an exclusion restriction, a variable that affects the probability of the event but not the abnormal return directly, and such instruments are notoriously hard to find in event-study settings.

**Counterfactual-observation methods** are the alternative. Two are common in event-study work. **[Propensity-score matching](#sec-propensity-scores)** pairs each event firm with a non-event firm that has similar observable characteristics, on the logic that conditional on observables the event is as good as random. **Switching regression** explicitly models the two regimes (event vs. no event) jointly with the selection mechanism, allowing for unobserved heterogeneity in the relationship between firm characteristics and outcomes across the two regimes. Matching is credible when the observables capture the bulk of the selection process. Switching regression is a parametric model that allows selection on unobservables, at the price of an exclusion restriction.

The remainder of this section walks through each correction in turn, with a code example for the Heckman and propensity-score-matching cases.

------------------------------------------------------------------------

1.  **Heckman Selection Model**

A Heckman selection model can be used when private information influences both event participation and abnormal returns.

**Examples**: @chen2009does; @wiles2012effect; @fang2015timing

**Steps:**

1.  **First Stage (Selection Equation):** Model the firm's probability of experiencing the event using a Probit regression.

2.  **Second Stage (Outcome Equation):** Model abnormal returns, controlling for the estimated inverse Mills ratio ($\lambda$).


``` r
# Load required libraries
library(sampleSelection)

# Simulated dataset for Heckman model. `private_info` is what managers know
# and the analyst does not. It moves both the decision and the return.
set.seed(123)
n_firms      <- 500
private_info <- rnorm(n_firms)
df_heckman   <- data.frame(
    firm_id   = 1:n_firms,
    firm_size = runif(n_firms, 1, 10),  # Firm characteristic
    z         = rnorm(n_firms)          # Moves the decision, not the return
)

# Event occurrence (selection)
df_heckman$event <- as.integer(
    -1.5 + 0.2 * df_heckman$firm_size + 0.8 * df_heckman$z + private_info > 0
)

# Abnormal returns exist only for firms that have the event.
# The true slope on firm size is -0.002.
df_heckman$abnormal_return <- ifelse(
    df_heckman$event == 1,
    0.02 - 0.002 * df_heckman$firm_size + 0.03 * private_info +
        rnorm(n_firms, sd = 0.04),
    NA
)

# Heckman Selection Model, two-step estimator
heckman_model <- selection(
    selection = event ~ firm_size + z,      # Selection equation
    outcome = abnormal_return ~ firm_size,  # Outcome equation
    data = df_heckman,
    method = "2step"
)

# Summary of Heckman model
summary(heckman_model)
#> --------------------------------------------
#> Tobit 2 model (sample selection model)
#> 2-step Heckman / heckit estimation
#> 500 observations (296 censored and 204 observed)
#> 8 free parameters (df = 493)
#> Probit selection equation:
#>             Estimate Std. Error t value Pr(>|t|)    
#> (Intercept) -1.68860    0.18293  -9.231  < 2e-16 ***
#> firm_size    0.24345    0.02903   8.385 5.36e-16 ***
#> z            0.86323    0.08318  10.378  < 2e-16 ***
#> Outcome equation:
#>             Estimate Std. Error t value Pr(>|t|)
#> (Intercept)  0.01395    0.01329   1.050    0.294
#> firm_size   -0.00183    0.00149  -1.228    0.220
#> Multiple R-Squared:0.1783,	Adjusted R-Squared:0.1701
#>    Error terms:
#>               Estimate Std. Error t value Pr(>|t|)    
#> invMillsRatio  0.03931    0.00783   5.021 7.21e-07 ***
#> sigma          0.05111         NA      NA       NA    
#> rho            0.76918         NA      NA       NA    
#> ---
#> Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
#> --------------------------------------------

# For comparison: OLS on the event firms, ignoring selection
coef(lm(abnormal_return ~ firm_size, data = df_heckman))
#>  (Intercept)    firm_size 
#>  0.059494872 -0.004907521
```

**Interpretation**

-   The coefficient on the inverse Mills ratio (`invMillsRatio`) measures how private information affects abnormal returns. Here it is 0.039 with a standard error of 0.008, and the simulation set it to 0.03. A coefficient that is not significant does not rule out selection.

-   The variable `z` is the exclusion restriction. It enters the selection equation and not the outcome equation. The two-step slope on firm size is -0.0018, close to the true -0.002, whereas OLS on the event firms gives -0.0049.

-   Without `z`, the model would be identified only by the nonlinearity of the Mills ratio. A weak exclusion variable has a similar effect. The Mills ratio is then nearly collinear with the regressors, and the second-stage estimates are unreliable.

2.  **Propensity Score Matching**

PSM matches event firms with similar non-event firms, controlling for selection bias.

**Examples of PSM in Finance and Marketing:**

-   **Finance:** [@iskandar2013valuation; @doan2021does; @masulis2011venture].

-   **Marketing:** [@warren2017how; @borah2014make; @cao2013wedded].


``` r
# Load required libraries
library(MatchIt)

# Simulated dataset
set.seed(123)
df_psm <- data.frame(
    firm_id = 1:1000,
    event = rbinom(1000, 1, 0.5),  # 50% of firms experience an event
    firm_size = runif(1000, 1, 10),
    market_cap = runif(1000, 100, 10000)
)

# Propensity score matching (PSM)
match_model <- matchit(event ~ firm_size + market_cap, data = df_psm, method = "nearest")

# Summary of matched sample
summary(match_model)
#> 
#> Call:
#> matchit(formula = event ~ firm_size + market_cap, data = df_psm, 
#>     method = "nearest")
#> 
#> Summary of Balance for All Data:
#>            Means Treated Means Control Std. Mean Diff. Var. Ratio
#> distance          0.4987        0.4875          0.2093     1.0656
#> firm_size         5.2627        5.6998         -0.1683     1.0530
#> market_cap     5208.5283     4868.5828          0.1163     1.0483
#>            eCDF Mean eCDF Max
#> distance      0.0602   0.1152
#> firm_size     0.0494   0.0902
#> market_cap    0.0359   0.0713
#> 
#> Summary of Balance for Matched Data:
#>            Means Treated Means Control Std. Mean Diff. Var. Ratio
#> distance          0.4987        0.4898          0.1668     1.1170
#> firm_size         5.2627        5.6182         -0.1369     1.0693
#> market_cap     5208.5283     4949.8521          0.0885     1.0594
#>            eCDF Mean eCDF Max Std. Pair Dist.
#> distance      0.0489   0.1034          0.1673
#> firm_size     0.0404   0.0872          0.6549
#> market_cap    0.0283   0.0649          0.9168
#> 
#> Sample Sizes:
#>           Control Treated
#> All           507     493
#> Matched       493     493
#> Unmatched      14       0
#> Discarded       0       0

# Extract matched data
matched_data <- match.data(match_model)

```

**Advantages of PSM**

-   Controls for observable differences between event and non-event firms.

-   Reduces selection bias while maintaining a valid control group.

3.  **Switching Regression**

A Switching Regression Model accounts for selection on unobservables using instrumental variables.

-   Example: @cao2013wedded applied switching regression to compare two outcomes while correcting for selection bias.

## Voluntary and Involuntary Events {#sec-voluntary-involuntary-events}

Tables \@ref(tab:event-study-firm-initiated) and \@ref(tab:event-study-non-firm) sort events by whether the firm initiated them. The split is more than a filing system. It changes what the abnormal return estimates, which assumptions the estimate needs, and which corrections are available. A dividend increase is a choice made by managers who know more than investors, so its announcement return mixes the value of the payout with what the choice reveals. The sudden death of a chief executive is not a choice, so its announcement return comes much closer to the value of the event itself [@johnson1985analysis]. Most events sit between these poles, and the analyst has to say where.

There is a second complication. Even when the event is imposed on the firm, the firm usually decides when and how investors hear about it. Disclosure changes tend to arrive together with changes in the firm's underlying economics [@healy2001information], so a reaction to a disclosure can be a reaction to the news, to the choice to disclose it, or to both [@leuz2016economics]. @bochkay2026capturing build a measure of firms' economic events from mandatory Form 8-K items for exactly this reason: to separate what happened to the firm from what the firm chose to say about it. This section works through what the two layers of discretion mean for event-study validity.

### Two Layers of Discretion {#sec-two-layers-discretion}

Every event in a sample carries two codes. The first records who set off the underlying event: management, or someone outside the firm (a regulator, a court, a creditor, an exchange, an attacker, nature). The second records who controlled the disclosure: a rule that fixes the deadline and content, or the firm itself. Table \@ref(tab:es-discretion-grid) crosses the two.

| **Underlying event** | **Disclosure** | **Examples** | **What the abnormal return measures** | **Main threats** |
|----|----|----|----|----|
| Chosen by the firm | Set by a rule | Completed acquisition (8-K Item 2.01), new credit agreement (Item 2.03), restructuring charge (Item 2.05) | The surprise in the action plus what the choice reveals about management's private information | Selection on private information, partial anticipation, a press release that precedes the filing |
| Chosen by the firm | Chosen by the firm | Product launch, voluntary carbon goal, management earnings forecast, CSR pledge | The same mixture, plus the effect of when and how the firm announced | All of the above, plus strategic timing, bundling and prominence |
| Imposed on the firm | Set by a rule | Auditor resignation (Item 4.01), debt acceleration (Item 2.04), material cybersecurity incident (Item 1.05) | The value of the event, net of whatever the market had already anticipated | Materiality judgments and timing inside the deadline, leakage through other channels, a firm response bundled with the news |
| Imposed on the firm | Chosen by the firm | A cyberattack or a product defect the firm learns of before investors do, a lawsuit management deems immaterial, the sudden death of an executive (often reported voluntarily, because Item 5.02 does not require it) | The reaction among the events the firm chose to reveal | Disclosure selection, because the events that stay hidden differ from those revealed |

Table: (\#tab:es-discretion-grid) Two layers of discretion in an event study: who set off the underlying event and who controlled its disclosure.

Two points about the grid matter in practice. First, a mandatory filing does not make the event involuntary. An 8-K for a completed acquisition is required by rule, but the acquisition was management's decision, and the filing usually follows a press release that already moved the price. Second, the boundaries between cells are contested, and the classification rule is itself a research design choice. Chief executive departures are the best documented case. Firms rarely announce a firing, so researchers infer forced departures from press coverage, age and the stated reason [@warner1988stock; @parrino1997ceo; @huson2001internal], and @gentry2021database release an open database that codes the reason for each S&P 1500 departure. Similar splits arise for auditor resignations versus dismissals [@shu2000auditor], restatements that correct errors versus irregularities [@hennes2008importance], voluntary deregistration versus forced delisting [@leuz2008firms], and proactive versus passive product recalls [@chen2009does]. Fix the rule before looking at returns, report how many events are ambiguous, and show that the results survive moving the ambiguous cases from one group to the other.

### What the Abnormal Return Identifies {#sec-voluntary-estimand}

Let $\delta_i$ be the change in firm value that event $i$ causes, and let $p_i$ be the probability investors attached to the event before it was announced. If the event carries no other news, the announcement return prices only the surprise [@malatesta1985partially]:

$$
E[CAR_i] = (1 - p_i)\,\delta_i .
$$

For an involuntary event that nobody saw coming, $p_i \approx 0$ and the abnormal return measures $\delta_i$. Sudden deaths come close to this ideal, which is why @johnson1985analysis and @nguyen2010value use them to value executives and independent directors. Voluntary events are often widely expected (an acquisitive firm announces another deal, a firm with excess cash raises its dividend), so $p_i$ is large and the abnormal return understates $\delta_i$.

A voluntary event adds a second term. Suppose the firm acts when $W_i'\gamma + \eta_i > 0$, where $\eta_i$ is information only management has. The decision reveals that $\eta_i$ was high enough, so

$$
E[CAR_i \mid \text{act}, X_i] = X_i'\beta + \pi\,\lambda(W_i'\gamma),
$$

where $\lambda$ is the inverse Mills ratio and $\pi$ measures how much of the reaction comes from the revealed private information [@acharya1993value; @eckbo1990consistent; @prabhala1997conditional; @li2007selfselection]. Three consequences follow.

1.  The average abnormal return remains a valid answer to a narrow question: how much did firms that chose to act gain on announcement? @prabhala1997conditional shows that the standard tests of whether the event carries news stay valid under self-selection. The average is not the effect the action would have had on a randomly chosen firm.
2.  Cross-sectional regressions of abnormal returns on firm characteristics are biased whenever those characteristics also drive the decision, because $\lambda$ is omitted and correlated with $X_i$. The corrections in Section \@ref(sec-sample-selection-bias) apply, and they work only with a variable that moves the decision without moving the reaction.
3.  Comparing voluntary and involuntary versions of the same event does not estimate the effect of choosing. The firms that act on their own differ in what they know. @chen2009does find that firms that manage a product recall proactively, responding quickly to consumer complaints, lose more value than firms that respond passively. The market reads a proactive recall as a sign that the harm is severe enough that the firm had no choice but to act swiftly.

The last point is easy to get wrong, so the next simulation makes it concrete.

### Simulation: When Acting Voluntarily Looks Costly {#sec-voluntary-recall-sim}

Each simulated sample holds 2,000 product recalls. The defect's severity is known to the firm and revealed to investors on the announcement. A firm recalls proactively when the defect is severe or when acting is cheap for reasons unrelated to value (for instance, a regulator's inspection happens to be under way). Holding severity fixed, acting proactively raises value by 0.5 percentage points. The researcher sees severity only through a noisy measure of the underlying event, such as the count of recent event-driven 8-K items introduced below, or injury reports. We vary the reliability of that measure, the share of its variance that reflects true severity.


``` r
library(dplyr)
library(fixest)

# One sample of recalls. `sev` is how bad the defect is, which the firm knows
# and investors learn only when the recall is announced. The firm acts
# proactively when the defect is severe or when acting is cheap (`cost`).
# Acting proactively raises value by `tau` percent, holding severity fixed.
one_draw <- function(n = 2000, tau = 0.5, rel = c(0.25, 0.5, 0.75, 0.9)) {
  sev       <- rnorm(n)
  cost      <- rnorm(n)
  proactive <- as.numeric(1.2 * sev + 0.8 * cost + rnorm(n) > 0)
  car       <- -1 - 1.5 * sev + tau * proactive + rnorm(n, 0, 2)
  # The researcher sees severity only through a noisy measure of the
  # underlying event, such as recent event-driven 8-K items or injury reports.
  # Its reliability is the share of its variance that is true severity.
  with_proxy <- sapply(rel, function(r) {
    proxy <- sev + rnorm(n, 0, sqrt(1 / r - 1))
    coef(lm(car ~ proactive + proxy))[["proactive"]]
  })
  c(
    "No control"        = coef(lm(car ~ proactive))[["proactive"]],
    setNames(with_proxy, paste0("Proxy, reliability ", rel)),
    "IV: cost shifter"  = coef(feols(car ~ 1 | proactive ~ cost,
                                     data.frame(car, proactive, cost)))[["fit_proactive"]],
    "True severity"     = coef(lm(car ~ proactive + sev))[["proactive"]]
  )
}

set.seed(2026)
recall_sims <- t(replicate(200, one_draw()))

data.frame(
  estimator = colnames(recall_sims),
  mean      = colMeans(recall_sims),
  sd        = apply(recall_sims, 2, sd),
  bias      = colMeans(recall_sims) - 0.5,
  row.names = NULL
) |>
  knitr::kable(digits = 2, col.names = c("Estimator", "Mean estimate", "SD", "Bias"),
               caption = "Estimates of the effect of a proactive recall (true value 0.5 percentage points) over 200 simulated samples of 2,000 recalls.")
```



Table: (\#tab:es-vol-recall-sim)Estimates of the effect of a proactive recall (true value 0.5 percentage points) over 200 simulated samples of 2,000 recalls.

|Estimator               | Mean estimate|   SD|  Bias|
|:-----------------------|-------------:|----:|-----:|
|No control              |         -1.13| 0.10| -1.63|
|Proxy, reliability 0.25 |         -0.82| 0.10| -1.32|
|Proxy, reliability 0.5  |         -0.45| 0.11| -0.95|
|Proxy, reliability 0.75 |         -0.02| 0.11| -0.52|
|Proxy, reliability 0.9  |          0.27| 0.12| -0.23|
|IV: cost shifter        |          0.48| 0.32| -0.02|
|True severity           |          0.50| 0.12|  0.00|



Table \@ref(tab:es-vol-recall-sim) reports the results. Without a control for severity, proactive recalls look about 1.1 percentage points worse than passive ones, although acting proactively helps. The sign flips because proactive firms are the ones with severe defects, exactly the pattern @chen2009does report. Controlling for a measure of the underlying event moves the estimate toward the truth, but a noisy measure removes only part of the bias. Even at a reliability of 0.9 the estimate falls short. The cost shifter recovers the effect because it moves the decision without touching value, but its standard error is about three times larger, and in real data that exclusion restriction has to be argued from the setting. Two lessons carry over to real studies. A contrast between voluntary and involuntary events is a contrast between different underlying events, and a better measure of what happened to the firm buys more than any choice of benchmark model or test statistic.

### Separating the Event from the Disclosure: Evidence from Form 8-K {#sec-8k-events}

Form 8-K is the U.S. current report. Since the SEC's rule took effect on August 23, 2004, firms must file most items within four business days of the triggering event, and the cover page records the date of the earliest event reported. Filings under the post-2004 items move prices [@lerman2010new], and @carter1999relevance studied the market's response to 8-Ks under the earlier, slower deadlines. Researchers use 8-Ks in two incompatible ways. Some count all filings as a measure of information flow [@zhao2017information]. Others separate the three items with a large voluntary component, Item 2.02 (results of operations, the earnings release), Item 7.01 (Regulation FD disclosure) and Item 8.01 (other events), and use them to measure voluntary disclosure while treating the rest as controls [@he2020measuring].

@bochkay2026capturing turn the second approach around. Of the 31 items in their sample period, they classify 27 as event-driven: the rule ties the filing to an event, such as a material agreement, a new obligation, a change in governance or an executive departure. Their measure, Event8K, counts a firm's event-driven items filed over the twelve months that end with the current fiscal quarter. Items 2.02, 7.01 and 8.01 form a separate disclosure-driven count, and Item 9.01 (exhibits) is dropped because it only accompanies other items. Using 8-Ks filed from August 2004 through 2018 for 90,051 firm-quarters of 3,694 nonfinancial firms, they report:

-   The average firm files 7.3 event-driven and 9.4 disclosure-driven items over twelve months. About half the variation in the event-driven count is not explained by firm or time fixed effects, so the measure moves within firms over time.
-   A one standard deviation increase in Event8K goes with an 8.9% to 16% larger absolute change in earnings in each of the next four quarters, relative to the median, and earnings persistence in the top quintile is about 20% lower than in the bottom quintile.
-   The measure predicts higher future idiosyncratic and option-implied volatility. If the filings were just more disclosure, uncertainty would fall. That it rises is evidence that the measure captures real changes in fundamentals.
-   It predicts changes in the business description, risk factors and MD&A of 10-K and 10-Q reports, and in management's prepared remarks on earnings calls, which no rule requires.
-   Adding it to two published disclosure regressions shrinks the original effects. The association between changes in accounting metrics and MD&A modifications in @brown2011large falls by 28% to 43%. In @lehavy2011effect, the measure explains away the association between 10-K readability and analyst following and cuts the readability effect on forecast errors and dispersion by 32% and 30%.

The authors are careful about the limits. Managers decide what is material, so a firm with a high materiality threshold files fewer items, and the count is a conservative measure of what happened. The 27 items are the events the SEC chose to list, not every event that matters. A version that weights each item by its content using a large language model predicts outcomes better, at the cost of the simplicity that makes the raw count easy to use as a control.

For event studies, the 8-K evidence has four uses.

1.  **Coding the two layers.** The item number tells you the disclosure regime, not who set off the event. Table \@ref(tab:es-8k-items) lists the common items with a rough coding of the initiator. Item 5.02 filings alone include planned retirements, dismissals and, when firms choose to report them, deaths, so the item code is a starting point for classification, not the classification.
2.  **Dating.** Date each event from its first public revelation, which for many voluntary events is a press release that precedes the filing, and for involuntary events is the earliest of the filing, a press release and outside coverage. The date of the earliest event reported on the cover page tells when the event occurred, which is the right date only if investors could observe it then. The gap between that date and the first public revelation is a measure of disclosure discretion. When the 2004 rule shortened the deadline, filings that the new deadline constrained were followed by more information asymmetry and investor disagreement [@watkins2022consequences].
3.  **Screening confounds.** Event-driven items whose underlying event or filing falls inside the event window are a free, rule-based confound screen for U.S. firms. An item confounds the estimate only if investors learned of it inside the window. It complements commercial event databases such as Capital IQ Key Developments (Section \@ref(sec-confounders-event-studies)).
4.  **Controlling for the underlying economics.** When a cross-sectional regression asks whether a feature of the disclosure (tone, readability, timing, prominence) changes the reaction, the trailing Event8K count proxies for the economic change that drives both. The simulation above shows why such a control helps and why a noisy one helps only partly.

Disclosure choices around the same event deserve their own attention, because they shift the measured reaction even when the event is imposed. Managers withhold bad news [@kothari2009managers]. They release negative non-earnings 8-K news after trading hours and bundle negative with positive items [@segal2016managers], although Segal and Segal find no sign that the strategy mutes the price reaction, unlike the weaker response to Friday earnings announcements in @dellavigna2009investor. They issue an unrelated press release alongside a negative 8-K to raise investors' processing costs [@rawson2023managers], and they bury restatements in the body or footnotes of a press release rather than its headline [@files2009stealth]. @amir2018firms compare cyberattacks that firms disclosed with attacks that were withheld and later revealed by outsiders. Withheld attacks are followed by an equity decline of about 3.6% in the month of discovery, disclosed attacks by about 0.7%, consistent with managers withholding the more severe attacks. When disclosure is discretionary, the sample of disclosed events is selected on the news, and the average reaction to disclosed events understates the cost of the events themselves. Theory predicts that withholding should unravel, because investors read silence as bad news, and explains when it does not [@grossman1981informational; @verrecchia1983discretionary; @dye1985disclosure].


``` r
items_8k <- tibble::tribble(
  ~item,  ~title,                                                       ~bochkay, ~initiator,
  "1.01", "Entry into a material definitive agreement",                 "Event-driven", "Firm",
  "1.02", "Termination of a material definitive agreement",             "Event-driven", "Either",
  "1.03", "Bankruptcy or receivership",                                 "Event-driven", "Either",
  "1.05", "Material cybersecurity incidents",                           "Event-driven", "Outside party",
  "2.01", "Completion of acquisition or disposition of assets",         "Event-driven", "Firm",
  "2.02", "Results of operations and financial condition",              "Disclosure-driven", "Varies",
  "2.03", "Creation of a direct financial obligation",                  "Event-driven", "Firm",
  "2.04", "Triggering events that accelerate a financial obligation",   "Event-driven", "Outside party",
  "2.05", "Costs associated with exit or disposal activities",          "Event-driven", "Firm",
  "2.06", "Material impairments",                                       "Event-driven", "Either",
  "3.01", "Notice of delisting or failure to meet a listing standard",  "Event-driven", "Either",
  "3.02", "Unregistered sales of equity securities",                    "Event-driven", "Firm",
  "4.01", "Changes in registrant's certifying accountant",              "Event-driven", "Either",
  "4.02", "Non-reliance on previously issued financial statements",     "Event-driven", "Either",
  "5.01", "Changes in control of registrant",                           "Event-driven", "Either",
  "5.02", "Departure or appointment of directors and certain officers", "Event-driven", "Either",
  "5.03", "Amendments to articles of incorporation or bylaws",          "Event-driven", "Firm",
  "5.07", "Submission of matters to a vote of security holders",        "Event-driven", "Either",
  "7.01", "Regulation FD disclosure",                                   "Disclosure-driven", "Varies",
  "8.01", "Other events",                                               "Disclosure-driven", "Varies",
  "9.01", "Financial statements and exhibits",                          "Exhibit", "Not applicable"
)

items_8k |>
  knitr::kable(col.names = c("Item", "Title", "Bochkay et al. (2026)", "Who sets off the event"),
               caption = "Common Form 8-K items, the event-driven versus disclosure-driven split of Bochkay et al. (2026), and a rough coding of who sets off the underlying event. The last column is a judgment call made for this chapter, not part of their measure.")
```



Table: (\#tab:es-8k-items)Common Form 8-K items, the event-driven versus disclosure-driven split of Bochkay et al. (2026), and a rough coding of who sets off the underlying event. The last column is a judgment call made for this chapter, not part of their measure.

|Item |Title                                                      |Bochkay et al. (2026) |Who sets off the event |
|:----|:----------------------------------------------------------|:---------------------|:----------------------|
|1.01 |Entry into a material definitive agreement                 |Event-driven          |Firm                   |
|1.02 |Termination of a material definitive agreement             |Event-driven          |Either                 |
|1.03 |Bankruptcy or receivership                                 |Event-driven          |Either                 |
|1.05 |Material cybersecurity incidents                           |Event-driven          |Outside party          |
|2.01 |Completion of acquisition or disposition of assets         |Event-driven          |Firm                   |
|2.02 |Results of operations and financial condition              |Disclosure-driven     |Varies                 |
|2.03 |Creation of a direct financial obligation                  |Event-driven          |Firm                   |
|2.04 |Triggering events that accelerate a financial obligation   |Event-driven          |Outside party          |
|2.05 |Costs associated with exit or disposal activities          |Event-driven          |Firm                   |
|2.06 |Material impairments                                       |Event-driven          |Either                 |
|3.01 |Notice of delisting or failure to meet a listing standard  |Event-driven          |Either                 |
|3.02 |Unregistered sales of equity securities                    |Event-driven          |Firm                   |
|4.01 |Changes in registrant's certifying accountant              |Event-driven          |Either                 |
|4.02 |Non-reliance on previously issued financial statements     |Event-driven          |Either                 |
|5.01 |Changes in control of registrant                           |Event-driven          |Either                 |
|5.02 |Departure or appointment of directors and certain officers |Event-driven          |Either                 |
|5.03 |Amendments to articles of incorporation or bylaws          |Event-driven          |Firm                   |
|5.07 |Submission of matters to a vote of security holders        |Event-driven          |Either                 |
|7.01 |Regulation FD disclosure                                   |Disclosure-driven     |Varies                 |
|8.01 |Other events                                               |Disclosure-driven     |Varies                 |
|9.01 |Financial statements and exhibits                          |Exhibit               |Not applicable         |



Item 1.05, for material cybersecurity incidents, was added in 2023, after the sample of @bochkay2026capturing ends. Under their rule of counting every item except 2.02, 7.01, 8.01 and 9.01, it joins the event-driven group. It also shows how the two layers interact inside a single rule: the four-day clock starts when the firm determines that the incident is material, not when the attack happens.

The next chunk builds Event8K from a filing index and runs the confound screen. The filing index here is simulated, so the counts are not realistic. With real data, the items come from the header of each 8-K on EDGAR, one row per item, and the event date from the cover page.


``` r
# Toy filing index: one row per item, with the date of the event it reports
# (the cover page's "date of earliest event reported") and the filing date.
set.seed(11)
n_items <- 3000
filings <- tibble(
  firm       = sample(1:60, n_items, replace = TRUE),
  event_date = as.Date("2016-01-01") + sample(0:(4 * 365), n_items, replace = TRUE),
  item       = sample(items_8k$item, n_items, replace = TRUE)
) |>
  mutate(file_date = event_date + sample(0:5, n(), replace = TRUE)) |>
  left_join(select(items_8k, item, bochkay), by = "item")

# Event8K: event-driven items filed from the end of quarter t - 4 (inclusive)
# to the end of quarter t (exclusive). Disc8K counts Items 2.02, 7.01 and 8.01.
quarter_ends <- seq(as.Date("2017-04-01"), as.Date("2020-01-01"), by = "quarter") - 1
event8k <- tidyr::expand_grid(firm = 1:60, qend = quarter_ends) |>
  mutate(qstart = as.Date(paste0(as.integer(format(qend, "%Y")) - 1,
                                 format(qend, "-%m-%d")))) |>
  left_join(filings, by = join_by(firm, qstart <= file_date, qend > file_date)) |>
  group_by(firm, qend) |>
  summarise(Event8K = sum(bochkay == "Event-driven", na.rm = TRUE),
            Disc8K  = sum(bochkay == "Disclosure-driven", na.rm = TRUE), .groups = "drop")
head(event8k, 4)
#> # A tibble: 4 × 4
#>    firm qend       Event8K Disc8K
#>   <int> <date>       <int>  <int>
#> 1     1 2017-03-31      16      4
#> 2     1 2017-06-30      13      3
#> 3     1 2017-09-30       9      2
#> 4     1 2017-12-31       4      1

# Confound screen: event-driven items whose underlying event falls within one
# day of each focal event. The first three focal dates coincide with an item
# filed three or more days later. The fourth has no item nearby.
event_items <- filter(filings, bochkay == "Event-driven")
focal <- event_items |>
  filter(file_date - event_date >= 3) |>
  slice(1:3) |>
  transmute(firm, day0 = event_date) |>
  bind_rows(tibble(firm = 15, day0 = as.Date("2019-02-20"))) |>
  mutate(lo = day0 - 1, hi = day0 + 1)
screen <- function(date_col) {
  focal |>
    left_join(rename(event_items, d = all_of(date_col)),
              by = join_by(firm, lo <= d, hi >= d)) |>
    group_by(firm, day0) |>
    summarise(n = sum(!is.na(item)), .groups = "drop")
}
inner_join(screen("event_date"), screen("file_date"), by = c("firm", "day0"),
           suffix = c("_by_event_date", "_by_filing_date"))
#> # A tibble: 4 × 4
#>    firm day0       n_by_event_date n_by_filing_date
#>   <dbl> <date>               <int>            <int>
#> 1    15 2019-02-20               0                0
#> 2    16 2019-06-02               1                0
#> 3    34 2016-07-15               1                0
#> 4    58 2019-03-27               1                0
```

Screening by event date flags the three overlapping events. Screening by filing date misses all three, because each filing arrived after the window closed. The two screens answer different questions. An event that investors could observe when it happened is caught by its event date, and one they first learned of from the filing is caught by its filing date, so with real data run both. In daily data, define the window in trading days and move events that occur after the close to the next trading day, as in Section \@ref(sec-intraday-event-studies).

### Designs That Borrow an Involuntary Component {#sec-borrow-involuntary}

When the research question is causal and the event is voluntary, the strongest designs find a part of the event that nobody chose. Each one buys credibility by narrowing the population the estimate describes, and the write-up should say so.

-   **Deaths and incapacity.** Sudden deaths remove an executive or director for reasons unrelated to the firm's prospects [@johnson1985analysis; @nguyen2010value]. The estimate is the value of that person to that firm, not the value of turnover in general.
-   **Close votes.** Shareholder proposals that pass or fail by a few votes are close to random near the threshold. @cunat2012vote use this to value governance proposals and @flammer2015corporate to value CSR proposals, both with a regression discontinuity (Chapter \@ref(sec-regression-discontinuity)). The estimate applies to contested proposals.
-   **Rules instead of committees.** Additions to the S&P 500 are chosen by a committee [@shleifer1986demand]. Russell index membership follows a market-capitalization ranking, which @chang2015regression exploit with a regression discontinuity.
-   **Shocks to the information environment.** Brokerage closures end analyst coverage for reasons unrelated to the covered firms [@kelly2012testing]. Disclosure mandates impose disclosure on firms that had not chosen it [@greenstone2006mandated].
-   **Calendar mechanics in timing.** Firms choose when to announce earnings, which ties timing to the news. @noh2021calendar use calendar rotations, the shift in the weekday on which a firm's habitual announcement date falls from one year to the next, as variation in timing that firms do not choose.

### A Checklist for Voluntary and Involuntary Events {#sec-voluntary-checklist}

1.  Code both layers for every event: who set off the underlying event, and who controlled the disclosure. Report the cell counts of Table \@ref(tab:es-discretion-grid) for the sample.
2.  Write the classification rule before looking at returns. Report the ambiguous cases and show that results survive reclassifying them.
3.  Date each event from its first public revelation. Record the event date, the announcement date and the filing date, and report the lags.
4.  For voluntary events, describe the average abnormal return as the reaction among firms that chose to act. For cross-sectional tests, model the choice and argue for the exclusion restriction, or present the slopes as associations among the firms that acted.
5.  For involuntary events, ask whether the firm controlled the disclosure. If it did, compare events the firm disclosed with events revealed by others, in the spirit of @amir2018firms.
6.  Do not read a difference between voluntary and involuntary versions of an event as the effect of choosing. The groups differ in their underlying events.
7.  Control for concurrent changes in the firm's economics with the trailing count of event-driven 8-K items [@bochkay2026capturing] or a comparable measure, and screen the event window with items dated by the underlying event and by the filing.
8.  When the claim is causal, look for an involuntary component of the event and state the narrower population the resulting estimate describes.

------------------------------------------------------------------------

## Does CAR Measure Value Creation? Evidence from M&A {#sec-car-value-creation-gap}

The discussion so far has treated the cumulative abnormal return as a well-defined object: under the four assumptions in Section \@ref(sec-key-assumptions), CAR is the market's revaluation of the firm in light of the event's information content. A separate and harder question is whether that revaluation actually tracks the *ex-post* value created by the event. The two are not the same. CAR measures what investors believed about the event at the moment the news broke; ex-post value is what the event actually produced over the subsequent months and years. A growing body of work shows that the gap between the two can be large, persistent, and in places systematic. The cleanest setting in which to see this is corporate mergers and acquisitions, where the event is precisely dated, the dollar stakes are enormous, and ex-post outcomes (operating performance, productivity, divestitures, write-downs) are observable.

### The M&A Stylized Facts

The textbook short-window finding is by now well-rehearsed. @bradley1988synergistic showed that the combined CAR of target and acquirer, the *synergy gain*, is reliably positive around tender-offer announcements, around 7.4 percent of combined market capitalization on average. The split between target and acquirer is lopsided: targets routinely earn 20 to 30 percent abnormal returns around mergers and 30 to 40 percent around tender offers, while acquirers earn close to zero on average. @andrade2001new synthesized two decades of this evidence and concluded that mergers create value, but that the acquirer's share is small and often negative. The standard inference was that markets price the deal efficiently, the gains accrue to targets because of competitive bidding, and the average acquirer is paying close to fair value.

That inference began to fray in the early 2000s. @moeller2004firm document a strong size effect: large acquirers earn significantly *negative* announcement returns, even as small acquirers earn positive ones. @moeller2005wealth quantify the aggregate consequence: acquirers lost on the order of 240 billion dollars at announcement during the 1998 to 2001 merger wave alone, against 7 billion dollars in all of the 1980s. @bhagat2005tender propose probability-scaled CARs and methods that exploit returns at intervening events to back out the surprise component of the announcement, and conclude that the perceived value improvements from tender offers are larger than raw CAR suggests, that is, that raw CAR understates value creation. @bouwman2009market show that announcement returns vary systematically with the market valuation environment in which the deal is launched, with high-valuation acquisitions earning high short-run CAR but underperforming over the long run. @bargeron2008why decompose the public-versus-private acquirer gap and link it to differences in bidder managerial ownership, a channel that announcement-window CAR cannot reveal. Governance matters too. @cai2012board find that acquirers earn higher announcement returns when the two firms are connected through their boards, while @harford2012sources trace value destruction to entrenched managers, who avoid private targets and choose targets with low synergies.

Two strands of evidence push directly against the CAR-as-value-creation interpretation. The *long-run shareholder benefit* literature, anchored by @loughran1997long, documents large negative five-year buy-and-hold abnormal returns for *stock-merger* acquirers (around minus 25 percent over five years in their sample) alongside positive five-year returns for cash-tender-offer acquirers, a divergence that is entirely invisible in the announcement window. The *operating-performance and restructuring* literature anchors at @healy1992corporate, who use accounting cash-flow data on the 50 largest US mergers from 1979 through mid-1984 to document post-merger operating-performance gains, and extends through @maksimovic2001market and @maksimovic2011postmerger, who use Census plant-level data to show that acquirers extensively reorganize target assets in the years after the deal, selling roughly 27 percent of target plants and closing another 19 percent within three years. Whatever value mergers ultimately create or destroy is realized through this restructuring, not through the announcement-window price move. @maksimovic2013private extend the comparison to public versus private acquirer waves and find that the two sets of acquirers differ systematically in the magnitude of productivity gains they generate, with public-firm acquirers realizing larger gains on-the-wave and when their stock is highly valued. @golubov2015extraordinary close the loop by showing that acquirer announcement returns are persistent at the firm level, the same acquirers earn unusually high or low CAR across multiple deals, suggesting that CAR reflects an acquirer-specific characteristic that travels with the firm rather than a deal-specific assessment.

### The (Missing) Relation

@bendavid2026missing put this body of evidence on a sharper footing. They take as their premise the workhorse interpretation, that the acquirer's announcement-period CAR is the market's expectation of the value the deal will create, and ask the obvious question: does CAR correlate with ex-post outcomes? They construct a battery of value-creation measures using post-deal data: changes in operating performance, write-downs and impairments of acquired goodwill, divestitures of acquired assets, and the long-horizon survival of the combined entity. They then show, across a large sample of US acquisitions, that announcement CAR is essentially uncorrelated with each of these ex-post outcomes. The missing relation is not a statistical artifact of a particular benchmark or window. The result survives a wide range of factor-model and characteristic-benchmark choices and a wide range of event-window definitions.

Two of their secondary results matter for how to read the broader literature. First, a simple characteristics-based model using only information publicly available at announcement time predicts ex-post outcomes reasonably well, that is, the missing relation is not because outcomes are intrinsically unpredictable. Second, decomposing CAR into a component driven by acquirer characteristics and a component driven by deal characteristics shows that the acquirer-specific component dominates: announcement-period CAR is mostly news about the standalone acquirer that happens to arrive on the deal date, not news about the deal itself. This rationalizes the @golubov2015extraordinary persistence finding and explains why CAR fails as a deal-quality signal in the first place: it is mostly not measuring the deal.

### A Replication on Public Data {#sec-car-bhar-replication}

@bendavid2026missing work from a large proprietary panel of deals matched to SDC Platinum and Compustat, which is not reproducible without a WRDS subscription. Under the *Journal of Finance*'s Data and Code Sharing Policy, the authors' code is deposited alongside the published article, but the underlying SDC, CRSP, and Compustat inputs remain restricted to WRDS subscribers, so the official package documents rather than removes this barrier. What *is* reproducible with nothing more than free daily stock prices is the closely related question that motivates the Loughran-Ritter strand of the literature discussed above: does the market's announcement-window verdict on a deal (CAR) line up with what happened to the acquirer's stock over the following three years (BHAR)? The two measures are not identical to the operating-performance and impairment measures in @bendavid2026missing, a price-based long-run return is itself a noisy, discount-rate-contaminated object, but the exercise is a direct, from-scratch look at the same underlying claim: that a short announcement window is a poor guide to how a deal actually turns out.

The replication uses nineteen large, well-documented US acquisitions announced between 2005 and 2018, chosen because each acquirer traded under a single unchanged ticker for years before and after the deal, which keeps the exercise a plain market-model calculation with no ticker-splicing. The list deliberately spans both deals with a reputation for destroying value (HP/Autonomy, eBay/Skype, Bank of America/Countrywide) and deals with a reputation for creating it (Disney/Pixar, Disney/Marvel, Amazon/Whole Foods), so the sample holds both failures and successes. Because reputation reflects the later outcome, the sample is selected on that outcome, and the exercise is an illustration rather than a test.


``` r
library(tidyverse)

deals <- read.csv("data/car_bhar_replication.csv") %>%
  mutate(date = as.Date(date), announce_date = as.Date(announce_date))

# One row per firm-day: rel_day = 0 is the announcement's first trading day
# (Disney/Lucasfilm uses Oct 31, 2012, the first day markets reopened after
# Hurricane Sandy closed the NYSE on the announcement date itself).
c(n_deals = n_distinct(deals$deal), n_firm_days = nrow(deals))
#>     n_deals n_firm_days 
#>          19       19779
```

For each deal the estimation window is trading days -260 to -31 relative to the announcement, exactly the market-model setup from Step 2 and Step 3 of Section \@ref(sec-event-studies). CAR is the sum of market-model abnormal returns over the three-day window (-1, +1). BHAR is the buy-and-hold abnormal return, computed with the same product formula as Section \@ref(sec-buy-and-hold-abnormal-returns-bhar), from two trading days after the announcement out to roughly three years later (trading day +761), against SPY as the benchmark in both stages.


``` r
compute_deal <- function(sub) {
  est <- filter(sub, rel_day >= -260, rel_day <= -31)
  ev  <- filter(sub, rel_day >= -1,  rel_day <= 1)
  lr  <- filter(sub, rel_day >= 2,   rel_day <= 761)

  mm <- lm(ret_stock ~ ret_mkt, data = est)
  ar_event <- ev$ret_stock - predict(mm, newdata = ev)
  car <- sum(ar_event)

  stock_gross <- prod(1 + (exp(lr$ret_stock) - 1))
  mkt_gross   <- prod(1 + (exp(lr$ret_mkt) - 1))
  bhar <- stock_gross - mkt_gross

  tibble(CAR = car, BHAR = bhar, beta = coef(mm)[["ret_mkt"]])
}

results <- deals %>%
  group_by(deal) %>%
  group_modify(~ compute_deal(.x)) %>%
  ungroup() %>%
  arrange(desc(CAR))
```



Table: (\#tab:mna-car-bhar-table)Three-day announcement-window CAR versus three-year buy-and-hold abnormal return (BHAR) for nineteen large US acquisitions, both measured against SPY. Deals are sorted by announcement CAR.

|deal                            | 3-day CAR| 3-year BHAR| Market beta|
|:-------------------------------|---------:|-----------:|-----------:|
|Comcast / NBCUniversal          |     0.082|       1.090|       1.183|
|Disney / 21st Century Fox       |     0.034|       0.145|       0.619|
|Berkshire Hathaway / BNSF       |     0.023|      -0.139|       0.801|
|Amazon / Whole Foods            |     0.011|       1.437|       1.012|
|Bank of America / Countrywide   |     0.008|      -0.570|       1.057|
|Verizon / Yahoo                 |    -0.013|      -0.269|       0.702|
|Disney / Pixar                  |    -0.014|       0.141|       0.882|
|eBay / Skype                    |    -0.016|      -0.462|       1.110|
|Disney / Marvel                 |    -0.017|       0.576|       1.100|
|Disney / Lucasfilm              |    -0.023|       0.900|       1.111|
|AT&T / DirecTV                  |    -0.027|      -0.048|       0.755|
|Merck / Schering-Plough         |    -0.035|      -0.093|       0.822|
|Bank of America / Merrill Lynch |    -0.057|      -0.802|       1.966|
|Google / Motorola Mobility      |    -0.060|       0.373|       1.029|
|CVS Health / Aetna              |    -0.070|      -0.367|       0.667|
|Microsoft / Nokia D&S           |    -0.080|       0.588|       0.926|
|IBM / Red Hat                   |    -0.082|      -0.548|       0.960|
|Pfizer / Wyeth                  |    -0.101|      -0.112|       0.777|
|HP / Autonomy                   |    -0.273|      -0.163|       0.762|



In Table \@ref(tab:mna-car-bhar-table), HP/Autonomy shows the most extreme announcement reaction, a -27 percent three-day CAR, but that number is not a clean read on the Autonomy deal at all: HP bundled the acquisition announcement with news that it was considering spinning off its PC business and killing the webOS TouchPad on the same day, August 18, 2011, so the announcement window absorbed three pieces of firm-specific news at once. It is the muddiest event in the sample, exactly the case the Implications for Practice discussion below warns about, and it happens to be the deal later confirmed, via an \$8.8 billion goodwill impairment and a UK High Court fraud finding against Autonomy's founder, to have destroyed the most value. Figure \@ref(fig:mna-car-bhar-plot) sets the announcement reaction against the long-run return for every deal in the sample.


``` r
ggplot(results, aes(CAR, BHAR)) +
  geom_point(size = 2) +
  geom_smooth(method = "lm", se = TRUE, linetype = "dashed") +
  geom_hline(yintercept = 0, linetype = "dotted") +
  geom_vline(xintercept = 0, linetype = "dotted") +
  labs(x = "3-day announcement CAR", y = "3-year BHAR") +
  causalverse::ama_theme()
```

<div class="figure" style="text-align: center">
<img src="33-event-study_files/figure-html/mna-car-bhar-plot-1.png" alt="Scatter plot of nineteen acquisitions. Announcement returns range from about minus 0.27 to 0.08, and three-year returns range from about minus 0.8 to 1.4. The fitted line slopes upward from about minus 0.5 to 0.4, but its shaded confidence band is wide and includes zero across the whole range." width="90%" />
<p class="caption">(\#fig:mna-car-bhar-plot)Three-day announcement CAR against three-year buy-and-hold abnormal return for nineteen large US acquisitions. The dashed line is the OLS fit; a flat or noisy relationship is what the missing-relation result predicts.</p>
</div>


```
#> Pearson correlation: 0.32 (95% CI -0.16 to 0.67, p = 0.18, n = 19)
```

The correlation is positive but small, imprecisely estimated, and not distinguishable from zero at conventional levels with a sample this size. That is the point: even on a hand-picked set of highly visible deals with three-day CARs ranging from minus 27 percent to plus 8 percent, the announcement's verdict does not reliably forecast where the stock stands three years later. Disney's four acquisitions in the table make the case in miniature. Pixar and Marvel earned negative announcement CAR (the market's initial reaction was that Disney overpaid) but went on to strong positive three-year BHAR, while Lucasfilm's announcement CAR was the most negative of the four and its long-run BHAR the most positive, the opposite of what a CAR-as-value-creation reading would predict. This is a small, non-random, US-only, price-based replication, not a substitute for the accounting-based panel in @bendavid2026missing, but it points the same way with nothing more than free data and a market model: in this sample the announcement window says little that is reliable about the long run. It cannot show that the two are unrelated. With nineteen deals only a correlation of about 0.6 or more would be detected with 80 percent power, so the data are also consistent with a moderate positive relation. A natural extension is to pull a larger sample from CRSP and SDC Platinum, add the impairment- and divestiture-based outcomes from Compustat that @bendavid2026missing use, and check whether the weak correlation survives the larger, unselected sample, which is the check to run before generalizing from a small hand-picked set of deals.

### Implications for Practice

The Ben-David et al. result does not invalidate event studies, but it sharply constrains what claims they can support. Three implications are worth flagging.

First, for M&A specifically, *announcement CAR is a poor proxy for expected value creation*. Treating it as one, for example by using it as the dependent variable in a cross-sectional regression of "what deal characteristics create value", is essentially regressing on an outcome whose signal-to-noise ratio for the deal is close to zero. Modern best practice in M&A empirics increasingly pairs CAR with ex-post measures, operating-performance changes [@healy1992corporate], productivity gains [@maksimovic2001market; @maksimovic2011postmerger], impairment- and divestiture-based outcomes [@bendavid2026missing], or asset-level decompositions of where the gains actually originate [@masulis2023sources, who find that acquirer announcement returns and post-merger performance both rise with the target's share of intangible assets], and treats agreement between the two as the substantive finding.

Second, the result generalizes to event studies in any setting where the focal event arrives bundled with substantial firm-specific information. Earnings announcements, regulatory rulings affecting a single firm, and major product launches all share the structural feature that the announcement-window CAR is dominated by news about the firm that happens to arrive on the event date. The cleaner the event (a regulatory decision affecting many firms simultaneously, a court ruling with timing exogenous to the firm), the closer CAR comes to measuring the event's effect; the muddier the event (a strategic firm choice with substantial coincident firm-specific news), the more the warning applies.

Third, the result reinforces the case made elsewhere in the chapter that long-horizon and ex-post measures are not just a robustness check on short-window CAR but a substantively different object. The chapter's [long-run event-study section](#sec-buy-and-hold-abnormal-returns-bhar) and the productivity- and restructuring-based literature it references are the natural complement to the short-window machinery: when announcement returns and long-run outcomes diverge, that divergence is itself evidence, and the @bendavid2026missing result says the divergence is the rule rather than the exception in M&A. The historical survey in @andrade2001new, the modern critique in @bendavid2026missing, and the handbook treatment in @betton2008corporate together map out the territory.

------------------------------------------------------------------------

## Replicating a Published Event Study: Environmental CSR and Materiality {#sec-csr-materiality-replication}

@flammer2013corporate is one of the most cited event studies in management. She hand-collected Wall Street Journal articles reporting environmental news about US-listed firms from 1980 to 2009, classified each as eco-friendly or eco-harmful (the issues run from emissions, oil spills, and hazardous waste to recycling and climate change), and found that investors reward the first and punish the second, with the reward shrinking and the punishment growing over the three decades. @kofford2026materiality reopen the study in three steps. A narrow replication rebuilds her 1980 to 2009 sample with her design. A quasi-replication extends the sample through 2019, a decade in which sustainability investing was institutionalized. An extension then splits every event by whether the environmental issue is financially material for the firm's industry under the SASB standards, the materiality map that @khan2016corporate showed separates sustainability investments that pay from those that do not.

The section is built as a template for what a reader can do with a well-documented replication package when the underlying price data are licensed. The abnormal returns come from CRSP through Eventus, neither of which can be redistributed, so per-event CARs are not available to us. The authors' Dataverse deposit [@kofford2026materialitydata], released into the public domain under CC0, ships everything else: the 512 hand-coded events, their SASB materiality coding, the confounding-event flags, and the Eventus result listings behind most published table cells. Those listings carry, for every event, the market-model parameters estimated in the pre-event window, and for every cell, the count, mean CAR, positive-to-negative split, and test statistics. That turns out to be enough to verify the published inference, recover cells the deposit does not ship, and ask a question the published tables leave open: how much can a cell of 49 events tell us?

### The Design and What the Deposit Contains

The design is the textbook short-window event study from Section \@ref(sec-event-studies). The event date is the article's publication date, moved forward to the next trading day for the 26 articles that appeared on a day the market was closed. Normal returns come from a market model against the CRSP equally weighted index, fitted by OLS on 200 trading days ending 41 days before the event. The abnormal return is cumulated over the two-day window $(-1, 0)$, and significance is assessed with the original Patell Z (Section \@ref(patell-standardized-residual-psr)) and the generalized sign Z of @cowan1992nonparametric.

The extract in `data/flammer_materiality/` is built from the deposit by `build.R` in the same folder. `events.csv` holds one row per event with its coding and the market-model parameters Eventus printed for it, and `eventus_cells.csv` holds one row per published cell and window.


``` r
library(tidyverse)

csr_events <- read.csv("data/flammer_materiality/events.csv") %>%
  mutate(evt_date = as.Date(evt_date),
         decade   = paste0(floor(cyear / 10) * 10, "s"),
         material = if_else(sasb_material == 1, "Material", "Immaterial"))
csr_cells <- read.csv("data/flammer_materiality/eventus_cells.csv")

csr_cell <- function(listing, win = "(-1,0)") {
  r <- filter(csr_cells, .data$listing == !!listing, window == win)
  stopifnot(nrow(r) == 1)
  r
}

csr_events %>%
  count(type, decade, material) %>%
  pivot_wider(names_from = c(type, material), values_from = n,
              names_glue = "{type}, {tolower(material)}") %>%
  rename(Decade = decade) %>%
  knitr::kable(caption = "Environmental news events in the Kofford, Lewis, and Melancon (2026) sample by decade, valence, and SASB materiality. The 1980 to 2009 rows are the narrow replication of Flammer (2013); the 2010s are the quasi-replication.")
```



Table: (\#tab:csrmat-data)Environmental news events in the Kofford, Lewis, and Melancon (2026) sample by decade, valence, and SASB materiality. The 1980 to 2009 rows are the narrow replication of Flammer (2013); the 2010s are the quasi-replication.

|Decade | eco-friendly, immaterial| eco-friendly, material| eco-harmful, immaterial| eco-harmful, material|
|:------|------------------------:|----------------------:|-----------------------:|---------------------:|
|1980s  |                        4|                     18|                      11|                    44|
|1990s  |                       12|                     25|                      14|                    63|
|2000s  |                       16|                     42|                       8|                    16|
|2010s  |                       30|                     72|                      16|                   121|



Two features of the sample matter for everything that follows. First, 401 of the 512 events are SASB material, so the immaterial cells are small: 62 eco-friendly and 49 eco-harmful events over forty years, and as few as four in a single decade. Second, the 2010s supply almost half the events, so any pooled 1980 to 2019 number leans heavily on the most recent decade.

### The Published Abnormal Returns

Table \@ref(tab:csrmat-headline) reads the headline numbers straight off the deposited listings.



Table: (\#tab:csrmat-headline)Market-model abnormal returns around environmental news, from the Eventus listings in the Kofford, Lewis, and Melancon (2026) deposit. The window is (-1, 0) unless stated. The starred four-factor statistic is the standardized cross-sectional Z, which Eventus reports in place of Patell's Z for that benchmark.

|Valence      |Specification                     |   N| Mean CAR (%)|   + : -   | Patell Z| Gen. sign Z|
|:------------|:---------------------------------|---:|------------:|:---------:|--------:|-----------:|
|Eco-friendly |1980 to 2009 (narrow replication) | 117|         0.84|  79 : 38  |    3.576|       4.205|
|Eco-friendly |1980 to 2019 (quasi-replication)  | 219|         0.37| 125 : 94  |    2.099|       2.515|
|Eco-friendly |Excluding confounded events       | 201|         0.37| 116 : 85  |    2.064|       2.575|
|Eco-friendly |Carhart four-factor benchmark     | 219|         0.43| 128 : 91  |   2.572*|       2.778|
|Eco-friendly |Window (-1, 1)                    | 219|         0.25| 114 : 105 |    1.140|       1.028|
|Eco-friendly |Window (-1, 2)                    | 219|         0.21| 122 : 97  |    0.591|       2.109|
|Eco-friendly |Window (-1, 3)                    | 219|         0.23| 111 : 108 |    0.724|       0.622|
|Eco-harmful  |1980 to 2009 (narrow replication) | 156|        -0.64|  60 : 96  |   -3.466|      -2.490|
|Eco-harmful  |1980 to 2019 (quasi-replication)  | 293|        -0.84| 107 : 186 |   -6.746|      -4.251|
|Eco-harmful  |Excluding confounded events       | 268|        -0.93| 94 : 174  |   -6.844|      -4.547|
|Eco-harmful  |Carhart four-factor benchmark     | 293|        -0.85| 106 : 187 |  -4.734*|      -4.492|
|Eco-harmful  |Window (-1, 1)                    | 293|        -0.94| 107 : 186 |   -6.282|      -4.251|
|Eco-harmful  |Window (-1, 2)                    | 293|        -0.90| 117 : 176 |   -5.329|      -3.082|
|Eco-harmful  |Window (-1, 3)                    | 293|        -0.99| 116 : 177 |   -5.421|      -3.199|





The narrow replication confirms the pattern @flammer2013corporate reported, as the authors conclude: a 0.84 percent two-day abnormal return for eco-friendly news (Patell Z = 3.58) and -0.64 percent for eco-harmful news (Patell Z = -3.47). Adding the 2010s tells two different stories for the two valences. The penalty for eco-harmful news is large and stable across every specification in the table, including the four-factor benchmark, the exclusion of confounded events, and every wider window. The reward for eco-friendly news is not. The pooled 1980 to 2019 estimate falls to 0.37 percent, because the 2010s eco-friendly events earn -0.18 percent on their own, and widening the window by a single day to $(-1, 1)$ cuts the Patell Z to 1.14. A reader who stops at the $(-1, 0)$ row would miss that the positive reaction rests on one window and three decades.

### Reproducing the Test Statistics from the Deposit

The generalized sign test of @cowan1992nonparametric compares the number of positive event-window CARs, $w$, with the number expected from the share of positive abnormal returns each firm shows in its own estimation window:

$$
\hat{p} = \frac{1}{n}\sum_{i=1}^{n} \frac{1}{T_i}\sum_{t \in \text{est}} \mathbb{1}\{AR_{it} > 0\},
\qquad
Z_{GS} = \frac{w - n\hat{p}}{\sqrt{n\hat{p}(1-\hat{p})}}.
$$

Both ingredients are in the deposit. $w$ is the positive count in each cell listing, and each event's share of positive estimation-window residuals is in its parameter row. So we can rebuild every cell from the hand-coded event list (selecting events by valence, period, decade, materiality, and confound flag), average their $\hat{p}_i$, and recompute $Z_{GS}$ without touching a single return.


``` r
csr_members <- function(listing) {
  sel <- csr_events$type == if (grepl("Eco-friendly", listing)) "eco-friendly" else "eco-harmful"
  if (grepl("^Table 2", listing)) sel <- sel & csr_events$replication == 1
  dec <- str_extract(listing, "(19|20)\\d0s")
  if (!is.na(dec)) sel <- sel & csr_events$decade == dec
  if (grepl("SASB Material", listing))   sel <- sel & csr_events$sasb_material == 1
  if (grepl("SASB Immaterial", listing)) sel <- sel & csr_events$sasb_material == 0
  if (grepl("Confounding", listing))     sel <- sel & csr_events$confound == 0
  sel
}

csr_check <- csr_cells %>%
  filter(grepl("^Table [245789] ", listing), !grepl("Four Factor", listing)) %>%
  rowwise() %>%
  mutate(sel     = list(csr_members(listing)),
         n_coded = sum(sel),
         p_hat   = mean(csr_events$pct_resid_pos[sel]),
         z_gs    = (n_pos - n * p_hat) / sqrt(n * p_hat * (1 - p_hat))) %>%
  ungroup()

c(cells_checked      = nrow(csr_check),
  counts_match       = sum(csr_check$n_coded == csr_check$n),
  max_abs_z_gap      = round(max(abs(csr_check$z_gs - csr_check$gsign_z)), 4))
#> cells_checked  counts_match max_abs_z_gap 
#>       59.0000       59.0000        0.0012
```

Every one of the 59 cell-window combinations in Tables 2, 4, 5, 7, 8, and 9 is reproduced: the event counts implied by the hand coding equal the counts Eventus processed, and the recomputed generalized sign Z agrees with the printed value to within 0.0012, which is rounding: Eventus prints the statistic to three decimals and each firm's share of positive residuals to two. This is a stronger check than it looks. It confirms the event dates, the valence coding, the decade and materiality splits, and the confound exclusions all at once, because a single misassigned event shifts both $w$ and $\hat{p}$. What it cannot confirm is the CARs themselves, which need CRSP.

### Recovering Cells the Deposit Does Not Ship

The deposit's README is explicit that a few listings are missing: the eco-harmful halves of the material/immaterial split, three eco-harmful decade-by-materiality cells, and the 2010s eco-harmful decade cell. Because a mean CAR times its count is a sum, and sums add across disjoint cells, these can be recovered by subtraction. The age-tercile listings (Online Appendix Table C2 in the paper) partition every eco-harmful event by materiality, which gives the two materiality totals; the decade cells then follow by differencing.


``` r
csr_sum <- function(listings) sum(map_dbl(listings, ~ with(csr_cell(.x), n * mean_car)))
c2 <- function(mat) paste0("Table C2 - Age T", 1:3, " - SASB ", mat, " - Eco-harmful (-1,0)")
t8 <- function(mat, dec, v = "Eco-harmful") paste0("Table 8 - SASB ", mat, " - ", dec, " - ", v, " (-1,0)")
t5 <- function(dec) paste0("Table 5 - ", dec, " - Eco-harmful (-1,0)")
n_of <- function(mat, dec = NULL) sum(csr_events$type == "eco-harmful" & csr_events$material == mat &
                                      (if (is.null(dec)) TRUE else csr_events$decade == dec))

csr_t4h      <- csr_cell("Table 4 - Eco-harmful (-1,0)")
harm_mat_sum <- csr_sum(c2("Material"))
harm_imm_sum <- csr_sum(c2("Immaterial"))
harm_10s_sum <- with(csr_t4h, n * mean_car) - csr_sum(t5(c("1980s", "1990s", "2000s")))
harm_mat_90s <- harm_mat_sum - csr_sum(t8("Material", c("1980s", "2000s", "2010s")))

csr_derived <- tribble(
  ~type,         ~material,    ~decade,  ~mean_car,
  "eco-harmful", "Material",   "all",    harm_mat_sum / n_of("Material"),
  "eco-harmful", "Immaterial", "all",    harm_imm_sum / n_of("Immaterial"),
  "eco-harmful", "Material",   "1990s",  harm_mat_90s / n_of("Material", "1990s"),
  "eco-harmful", "Immaterial", "1990s",  (csr_sum(t5("1990s")) - harm_mat_90s) / n_of("Immaterial", "1990s"),
  "eco-harmful", "Immaterial", "2010s",  (harm_10s_sum - csr_sum(t8("Material", "2010s"))) / n_of("Immaterial", "2010s"))

# consistency: the two materiality totals must add back to the published Table 4 mean
c(implied_total = round(100 * (harm_mat_sum + harm_imm_sum) / csr_t4h$n, 3),
  published     = 100 * csr_t4h$mean_car)
#> implied_total     published 
#>        -0.837        -0.840
```

The listings print mean CARs to two decimals of a percent, so each printed mean can be off by up to 0.005 percentage points, and the two materiality totals inherit an error of at most that size. The decade cells found by differencing carry more, because the errors of the subtracted cells add up over few events: at most 0.03 points for the material 1990s cell and 0.18 points for the two immaterial cells. The null standard errors of those cells, computed below, are several times larger. The implied total matches the published Table 4 mean, which confirms that the age-tercile cells cover all 293 eco-harmful events.

### Extension: How Much Can a Cell of 49 Events Tell Us?

The extension's headline is that investor reactions concentrate in material events. The immaterial cells are small, so the obvious question is whether a null reaction in those cells is evidence of indifference or simply too little data. Answering it needs a standard error, and the deposit does not report cross-sectional dispersion of CARs. It does report each event's estimation-window residual standard deviation $s_i$, and under the null of no event effect and no change in volatility, a two-day market-model CAR has a variance of about $2 s_i^2 (1 + 1/T)$, ignoring the small market-return term in the Patell correction $C_{it}$ and the equally small covariance between the two prediction errors. With events on different dates, the null standard error of a cell's mean CAR is then

$$
SE_0(\overline{CAR}) = \frac{1}{n}\sqrt{\sum_{i=1}^{n} 2 s_i^2 \left(1 + \frac{1}{T}\right)}.
$$

Before trusting this yardstick, check it. The newer Eventus layout prints the portfolio time-series (CDA) t, whose implied standard error, $\overline{CAR}/t_{CDA}$, is computed from the time series of the cell's equally weighted portfolio residual and so allows for any cross-correlation that the formula above ignores.


``` r
csr_T <- 200
se_null <- function(s) sqrt(sum(2 * s^2 * (1 + 1 / csr_T))) / length(s)

tibble(cell    = c("All eco-harmful", "Eco-friendly, unconfounded", "Eco-harmful, unconfounded"),
       listing = c("Table 4 - Eco-harmful (-1,0)",
                   "Table 9 row 6 - Excluding Confounding Events - Eco-friendly (-1,0)",
                   "Table 9 row 6 - Excluding Confounding Events - Eco-harmful (-1,0)")) %>%
  rowwise() %>%
  mutate(se_from_cda = with(csr_cell(listing), mean_car / cda_t),
         se_null     = se_null(csr_events$resid_sd[csr_members(listing)]),
         ratio       = se_from_cda / se_null) %>%
  ungroup() %>%
  select(-listing) %>%
  knitr::kable(digits = c(0, 5, 5, 2),
    caption = "Null standard error of the mean (-1, 0) CAR built from per-event residual standard deviations, against the standard error implied by the Eventus portfolio time-series (CDA) t.")
```



Table: (\#tab:csrmat-null-se)Null standard error of the mean (-1, 0) CAR built from per-event residual standard deviations, against the standard error implied by the Eventus portfolio time-series (CDA) t.

|cell                       | se_from_cda| se_null| ratio|
|:--------------------------|-----------:|-------:|-----:|
|All eco-harmful            |     0.00151| 0.00147|  1.03|
|Eco-friendly, unconfounded |     0.00157| 0.00158|  0.99|
|Eco-harmful, unconfounded  |     0.00161| 0.00153|  1.05|



The two agree to within a few percent, so the per-event residual standard deviations give a reliable picture of how noisy each cell is. Table \@ref(tab:csrmat-mde) applies the yardstick to the four valence-by-materiality cells.


``` r
csr_mi <- tribble(
  ~type,          ~material,    ~mean_car,
  "eco-friendly", "Material",   csr_cell("Table 7 - SASB Material - Eco-friendly (-1,0)")$mean_car,
  "eco-friendly", "Immaterial", csr_cell("Table 7 - SASB Immaterial - Eco-friendly (-1,0)")$mean_car,
  "eco-harmful",  "Material",   harm_mat_sum / n_of("Material"),
  "eco-harmful",  "Immaterial", harm_imm_sum / n_of("Immaterial")) %>%
  rowwise() %>%
  mutate(sel  = list(csr_events$type == type & csr_events$material == material),
         n    = sum(sel),
         se0  = se_null(csr_events$resid_sd[sel]),
         mde  = (qnorm(0.975) + qnorm(0.80)) * se0) %>%
  ungroup() %>%
  select(-sel)

csr_contrast <- csr_mi %>%
  group_by(type) %>%
  summarise(diff = mean_car[material == "Material"] - mean_car[material == "Immaterial"],
            se_diff = sqrt(sum(se0^2)), .groups = "drop") %>%
  mutate(z_diff = diff / se_diff)

csr_mi %>%
  left_join(csr_contrast, by = "type") %>%
  transmute(Valence = type, SASB = material, N = n,
            `Mean CAR (%)` = round(100 * mean_car, 2),
            `Null SE (%)`  = round(100 * se0, 2),
            `MDE, 80% power (%)` = round(100 * mde, 2),
            `Material minus immaterial, z` = ifelse(material == "Material", round(z_diff, 2), NA)) %>%
  knitr::kable(caption = "Abnormal returns by valence and SASB materiality, with null standard errors and minimum detectable effects (two-sided 5 percent test, 80 percent power) built from per-event residual standard deviations. Eco-harmful means are derived by additivity from the age-tercile listings.")
```



Table: (\#tab:csrmat-mde)Abnormal returns by valence and SASB materiality, with null standard errors and minimum detectable effects (two-sided 5 percent test, 80 percent power) built from per-event residual standard deviations. Eco-harmful means are derived by additivity from the age-tercile listings.

|Valence      |SASB       |   N| Mean CAR (%)| Null SE (%)| MDE, 80% power (%)| Material minus immaterial, z|
|:------------|:----------|---:|------------:|-----------:|------------------:|----------------------------:|
|eco-friendly |Material   | 157|         0.58|        0.18|               0.50|                         2.29|
|eco-friendly |Immaterial |  62|        -0.17|        0.27|               0.77|                           NA|
|eco-harmful  |Material   | 244|        -0.94|        0.15|               0.43|                        -1.34|
|eco-harmful  |Immaterial |  49|        -0.32|        0.44|               1.23|                           NA|





The answer differs by valence. For eco-friendly news the contrast is clear: material events earn 0.58 percent, immaterial events -0.17 percent, and the difference is 2.3 null standard errors. For eco-harmful news it is not. The 49 immaterial events average -0.32 percent, but the cell's minimum detectable effect is 1.23 percent, larger in magnitude than the 0.94 percent penalty on material events, and the material-minus-immaterial contrast is only -1.3 standard errors. A 95 percent interval around the immaterial mean runs from -1.18 to 0.54 percent and contains the material estimate. Because these standard errors assume no event-induced volatility, they are lower bounds, so the true contrasts are if anything weaker. The paper's own contrast is a Welch t-test on event-level CARs, which needs the CRSP data; the point here is what the deposit alone can establish, and it establishes the materiality gap for good news but leaves it open for bad news.

Figure \@ref(fig:csrmat-decades) adds the time dimension, plotting every decade-by-materiality cell with its null 95 percent interval.


``` r
csr_decades <- expand_grid(type = c("eco-friendly", "eco-harmful"),
                           material = c("Material", "Immaterial"),
                           decade = c("1980s", "1990s", "2000s", "2010s")) %>%
  rowwise() %>%
  mutate(sel = list(csr_events$type == type & csr_events$material == material & csr_events$decade == decade),
         n   = sum(sel),
         se0 = se_null(csr_events$resid_sd[sel]),
         listing = t8(material, decade, if (type == "eco-friendly") "Eco-friendly" else "Eco-harmful"),
         source  = if (listing %in% csr_cells$listing) "Published" else "Derived") %>%
  ungroup() %>%
  select(-sel) %>%
  left_join(filter(csr_cells, window == "(-1,0)") %>% select(listing, mean_car), by = "listing") %>%
  rows_update(select(filter(csr_derived, decade != "all"), type, material, decade, mean_car),
              by = c("type", "material", "decade"))

ggplot(csr_decades, aes(decade, 100 * mean_car, colour = material, group = material)) +
  geom_hline(yintercept = 0, linetype = "dotted") +
  geom_line(position = position_dodge(width = 0.4), alpha = 0.5) +
  geom_errorbar(aes(ymin = 100 * (mean_car - 1.96 * se0), ymax = 100 * (mean_car + 1.96 * se0)),
                width = 0.15, position = position_dodge(width = 0.4)) +
  geom_point(aes(shape = source), size = 2.8, stroke = 1.2, fill = "white",
             position = position_dodge(width = 0.4)) +
  scale_shape_manual(values = c(Published = 16, Derived = 21)) +
  facet_wrap(~ type, labeller = as_labeller(c(`eco-friendly` = "Eco-friendly news",
                                              `eco-harmful`  = "Eco-harmful news"))) +
  labs(x = NULL, y = "Mean CAR(-1, 0), percent", colour = "SASB issue", shape = NULL) +
  causalverse::ama_theme() +
  theme(legend.position = "bottom")
```

<div class="figure" style="text-align: center">
<img src="33-event-study_files/figure-html/csrmat-decades-1.png" alt="Two panels of point estimates with intervals by decade, from the 1980s to the 2010s, comparing material and immaterial issues. For eco-friendly news on material issues, the mean return falls from about 1.4 percent in the 1980s to about zero in the 2010s. For eco-harmful news on material issues, it moves from about minus 0.6 percent to about minus 1.2 percent. Estimates for immaterial issues stay within about 0.7 percent of zero, with wide intervals that nearly all include it." width="90%" />
<p class="caption">(\#fig:csrmat-decades)Mean (-1, 0) abnormal return by decade, SASB materiality, and valence, with 95 percent intervals from the null standard error. Hollow points are cells recovered by additivity because the deposit does not ship their listings.</p>
</div>

Among material events the eco-friendly reward declines decade by decade until it disappears in the 2010s, while the eco-harmful penalty is larger after 2000 than before. The immaterial intervals are wide enough to contain most of what the material series does. A weighted regression of the cell means on a decade index, weighting each cell by its inverse null variance, puts numbers on the trends without needing event-level data.


``` r
csr_decades %>%
  mutate(d = match(decade, c("1980s", "1990s", "2000s", "2010s")) - 1) %>%
  group_by(type, material) %>%
  group_modify(~ {
    fit <- lm(mean_car ~ d, data = .x, weights = 1 / se0^2)
    se  <- sqrt(vcov(fit)[2, 2]) / summary(fit)$sigma   # known-variance standard error
    tibble(`Change per decade (pp)` = round(100 * coef(fit)[["d"]], 2),
           SE = round(100 * se, 2), z = round(coef(fit)[["d"]] / se, 2))
  }) %>%
  ungroup() %>%
  knitr::kable(caption = "Grouped-data trend in mean (-1, 0) CAR across decades, by valence and materiality: weighted least squares on the four decade cells with known null variances.")
```



Table: (\#tab:csrmat-trend)Grouped-data trend in mean (-1, 0) CAR across decades, by valence and materiality: weighted least squares on the four decade cells with known null variances.

|type         |material   | Change per decade (pp)|   SE|     z|
|:------------|:----------|----------------------:|----:|-----:|
|eco-friendly |Immaterial |                  -0.36| 0.29| -1.26|
|eco-friendly |Material   |                  -0.51| 0.16| -3.28|
|eco-harmful  |Immaterial |                  -0.18| 0.38| -0.46|
|eco-harmful  |Material   |                  -0.21| 0.12| -1.72|



The material eco-friendly decline is the one trend that the cell data pin down well. The material eco-harmful penalty grows by about a fifth of a percentage point per decade, but with four cells and the 1990s value derived, that slope is suggestive rather than decisive, and the immaterial slopes are uninformative. The paper's own decade test is a robust regression on event-level CARs; this grouped version is the most the deposit allows, and it agrees in direction.

### Extension: Why the Choice of Test Statistic Matters Here

The authors kept Eventus's original Patell Z, which the software itself flags as not recommended, because it is the statistic @flammer2013corporate reported and the published values reproduce only with it. That is the right choice for a narrow replication. It is worth knowing what it costs. As Section \@ref(sec-bmp-test) explains, Patell's Z assumes the event window is no more volatile than the estimation window. If news days are more volatile, as they usually are, Patell over-rejects, while the BMP statistic of @boehmer1991eventstudy rescales by the cross-sectional dispersion of the standardized CARs and does not. The simulation below draws placebo CARs with no true effect, using the actual residual standard deviations of two cells, and inflates event-window variance by a factor $k$.


``` r
set.seed(20261105)
csr_sim <- function(s, k, delta = 0, R = 4000) {
  n    <- length(s)
  S    <- matrix(s, n, R)
  shat <- S * sqrt(rchisq(n * R, csr_T - 2) / (csr_T - 2))          # estimated s_i
  car  <- delta + sqrt(2 * k) * S * matrix(rnorm(n * R), n, R)      # two-day CAR
  scar <- car / (shat * sqrt(2 * (1 + 1 / csr_T)))
  patell <- colSums(scar) / sqrt(n * (csr_T - 2) / (csr_T - 4))
  bmp    <- colMeans(scar) / (apply(scar, 2, sd) / sqrt(n))
  cs_t   <- colMeans(car)  / (apply(car, 2, sd) / sqrt(n))
  c(Patell = mean(abs(patell) > qnorm(0.975)),
    BMP    = mean(abs(bmp)    > qt(0.975, n - 1)),
    `Cross-sectional t` = mean(abs(cs_t) > qt(0.975, n - 1)))
}

s_imm  <- csr_events$resid_sd[csr_events$type == "eco-friendly" & csr_events$material == "Immaterial"]
s_harm <- csr_events$resid_sd[csr_events$type == "eco-harmful"]

csr_size <- expand_grid(cell = c("Immaterial eco-friendly (n = 62)", "All eco-harmful (n = 293)"),
                        k = c(1, 1.5, 2, 3)) %>%
  rowwise() %>%
  mutate(res = list(csr_sim(if (grepl("62", cell)) s_imm else s_harm, k))) %>%
  unnest_wider(res)

knitr::kable(csr_size, digits = 3,
  caption = "Rejection rates of a nominal 5 percent test under the null of no event effect, simulated with the actual residual standard deviations of two cells, when event-window variance is k times estimation-window variance (4,000 replications).")
```



Table: (\#tab:csrmat-sim)Rejection rates of a nominal 5 percent test under the null of no event effect, simulated with the actual residual standard deviations of two cells, when event-window variance is k times estimation-window variance (4,000 replications).

|cell                             |   k| Patell|   BMP| Cross-sectional t|
|:--------------------------------|---:|------:|-----:|-----------------:|
|Immaterial eco-friendly (n = 62) | 1.0|  0.048| 0.049|             0.048|
|Immaterial eco-friendly (n = 62) | 1.5|  0.113| 0.052|             0.054|
|Immaterial eco-friendly (n = 62) | 2.0|  0.171| 0.056|             0.054|
|Immaterial eco-friendly (n = 62) | 3.0|  0.254| 0.052|             0.055|
|All eco-harmful (n = 293)        | 1.0|  0.053| 0.055|             0.052|
|All eco-harmful (n = 293)        | 1.5|  0.108| 0.052|             0.048|
|All eco-harmful (n = 293)        | 2.0|  0.170| 0.050|             0.054|
|All eco-harmful (n = 293)        | 3.0|  0.261| 0.053|             0.052|





With no variance increase all three tests hold their size. Once the event-window variance doubles, Patell rejects a true null about 17 percent of the time, more than three times its nominal rate, while BMP and the cross-sectional t stay near 5 percent. The same simulation answers the power question directly: if immaterial eco-friendly events carried the same 0.58 percent reward as material ones, a BMP test on the 62 events would detect it about 69 percent of the time without a variance increase and only about 41 percent of the time with a doubling. Reporting BMP next to Patell, and a power calculation next to every null cell, are the two additions that would make a replication like this one harder to misread.

### Using the Result in Practice

For a sustainability or investor-relations team, the result is a prioritization rule: environmental initiatives that address the issues SASB flags as material for the firm's industry (the standards are now maintained by the ISSB) are where the market's reward has been concentrated for forty years, though that reward has shrunk to nothing in the most recent decade, while the penalty for harmful news on material issues has, if anything, grown. For an analyst screening ESG news flow, the same map says where to expect price-relevant information. For an expert witness in securities litigation, where event studies are routinely offered as evidence of price impact, this section is a caution in both directions. A significant Patell Z on a small set of announcement days can be an artifact of event-day volatility, and an insignificant reaction in a cell of a few dozen events is not evidence that the news did not matter: with the residual volatility of these firms, a cell of 49 events cannot reliably detect a reaction smaller than about 1.2 percent. Computing the minimum detectable effect from the estimation-window residuals, as above, takes a few lines and should accompany any claim that investors did not react.

------------------------------------------------------------------------

## Long-run Event Studies

Long-horizon event studies analyze the long-term impact of corporate events on stock prices. These studies commonly assume that the distribution of abnormal returns has a mean of zero [@sorescu2017, p. 192]. The evidence of @sorescu2017 that samples with and without confounding events yield similar results comes from three-day windows and does not carry over to long horizons.

However, long-run event studies face several methodological challenges:

-   Systematic biases over time: Estimation errors can accumulate over long periods.
-   Sensitivity to model specification: The choice of asset pricing models can influence results.

Long-run event studies typically use event windows of **12 to 60 months** [@loughran1995new; @brav1997myth].

There are three primary methods for measuring long-term abnormal stock returns:

-   Buy-and-Hold Abnormal Returns (BHAR)
-   [Long-term Cumulative Abnormal Returns (LCARs)](#long-term-cumulative-abnormal-returns-lcars)
-   [Calendar-time Portfolio Abnormal Returns (CTARs)](#sec-calendar-time-portfolio-abnormal-returns), also known as Jensen's Alpha, which better handles cross-sectional dependence and is less sensitive to asset pricing model misspecification.

**Types of Events Analyzed in Long-run Studies**

1.  **Unexpected changes in firm-specific variables**\
    These events are typically not announced, may not be immediately visible to all investors, and their impact on firm value is complex. Examples include:
    -   The effect of customer satisfaction scores on firm value [@jacobson2009financial].
    -   Unexpected changes in marketing expenditures and their potential mispricing effects [@kim2011stock].
2.  **Events with complex consequences**\
    Investors may take time to fully incorporate the information into stock prices. For example:
    -   The long-term impact of acquisitions depends on post-merger integration [@sorescu2007some].

Below is an example using the `crseEventStudy` package, which calculates standardized abnormal returns:


``` r
library(crseEventStudy)

# Example using demo data from the package
data(demo_returns)

SAR <- sar(event = demo_returns$EON,
           control = demo_returns$RWE,
           logret = FALSE)

mean(SAR)
#> [1] 0.006870196
```

### Buy-and-Hold Abnormal Returns (BHAR) {#sec-buy-and-hold-abnormal-returns-bhar}

BHAR is one of the most widely used methods in long-term event studies. It involves constructing a portfolio of benchmark stocks that closely match event firms over the same period and then comparing their returns. The approach was popularized by @loughran1995new in their work on long-run post-issue performance, refined methodologically by @barber1997firm, and given a careful treatment of the inferential problems that long horizons introduce by @lyon1999improved, these three papers are the entry points to the literature, and the procedural choices below largely reflect their accumulated guidance.

BHAR measures returns from:

1.  Buying stocks in event firms.

2.  Shorting stocks in similar non-event firms.

Although cross-sectional correlations can inflate t-statistics and distort significance levels, BHAR's rank order remains reliable [@markovitch2008findings; @sorescu2007some].

To construct the benchmark portfolio, firms are matched based on:

-   Size

-   Book-to-market ratio

-   Momentum

Matching strategies vary across studies. Below are two common procedures:

1.  The approach of @barber1997firm

-   Each July, all common stocks in the CRSP database are classified into ten deciles based on market capitalization from the previous June.

-   Within each size decile, firms are further grouped into five quintiles based on their book-to-market ratios as of the prior December.

-   The benchmark portfolio consists of non-event firms that fit these criteria.

2.  The approach of @wiles2010stock

-   Firms in the same two-digit SIC code with market values between 50% and 150% of the focal firm are selected.

-   From this subset, the 10 firms with the closest book-to-market ratios form the benchmark portfolio.

With the abnormal-return primitive $AR_{it}$ and the arithmetic accumulator $CAR_{it}$ already defined in Section \@ref(sec-event-studies) (Step 4), the long-run object of interest swaps the sum for a product over the post-event window:

$$
BHAR_{t=1}^{T} = \prod_{t=1}^{T} (1 + R_{it}) - \prod_{t=1}^{T} (1 + E(R_{it}))
$$

Unlike CAR, which is arithmetic, BHAR is geometric.

-   In short-term studies, differences between CAR and BHAR are minimal.

-   In long-term studies, the discrepancy is significant. For instance, @barber1997firm show that when annual BHAR exceeds 28%, it dramatically surpasses CAR.

To avoid favoring recent events, researchers in cross-sectional event studies typically treat all events equally when assessing their impact on the stock market over time. This approach helps in identifying abnormal changes in stock prices, particularly when analyzing a series of unplanned events.

However, long-run event studies face several biases that can distort abnormal return calculations:

1.  **Construct Benchmark Portfolios with Fixed Constituents**

One recommended approach is to form benchmark portfolios that do not change their constituent firms over time [@mitchell2000managerial]. This helps mitigate the following biases:

-   **New Listing Bias**\
    Newly public companies often underperform relative to a balanced market index [@ritter1991long]. Including these firms in event studies may distort long-term return expectations. This issue, termed new listing bias, was first identified by @barber1997firm.

-   **Rebalancing Bias**\
    Regularly rebalancing an equal-weighted portfolio can lead to overestimated long-term returns. This is because the process systematically sells winning stocks and buys underperformers, which tends to skew buy-and-hold abnormal returns downward [@barber1997firm].

-   **Value-Weight Bias**\
    Value-weighted portfolios, which assign higher weights to larger market capitalization stocks, may misstate BHARs. Weights move with prices, so no trading is needed and there is no rebalancing bias. The concern is instead that a few very large firms dominate the benchmark, which may then be a poor match for small event firms.

2.  **Buy-and-Hold Without Annual Rebalancing**

Another method involves holding an initial portfolio fixed throughout the investment period. In this approach, returns are compounded, and the average is calculated across all securities:

$$
\prod_{t = s}^{T} (1 + E(R_{it})) = \sum_{j=1}^{n_s} \left( w_{js} \prod_{t=s}^{T} (1 + R_{jt}) \right)
$$

where:

-   $s$ = period in which the portfolio is formed, and $T$ = last period of the holding period,

-   $E(R_{it})$ = benchmark return for event firm $i$ at time $t$,

-   $R_{jt}$ = return on security $j$ of the benchmark portfolio at time $t$,

-   $n_s$ = number of securities in the portfolio at formation period $s$,

-   $w_{js}$ = initial weight of security $j$ in the portfolio at period $s$ (either equal-weighted or value-weighted).

Key Characteristics of This Approach

1.  **No Monthly Adjustments**\
    The portfolio remains fixed based on stocks available at time $s$, meaning:

    -   No new stocks are added after period $s$.
    -   No rebalancing occurs each period.

2.  **Avoids Rebalancing Bias**\
    Since there is no forced buying or selling, distortions due to rebalancing are minimized.

3.  **Market-Weight Adjustment is Required**\
    Since value-weighted portfolios favor larger firms, adjustments may be necessary to prevent a few very large firms from exerting excessive influence on portfolio returns.

------------------------------------------------------------------------

-   The choice between equal-weighted and value-weighted portfolios affects results:
    -   **Equal-weighted portfolios** ensure each firm contributes equally.
    -   **Value-weighted portfolios** reflect real-world investment scenarios but may be skewed toward larger firms.
-   Researchers should define minimum inclusion criteria (e.g., enough pre-event data to form the match). Do not require firms to survive a set time after the event, because that conditions on the outcome and creates survivorship bias. For firms that disappear, use the delisting return and then the benchmark return.

For empirical research, Wharton Research Data Services (WRDS) provides an automated tool for computing Buy-and-Hold Abnormal Returns. This tool allows researchers to generate all types of BHAR measures based on different weighting and rebalancing approaches:

-   **Equal-weighted vs. Value-weighted portfolios**
-   **With vs. Without annual rebalancing**

The WRDS platform enables users to upload their own event data and apply these methodologies efficiently. More details can be found at [WRDS Long-Run Event Study](https://wrds-www.wharton.upenn.edu/pages/get-data/event-study-wrds/long-run-event-study-upload-you-own-events/).

The WRDS tool provides several options for customizing event study settings, summarized in Table \@ref(tab:event-study-wrds-parameters).

| **Parameter** | **Description**                                                                             |
|---------------|---------------------------------------------------------------------------------------------|
| **MINWIN**    | The minimum number of months a firm must trade after the event to be included in the study. |
| **MAXWIN**    | The maximum number of months considered in the event study.                                 |
| **MONTH**     | The event window length (e.g., 12, 24, or 36 months) for BHAR calculation.                  |

Table: (\#tab:event-study-wrds-parameters) WRDS long-run event-study parameters and what they control.

If a firm's monthly returns are missing during the selected event window, matching portfolio returns are used to fill in the gaps. This ensures that BHAR calculations remain consistent even when individual firm data is incomplete.

------------------------------------------------------------------------

### Long-term Cumulative Abnormal Returns (LCARs) {#long-term-cumulative-abnormal-returns-lcars}

Long-term Cumulative Abnormal Returns (LCARs) measure the total abnormal return of an event firm over an extended period post-event. Unlike Buy-and-Hold Abnormal Returns, which use compounding, LCARs sum up abnormal returns over time.

This method is widely used in long-run event studies and is particularly useful for examining how an event's impact evolves gradually rather than instantaneously.

Following @sorescu2007some, the LCAR for firm $i$ over the post-event horizon $(1,T)$ is:

$$
LCAR_{iT} = \sum_{t = 1}^{T} (R_{it} - R_{pt})
$$

where:

-   $R_{it}$ = Rate of return of stock $i$ in month $t$.

-   $R_{pt}$ = Rate of return on the counterfactual (benchmark) portfolio in month $t$.

LCARs aggregate monthly abnormal returns to capture the cumulative effect of an event over time.

------------------------------------------------------------------------

#### Key Considerations in Using LCARs

1.  **Benchmark Portfolio Selection**

The choice of counterfactual portfolio $R_{pt}$ is critical, as it serves as a reference point for detecting abnormal performance. Common benchmarks include:

-   Size and book-to-market matched portfolios\
    Firms are grouped based on market capitalization and book-to-market ratio to control for firm characteristics.

-   Industry-matched portfolios\
    Firms within the same industry (e.g., 2-digit SIC code) provide a relevant comparison.

-   Market model expectations\
    Expected returns are estimated using asset pricing models such as the CAPM or Fama-French 3-factor model.

2.  **Event Window Length**

Long-term event studies use windows ranging from 12 to 60 months [@loughran1995new; @brav1997myth]. A longer window captures the full market reaction but increases the risk of contamination from unrelated events.

3.  **Statistical Significance Issues**

Since LCARs use a simple summation of abnormal returns, they can suffer from:

-   Cross-sectional dependence: Abnormal returns across firms may be correlated, inflating t-statistics.
-   Variance drift: The standard deviation of cumulative returns grows over time, complicating inference.

To correct these biases, researchers often use:

-   Bootstrapping methods
-   [Calendar-time portfolio approaches](#sec-calendar-time-portfolio-abnormal-returns) (e.g., Jensen's Alpha)
-   Skewness-adjusted t-tests [@lyon1999improved]

------------------------------------------------------------------------

Table \@ref(tab:event-study-lcar-vs-bhar) contrasts the two long-run abnormal return aggregations.

| Feature                | LCAR                                             | BHAR                                                     |
|------------------------|--------------------------------------------------|----------------------------------------------------------|
| **Computation**        | Sum of abnormal returns                          | Compounded firm return minus compounded benchmark return |
| **Return Aggregation** | Arithmetic                                       | Geometric                                                |
| **Main Issue**         | Variance drift                                   | Rebalancing bias                                         |
| **Best for**           | Identifying gradual changes in stock performance | Capturing compounding effects                            |

Table: (\#tab:event-study-lcar-vs-bhar) Long-run cumulative abnormal returns (LCAR) versus buy-and-hold abnormal returns (BHAR).

In short-term studies, LCAR and BHAR tend to yield similar results, but in long-term studies, BHAR amplifies the impact of extreme returns, whereas LCAR provides a more linear view.

------------------------------------------------------------------------

Figure \@ref(fig:es-lcar-trajectories) plots simulated long-run cumulative abnormal return paths for 50 event firms over a 60-month event window.


``` r
# Load necessary packages
library(tidyverse)
library(ggplot2)


# Simulate stock returns and benchmark portfolio returns
set.seed(123)
months <- 60  # 5-year event window
firms <- 50   # Number of event firms

# Generate random stock returns (normally distributed)
stock_returns <-
    matrix(rnorm(months * firms, mean = 0.01, sd = 0.05),
           nrow = months,
           ncol = firms)

# Generate benchmark portfolio returns
benchmark_returns <- rnorm(months, mean = 0.009, sd = 0.03)

# Compute LCAR for each firm
LCARs <-
    apply(stock_returns, 2, function(stock)
        cumsum(stock - benchmark_returns))

# Convert to data frame for visualization
LCAR_df <- as.data.frame(LCARs) %>%
    mutate(Month = 1:months) %>%
    pivot_longer(-Month, names_to = "Firm", values_to = "LCAR")

# Plot LCAR trajectories
ggplot(LCAR_df, aes(x = Month, y = LCAR, group = Firm)) +
    geom_line(alpha = 0.3) +
    theme_minimal() +
    labs(
        title = "Long-term Cumulative Abnormal Returns (LCARs)",
        x = "Months Since Event",
        y = "Cumulative Abnormal Return",
        caption = "Each line represents an event firm's LCAR trajectory."
    )
```

<div class="figure" style="text-align: center">
<img src="33-event-study_files/figure-html/es-lcar-trajectories-1.png" alt="Line chart with 50 thin lines that start together at zero. The lines spread steadily over 60 months, and by the end they range from about minus 0.6 to 1.2, with most between minus 0.5 and 0.8." width="90%" />
<p class="caption">(\#fig:es-lcar-trajectories)Simulated long-run cumulative abnormal return (LCAR) trajectories for 50 firms over a 60-month event window, with each line representing one firm's cumulative abnormal return relative to a benchmark portfolio.</p>
</div>

### Calendar-time Portfolio Abnormal Returns (CTARs) {#sec-calendar-time-portfolio-abnormal-returns}

The Calendar-time Portfolio Abnormal Returns (CTARs) method, also known as Jensen's Alpha approach, is widely used in long-run event studies to address cross-sectional dependence among firms experiencing similar events. Unlike BHAR or LCAR, which focus on individual stock returns, CTARs evaluate portfolio-level abnormal returns over time.

This method follows the strict procedure outlined in @wiles2010stock and has key advantages:

-   Controls for cross-sectional correlation by aggregating event firms into portfolios.

-   Reduces model misspecification biases by relying on time-series regressions instead of individual firm-level return calculations.

------------------------------------------------------------------------

#### Constructing the Calendar-time Portfolio

1.  Portfolio Formation
    -   A portfolio is constructed for every day in the calendar time (including all firms that experience an event on that day) and followed over the event days $s$ of the window.\
    -   In a long-run study, the portfolio on day $t$ instead holds every firm whose event occurred within the preceding holding period. There is then one portfolio return per calendar day, and the test uses the mean, or the alpha, of that single series in place of steps 5 to 7.\
    -   Securities in each portfolio are equally weighted to avoid bias from firm size differences.
2.  Compute the Average Abnormal Return for Each Portfolio

For a given portfolio $P$ on day $t$:

$$
AAR_{Pt} = \frac{\sum_{i=1}^S AR_i}{S}
$$

where:

-   $S$ = Number of stocks in portfolio $P$.

-   $AR_i$ = Abnormal return for stock $i$ in the portfolio.

3.  Calculate the Standard Deviation of AAR over the Preceding $k$ Days

    The time-series standard deviation of $AAR_{Pt}$, denoted as $SD(AAR_{Pt})$, is calculated using the preceding $k$ days (rolling window), assuming independence over time.

4.  Standardize the Average Abnormal Return

$$
SAAR_{Pt} = \frac{AAR_{Pt}}{SD(AAR_{Pt})}
$$

5.  Compute the Average Standardized Abnormal Return (ASAAR)

For each event day $s$ of the window, the standardized abnormal returns are averaged across all portfolios in the full calendar time:

$$
ASAAR_s = \frac{1}{n} \sum_{t=1}^{255} SAAR_{P_t,s} \times D_t
$$

where:

-   $SAAR_{P_t,s}$ is the standardized abnormal return, on event day $s$, of the portfolio $P_t$ formed on calendar day $t$.

-   $D_t = 1$ when at least one security is in portfolio $P_t$, otherwise $D_t = 0$.

-   $n$ is the number of days where at least one firm is in the portfolio, defined as:

$$
n = \sum_{t=1}^{255} D_t
$$

6.  Compute the Cumulative Average Standardized Abnormal Return (CASSAR)

The cumulative impact of events over a time horizon $S_1$ to $S_2$ is given by:

$$
CASSAR_{S_1, S_2} = \sum_{s=S_1}^{S_2} ASAAR_s
$$

7.  Compute the Test Statistic

Under the null, each $SAAR$ has variance of about one, so $ASAAR_s$ has variance $1/n$ when the portfolios are independent. If the $ASAAR_s$ values are also independent over time, the standard deviation of the cumulative metric is:

$$
\sqrt{\frac{S_2 - S_1 + 1}{n}}
$$

Thus, the test statistic for assessing statistical significance is:

$$
t = \frac{\sqrt{n} \, CASSAR_{S_1, S_2}}{\sqrt{S_2 - S_1 + 1}}
$$

------------------------------------------------------------------------

#### Limitations of the CTAR Method

While CTAR offers robust cross-sectional controls, it has notable limitations:

1.  Cannot Examine Individual Stock Differences
    -   CTAR only evaluates portfolio-level differences, masking firm-level variations.
    -   A workaround is to construct multiple portfolios based on relevant firm characteristics (e.g., size, book-to-market, industry) and compare their intercepts.
2.  Low Statistical Power
    -   CTAR has been criticized for low power (i.e., high Type II error rates) [@loughran2000uniformly].
    -   Detecting significant abnormal returns requires a large number of event firms and a sufficiently long time-series.

------------------------------------------------------------------------

### Modern Concerns in Long-Run Inference {#sec-long-run-modern-concerns}

The three long-run estimators above (BHAR, LCAR, CTAR) came with early warnings about skewness and benchmark choice [@barber1997firm; @lyon1999improved]. More recent results sharpen both warnings, on the distribution side and on the benchmark side.

@bessembinder2018do documents the extreme skewness of long-run individual-stock returns. Across the full CRSP universe from 1926 to 2016, the median stock underperforms the one-month Treasury bill over its lifetime, and only 4.3% of stocks account for all aggregate net wealth creation; the remaining 95.7% collectively earn zero in excess of T-bills. @bessembinder2023long extend this finding to 64,000 stocks in 42 countries and show the pattern is global. The implication for long-run event studies is direct: the cross-section of $T$-month BHAR is not a tractable bell curve but a sharply right-skewed distribution with a small number of extreme winners. Standard $t$-tests on the BHAR mean are mis-sized in this setting, and the skewness-adjusted tests in @lyon1999improved should be treated as a floor on the corrections needed rather than a complete solution. Bootstrap inference (resampling the cross-section of event firms) and reporting of medians, percentiles, and dollar-weighted means alongside mean BHAR are now expected in long-horizon studies that aspire to publication.

@bessembinder2019characteristic provide the parallel correction on the benchmark side. They use the fitted values from market-wide regressions of returns on lagged firm characteristics as the benchmark, and show that it explains returns after corporate events better than recent four- and five-factor models. Many published long-run abnormal returns shrink toward zero or disappear once the benchmark is calibrated to event-firm characteristics rather than to a universe-wide factor model. The characteristic-benchmark approach is now the most defensible single choice for long-horizon designs and provides a stringent robustness check on factor-model-based BHAR.

Taken together, these three results substantially raise the bar for what long-run event studies need to show. A modern long-horizon design should: (i) report results under both factor-model and characteristic benchmarks, (ii) report bootstrap confidence intervals alongside parametric ones, (iii) report the median and the right-tail percentiles of the BHAR distribution alongside the mean, and (iv) cross-check BHAR against calendar-time portfolio (CTAR) results to detect cross-sectional-correlation contamination. Where these checks agree, the inference is on solid ground; where they disagree, the disagreement is usually substantively informative and worth tracing rather than averaging away.

------------------------------------------------------------------------

## Aggregation

### Over Time

To assess the impact of events on stock performance over time, we calculate the Cumulative Abnormal Return (CAR) for the event windows.

**Hypotheses**:

-   $H_0$: The standardized cumulative abnormal return (SCAR) for stock $i$ is 0 (i.e., the event has no effect on stock performance).
-   $H_1$: The SCAR is not 0 (i.e., the event does have an effect on stock performance).

### Across Firms and Over Time

In addition to evaluating CAR for individual stocks, we may want to aggregate results across multiple firms to determine whether events systematically affect stock prices.

**Additional Assumptions**:

-   **Uncorrelated Abnormal Returns:** The abnormal returns of different stocks are assumed to be uncorrelated. This is a strong assumption, but it holds reasonably well if event windows for different stocks do not overlap.
-   **Overlapping Event Windows:** If event windows do overlap, follow the methodology proposed by @bernard1987cross and @schipper1983evidence, @schipper1983effects.

**Hypotheses**:

-   $H_0$: The mean abnormal return across all firms is 0 (i.e., there is no systematic effect of the event).
-   $H_1$: The mean abnormal return across all firms is different from 0 (i.e., the event has a systematic effect).

### Statistical Tests

The parametric (t-test, [Patell Standardized Residual](#patell-standardized-residual-psr)) and non-parametric (sign, Wilcoxon, generalized sign, Corrado rank) tests cataloged in Section \@ref(sec-testing-in-event-studies) carry over directly to the cross-firm aggregate, with the choice between aggregating CAR or SCAR turning on whether the true abnormal return is larger for firms with higher return variance (favoring CAR) or is roughly constant across firms (favoring SCAR).

------------------------------------------------------------------------

## Heterogeneity in the Event Effect

The impact of an event on stock performance can vary significantly across firms due to firm-specific or event-specific characteristics. We model this heterogeneity using the following regression framework:

$$
y = X \theta + \eta
$$

where:

-   $y$ = Cumulative Abnormal Return (CAR) for a given event window.
-   $X$ = Matrix of firm- or event-specific characteristics that explain heterogeneity in the event effect.
-   $\theta$ = Vector of coefficients capturing the impact of these characteristics on abnormal returns.
-   $\eta$ = Error term, capturing unobserved factors.

Selection bias can arise if firm characteristics influence both the likelihood of experiencing the event and the magnitude of abnormal returns. One common issue is investor anticipation:

-   **Example:** Larger firms might benefit more from an event, leading investors to preemptively price in the expected effect, potentially distorting CAR measurements.

-   This can result in an endogeneity problem, where expected returns are systematically related to firm characteristics.

White's heteroskedasticity-consistent $t$-statistics handle the unequal variance of CARs across firms, but they do not remove this bias. Bias from selection or anticipation needs a model of the selection process or a research design, as discussed in Section \@ref(sec-voluntary-estimand).

> **Key Point:** Even if the average CAR is not significantly different from zero, analyzing heterogeneity remains essential, particularly when CAR variance is high [@boyd2010chief].

------------------------------------------------------------------------

### Common Variables Affecting CAR in Marketing and Finance

Event effects on stock returns can be influenced by various firm-specific and market-specific factors. The following variables are commonly examined in event studies, as summarized in @sorescu2017 (Table 4).

**Firm-Specific Characteristics**

1.  **Firm Size**
    -   **Finance Literature:** Typically **negatively correlated** with abnormal returns.
    -   **Marketing Literature:** Results are **mixed**, suggesting different dynamics.
    -   **Interpretation:** Large firms may have less information asymmetry, leading to smaller stock reactions.
2.  **Number of Event Occurrences**
    -   A firm that frequently experiences similar events may see diminishing stock market reactions over time.
3.  **R&D Expenditure**
    -   Higher R&D investment often signals long-term innovation potential but may also increase risk, affecting abnormal returns.
4.  **Advertising Expense**
    -   Can enhance brand equity and consumer perception, leading to a stronger stock price response to events.
5.  **Marketing Investment (SG&A - Selling, General & Administrative Expenses)**
    -   A proxy for strategic spending on market development.
    -   High marketing investment may drive higher abnormal returns if perceived as value-enhancing.
6.  **Financial Leverage (Debt-to-Equity Ratio)**
    -   High leverage can amplify risk, leading to more pronounced market reactions to events.
7.  **Book-to-Market Ratio**
    -   A fundamental indicator of valuation.
    -   High book-to-market firms (value stocks) may respond differently to events compared to low book-to-market firms (growth stocks).
8.  **Return on Assets (ROA)**
    -   A measure of firm profitability.
    -   Higher ROA firms may be less susceptible to negative shocks.
9.  **Free Cash Flow**
    -   High free cash flow can signal financial flexibility, potentially mitigating negative event impacts.
10. **Sales Growth**
    -   A proxy for firm momentum.
    -   Higher growth firms may exhibit stronger abnormal returns following positive events.
11. **Firm Age**
    -   Younger firms may experience higher abnormal returns due to greater investor uncertainty and information asymmetry.

------------------------------------------------------------------------

**Industry-Specific & Market-Level Characteristics**

12. **Industry Concentration (Herfindahl-Hirschman Index - HHI, Number of Competitors)**
    -   High industry concentration (fewer competitors) can reduce competitive pressure, leading to stronger abnormal returns.
13. **Market Share**
    -   Firms with higher market share may experience weaker abnormal returns due to already-established dominance.
14. **Market Size (Total Sales Volume within the Firm's SIC Code)**
    -   A measure of industry attractiveness.
    -   Events occurring in larger markets may have muted effects due to broader investor diversification.
15. **Marketing Capability**
    -   Firms with stronger marketing capabilities may better leverage events for long-term brand and revenue growth, influencing CAR.

------------------------------------------------------------------------

## Expected Return Calculation {#sec-expected-return-calculation}

Expected return models are essential for estimating abnormal returns in event studies. These models help separate normal stock price movements from those caused by specific events.

------------------------------------------------------------------------

### **Statistical Models for Expected Returns**

Statistical models rely on assumptions about the behavior of returns, often assuming stable distributions [@owen1983class]. These models do not impose economic constraints but instead focus on statistical properties of returns.

#### **Constant Mean Return Model**

The simplest statistical model assumes that a stock's expected return is simply its historical mean return:

$$
Ra_{it} = R_{it} - \bar{R}_i
$$

where:

-   $R_{it}$ = observed return of stock $i$ in period $t$
-   $\bar{R}_i$ = mean return of stock $i$ over the estimation period
-   $Ra_{it}$ = abnormal return in period $t$ (i.e., deviation from historical average)

**Assumptions:**

-   The expected return of each stock is constant over time.
-   This assumption is questionable, as market conditions evolve dynamically.

> **Empirical Note:**\
> The constant mean return model typically delivers similar results to more complex models since the variance of abnormal returns is not substantially reduced when using more sophisticated statistical approaches [@brown1985using].

------------------------------------------------------------------------

#### **Market Model**

A widely used alternative to the constant mean model is the market model, which assumes that stock returns are linearly related to market returns:

$$
R_{it} = \alpha_i + \beta_i R_{mt} + \epsilon_{it}
$$

where:

-   $R_{it}$ = return of stock $i$ in period $t$
-   $R_{mt}$ = market return in period $t$ (e.g., S&P 500 index)
-   $\alpha_i$ = stock-specific intercept (capturing average return not explained by the market)
-   $\beta_i$ = systematic risk (market beta) of stock $i$
-   $\epsilon_{it}$ = zero-mean error term with variance $\sigma^2$, capturing idiosyncratic risk

**Notes on Implementation:**

-   The market return ($R_{mt}$) is typically proxied using:
    -   S&P 500 index
    -   CRSP value-weighted index
    -   CRSP equal-weighted index
-   If $\beta_i = 0$, the market model reduces to the constant mean return model.

> **Key Insight:**\
> The better the fit of the market model, the lower the variance of abnormal returns, making it easier to detect event effects.

**Robust Estimation:**

-   To account for heteroskedasticity and autocorrelation, it is recommended to use the Generalized Method of Moments (GMM) for estimation.

------------------------------------------------------------------------

#### **Fama-French Multifactor Models**

The Fama-French family of models extends the market model by incorporating additional factors that capture systematic risks beyond market exposure.

**Key Considerations:**

-   There is a distinction between using total return and excess return as the dependent variable.
-   The correct specification involves excess returns for both individual stocks and the market portfolio [@fama2010luck, p. 1917].

> Interpretation of $\alpha_i$:\
> $\alpha_i$ represents the abnormal return, i.e., the return that is unexplained by the model.

##### **Fama-French Three-Factor Model (FF3)**

This model is due to @fama1993common:

$$
\begin{aligned}
E(R_{it}|X_t) - r_{ft} &= \alpha_i + \beta_{1i} (E(R_{mt}|X_t )- r_{ft}) \\
&+ b_{2i} SMB_t + b_{3i} HML_t
\end{aligned}
$$

where:

-   $r_{ft}$ = risk-free rate (e.g., 3-month Treasury bill)
-   $R_{mt}$ = market return (e.g., S&P 500)
-   $SMB_t$ = size factor (returns on small-cap stocks minus large-cap stocks)
-   $HML_t$ = value factor (returns on high book-to-market stocks minus low book-to-market stocks)

##### **Fama-French Four-Factor Model (FF4)**

@carhart1997persistence extends FF3 by adding a momentum factor:

$$
\begin{aligned}
E(R_{it}|X_t) - r_{ft} &= \alpha_i + \beta_{1i} (E(R_{mt}|X_t )- r_{ft}) \\
&+ b_{2i} SMB_t + b_{3i} HML_t + b_{4i} UMD_t
\end{aligned}
$$

where:

-   $UMD_t$ = momentum factor (returns of high past-return stocks minus low past-return stocks)

> **Practical Application in Marketing:**\
> @sorescu2017 [p. 195] recommend:
>
> -   Market Model for short-term event windows.
>
> -   Fama-French Model for long-term windows.
>
> -   However, the statistical properties of the FF model for daily event studies remain untested.

##### **Fama-French Five-Factor Model (FF5)**

@fama2015five augment FF3 with a profitability factor and an investment factor:

$$
\begin{aligned}
E(R_{it}|X_t) - r_{ft} &= \alpha_i + \beta_{1i} (E(R_{mt}|X_t) - r_{ft}) + b_{2i} SMB_t + b_{3i} HML_t \\
&\quad + b_{4i} RMW_t + b_{5i} CMA_t
\end{aligned}
$$

where $RMW_t$ is the return on a portfolio of robust-minus-weak operating profitability stocks and $CMA_t$ is the return on conservative-minus-aggressive investment stocks. FF5 is the current default factor model in cross-sectional asset-pricing tests, and it has largely displaced FF3 in event-study work where the sample includes substantial cross-firm variation in profitability and investment policy. The value factor HML becomes statistically redundant in FF5 in some samples, which is itself diagnostic information about the source of the anomaly.

##### **Hou-Xue-Zhang q-Factor Model**

@hou2015digesting develop a parallel four-factor model derived from the neoclassical investment-q framework: market, size, investment, and profitability factors. The q-factor model has comparable or better explanatory power to FF5 across a wide range of cross-sectional anomalies, and the underlying interpretation, linking returns to firms' investment and profitability decisions, is closer to the economic-equilibrium logic that motivates CAPM than to the empirical-factor logic that motivates FF3. For event studies of corporate actions where the event itself plausibly changes investment policy (capital expenditure announcements, divestitures, acquisitions), the q-factor model provides a more theoretically coherent benchmark than the Fama-French models.

##### **Mispricing and Behavioral Factors**

A separate strand of the recent literature augments the standard factor models with factors built explicitly from mispricing or behavioral signals. @stambaugh2017mispricing construct two mispricing factors, MGMT and PERF, from anomalies grouped by their relation to managerial action and to firm performance, and show that the resulting four-factor model (market, size, MGMT, PERF) absorbs the bulk of anomaly-based predictability. @daniel2020short propose short-horizon (PEAD-based) and long-horizon (financing-based) behavioral factors that capture distinct components of the cross-section. For event studies in marketing and management, where investor under- or over-reaction to soft information is often the substantive question, these models show whether an event return goes beyond known mispricing patterns. The cost is that a behavioral factor can absorb the very reaction the researcher is studying, so results should also be reported under a benchmark without it.

##### **Characteristic-Based Benchmarks**

The factor models above net out priced risk by regressing returns on common factors. A complementary approach nets out *characteristic* exposure. One way is to match each event firm to a portfolio of non-event firms with similar size, book-to-market, momentum, and (where relevant) profitability and investment characteristics. Another is to use the fitted values from regressions of returns on lagged characteristics. @bessembinder2019characteristic show that this second benchmark explains returns after corporate events better than recent four- and five-factor models, and they document that many published long-run abnormal returns shrink toward zero or disappear once the benchmark is calibrated to event-firm characteristics rather than to a universe-wide factor model. For long-horizon designs the characteristic benchmark is now the most defensible choice, and for short-horizon designs it provides a useful robustness check on factor-model results.

##### **Machine-Learning Normal-Return Models**

The factor-model and characteristic-benchmark approaches both fit a small number of linear features. A separate methodological frontier fits the expected-return model with high-dimensional, nonlinear machine-learning predictors. @gu2020empirical benchmark a range of ML estimators (penalized regression, random forests, gradient-boosted trees, neural networks) and find that the best of them, trees and neural networks, forecast returns better than leading regression-based strategies, with the gains traced to nonlinear interactions among predictors. The same forecasts can serve as the normal return in an event study, which is most attractive where linear factor models fit poorly. The practical caveat is that ML normal-return models trade interpretability for fit, the abnormal return becomes the residual from a black-box prediction rather than a clean deviation from a market-model intercept, and they require careful out-of-sample protocols to avoid look-ahead contamination in the estimation window.

------------------------------------------------------------------------

### **Economic Models for Expected Returns**

Economic models impose theoretical constraints on expected returns based on equilibrium asset pricing theory. The two most widely used models are:

#### **Capital Asset Pricing Model (CAPM)** {#capital-asset-pricing-model-capm}

CAPM is derived from modern portfolio theory and assumes that expected returns are determined solely by market risk:

$$
E(R_i) = R_f + \beta_i (E(R_m) - R_f)
$$

where:

-   $E(R_i)$ = expected return of stock $i$
-   $R_f$ = risk-free rate
-   $E(R_m) - R_f$ = market risk premium (excess return of market portfolio)
-   $\beta_i$ = firm-specific market beta (systematic risk measure)

> **Key Assumption:**\
> Investors hold the market portfolio, and only systematic risk (beta) matters.

------------------------------------------------------------------------

#### **Arbitrage Pricing Theory (APT)** {#arbitrage-pricing-theory-apt}

APT generalizes CAPM by allowing multiple risk factors to drive expected returns:

$$
R = R_f + \Lambda f + \epsilon
$$

where:

-   $\Lambda$ = factor loadings (sensitivities to risk factors)
-   $f \sim N(\mu, \Omega)$ = vector of risk factors
    -   $\mu$ = expected risk premiums
    -   $\Omega$ = factor covariance matrix
-   $\epsilon \sim N(0, \Psi)$ = idiosyncratic error term

> **APT vs. CAPM:**
>
> -   CAPM assumes a single factor (market risk).
>
> -   APT allows multiple systematic factors, making it more flexible for empirical applications.

------------------------------------------------------------------------

**Summary: Model Comparison**

Table \@ref(tab:event-study-return-models) compares the expected-return models commonly used to compute abnormal returns.

| Model                                 | Key Assumptions                                                         | Factors Considered                                            | Best Use Case                                    |
|---------------------------------------|-------------------------------------------------------------------------|---------------------------------------------------------------|--------------------------------------------------|
| Constant Mean Return                  | Constant expected return                                                | None                                                          | Simple event studies                             |
| Market Model                          | Linear relationship with market returns                                 | Market factor ($R_m$)                                         | Short-term studies                               |
| CAPM                                  | Market is the only risk factor                                          | Market factor ($R_m$)                                         | Classic asset pricing                            |
| APT                                   | Multiple systematic risks matter                                        | Market + other factors                                        | Flexible risk modeling                           |
| Fama-French (FF3) [@fama1993common]   | Size and value factors matter                                           | Market, Size (SMB), Value (HML)                               | Medium- to long-term studies                     |
| Carhart (FF4) [@carhart1997persistence] | Momentum also matters                                                  | Market, Size, Value, Momentum                                 | Momentum-driven strategies                       |
| Fama-French Five-Factor [@fama2015five] | Profitability and investment matter                                   | Market, Size, Value, RMW, CMA                                 | Current default for long-horizon designs         |
| q-Factor [@hou2015digesting]          | Returns track investment-q                                              | Market, Size, Investment, Profitability                       | Corporate actions changing investment policy     |
| Mispricing factors [@stambaugh2017mispricing] | Mispricing channels persist                                      | Market, Size, MGMT, PERF                                      | Anomaly-rich samples                             |
| Behavioral factors [@daniel2020short] | Investor under- or over-reaction priced                                 | Market + PEAD + FIN                                           | Behavioral hypotheses, marketing/management      |
| Characteristic benchmark [@bessembinder2019characteristic] | Lagged characteristics predict normal returns    | Implicit, via fitted return from regressions on characteristics | Long-horizon studies, robustness check           |
| Machine-learning model [@gu2020empirical] | Nonlinear, high-dimensional predictors                              | Many; selected by penalized or tree ensembles                 | Samples where linear factor models fit poorly    |

Table: (\#tab:event-study-return-models) Expected-return models for event studies, with key assumptions, factors, and recommended use cases. The block of post-FF4 models, FF5, q-factor, mispricing/behavioral, characteristic-benchmark, and machine-learning, has become the modern menu; the choice among them is increasingly driven by what the event plausibly changes (risk, characteristics, or behavior) rather than by historical convention.

------------------------------------------------------------------------

## Application of Event Study

Software for event studies spans short-window finance event studies, panel-DiD-style econometric event studies, and high-throughput pipelines for tens of millions of firm-events. Table \@ref(tab:event-study-r-packages) groups the most-used packages by what they are designed for.

| Package                                       | Language | What it does                                                                                                                            |
|-----------------------------------------------|--------------------|----------------------------------------------------------------------------------------------------------------------------|
| `eventstudyfin`                               | R        | AR, CAR and BHAR under expected-return models from the market model to Fama-French and q-factor models, with 28 test statistics and `es_diagnose()` to check their assumptions on the sample. Also control-firm ATT estimators with placebo or event-date clustered inference following @goldsmith2025causal, and Brown-Warner size and power simulation. Installable from `mikenguyen13/eventstudyfin` |
| `eventstudies`                                | R        | Classical short-window event studies; bootstrap inference plus t-test and Patell; maintained at `xKDR/eventstudies` on GitHub          |
| `erer`                                        | R        | Compact implementation of the canonical market-model event study with built-in plotting                                                 |
| `estudy2`                                     | R        | Most complete suite of parametric and nonparametric tests, including Patell, BMP, Kolari-Pynnonen ADJ-BMP, GRANK, Corrado, Cowan; installable from `irudnyts/estudy2` |
| `EventStudy`                                  | R        | Commercial event-study API client (EventStudyTools.com), with subscription tiers                                                        |
| `AbnormalReturns`                             | R        | Lightweight market-model and constant-mean abnormal-return helpers, installable from `axelperschmann/AbnormalReturns`                  |
| `PerformanceAnalytics`                        | R        | General risk and performance toolkit; useful for long-run BHAR and CTAR construction                                                    |
| `crseEventStudy`                              | R        | Standardized abnormal returns with cross-sectionally and serially robust SEs                                                            |
| `eventstudyr`                                 | R        | Panel-DiD-style event-study estimation implementing @freyaldenhoven2025visualization, with sup-t bands and "least wiggly" Wald-region paths; maintained at `JMSLab/eventstudyr`, on CRAN |
| `fixest`                                      | R        | The workhorse for econometric event studies; `i()` syntax for dummy expansion and `sunab()` for the @sun2021estimating estimator       |
| `did`                                         | R        | Canonical @callaway2021difference implementation: group-time ATTs with multiple periods                                                 |
| `did2s`                                       | R        | Two-stage @gardner2022two estimator (numerically equivalent to the @borusyak2024revisiting imputation under standard panel designs)     |
| `didimputation`                               | R        | Dedicated implementation of the @borusyak2024revisiting imputation event-study                                                          |
| `HonestDiD`                                   | R        | Partial-identification bounds under relaxed parallel trends [@rambachan2023more]                                                        |
| `etwfe`                                       | R        | Extended TWFE / two-way Mundlak DiD                                                                                                     |
| `staggered`                                   | R        | Efficient estimator under random treatment timing (Roth and Sant'Anna)                                                                  |
| `AbnormalReturns.jl`                          | Julia    | High-throughput regression-based abnormal returns for millions of firm-events                                                            |
| `eventstudy`                                  | Python   | Market model, constant-mean, FF3; AR, CAR, AAR, CAAR routines                                                                            |
| `eventstudy2` (Stata)                         | Stata    | Kaspereit's flexible event-study command                                                                                                |
| `csdid`, `did_imputation`, `did_multiplegt_dyn`, `eventdd` | Stata | Modern staggered-DiD estimators ported to Stata                                                                                          |

Table: (\#tab:event-study-r-packages) Software for short-window finance event studies (top block), panel-DiD-style econometric event studies (middle block), and non-R alternatives (bottom block). The split mirrors the distinction made explicit in Section \@ref(sec-econometric-event-study-designs).

To install the main R packages, run:


``` r
install.packages(
    c(
        "erer",
        "EventStudy",
        "PerformanceAnalytics",
        "crseEventStudy",
        "eventstudyr",
        "fixest",
        "did",
        "did2s",
        "didimputation",
        "HonestDiD",
        "etwfe",
        "staggered",
        "tidyquant",
        "tidyverse"
    )
)

# Not on CRAN:
# remotes::install_github("mikenguyen13/eventstudyfin")
# remotes::install_github("irudnyts/estudy2")
# remotes::install_github("xKDR/eventstudies")
# remotes::install_github("axelperschmann/AbnormalReturns")

# Development version, which may be ahead of CRAN:
# remotes::install_github("JMSLab/eventstudyr")
```

### **Sorting Portfolios for Expected Returns**

A common approach in finance is to sort stocks into portfolios based on firm characteristics such as size and book-to-market (B/M) ratio. This method helps control for the possibility that standard models (e.g., Fama-French) may not be correctly specified.

**Sorting Process**

1.  Sort all stock returns into 10 deciles based on size (market capitalization).

2.  Within each size decile, sort returns into 10 deciles based on B/M ratio.

3.  Calculate the average return of each portfolio for each period (i.e., the expected return for stocks given their characteristics).

4.  Compare each stock's return to its corresponding portfolio.

> **Important Notes:**
>
> -   Sorting often leads to more conservative estimates compared to Fama-French models.
>
> -   If the event study results change depending on the sorting order (e.g., sorting by B/M first vs. size first), this suggests that the findings are not robust.

### **`erer` Package**

The `erer` package provides a straightforward implementation of event studies.

**Step 1: Load Required Libraries**


``` r
library(erer)
library(ggplot2)
library(dplyr)
```

**Step 2: Load Sample Data**

The package includes an example dataset, `daEsa`, which contains stock returns and event dates.


``` r
data(daEsa)
head(daEsa)
#>       date       tb3m    sp500     bbc     bow     csk      gp      ip
#> 1 19900102  0.3973510  1.76420  2.5352  1.3575  0.6289  4.1237  1.3274
#> 2 19900103  0.6596306 -0.25889  0.2747  0.8929  6.2500  0.9901 -0.2183
#> 3 19900104 -0.5242464 -0.86503 -1.3699 -0.4425 -2.3529  0.7353 -0.4376
#> 4 19900105 -0.6587615 -0.98041 -0.5556 -0.4444  1.2048  0.0000  0.2198
#> 5 19900108  0.0000000  0.45043 -1.3966 -0.8929 -1.1905  0.4866 -0.2193
#> 6 19900109  0.1326260 -1.18567  0.2833 -0.4505 -2.4096 -0.2421 -2.1978
#>       kmb     lpx     mwv     pch     pcl      pop     tin     wpp
#> 1  1.8707  1.7341  1.6529  4.0816  1.5464  2.43525 -1.0791  2.9197
#> 2 -0.3339  0.8523  2.0325  0.0000  0.5076  1.41509 -1.4545  0.7092
#> 3 -0.1675 -0.2817  0.3984  0.3268 -0.5051 -0.93023 -0.1845  2.1127
#> 4 -0.6711 -0.8475 -0.3968 -0.6515 -0.5076  0.00000  0.5545 -0.6897
#> 5  1.0135 -0.5698 -0.3984  0.3279  1.0204 -0.93897 -0.5515 -0.6944
#> 6 -2.1739 -0.2865 -1.6000  0.3268 -2.5253 -3.79147 -2.4030  0.6993
#>        wy
#> 1  2.7149
#> 2 -2.2026
#> 3 -0.9009
#> 4 -0.4545
#> 5  0.0000
#> 6 -1.8265
```

**Step 3: Compute Abnormal Returns**

We define the estimation window (250 days before the event) and the event window ($\pm5$ days around the event):


``` r
hh <- evReturn(
    y = daEsa,      
    firm = "wpp",   
    y.date = "date",
    index = "sp500", 
    est.win = 250,   
    event.date = 19990505, 
    event.win = 5    
)

```

**Step 4: Visualizing the Results**

Figure \@ref(fig:es-erer-evreturn-plot) plots the abnormal-return path produced by `erer::evReturn()` for the WPP/SP500 example over the $\pm5$-day event window.


``` r
plot(hh)
```

<div class="figure" style="text-align: center">
<img src="33-event-study_files/figure-html/es-erer-evreturn-plot-1.png" alt="Line chart of cumulative abnormal return in percent for each day from minus 5 to 5. The line starts at about 4.6, peaks at about 6 two days before the event, and falls to about 1.8 on the event day and minus 0.9 two days after it. It recovers to about 4.4 by day 5." width="90%" />
<p class="caption">(\#fig:es-erer-evreturn-plot)Abnormal-return path for WPP relative to the S\&P 500 over a $\pm5$-day event window, generated by the erer package's evReturn() routine.</p>
</div>

### Eventus

Eventus produces two types of output:

1.  [Basic Event Study]: average abnormal returns for the sample, under a choice of estimation methods (e.g., the market model or the calendar-time approach). It does not report the return of each event, so it cannot feed a regression that explains abnormal returns.

2.  [Cross-sectional Analysis of Eventus]: abnormal returns for each event, from monthly or daily data, which can be the dependent variable in such a regression.

For the expected-return model, @sorescu2017 recommend the market model for short windows and the Fama-French model for long ones.

#### Basic Event Study

1.  Input a text file containing a firm identifier (e.g., PERMNO, CUSIP) and the event date.
2.  Choose the market index, equally weighted or value weighted (i.e., weighted by market capitalization). Fama-French and Carhart factors are also available.
3.  Set the estimation options.
    1.  `ESTLEN` sets the length of the estimation period in trading days. A longer period gives more precise estimates, and a single outlier in it carries less weight. Table \@ref(tab:event-study-estimation-window) lists common choices.

    2.  With the "autodate" option, the first trading day after the event date is used if the event falls on a weekend or holiday.
4.  Choose the window for abnormal returns, which depends on the event.
5.  Choose the test, either parametric (including [Patell Standardized Residual (PSR)](#patell-standardized-residual-psr)) or non-parametric.

#### Cross-sectional Analysis of Eventus

The steps are those of the [Basic Event Study], and the output lists the abnormal return of each event.

------------------------------------------------------------------------

## Practical Guidance on Event Studies

Whether an event study is an appropriate tool depends less on the method itself and more on the setting in which it is deployed. The classical finance setting, a single firm, a precisely dated announcement, liquid continuously priced securities, and an event window short enough that confounding news is unlikely, is where the method earns its reputation. Regulatory rulings whose timing is exogenous, unexpected earnings surprises, sudden executive departures, and M&A announcements all fit. Outside this zone, the method can still be useful, but it begins to inherit the identification challenges of whatever surrounding design is doing the causal work.

The biggest threat to a clean event study is not the statistics but the narrative. Confounding news is the number-one reason event-study estimates are disputed in practice. If a regulatory announcement coincides with an earnings release, a macroeconomic shock, or a peer firm's news event, the abnormal returns reflect all of it. The remedy is boring but essential: check a news feed for every day in the event window, document what you find, and either pre-commit to a specification that excludes contaminated events or report robustness to their exclusion.

Two inference issues deserve specific attention. Cross-sectional correlation arises when many firms experience the same event on the same day, a sector-wide regulation, a macro shock, a regulatory deadline. Abnormal returns across those firms are not independent, and conventional $t$-tests overstate significance. Calendar-time abnormal returns (CTARs) or clustering at the event-date level fix this. Long-horizon studies (BHARs over one to five years) introduce a different problem: new-listing bias, rebalancing bias, and outcome skewness make long-run estimates notoriously fragile, as documented by @barber1997firm and @lyon1999improved, with the modern distributional and benchmark refinements collected in Section \@ref(sec-long-run-modern-concerns). Treat long-horizon event studies with caution, and always compare BHAR to calendar-time-portfolio results. When the event has a precise public timestamp, the intraday designs surveyed in Section \@ref(sec-intraday-event-studies) shrink the window from days to minutes and remove most of the coincident-news contamination.

The framing matters as much as the mechanics. As emphasized in the opening note to this chapter, abnormal returns *describe* market reactions, they are not automatically causal effects of the event on firm value. Claiming causality requires the event to be unanticipated, precisely dated, and exclusive of confounding news. Where those conditions are plausible (a surprise SEC enforcement action, a court ruling whose timing is outside the firm's control), the event study does identify a causal quantity. Where they are not, the honest framing is "the stock moved around this event by $X$%" rather than "the event caused an $X$% change in firm value."

Even where the conditions are met, the further leap from "the market priced this event at $X$%" to "the event will create $X$% of value" is a separate claim that the @bendavid2026missing results push back on: in M&A and any other setting where the announcement bundles substantial firm-specific news, announcement-period CAR can be dominated by news about the standalone firm rather than about the event. Section \@ref(sec-car-value-creation-gap) lays out the implications. For event studies that aspire to claims about *value creation* rather than market reactions, the modern standard is to pair CAR with ex-post outcomes (operating performance, productivity, divestitures, impairments) and treat agreement between the two as the substantive finding.

For a complete writeup: justify the event and estimation windows (and apply the contaminated-window adjustment of Section \@ref(sec-contaminated-estimation) when serial events or active industry news flow make the estimation window dirty); specify the expected-return model and show its fit in the estimation window (Section \@ref(sec-expected-return-calculation) gives the modern menu of FF5, q-factor, behavioral, characteristic-benchmark, and machine-learning alternatives); report CAR or ACAR with an appropriate test statistic (Patell, BMP, ADJ-BMP/GRANK, or a nonparametric rank test, depending on whether event-induced variance or cross-sectional correlation is the binding concern, per Sections \@ref(sec-bmp-test) and \@ref(sec-kolari-pynnonen-test)); run placebo event studies on non-event dates; include a narrative audit of the event window for confounding news; and, for any claim about value creation rather than market reaction, report ex-post outcomes alongside CAR.

## Econometric Event-Study Designs {#sec-econometric-event-study-designs}

The preceding sections of this chapter cover the *finance* event study: a single information event, a market or factor model fit on a pre-event estimation window, and abnormal returns aggregated over a short event window. That object is descriptive by construction and becomes causal only under the strong identifying assumptions of the Efficient Market Hypothesis, precise event dating, and absence of confounding news.

A second, distinct object also travels under the name "event study" in modern empirical economics: the *dynamic difference-in-differences* regression that traces leads and lags around the timing of a treatment in panel data. The two methods share a visual vocabulary, a coefficient indexed by event time plotted against zero, but they differ fundamentally in the data, the estimand, and the identifying assumptions. Because this chapter sits among quasi-experimental designs, it is important that readers leaving this chapter understand both meanings of the term and know where to go for the modern panel design. This section bridges the two.

### Finance versus Panel Econometric Event Studies

Table: (\#tab:event-study-comparison) Finance event studies versus econometric event studies.

| Dimension                  | Finance event study                                      | Econometric event study                                            |
|----------------------------|----------------------------------------------------------|--------------------------------------------------------------------|
| Data structure             | Daily returns on a small number of firms; short window   | Panel of units over many periods; long pre- and post-treatment     |
| Outcome                    | Abnormal stock return relative to a market or factor model | Any panel outcome (employment, prices, sales, health)             |
| Estimand                   | Cumulative abnormal return $\text{CAR}$ around an event  | Dynamic average treatment effect $\beta_k$ at event time $k$       |
| Identifying assumption     | Efficient markets, no confounding news, correct return model | Parallel trends, no anticipation, stable composition (panel DiD)  |
| Counterfactual             | Predicted return from market/factor model                | Untreated or not-yet-treated units in the same period              |
| Treatment timing           | Firm-specific event dates, aligned in event time (a common date is a special case) | Staggered: treatment date $g_i$ varies across units                |
| Inference target           | Did the market price the event in?                       | What is the path of the treatment effect over time?                |

Table \@ref(tab:event-study-comparison) lays out the contrast across the dimensions that most shape interpretation: data structure, outcome, target estimand, identifying assumption, counterfactual, treatment timing, and the question being asked.

The two designs answer different questions. The finance event study asks: did the asset price move when this information arrived, in a way the market model could not have predicted? The econometric event study asks: across many units treated at potentially different dates, what is the average dynamic path of an outcome before and after treatment, relative to comparable untreated units? The first inherits its causal interpretation from the Efficient Market Hypothesis; the second inherits it from a [Difference-in-Differences](#sec-difference-in-differences) design.

### The Standard Event-Study Regression

Let $Y_{it}$ be the outcome for unit $i$ in period $t$, and let $g_i$ denote the period in which unit $i$ first receives treatment. Define *event time* as $k_{it} = t - g_i$, the number of periods since (or until) treatment for unit $i$. The standard two-way fixed-effects event-study specification is

$$
Y_{it} = \alpha_i + \lambda_t + \sum_{\substack{k = -K \\ k \neq -1}}^{L} \beta_k \cdot \mathbb{1}\{t - g_i = k\} + \varepsilon_{it},
$$

where $\alpha_i$ are unit fixed effects, $\lambda_t$ are period fixed effects, and the indicator $\mathbb{1}\{t - g_i = k\}$ equals one when unit $i$ is exactly $k$ periods from its treatment date in period $t$. The period $k = -1$ is omitted as the reference category, so every $\beta_k$ is interpreted as a difference relative to the last pre-treatment period.

Three modeling choices deserve emphasis.

**Reference period.** Dropping $k = -1$ is conventional because the last pre-treatment period is typically the cleanest comparison: the unit is not yet treated, but is closest in time to the treated state. Coefficients $\beta_k$ for $k < -1$ then function as *pre-trend tests*. If parallel trends holds, these coefficients should be statistically indistinguishable from zero. Coefficients $\beta_k$ for $k \geq 0$ are the *dynamic treatment effects*: $\beta_0$ is the on-impact effect, $\beta_1$ the one-period-after effect, and so on.

**Endpoint binning.** With unbalanced panels and staggered treatment, some event times are observed for only a handful of units, especially at the extreme leads and lags. Two problems follow. First, $\beta_k$ at the endpoints is identified from very few observations and therefore noisy. Second, and more subtly, leaving out the event times beyond the window without binning them restricts their effects to equal the effect in the reference period, because those observations join the reference group. When that restriction is false, the other coefficients are biased. The standard fix is to *bin* the endpoints: replace $\mathbb{1}\{t - g_i = -K\}$ with $\mathbb{1}\{t - g_i \leq -K\}$ and $\mathbb{1}\{t - g_i = L\}$ with $\mathbb{1}\{t - g_i \geq L\}$, so that all events outside the window are absorbed into the boundary indicators. @schmidheiny2023event establish the equivalence of binned event-study and distributed-lag specifications and provide guidance on choosing $K$ and $L$.

**Never-treated and not-yet-treated units.** Units that never receive treatment have undefined event time; they enter the regression only through the unit and period fixed effects, serving as controls. Some implementations encode their event time as `NA`, others as a large value such as `10000`. A large value must be moved to the reference category before the endpoints are binned, as in the example below, because the binning rule would otherwise place never-treated units in the last post-treatment bin. The distinction matters in software but not in principle.

### Worked Example with `fixest`

The `fixest` package implements the event-study regression compactly through the `i()` operator, which expands a categorical variable into indicators with a chosen reference level. Fitting an event study with leads and lags around treatment timing reduces to one line.

Figure \@ref(fig:event-study-fixest) plots the dynamic coefficients from a TWFE event-study regression on simulated staggered-adoption data.


``` r
library(fixest)
library(data.table)

# Simulate a staggered-adoption panel.
set.seed(20260430)
n_units  <- 200
n_years  <- 20
years    <- 2001:(2000 + n_years)

# Treatment cohorts: 2008, 2012, 2016, plus a never-treated group.
cohort_pool <- c(2008, 2012, 2016, NA_integer_)
units       <- data.table(
    id = 1:n_units,
    g  = sample(cohort_pool, n_units, replace = TRUE)
)

panel <- CJ(id = units$id, year = years)
panel <- merge(panel, units, by = "id")

# Event time. Never-treated units get a placeholder and join the reference bin below.
panel[, time_to_treat := ifelse(is.na(g), 1000L, year - g)]
panel[, treated_post  := !is.na(g) & year >= g]

# Outcome: unit and year FEs plus a true dynamic effect that grows then plateaus.
true_effect <- function(k) ifelse(k < 0, 0, pmin(0.5 + 0.25 * k, 2.0))
panel[, unit_fe := rnorm(n_units)[id]]
panel[, year_fe := (year - 2000) * 0.05]
panel[, y := unit_fe + year_fe +
            ifelse(treated_post, true_effect(time_to_treat), 0) +
            rnorm(.N, sd = 0.5)]

# Bin the endpoints at -5 and +8 so the extremes don't drive the estimates.
panel[, ttt_bin := pmin(pmax(time_to_treat, -5L), 8L)]
panel[is.na(g), ttt_bin := -1L]   # never-treated absorbed into reference

es_fit <- feols(
    y ~ i(ttt_bin, ref = -1) | id + year,
    data    = panel,
    cluster = ~ id
)

iplot(
    es_fit,
    main      = "",
    xlab      = "Event time (years from treatment)",
    ylab      = "Estimated coefficient",
    ref.line  = -1,
    pt.join   = TRUE
)
```

<div class="figure" style="text-align: center">
<img src="33-event-study_files/figure-html/event-study-fixest-1.png" alt="Coefficient plot of event-study estimates by event time from minus 5 to 8. Pre-treatment coefficients hover near zero. Post-treatment coefficients rise steadily from about 0.5 at event time 0 to about 2 at event time 6 and level off there." width="90%" />
<p class="caption">(\#fig:event-study-fixest)Event-study coefficients from a two-way fixed-effects regression on simulated staggered-adoption data, with the period before treatment as the reference.</p>
</div>

Two implementation details are worth flagging. First, `i(ttt_bin, ref = -1)` produces one indicator per unique value of `ttt_bin` other than $-1$, automatically following the convention that the period immediately before treatment is the reference. Second, clustering at the unit level (`cluster = ~ id`) handles the within-unit serial correlation that is endemic to panel event studies. Plot output can equivalently be produced through `ggiplot::ggiplot(es_fit)` for a `ggplot2`-based version that is easier to customize.

### Bias from Heterogeneous Treatment Effects

The TWFE event study above shares a defect with the static [Two-Way Fixed Effects](#sec-difference-in-differences) DiD estimator: when treatment effects vary across cohorts or across event time, the OLS estimate of any $\beta_k$ is a weighted average of cohort-specific effects whose weights can be negative, producing a coefficient that does not correspond to any economically meaningful average treatment effect. The mechanism is the same one analyzed at length in Chapter \@ref(sec-modern-estimators-for-staggered-adoption): already-treated units serve as controls for not-yet-treated units, so heterogeneous post-treatment effects contaminate the comparison. The pre-trend coefficients are similarly polluted, which means a flat pre-trend is *not* sufficient evidence of parallel trends in a staggered setting.

The cleanest fix that stays within the `fixest` workflow is the @sun2021estimating estimator, which interacts cohort indicators with event-time indicators and reports a properly weighted average. In `fixest`, this is one function call.


``` r
# Never-treated units get a cohort outside the sample, because rows with NA are dropped.
panel[, cohort := ifelse(is.na(g), 10000, g)]

sa_fit <- feols(
    y ~ sunab(cohort, year) | id + year,
    data    = panel,
    cluster = ~ id
)

# iplot(sa_fit) plots the cohort-aggregated dynamic effects.
```

The `sunab(cohort, year)` syntax expects the cohort variable `cohort` (calendar period of first treatment, with never-treated units given a value outside the sample period such as `10000`, because rows with `NA` are dropped) and the calendar period `year`. The estimator returns event-time coefficients $\beta_k$ that are interaction-weighted across cohorts and immune to the heterogeneous-effects contamination of vanilla TWFE. Other modern alternatives include @callaway2021difference (group-time ATTs) and @borusyak2024revisiting (imputation-based event studies); both are surveyed in Chapter \@ref(sec-modern-estimators-for-staggered-adoption).

### Cross-Reference and Scope

This section is a bridge, not a complete treatment. The goal is to make explicit the conceptual jump from finance event studies (where the counterfactual is a market-model prediction) to econometric event studies (where the counterfactual is an untreated unit), and to flag the standard `fixest` workflow that most empirical readers will encounter. For full coverage of the modern staggered-adoption estimators, including @callaway2021difference, @sun2021estimating, @borusyak2024revisiting, and the underlying decomposition results that motivate them, readers should consult Chapter \@ref(sec-modern-estimators-for-staggered-adoption). For the foundational identification framework of parallel trends, no anticipation, and stable composition, see Chapter \@ref(sec-difference-in-differences).

The practical upshot for an applied reader: if your data are daily returns around an information event, use the finance machinery in the earlier sections of this chapter. If your data are a panel of units treated at different dates with an outcome you wish to track dynamically, use a [DiD](#sec-difference-in-differences)-style event study, bin the endpoints, treat the pre-trend coefficients as a diagnostic rather than a proof, and reach for a heterogeneity-robust estimator such as `sunab()` whenever staggered adoption is involved.
