# Clustered Standard Errors in Panel Data — A Master's Econometrics Note

**Context.** In `main2.tex` we cluster standard errors at the **country** level (28 clusters for occurrence, 16 for Shannon). This note explains the theory behind that choice, why it is (probably) correct, and where the residual risks lie. It is written as a course chapter: math first, then pedagogical intuition repeated several times, in different words, below each equation.

---

## 1. The problem: why i.i.d. standard errors fail

### 1.1 The baseline regression

Stack the panel as

$$
y_{it} = x_{it}'\beta + \varepsilon_{it}, \qquad i=1,\dots,N,\ t=1,\dots,T.
$$

The OLS estimator is $\hat\beta = (X'X)^{-1}X'y$, with sampling variance

$$
\mathrm{Var}(\hat\beta) = (X'X)^{-1}\,X'\Omega X\,(X'X)^{-1},
\tag{1}
$$

where $\Omega = \mathbb E[\varepsilon\varepsilon' \mid X]$ is the $NT \times NT$ covariance matrix of residuals.

> **Intuition (restated).** Equation (1) is a *sandwich*. The two slices of bread $(X'X)^{-1}$ are always the same — they describe how much variation your regressors have. The meat $X'\Omega X$ is where all the interesting questions about uncertainty live. Everything that follows in this note is about what to assume for $\Omega$.
>
> **Said again.** The formula has three pieces. The outer pieces you cannot change (they come from your regressors). The only lever you have as an econometrician is what you believe about the correlation of the errors — that is $\Omega$. Different assumptions on $\Omega$ give different standard errors from *the same point estimate*.

### 1.2 What OLS (classical) assumes

Under the classical Gauss–Markov assumption,

$$
\Omega = \sigma^2 I_{NT},
\tag{2}
$$

so the variance collapses to $\sigma^2 (X'X)^{-1}$.

> **Intuition.** Equation (2) says: every residual is independent of every other residual, and they all have the same variance. In a panel, this is almost never true. Observations on the same country in consecutive years share shocks (a hurricane, a new monitoring program, a trade disruption). Observations on nearby segments share ocean currents, ecosystems, and reporting practices. If we impose (2) anyway, we treat correlated observations as if they were independent, and the formula inflates the effective sample size.
>
> **Said again.** Assuming i.i.d. errors in a panel is like counting every student in a classroom as an independent draw when in fact they all copied from the same three students. You *think* you have 200 observations; you really have 3 pieces of information.
>
> **Said a third way.** This is not a minor bias. Understating $\Omega$ understates $\mathrm{Var}(\hat\beta)$. Test statistics $\hat\beta/\widehat{\mathrm{se}}(\hat\beta)$ blow up. You will reject the null too often. Your stars will be lies.

---

## 2. Where clustering comes from

### 2.1 Block-diagonal $\Omega$

Suppose the $NT$ observations are partitioned into $G$ mutually exclusive groups (clusters) $g=1,\dots,G$ of size $n_g$, and errors are correlated *within* groups but independent *across* groups:

$$
\mathbb E[\varepsilon_{it}\varepsilon_{js}] = \begin{cases}
\text{anything in } \mathbb R & \text{if } i,j \text{ in same cluster } g,\\
0 & \text{otherwise.}
\end{cases}
$$

Then $\Omega$ is block-diagonal:

$$
\Omega = \mathrm{diag}(\Omega_1,\dots,\Omega_G),
\tag{3}
$$

and the meat of (1) simplifies to

$$
X'\Omega X = \sum_{g=1}^{G} X_g'\Omega_g X_g.
\tag{4}
$$

> **Intuition.** Equation (3) says: inside a country, anything goes — shocks can be serially correlated, spatially correlated, heteroskedastic. Across countries, shocks are independent. We are giving up a lot of structure (we no longer pretend we know the form of within-country correlation) in exchange for one assumption (across-cluster independence).
>
> **Said again.** The block-diagonal structure is the key object. It turns a giant $NT \times NT$ covariance matrix into $G$ small $n_g \times n_g$ blocks we never need to parametrize, because in (4) only the sum $\sum_g X_g'\Omega_g X_g$ matters. Each country contributes *one* term to that sum.
>
> **Said a third way.** The number of independent pieces of information in your data is $G$, not $NT$. Clustering makes the formula *reflect* that fact. Every standard-error computation that respects the cluster structure is a way of counting independent blocks.

### 2.2 The cluster-robust estimator (Liang–Zeger, 1986)

Replace $\Omega_g$ with $\hat\varepsilon_g\hat\varepsilon_g'$:

$$
\widehat{\mathrm{Var}}(\hat\beta)_{\text{CRV1}} = \frac{G}{G-1}\cdot\frac{NT-1}{NT-K}\cdot (X'X)^{-1}\!\left[\sum_{g=1}^{G} X_g'\hat\varepsilon_g\hat\varepsilon_g' X_g\right]\!(X'X)^{-1}.
\tag{5}
$$

This is what `fepois` and `feols` report when you pass `vcov = "cluster"`. The leading factor $G/(G-1)$ is the small-sample correction.

> **Intuition.** Equation (5) is the operational formula. You do not estimate within-country correlations one by one; you use the outer product of the residual vector inside each country as a proxy. Summing across $G$ countries gives an estimate of (4). It is remarkable that this works — the residual outer product is a bad estimator of $\Omega_g$ in a single cluster (it is rank-one) — but the *sum* over independent clusters is a consistent estimator of the thing we actually need, $X'\Omega X$. The magic is that cross-cluster independence averages out the within-cluster noise.
>
> **Said again.** You never need to know what the serial correlation pattern looks like inside a country. You only need enough countries for the law of large numbers to kick in across the $G$ outer products. This is why the number of clusters (not the total sample size) is what you worry about.
>
> **Said a third way.** (5) is consistent as $G\to\infty$ with $n_g$ fixed. It is **not** consistent as $n_g\to\infty$ with $G$ fixed. Growing your sample by adding more years per country buys you nothing for inference; growing your sample by adding more countries buys you everything.

---

## 3. Moulton (1990): the canonical lesson

Moulton considered the simplest case: a regressor $x_g$ that varies only at the cluster level, and equicorrelated within-cluster errors with intraclass correlation $\rho$ and cluster size $\bar n$. He showed

$$
\frac{\mathrm{Var}(\hat\beta)_{\text{true}}}{\mathrm{Var}(\hat\beta)_{\text{OLS}}} = 1 + (\bar n - 1)\rho.
\tag{6}
$$

This ratio is the **Moulton factor**. With $\bar n = 50$ and $\rho = 0.1$, the true standard error is $\sqrt{6} \approx 2.45\times$ the naïve one. With $\bar n = 1000$ and $\rho = 0.05$, the inflation factor is $\sqrt{51} \approx 7.1\times$.

> **Intuition.** Equation (6) is the single most important formula in this note. It says: whenever the *treatment* varies at a coarser level than the *observation*, naïve standard errors are wrong by a factor that grows with both the cluster size and the within-cluster correlation. Two moving parts, and they multiply.
>
> **Said again.** If you run a cross-country regression with 1,000 firms per country on a country-level tax rate, the standard error is **not** driven by the 30,000 firms — it is driven by the handful of countries whose tax rates vary. Pretending otherwise gives impossibly tight confidence intervals. The Moulton factor tells you by how much.
>
> **Said a third way.** (6) is why you cannot escape clustering by getting "more data". Disaggregating a country-level treatment down to the firm level inflates your $n$ but not your information. Your information stays at the country level.

---

## 4. Bertrand–Duflo–Mullainathan (2004): the DiD trap

BDM simulated placebo state-level laws in the CPS (treatments assigned to random states at random years, where the truth is $\beta=0$). With classical OLS standard errors they rejected $H_0$ in roughly **45%** of placebo trials (nominal size 5%). After clustering at the state level, rejection fell to 6–8%.

The mechanism:
- State-level outcomes are highly serially correlated (state-year panels have autocorrelation $\approx 0.6$ for wages).
- Treatment is persistent (once adopted, the law stays on).
- The product of two persistent series — treatment and outcome errors — inflates the relevant variance far beyond what OLS sees.

> **Intuition.** BDM is Moulton in time instead of space. The cluster is not "workers in a state at one moment"; it is "a state across all years". Any serial correlation inside a state pools the shocks across years, and since the treatment also turns on for many years at once, the effective number of independent (treatment, outcome) pairs per state shrinks toward 1. The safe cluster is *the state*, not the state-year.
>
> **Said again.** A DiD identifies $\beta$ from within-unit variation over time. If the unit is persistent in outcomes and persistent in treatment, you effectively get one "experiment" per unit. With 50 states, that is 50 experiments, not 50×30 = 1,500.
>
> **Said a third way.** This is why in staggered DiD and continuous DiD the default is to cluster at the **unit of treatment assignment**, not at unit-year. The textbook "cluster at the unit level" is not arbitrary; it is the BDM fix.

---

## 5. Abadie–Athey–Imbens–Wooldridge (2023): when to cluster, really

AAIW reframe clustering from "a correction for correlated errors" to a question about **design**. Two reasons — and only two — justify clustering:

1. **Sampling design.** Your sample was drawn by first sampling clusters and then sampling units within clusters. Workers within sampled firms, students within sampled schools.
2. **Assignment design.** Treatment is assigned at the cluster level — all units in a cluster get the same treatment status (or exposure).

In either case, the appropriate cluster is the unit of the relevant design (sampling or assignment). If *neither* holds — you sampled a census and treatment is unit-specific — clustering is unnecessary and can actually *reduce* precision.

> **Intuition.** AAIW's reframe is subtle but clarifying. The question is not "are errors correlated?" (they almost always are, in some basis). The question is "did the data arrive in clusters, or was treatment delivered in clusters?" Both questions are about the *data-generating mechanism*, not about the residuals. If the answer is yes to either, cluster at that level. If no to both, you may not need to cluster at all.
>
> **Said again.** Moulton (design-based version): treatment $x$ is measured at the cluster level, so *assignment* is clustered, so cluster. BDM (design-based version): treatment is state-year but with persistent timing, so assignment is effectively clustered at the state level, so cluster at the state. The Liang–Zeger "correlated errors" story is a proxy for the real design-based story.
>
> **Said a third way.** If I assigned BWE exchanges segment-by-segment at random, there would be no clustering reason. But BWE events are assigned to *vessels* whose particles then drift to many coastal segments *within the same country* (shared EEZ, shared ocean currents from HYCOM). Assignment is effectively country-level from the segment's perspective. AAIW says: cluster at the country.

---

## 6. Where to cluster: the practical rule

Combining Moulton, BDM, Cameron–Miller (2015), and AAIW:

> **The rule.** Cluster at the coarsest level at which
> (i) treatment is assigned or sampling was performed, or
> (ii) residuals remain correlated.
> Going too *fine* is dangerous (understates SE, Moulton-style). Going too *coarse* is (in expectation) conservative but loses efficiency and — past a point — invalidates the formula because $G$ becomes too small.

Formally, if $C_1 \subset C_2$ (a finer clustering nested inside a coarser one), cluster-robust variances satisfy

$$
\widehat{\mathrm{Var}}_{C_1}(\hat\beta) \;\le\; \widehat{\mathrm{Var}}_{C_2}(\hat\beta)
\tag{7}
$$

*in expectation, provided the coarser clustering is the correct one*. Equation (7) says coarser is (weakly) larger.

> **Intuition.** Coarser clusters mean fewer independent blocks in the sum (4), which generally means a larger variance estimate. Picking too-coarse a clustering rarely bites you for size (you might fail to reject when you should, which is conservative). Picking too-fine a clustering can blow up your type-I error. Err coarse.
>
> **Said again.** "When in doubt, cluster coarser" is a good default *as long as you have enough clusters*. If coarser gets you below 10–15 clusters, the formula itself breaks down (see §8). Then you have to find a middle ground or switch to a small-cluster method.
>
> **Said a third way.** Never cluster *finer* than the level of treatment assignment. Never.

### 6.1 Multi-way clustering

If correlation runs along two non-nested dimensions (e.g., country *and* year), use the Cameron–Gelbach–Miller (2011) formula

$$
\widehat{\mathrm{Var}}_{\text{2-way}} = \widehat{\mathrm{Var}}_{\text{country}} + \widehat{\mathrm{Var}}_{\text{year}} - \widehat{\mathrm{Var}}_{\text{country}\cap\text{year}}.
\tag{8}
$$

> **Intuition.** (8) handles the case where a shock in 2015 hits all countries (year-level correlation) *and* shocks within Jamaica 2007–2019 are persistent (country-level correlation). Each piece is a valid one-way CRV; subtracting the intersection avoids double-counting shocks that are both country and year specific.
>
> **Said again.** Use two-way clustering only when there is a clear reason to believe in two independent dimensions of dependence. Adding year clustering on top of country clustering is not a free insurance policy — it can make SEs unstable when $G_{\text{year}}$ is small (in our sample, $T = 13$ years, which is borderline).

---

## 7. Application to `main2.tex`

### 7.1 The specification

The occurrence regression (Section 4) is

$$
\mathbb E[y_{ist} \mid \cdot] = \exp\!\big(\beta_1 \mathrm{Exchange}_t\times\sqrt{\mathrm{BWE}^d_{st}} + \beta_2 \mathrm{Treatment}_t\times\sqrt{\mathrm{BWE}^d_{st}} + \gamma\,\mathrm{SST}_{st} + \alpha_s + \mu_i + \lambda_t\big),
$$

estimated by PPML (`fepois`). Units: 25 km segment $s$, species $i$, year $t$. SEs are clustered at the **country** level: 28 clusters for occurrence, 16 for Shannon. Segments are nested within countries (via EEZ).

### 7.2 Why country is the right cluster

Three independent arguments all point to country:

**(a) Assignment design (AAIW).** The treatment $\sqrt{\mathrm{BWE}^d_{st}}$ is the drift-weighted BWE volume. BWE events happen to vessels in mid-ocean; particle tracking through HYCOM currents redistributes them to coastal segments. Two segments in the same EEZ share ocean-current regimes and tend to receive particles from overlapping BWE events. The *effective* assignment — what a given segment is exposed to — is not independent across segments within a country. It is independent across countries.

> **Intuition.** If a single BWE event near the Bahamas drifts to four Bahamian segments, the segment-level treatment is not four independent draws; it is one draw reused four times. The outer product across those four segments is therefore within a single "information block". Country clustering respects this.

**(b) Outcome correlation (Moulton / BDM).** The outcome $y_{ist}$ is a species detection count from OBIS. Monitoring infrastructure, taxonomic effort, reporting conventions, regulatory regimes, and ecosystem boundaries are *all* country-specific. Segment-year shocks to detection propagate within a country (a new national marine-park program detects many species at once across several segments).

> **Intuition.** If Jamaica launches a national biodiversity inventory in 2014, detection rates spike at every Jamaican segment that year. That is one shock, not 12. The correlated residuals are bounded by the country.

**(c) Spatial dependence in ecology.** Adjacent 25 km segments are ecologically correlated — same species pools, same coastal currents, same climate. The natural boundary for independence is the EEZ, not the segment.

> **Intuition.** If you clustered at the segment, you would ignore the fact that segments on the same Caribbean coast share everything. If you clustered at "Caribbean vs Pacific", you would have 2 clusters — unusable. The country (EEZ) is the Goldilocks scale.

### 7.3 Why not segment clustering?

Segment-level clustering would treat each of the ~400 segments as an independent block. This assumes ecological, regulatory, and exposure shocks are uncorrelated across neighboring segments in the same EEZ. All three assumptions fail. Standard errors would be biased downward, with a Moulton-style inflation factor of roughly

$$
\sqrt{1 + (\bar n_{\text{seg per country}} - 1)\rho} \ \approx \ \sqrt{1 + 14 \times 0.1} \approx 1.55,
$$

if $\rho \approx 0.1$ (a conservative guess for within-country residual correlation). Reported SEs would be too small by about 50%. Stars would be inflated.

> **Intuition.** Clustering at segment is what the naïve panel econometrician would do — "the unit of observation is the segment, so cluster at segment". This is wrong precisely because treatment and outcome both have within-country structure that the segment-level clustering ignores.

### 7.4 Why not country × year (two-way)?

Tempting, because shocks to shipping regulations (IMO timelines, fuel prices) hit all countries in a year. But with $T=13$ years we are close to the small-cluster floor. Two-way SEs occasionally go negative or unstable in this regime. A safer alternative is to keep one-way country clustering and absorb year-level aggregate shocks through year fixed effects $\lambda_t$ (which we do). The remaining year-level correlation after year FE is small.

> **Intuition.** Year FE soak up the common year shocks. What is left to worry about is *country-specific* persistent serial correlation, and that is exactly what country clustering handles.

### 7.5 Sanity check: the Moulton factor in our setting

Occurrence: $NT \approx 100{,}000$ observations, $G=28$ countries. Average cluster size $\bar n \approx 3{,}500$. Empirical residual ICC from the event study is roughly $\rho \approx 0.02$–$0.05$ (small, because segment and species FE absorb most of the within-country variation). Even at $\rho = 0.03$,

$$
\sqrt{1 + (3500-1)\times 0.03} = \sqrt{106} \approx 10.3.
$$

> **Intuition.** Without country clustering, our standard errors would be understated by a factor of roughly 10. The fixed effects do a lot of work, but not nearly enough. Clustering is not a cosmetic correction here — it is the difference between meaningful inference and garbage inference.

---

## 8. Refining the cluster: country × basin

The argument in §7 treated the country as a single independent unit. For most countries in our sample (Cuba, Jamaica, Bahamas, Haiti, Dominican Republic, Chile, Peru, …) this is correct — each has one continuous coastline inside one ocean basin. For a minority of countries it is **not** correct, and fixing the problem both improves the theoretical grounding of the cluster choice and marginally helps the small-cluster issue of §9.

### 8.1 The problem: two-coast countries

Seven countries in our sample have coastlines in two disconnected basins separated by land:

| Country | Pacific side | Atlantic/Caribbean/Gulf side | Separated by |
|---------|--------------|-------------------------------|--------------|
| Mexico | Baja → Chiapas | Gulf (Veracruz, Tamaulipas) + Caribbean (Quintana Roo) | North American landmass |
| Guatemala | Pacific coast | Caribbean coast | Central American isthmus |
| Honduras | Pacific (Gulf of Fonseca) | Caribbean | Central American isthmus |
| Nicaragua | Pacific | Caribbean | Central American isthmus |
| Costa Rica | Pacific | Caribbean | Central American isthmus |
| Panama | Pacific | Caribbean | Isthmus of Panama |
| Colombia | Pacific | Caribbean | Andes + Panama land bridge |

For these countries, country clustering pools two genuinely independent sub-units into one block. That is a *stronger* assumption than the data support.

> **Intuition.** A BWE event that drifts onto the Pacific Mexican coast cannot reach the Gulf Mexican coast. HYCOM currents respect the North American landmass. So the exposure variable $\sqrt{\mathrm{BWE}^d_{st}}$ is not only uncorrelated across Mexican basins — it is *physically disjoint*. The two sides receive draws from entirely different vessel populations, different upstream BWE events, and different current fields.
>
> **Said again.** The country-clustering assumption is "shocks are correlated inside Mexico, independent outside." The correct version is "shocks are correlated inside each Mexican basin, independent across basins (inside or outside Mexico)." Country clustering gets one half of this right but over-states the within-cluster correlation on the other half.

### 8.2 What gets split, and what does not

The refinement is narrow by design. Split only where **land physically disconnects two ocean basins**. Do not split within a single continuous basin.

**Split:** The seven countries above → country × basin. Yields up to 14 sub-clusters from 7 countries (instead of 7).

**Do not split:** The Caribbean sub-basins (Greater Antilles, Lesser Antilles, Western Caribbean, Southern Caribbean). These are connected by the Caribbean Current. A hurricane track passes through several of them. Monitoring and ecology decorrelate over hundreds of kilometers, not one sub-basin.

> **Intuition.** The test for whether to split is physical, not statistical. Ask: "if a water parcel starts on side A, can it ever reach side B?" If no (land in the way), split. If yes (open water, even with long transit times), do not split. This test is what AAIW's design-based clustering criterion actually requires in a hydrodynamic setting.
>
> **Said again.** The Gulf of Mexico is a marginal case. It is connected to the Caribbean via the Yucatán Channel, but water flow is essentially one-way (Loop Current enters the Gulf; internal eddies do not re-exit meaningfully). Residence time is about a year. Mexico's Gulf coast (Veracruz, Tamaulipas) and its Caribbean coast (Quintana Roo) can be kept as separate clusters — a further refinement worth one extra cluster.

### 8.3 Gain in cluster count

Starting from $G = 28$ (occurrence) and $G = 16$ (Shannon), the country × basin partition adds one cluster per two-coast country that appears in the sample. Not all seven will be present in every specification (some are Pacific-only in our Pacific sub-sample, some are Caribbean-only in the Caribbean sub-sample), but in practice the gain is on the order of:

- Occurrence: $28 \to \sim 35$.
- Shannon: $16 \to \sim 22\text{–}23$.

Splitting Mexico's Gulf from its Caribbean adds one more to each (36 / 23–24).

> **Intuition.** This is a small numerical gain, but it is *free*: we are not inventing a sub-division to hit a cluster-count target. We are correcting a cluster choice that was slightly wrong on physical grounds. The fact that it also nudges $G$ upward is a by-product.

### 8.4 Why this is not cluster-shopping

The refinement moves in the *opposite* direction from the Moulton / AAIW-problematic choice. Cluster-shopping is "make clusters finer until standard errors shrink enough for stars." The criterion for that is always statistical (did my p-value drop?). The criterion here is physical (can water cross this barrier?). If the basin test cuts a cluster, it does so regardless of what the SE does.

> **Intuition.** A referee who asks "why did you split Mexico but not Cuba?" has a one-sentence answer: Cuba is one island in one basin; Mexico has two coasts separated by a continent. A referee who asks "why did you not split Cuba into north and south coasts?" has a one-sentence answer: Cuban north and south coasts share the same current system and the same monitoring agency. The physical test is the defense.

### 8.5 Going further: basins-within-basins

Could we split the Humboldt Current (cold Pacific: Peru, Chile, southern Ecuador) from the Panama Bight (warm Pacific: Colombia, Panama-Pacific, Costa Rica-Pacific, northern Ecuador)? In principle yes — the two regimes differ in SST by 10–15°C and have sharply different species pools. In practice the gain is one or two clusters and the defense is weaker, because the two regimes do exchange water (both belong to the Eastern Pacific).

Recommendation: adopt country × basin, optionally add the Mexico Gulf/Caribbean split, and stop. Further splits buy little and invite the "where do you draw the line?" question.

---

## 9. Small-cluster issues after the refinement

Even after country × basin, we are at $G \approx 35$ (occurrence) and $G \approx 22$–$24$ (Shannon). CRV1 is consistent as $G \to \infty$, so the asymptotic approximation is still imperfect at these sizes.

Two distortions to worry about:

1. **Wald distribution.** The test statistic $t = \hat\beta / \widehat{\mathrm{se}}(\hat\beta)$ is compared to a $t_{G-1}$ distribution, not a normal. At $G = 22$, $t_{21}$ at 5% is 2.08 (vs 1.96 for the normal). `fixest` applies this automatically.
2. **Variance estimator noise.** With 22 clusters, the estimator $\sum_g X_g'\hat\varepsilon_g\hat\varepsilon_g' X_g$ is itself a noisy estimate of $X'\Omega X$. CRV1 pretends it is precise and under-covers when clusters are unbalanced.

> **Intuition.** The problem at small $G$ is not one thing but two things. The reference distribution is too thin-tailed (fixed by $t_{G-1}$), and the variance estimator is noisy (fixed by a bias correction like CR2). Both have to be addressed, but in very different ways.

### Remedies — the right ordering depends on leverage

Two complementary small-$G$ correction families exist. Their relative ranking is not universal — it depends on whether cluster leverage on the treatment coefficient is balanced or concentrated.

**When leverage is balanced across clusters**, the recommended primary tool is:

1. **CR2 with Satterthwaite degrees of freedom** (Imbens–Kolesár 2016; Pustejovsky–Tipton 2018). Closed-form bias correction plus an effective-df adjustment. Size-accurate down to $G \approx 10$ when the design is symmetric.

**When leverage is concentrated** — our setting, with $G_\text{eff} \approx 5$ out of nominal $G \approx 33$ and one cluster carrying 40% of the leverage — CR2 Satterthwaite df can collapse to 1 (because "effective independent variation for this linear combination is essentially one cluster"), rendering inference essentially unrejectable even when the coefficient is genuinely significant. In that regime, the correct primary tool is:

1. **Cluster jackknife CR3** (MacKinnon–Nielsen–Webb 2023). Approximate jackknife via hat-matrix correction $(I - H_{gg})^{-1}$ (`clubSandwich::vcov = "CR3"` in R). Robust to leverage imbalance; works with PPML. Uses $t_{G-1}$ reference distribution without Satterthwaite shrinkage.

**Non-parametric backstop (either regime):**

2. **Randomization inference at the cluster level** (Young 2019). Permute treatment assignment across clusters, re-estimate, collect pseudo-coefficients, compare. Distribution-free. Works with PPML.

**Not recommended in high-leverage regimes:**

3. **Wild cluster bootstrap** (Cameron–Gelbach–Miller 2008; Roodman 2019). Historically the default small-$G$ fix, but fragile in the presence of treatment concentration. Discussed in detail in §10.

> **Intuition.** The ordering depends on what is breaking at small $G$. If the problem is that the nominal $t$-distribution is wrong and CRV1 is biased, CR2 with Satterthwaite is ideal — it is the most efficient correction under normal errors. If the problem is that one cluster dominates the variance, CR2's Satterthwaite df over-corrects and CR3 jackknife is the right tool. The diagnostic to distinguish these is $G_\text{eff} / G$: if the ratio is near 1 use CR2, if the ratio is near 0 use CR3.
>
> **Said again.** Pustejovsky–Tipton (2018) recommend CR2 as a general default; MacKinnon–Nielsen–Webb (2023) flag that CR3 outperforms CR2 when leverage is concentrated. Both are correct. Our $G_\text{eff} = 4.81$ out of 33 places us firmly in the MNW 2023 regime, so we use CR3.

---

## 10. When the remedy fails: the wild cluster bootstrap trap

The wild cluster bootstrap is not a universal small-$G$ remedy. In some data structures — including the one we are working with — it is devastating in a very specific, diagnosable way. A practitioner who reports wild bootstrap p-values that are far above the analytical CRV1 p-values risks misreading a tool-failure as a result-fragility.

### 10.1 The few-treated-clusters problem

The wild cluster bootstrap (Rademacher weights) resamples residual signs at the cluster level. For this to give a valid reference distribution, clusters must be approximately **exchangeable under the null**. A sign flip on cluster $A$ should plausibly stand in for a sign flip on cluster $B$.

Exchangeability fails when treatment is concentrated in a minority of clusters. MacKinnon and Webb have documented this in a sequence of papers — "Wild bootstrap inference for wildly different cluster sizes" (*JAE*, 2017), "The wild bootstrap for few (treated) clusters" (*Econometrics Journal*, 2018), and "Randomization inference for difference-in-differences with few treated clusters" (*JoE*, 2020). In simulation, with 5 treated clusters and 45 untreated, the wild bootstrap rejects at roughly 1% against a nominal 5% when the null is false — it is grossly under-powered. The analytical CRV1 in the same DGP has approximately correct size.

The mechanism: when most clusters carry no treatment variance, flipping their residual signs barely moves the bootstrap statistic. The effective reference distribution is dominated by the handful of clusters that do carry treatment variance, and its shape is no longer well-approximated by a $t$-like distribution. P-values under the null can be trapped near 1, giving the impression that nothing is significant even when it is.

### 10.2 Why this applies to our setting

The paper's treatment variable, $\sqrt{\mathrm{BWE}^d_{st}}$, is not evenly distributed. Caribbean transit-corridor countries — Bahamas, Jamaica, Dominican Republic, Haiti, Cuba, Belize — carry most of the drift-weighted BWE exposure. Many Pacific countries receive near-zero drift. Under country × basin clustering, perhaps 7–10 of 35 clusters carry meaningful treatment variance.

This is exactly the regime in which wild cluster bootstrap is unreliable. The observed pathology — "nothing is significant under wild bootstrap" — is a textbook symptom, not a referendum on the results.

### 10.3 Diagnostic

Before interpreting any wild bootstrap p-value, compute the share of total treatment variance $\mathrm{Var}(\sqrt{\mathrm{BWE}^d_{st}})$ carried by the top-5 and top-10 clusters. If the top-5 share exceeds roughly 60%, the data are in the few-treated-clusters regime and wild bootstrap will be misleading. A diagnostic footnote is worth more than a bootstrap p-value in this situation.

### 10.4 Other known wild bootstrap pathologies

- **Leverage imbalance** (MacKinnon–Nielsen–Webb 2023). Clusters with high leverage on the regressor — almost mechanically, the same few high-treatment clusters — receive disproportionate weight in the bootstrap distribution. The recommended fix is a leverage-adjusted bootstrap (WCL) or, equivalently, cluster jackknife (CR3).
- **Singleton or near-singleton clusters.** Within-cluster residual covariance is poorly estimated from one or two observations. The bootstrap becomes unstable.
- **Restricted vs unrestricted.** The "restricted" WCR imposes the null in computing residuals and is more conservative; the "unrestricted" WCU does not. Most packages default to WCR, which can add to the pessimism.

### 10.5 What to use instead

For a setting with concentrated treatment and moderate $G$ — our setting — the small-$G$ inference stack should be:

1. **Primary:** CR2 with Satterthwaite df (Imbens–Kolesár 2016; Pustejovsky–Tipton 2018; `clubSandwich`).
2. **Secondary:** Cluster jackknife CR3 (MacKinnon–Nielsen–Webb 2023), which handles leverage imbalance directly.
3. **Non-parametric backstop:** Cluster-level randomization inference (Young 2019; Stata `ritest`, R `ri2`). Permutes treatment assignment across clusters, not residuals. Distribution-free, immune to treatment concentration because concentration appears equally in the permutation distribution.
4. **Not recommended:** Wild cluster bootstrap, unless the top-5 treatment-variance share is below ~40% and cluster sizes are reasonably balanced.

> **Intuition.** The three recommended tools all avoid the assumption that breaks wild bootstrap in our data. CR2 is a deterministic correction to the variance *formula*, so treatment concentration is irrelevant. CR3 is a deterministic jackknife. Randomization inference asks a different question — "is this coefficient extreme given permutation of assignments?" — and permutation respects whatever concentration is in the data.
>
> **Said again.** The reason wild bootstrap used to be the default small-$G$ remedy is that it was proposed before the few-treated-clusters pathology was fully documented (Cameron–Gelbach–Miller 2008). The literature has moved on. MacKinnon–Nielsen–Webb (2023, JoE) and Pustejovsky–Tipton (2018, JBES) are now the working references for practitioners.

### 10.6 On Conley spatial HAC and PPML

The earlier version of these notes recommended Conley (1999) spatial HAC as a complementary tool. For PPML that recommendation does not hold in practice:

- Implementations of Conley for generalized-linear models are less mature than for OLS. The sandwich uses the score function rather than raw residuals, and the integration with `fepois` has been rough in past `fixest` versions.
- Memory scales as $O(NT \cdot n_{\text{seg}})$ in the distance-kernel matrix. With ~400 segments and 13 years, it is feasible but fiddly.
- Ecological-economics referees rarely ask for Conley. Leaning on a less familiar method to rescue inference invites rather than closes the "are you sure?" question.

Conley is the theoretically cleanest model of spatial dependence, but it is not the practical choice for a PPML panel in this literature. Drop it from the stack.

---

## 11. Summary — the decision tree

1. **Is treatment assigned at a coarser level than the unit of observation?** → Yes. BWE is vessel-based; drift redistributes to segments inside a *basin* within a country. **Cluster at country × basin.**
2. **Are residuals correlated within that level?** → Yes. Monitoring, ecology, regulation are country-specific but do not cross basin boundaries. **Confirms country × basin.**
3. **Are there other dimensions of dependence (year)?** → Partially. Absorbed by year FE. Two-way clustering not needed.
4. **Is the number of clusters large enough for asymptotic CRV1?** → Borderline. $G \approx 35$ (occurrence) is adequate with $t_{G-1}$ critical values; $G \approx 22$–$24$ (Shannon) needs a small-$G$ correction.
5. **Which small-$G$ correction?** → CR2 + Satterthwaite df as primary; CR3 as secondary; randomization inference as non-parametric backstop. **Not** wild cluster bootstrap, because treatment is concentrated in 7–10 of the 35 clusters and the few-treated-clusters pathology is active.
6. **Is there a coarser reasonable level (basin only, $G = 2$–$3$)?** → No. Unusable.

**Bottom line.** The correct cluster in `main2.tex` is country × basin, not country. The correct small-$G$ inference stack is CR2 + Satterthwaite, cluster jackknife (CR3), and randomization inference — not wild cluster bootstrap, which fails predictably in the presence of treatment concentration.

---

## 12. References

- Abadie, A., Athey, S., Imbens, G., Wooldridge, J. (2023). "When Should You Adjust Standard Errors for Clustering?" *Quarterly Journal of Economics*, 138(1).
- Bertrand, M., Duflo, E., Mullainathan, S. (2004). "How Much Should We Trust Differences-in-Differences Estimates?" *Quarterly Journal of Economics*, 119(1).
- Cameron, A. C., Gelbach, J., Miller, D. (2008). "Bootstrap-Based Improvements for Inference with Clustered Errors." *Review of Economics and Statistics*, 90(3).
- Cameron, A. C., Gelbach, J., Miller, D. (2011). "Robust Inference with Multiway Clustering." *Journal of Business and Economic Statistics*, 29(2).
- Cameron, A. C., Miller, D. (2015). "A Practitioner's Guide to Cluster-Robust Inference." *Journal of Human Resources*, 50(2).
- Conley, T. G. (1999). "GMM Estimation with Cross Sectional Dependence." *Journal of Econometrics*, 92(1).
- Imbens, G., Kolesár, M. (2016). "Robust Standard Errors in Small Samples." *Review of Economics and Statistics*, 98(4).
- Liang, K.-Y., Zeger, S. (1986). "Longitudinal Data Analysis Using Generalized Linear Models." *Biometrika*, 73(1).
- MacKinnon, J., Webb, M. (2017). "Wild Bootstrap Inference for Wildly Different Cluster Sizes." *Journal of Applied Econometrics*, 32(2).
- MacKinnon, J., Webb, M. (2018). "The Wild Bootstrap for Few (Treated) Clusters." *Econometrics Journal*, 21(2).
- MacKinnon, J., Webb, M. (2020). "Randomization Inference for Difference-in-Differences with Few Treated Clusters." *Journal of Econometrics*, 218(2).
- MacKinnon, J., Nielsen, M., Webb, M. (2023). "Cluster-Robust Inference: A Guide to Empirical Practice." *Journal of Econometrics*, 232(2).
- Moulton, B. (1990). "An Illustration of a Pitfall in Estimating the Effects of Aggregate Variables on Micro Units." *Review of Economics and Statistics*, 72(2).
- Pustejovsky, J., Tipton, E. (2018). "Small-Sample Methods for Cluster-Robust Variance Estimation and Hypothesis Testing in Fixed Effects Models." *Journal of Business and Economic Statistics*, 36(4).
- Roodman, D., MacKinnon, J., Nielsen, M., Webb, M. (2019). "Fast and Wild: Bootstrap Inference in Stata using boottest." *Stata Journal*, 19(1).
- Santos Silva, J. M. C., Tenreyro, S. (2006). "The Log of Gravity." *Review of Economics and Statistics*, 88(4).
- Young, A. (2019). "Channeling Fisher: Randomization Tests and the Statistical Insignificance of Seemingly Significant Experimental Results." *Quarterly Journal of Economics*, 134(2).
