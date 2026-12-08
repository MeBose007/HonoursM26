## Two quantities we need first: $U(e)$ and $I_{\text{diff}}(e)$

Each figure is computed separately for each **feature** (26 in total), i.e. one way of summarising the functional network of an epoch. A feature consists of **elements** $e$: either **nodes** (the 19 electrodes) or **edges** (the 171 electrode pairs). All comparisons use the **weighted Jaccard similarity**: for one element, the smaller of two values divided by the larger,

$$J(e) = \frac{\min\{x_1(e), x_2(e)\}}{\max\{x_1(e), x_2(e)\}},$$

which equals 1 for identical values and 0 when one value is 0. When two recordings are compared, $J(e)$ is computed for each of the 12 matched epoch pairs (epoch $k$ with epoch $k$) and averaged.

### $U(e)$: universality of an element

Consider one edge and three infants (subjects) A, B and C in the same session, with values 0.8, 0.6 and 0.8. We compare every pair of infants:

- A vs B: 0.6 ÷ 0.8 = 0.75
- A vs C: 0.8 ÷ 0.8 = 1.00
- B vs C: 0.6 ÷ 0.8 = 0.75

The mean over pairs, 0.83, is the universality $U_s(e)$ of this element in session $s$. It quantifies how similar two randomly chosen infants are at this element. In the analysis, the mean is taken over all $\binom{19}{2} = 171$ infant pairs, separately for each session; $U(e)$ is the mean of $U_1(e)$ and $U_2(e)$. Values close to 1 indicate an element that is shared across the cohort.

### $I_{\text{diff}}(e)$: differential identifiability of an element

Now consider the same three infants at two sessions:

| Infant | Session 1 | Session 2 |
| :--- | :---: | :---: |
| A | 0.4 | 0.5 |
| B | 0.6 | 0.75 |
| C | 0.8 | 1.0 |

- **Self-similarity, $I_{\text{self}}(e)$:** each infant's session 1 compared with their own session 2 gives 0.80, 0.80 and 0.80, a mean of **0.80**.
- **Others-similarity, $I_{\text{others}}(e)$:** each infant's session 1 compared with a different infant's session 2 gives six comparisons, with a mean of about **0.65**.
- **Differential identifiability:** $I_{\text{diff}}(e) = I_{\text{self}}(e) - I_{\text{others}}(e) \approx 0.80 - 0.65 = 0.15$.

$I_{\text{diff}}(e) > 0$ indicates that infants resemble their own earlier recording more than they resemble other infants: the element carries a subject-specific signature ("fingerprint"). $I_{\text{diff}}(e) \approx 0$ indicates no such signature. The subtraction removes maturation shared by all infants between sessions, which lowers $I_{\text{self}}$ and $I_{\text{others}}$ alike. In the analysis, $I_{\text{self}}(e)$ is the mean over the 19 infants and $I_{\text{others}}(e)$ the mean over the $19 \times 18 = 342$ cross-subject combinations.

Significance is assessed by permutation tests (an element-shuffle null for $U_s(e)$, a subject-label permutation for $I_{\text{diff}}(e)$), with Benjamini–Hochberg FDR correction across the elements of each feature; an element is **significant** when $q < 0.05$. Confidence intervals are 95% intervals from an infant-level bootstrap.

---

## Figure 1: Identifiability matrices

The cross-session similarity matrix $M$ ($19 \times 19$) for six key features. Row $a$ is infant $a$ at session 1 and column $b$ is infant $b$ at session 2; each cell is the recording-level similarity $S$ between the two recordings. Cyan boxes mark the diagonal, i.e. each infant compared with themselves.

If infants were identifiable, the diagonal would stand out against the off-diagonal cells. Each panel title reports $I_{\text{diff}}$ (diagonal mean minus off-diagonal mean) with its FDR $q$ across the 26 features, and the 1-nearest-neighbour identification accuracy. Each panel has its own colour scale.

## Figure 2: Comparison of the four similarity types

For each of the 26 features, the recording-level estimates of:

- **within-session stability** $W_1, W_2$: the first six epochs of a recording compared with the last six, for the same infant;
- **universality** $U_1, U_2$: different infants in the same session;
- **longitudinal self-similarity** $I_{\text{self}}$: the same infant across sessions;
- **cross-subject baseline** $I_{\text{others}}$: different infants across sessions.

Each estimate is shown with its 95% infant-bootstrap confidence interval. The figure shows which type of comparison yields the highest similarity for each feature.

## Figure 3: Universality–individuality plane

Each point is one element of a feature, placed at $x = U(e)$ (universality) and $y = I_{\text{diff}}(e)$ (individuality); the dashed line marks $I_{\text{diff}}(e) = 0$.

| Marker | Meaning |
| :--- | :--- |
| Colour | Region (nodes) or region pair (edges) |
| Circle / triangle | Node or within-region edge / between-region edge |
| Filled | $U_s(e)$ significant in both sessions |
| Black ring | $I_{\text{diff}}(e)$ significant |

Each element is assigned to one of four classes, counted in the panel title: **Universal**, **Individual**, **Universal and Individual**, or **Neither**. The classes are determined by the FDR-corrected tests, not by the position of the point in the plane.

### What the position of a point tells us

- **Horizontal (shared):** the further right, the more alike different infants are at this element.
- **Vertical (personal):** the further above the dashed line, the more an infant resembles their own earlier recording rather than other infants. On the line means no individual signature; below the line is noise.

| Position | Meaning |
| :--- | :--- |
| Right, on the line | Shared by all infants (Universal) |
| Left, above the line | Specific to each infant and stable over time (Individual) |
| Right, above the line | Shared, but with a stable personal component (Universal and Individual) |
| Left, on or below the line | Neither shared nor personal (Neither) |

**Position shows size; the marker shows significance.** A point can sit far right or above the line and still fail its test, because the effect is no larger than chance (for example, when all elements of a feature have similar values, or when the effect is small relative to the variation across 19 infants). Rely on the filled markers and black rings for conclusions.

**The vertical axis is stretched.** $I_{\text{diff}}(e)$ values are much smaller than $U(e)$ values, so small vertical distances look larger than they are.

## Figure 4: Topography of individuality

Scalp maps (top view, nose upward) of $I_{\text{diff}}(e)$ for two node features and two edge features.

- **Node features:** each electrode is coloured by $I_{\text{diff}}(e)$ on a diverging scale centred on 0 (red positive, blue negative). A thick ring marks $q < 0.05$, and the three largest values are labelled.
- **Edge features:** only edges with significant $I_{\text{diff}}(e)$ ($q < 0.05$) are drawn, coloured by their value. The note under each map gives their number.

A cluster of significant electrodes or edges would indicate a region that carries subject-specific information. Each map uses its own colour scale.

## Figure 5: Developmental change between sessions

- **Panel A:** the change in universality, $\Delta U = U_2 - U_1$, for each feature, with its 95% paired bootstrap confidence interval. Positive values mean infants become more similar to one another between sessions. Colour indicates significance after FDR correction across the 26 features: green for a significant increase, red for a significant decrease, grey for not significant.
- **Panel B:** for one feature (f01), each infant's self-similarity $M[a, a]$ against the inter-session interval in days, with a least-squares line. The title reports the Spearman correlation $\rho$ with its bootstrap confidence interval, permutation $p$ and FDR $q$. A negative correlation would indicate that a longer interval reduces self-similarity. The two infants with unusually short intervals (sub-NORB00064 and sub-NORB00069) are labelled.

## Figure 6: Variance partition

For each element, a linear mixed-effects model splits the variance of its values (19 infants × 2 sessions × 12 epochs, after a rank-based inverse-normal transformation) into three components:

- **Infant (trait), blue:** stable differences between infants, shared by both sessions.
- **Session, orange:** shifts specific to one infant at one session (maturation, state on the day of recording).
- **Epoch (state), grey:** fluctuation between epochs within a recording (residual).

**Panel A** shows the mean proportions over the elements of each feature. **Panel B** shows them per region pair for f01; the supplementary figure does the same for every modelled feature. Only converged fits are averaged, and the binary adjacency features are not modelled. A large infant component would indicate a stable, trait-like measure; a large epoch component indicates a measure dominated by short-term state.

## Figure 7: Element similarity for every infant pair

One heatmap per session, for one feature (f01; all 26 in the supplement).

- **Rows:** the 171 infant pairs, sorted by their absolute age difference $|\Delta\text{age}|$ at that session (smallest at the top).
- **Columns:** the elements, grouped by region pair.
- **Colour:** the element similarity $J(e)$ of the pair, on a fixed scale from 0 to 1.

A strip above each heatmap gives the hemispheric category of each column (L left, R right, M midline), and a green line marks the twin pair. Bright vertical bands indicate elements that are similar across most pairs (universal elements). A gradient from top to bottom would indicate that infants close in age are more similar.

## Sibling figure: The twin pair

The cohort contains one pair of male twins (sub-NORB00086 and sub-NORB00087). For each session, the figure shows the distribution of the recording-level similarity $S$ over all 171 infant pairs, together with:

- **Red dashed line:** the twin pair, with its percentile rank among all pairs.
- **Orange ticks:** the matched set of other pairs involving either twin.
- **Green ticks:** the matched set of non-sibling pairs whose ages differ by at most 7 days.

A twin pair in the upper tail, also relative to both matched sets, would indicate greater similarity between siblings than between unrelated infants. With a single twin pair, this is a case study rather than a test of a general effect.

## Threshold bars: Exceedance of similarity thresholds

For each region (nodes) or region pair (edges) and each session, the percentage of element similarities $J(e)$, pooled over all 171 infant pairs and the elements of that group, that exceed a fixed threshold: 0.30, 0.50, 0.75 or 0.90. Each bar is stacked by hemispheric category (L-L, R-R, L-R, L-M, R-M, M-M for edges; L, R, M for nodes), with the total written above it.

Comparisons undefined under the 0/0 rule (both values 0) are excluded from the percentage. This figure is descriptive and carries no statistical test.

---

*Most figures show a few key features; files marked "Supplementary" show the same figure for all 26 features.*
