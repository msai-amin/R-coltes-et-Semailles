# H4 — chronology hypothesis for the 12 maître-thèmes

**Claim.** The twelve master-themes of *Récoltes et Semailles* co-occur in clusters that reflect Grothendieck's stated 1955–1970 intellectual chronology.

**Method (summary).**
1. Detect each theme paragraph-by-paragraph (regex lexicon anchored on §2.8's enumeration).
2. Compute pairwise Jaccard co-occurrence over paragraphs.
3. Ward-linkage hierarchical clustering, cut at k=5.
4. Compare to the expected chronology partition (5 classes) with the Adjusted Rand Index.
5. Permutation null (1 000 shuffles of theme labels) → p-value.
6. **Confound.** §2.8 itself enumerates the 12 themes; we exclude its paragraphs from co-occurrence to avoid a self-fulfilling result.

## Expected partition (chronology)

| theme | name | class |
|-------|------|-------|
| T1 | Tensor products / nuclear | pre-geometry (1950–55) |
| T2 | Six operations / derived cats | cohomology / connectors (1958–70) |
| T3 | Riemann–Roch–Grothendieck | foundations (1957–58) |
| T4 | Schémas | foundations (1957–58) |
| T5 | Topos | foundations (1957–58) |
| T6 | Étale / ℓ-adique | cohomology / connectors (1958–70) |
| T7 | Motifs | motives + anabelian |
| T8 | Cristaux | cohomology / connectors (1958–70) |
| T9 | ∞-champs / dérivateurs | orphans (post-1970) |
| T10 | Topologie modérée | orphans (post-1970) |
| T11 | Anabélien / G-T | motives + anabelian |
| T12 | Polyèdres réguliers | orphans (post-1970) |

## Results

| run | paragraphs | non-zero hits | observed ARI | null mean | null 95th %ile | p-value |
|-----|------------|---------------|--------------|-----------|----------------|---------|
| full corpus (body + notes), §2.8 excluded | 3,910 | 1,190 | 0.130 | 0.003 | 0.222 | 0.220 |
| Part I only | 464 | 17 | 0.224 | -0.005 | 0.094 | 0.016 |
| notes only | 691 | 171 | 0.108 | 0.004 | 0.213 | 0.309 |

## Figures

![heatmap](figures/h4_heatmap.png)

![dendrogram](figures/h4_dendrogram.png)

![chronology vs clusters](figures/h4_chronology_vs_clusters.png)

## Interpretation

On the full corpus the observed ARI is **0.130** with permutation p-value **0.220**. The null distribution is centred at 0.003 (95th percentile 0.222). At α = 0.05 the data **does not support** the chronology hypothesis.

**Reading the dendrogram.** Look for the schémas / topos / étale / cristaux block, the motives–anabelian sub-cluster, and the orphan triad of ∞-champs / topologie modérée / polyèdres réguliers. T1 (tensor products) is expected to stand alone; T2 (six operations) is the connector and may drift between clusters depending on the corpus subset.

**Caveat.** The lexicon was anchored on §2.8 and §§2.10–2.16. The Part-I and Notes-only sub-runs check whether the same structure emerges away from the explicit enumeration.