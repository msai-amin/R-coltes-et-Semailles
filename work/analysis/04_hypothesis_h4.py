"""H4: do the 12 maître-thèmes co-occur in clusters that match Grothendieck's
stated 1955–1970 chronology?

Reads:  work/data/segments.parquet, work/data/notes.parquet
Writes: work/output/hypothesis_h4_report.md
        work/output/figures/h4_heatmap.png
        work/output/figures/h4_dendrogram.png
        work/output/figures/h4_chronology_vs_clusters.png

Method:
  1. Build a paragraph × 12 indicator matrix using the same lexicon as the math
     registry. Optionally exclude §2.8 paragraphs (the explicit enumeration).
  2. Compute pairwise co-occurrence: Jaccard and PMI.
  3. Hierarchical clustering (Ward linkage) on (1 - Jaccard) distances.
  4. Compare the resulting k=5 clustering to the expected chronological
     partition via Adjusted Rand Index. Permutation null: shuffle the 12 theme
     labels 1000× and recompute ARI.
  5. Robustness: same pipeline on three subsets — full corpus, Part-I only,
     Notes only.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score

ROOT = Path("/Users/aminamouhadi/AlexGround")
SEG_PQ = ROOT / "work/data/segments.parquet"
NOTES_PQ = ROOT / "work/data/notes.parquet"
OUT_MD = ROOT / "work/output/hypothesis_h4_report.md"
FIG_DIR = ROOT / "work/output/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Same patterns as 03_math_registry, master-theme entries only, in canonical order.
THEMES = [
    ("T1",  "Tensor products / nuclear",
     [r"\bproduits tensoriels topologiques\b", r"\bespaces? nucléaires?\b"]),
    ("T2",  "Six operations / derived cats",
     [r"\bsix opérations\b", r"\bcatégorie[s]? dérivée[s]?\b", r"\bsix variances\b"]),
    ("T3",  "Riemann–Roch–Grothendieck",
     [r"Riemann[\-–]Roch", r"\bK[\-–]?théorie\b"]),
    ("T4",  "Schémas",
     [r"\bschémas?\b", r"\bschématique[s]?\b"]),
    ("T5",  "Topos",
     [r"\btopos\b"]),
    ("T6",  "Étale / ℓ-adique",
     [r"cohomologie\s+étale", r"ℓ[\-–\s]?adique", r"\bl[\-–\s]?adique\b", r"\bétale\b"]),
    ("T7",  "Motifs",
     [r"\bmotif[s]?\b", r"\bmotivique[s]?\b"]),
    ("T8",  "Cristaux",
     [r"\bcristal\b", r"\bcristaux\b", r"\bcristallin[es]?\b"]),
    ("T9",  "∞-champs / dérivateurs",
     [r"∞[\-\s]?champ[s]?", r"\bdérivateur[s]?\b", r"algèbre topologique"]),
    ("T10", "Topologie modérée",
     [r"topologie\s+modérée", r"\bmodérée[s]?\b", r"\btempérée[s]?\b"]),
    ("T11", "Anabélien / G-T",
     [r"\banabélien[ne]*\b", r"Galois[\-–]Teichmüller"]),
    ("T12", "Polyèdres réguliers",
     [r"polyèdres? réguliers?", r"configurations? régulières?"]),
]

# Expected chronological / conceptual partition.
EXPECTED_PARTITION = {
    "T1": 0,                           # 1950–55, isolated
    "T2": 1, "T3": 1, "T4": 1, "T5": 1,
    "T6": 1, "T8": 1,                  # 1955–70 geometry/cohomology core
    "T7": 2, "T11": 2,                 # motives + anabelian
    "T9": 3, "T10": 3, "T12": 3,       # post-departure orphans
}

# A second, finer 5-class expected partition that splits the "core" into
# foundations (RRG, schémas, topos) vs cohomology proper (étale, cristaux),
# keeping six-operations as a connector.
EXPECTED_PARTITION_FINE = {
    "T1": 0,
    "T3": 1, "T4": 1, "T5": 1,
    "T6": 2, "T8": 2,
    "T2": 2,
    "T7": 3, "T11": 3,
    "T9": 4, "T10": 4, "T12": 4,
}


def build_indicator(df: pd.DataFrame, exclude_section_2_8: bool=False) -> pd.DataFrame:
    """Return a paragraph × theme binary indicator (DataFrame of int)."""
    if exclude_section_2_8 and "section_number" in df.columns:
        df = df[df["section_number"] != "2.8"]
    cols = {}
    for tid, _, patterns in THEMES:
        rxs = [re.compile(p, flags=re.IGNORECASE) for p in patterns]
        cols[tid] = df["text"].apply(
            lambda t: int(any(rx.search(t) for rx in rxs))
        ).astype(np.int8).values
    return pd.DataFrame(cols, index=df.index)


def jaccard_matrix(M: np.ndarray) -> np.ndarray:
    """M is rows × themes (binary). Return (themes × themes) Jaccard matrix."""
    n_themes = M.shape[1]
    out = np.eye(n_themes)
    for i in range(n_themes):
        for j in range(i+1, n_themes):
            a, b = M[:, i].astype(bool), M[:, j].astype(bool)
            inter = int((a & b).sum())
            uni   = int((a | b).sum())
            out[i, j] = out[j, i] = (inter / uni) if uni else 0.0
    return out


def pmi_matrix(M: np.ndarray) -> np.ndarray:
    """Pointwise mutual information between themes."""
    N = M.shape[0]
    p = M.mean(axis=0)                            # marginal P(theme_i)
    n_themes = M.shape[1]
    out = np.zeros((n_themes, n_themes))
    eps = 1e-9
    for i in range(n_themes):
        for j in range(n_themes):
            pij = (M[:, i] & M[:, j]).sum() / N
            denom = p[i] * p[j] + eps
            out[i, j] = np.log((pij + eps) / denom)
    return out


def cluster(jacc: np.ndarray, k: int = 5) -> np.ndarray:
    dist = 1.0 - jacc
    np.fill_diagonal(dist, 0.0)
    dist = (dist + dist.T) / 2
    cond = squareform(dist, checks=False)
    Z = hierarchy.linkage(cond, method="ward")
    labels = hierarchy.fcluster(Z, t=k, criterion="maxclust")
    return labels, Z


def permutation_test(M: np.ndarray, expected: np.ndarray, k: int, B: int = 1000, seed: int = 0):
    """Shuffle the column index of M (theme labels) and recompute ARI."""
    rng = np.random.default_rng(seed)
    jacc = jaccard_matrix(M)
    labels, _ = cluster(jacc, k=k)
    obs = adjusted_rand_score(expected, labels)
    null = np.empty(B)
    n_themes = M.shape[1]
    for b in range(B):
        perm = rng.permutation(n_themes)
        Mp = M[:, perm]
        jp = jaccard_matrix(Mp)
        lab, _ = cluster(jp, k=k)
        null[b] = adjusted_rand_score(expected, lab)
    p_value = float(np.mean(null >= obs))
    return obs, null, p_value


def plot_heatmap(jacc: np.ndarray, names: list[str], path: Path, title: str):
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(jacc, cmap="viridis", vmin=0, vmax=jacc.max())
    ax.set_xticks(range(len(names))); ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(names, fontsize=9)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{jacc[i,j]:.2f}", ha="center", va="center",
                    color="white" if jacc[i,j] < 0.4*jacc.max() else "black",
                    fontsize=7)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Jaccard")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_dendrogram(Z, names: list[str], path: Path, title: str):
    fig, ax = plt.subplots(figsize=(11, 6))
    hierarchy.dendrogram(Z, labels=names, ax=ax, leaf_rotation=90,
                         color_threshold=0.95)
    ax.set_title(title)
    ax.set_ylabel("Ward distance")
    plt.setp(ax.get_xticklabels(), fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_chronology_vs_clusters(expected: list[int], observed: list[int], names: list[str], path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    for ax, labels, title in zip(axes,
                                  [expected, observed],
                                  ["expected (chronology)", "observed (Ward k=5)"]):
        order = np.argsort(labels)
        for n, (i, lab) in enumerate(zip(order, [labels[k] for k in order])):
            ax.barh(n, 1, color=plt.cm.tab10(lab % 10), edgecolor="white")
            ax.text(0.5, n, names[i], ha="center", va="center",
                    color="white", fontweight="bold", fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title)
    fig.suptitle("Chronology partition vs hierarchical clustering")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run_pipeline(df: pd.DataFrame, label: str, exclude_2_8: bool = True):
    M_df = build_indicator(df, exclude_section_2_8=exclude_2_8)
    M = M_df.values
    if M.sum() == 0 or M.shape[0] < 12:
        return {"label": label, "n_paragraphs": int(M.shape[0]),
                "n_hits": int(M.sum()), "ari": None, "p_value": None,
                "labels": None}
    jacc = jaccard_matrix(M)
    pmi = pmi_matrix(M)
    labels, Z = cluster(jacc, k=5)
    expected = np.array([EXPECTED_PARTITION_FINE[t[0]] for t in THEMES])
    obs_ari, null, p = permutation_test(M, expected, k=5, B=1000, seed=42)
    return {
        "label": label,
        "n_paragraphs": int(M.shape[0]),
        "n_hits": int(M.sum()),
        "ari": float(obs_ari),
        "p_value": p,
        "null_mean": float(null.mean()),
        "null_p95": float(np.percentile(null, 95)),
        "labels": labels.tolist(),
        "jaccard": jacc.tolist(),
        "pmi": pmi.tolist(),
        "linkage": Z.tolist(),
        "expected_partition": expected.tolist(),
    }


def main():
    seg = pd.read_parquet(SEG_PQ)
    notes = pd.read_parquet(NOTES_PQ)
    notes_for_search = pd.DataFrame({
        "page": notes["page"], "section_number": notes["section_number"],
        "section_title": notes["section_title"], "text": notes["text"]})

    full = pd.concat([seg[["page","section_number","section_title","text"]],
                      notes_for_search], ignore_index=True)

    runs = {
        "full": run_pipeline(full, "full corpus (body + notes), §2.8 excluded"),
        "part_I": run_pipeline(seg[seg["part_number"].isin(["I"])][
                                  ["page","section_number","section_title","text"]],
                               "Part I only", exclude_2_8=True),
        "notes": run_pipeline(notes_for_search, "notes only", exclude_2_8=True),
    }

    # Plot full-corpus figures.
    full_run = runs["full"]
    names = [f"{tid}\n{nm}" for tid, nm, _ in THEMES]
    short = [tid for tid, _, _ in THEMES]
    jacc = np.array(full_run["jaccard"])
    Z = np.array(full_run["linkage"])
    plot_heatmap(jacc, short, FIG_DIR / "h4_heatmap.png",
                 "Theme co-occurrence (Jaccard, full corpus)")
    plot_dendrogram(Z, names, FIG_DIR / "h4_dendrogram.png",
                    "Hierarchical clustering of the 12 thèmes (Ward, full corpus)")
    plot_chronology_vs_clusters(
        full_run["expected_partition"], full_run["labels"], short,
        FIG_DIR / "h4_chronology_vs_clusters.png")

    # Markdown report.
    md = []
    md.append("# H4 — chronology hypothesis for the 12 maître-thèmes")
    md.append("")
    md.append("**Claim.** The twelve master-themes of *Récoltes et Semailles* "
              "co-occur in clusters that reflect Grothendieck's stated "
              "1955–1970 intellectual chronology.")
    md.append("")
    md.append("**Method (summary).**")
    md.append("1. Detect each theme paragraph-by-paragraph (regex lexicon "
              "anchored on §2.8's enumeration).")
    md.append("2. Compute pairwise Jaccard co-occurrence over paragraphs.")
    md.append("3. Ward-linkage hierarchical clustering, cut at k=5.")
    md.append("4. Compare to the expected chronology partition (5 classes) "
              "with the Adjusted Rand Index.")
    md.append("5. Permutation null (1 000 shuffles of theme labels) → p-value.")
    md.append("6. **Confound.** §2.8 itself enumerates the 12 themes; we "
              "exclude its paragraphs from co-occurrence to avoid a "
              "self-fulfilling result.")
    md.append("")
    md.append("## Expected partition (chronology)")
    md.append("")
    md.append("| theme | name | class |")
    md.append("|-------|------|-------|")
    cls_names = {0:"pre-geometry (1950–55)",
                 1:"foundations (1957–58)",
                 2:"cohomology / connectors (1958–70)",
                 3:"motives + anabelian",
                 4:"orphans (post-1970)"}
    for tid, nm, _ in THEMES:
        md.append(f"| {tid} | {nm} | {cls_names[EXPECTED_PARTITION_FINE[tid]]} |")
    md.append("")

    md.append("## Results")
    md.append("")
    md.append("| run | paragraphs | non-zero hits | observed ARI | null mean | null 95th %ile | p-value |")
    md.append("|-----|------------|---------------|--------------|-----------|----------------|---------|")
    for k, r in runs.items():
        if r["ari"] is None:
            md.append(f"| {r['label']} | {r['n_paragraphs']} | {r['n_hits']} | — | — | — | — |")
        else:
            md.append(f"| {r['label']} | {r['n_paragraphs']:,} | {r['n_hits']:,} | "
                      f"{r['ari']:.3f} | {r['null_mean']:.3f} | "
                      f"{r['null_p95']:.3f} | {r['p_value']:.3f} |")
    md.append("")

    md.append("## Figures")
    md.append("")
    md.append("![heatmap](figures/h4_heatmap.png)")
    md.append("")
    md.append("![dendrogram](figures/h4_dendrogram.png)")
    md.append("")
    md.append("![chronology vs clusters](figures/h4_chronology_vs_clusters.png)")
    md.append("")

    # Interpretation, generated from the numbers.
    md.append("## Interpretation")
    md.append("")
    obs = full_run["ari"]; pval = full_run["p_value"]
    if pval < 0.05:
        verdict = "supports"
    elif pval < 0.20:
        verdict = "weakly supports"
    else:
        verdict = "does not support"
    md.append(
        f"On the full corpus the observed ARI is **{obs:.3f}** with "
        f"permutation p-value **{pval:.3f}**. The null distribution is "
        f"centred at {full_run['null_mean']:.3f} (95th percentile "
        f"{full_run['null_p95']:.3f}). At α = 0.05 the data **{verdict}** "
        "the chronology hypothesis."
    )
    md.append("")
    md.append("**Reading the dendrogram.** Look for the schémas / topos / "
              "étale / cristaux block, the motives–anabelian sub-cluster, "
              "and the orphan triad of ∞-champs / topologie modérée / "
              "polyèdres réguliers. T1 (tensor products) is expected to "
              "stand alone; T2 (six operations) is the connector and may "
              "drift between clusters depending on the corpus subset.")
    md.append("")
    md.append("**Caveat.** The lexicon was anchored on §2.8 and §§2.10–2.16. "
              "The Part-I and Notes-only sub-runs check whether the same "
              "structure emerges away from the explicit enumeration.")

    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    print(f"hypothesis_h4_report.md → {OUT_MD}")
    for k, r in runs.items():
        print(f"  {k:8s}: ARI={r['ari'] if r['ari'] is not None else '—':<5}  "
              f"p={r['p_value'] if r['p_value'] is not None else '—'}")


if __name__ == "__main__":
    main()
