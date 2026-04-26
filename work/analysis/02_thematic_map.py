"""Build the interactive thematic map.

Reads:  work/data/segments.parquet
Writes: work/output/thematic_map.html
        work/output/topics.parquet  (paragraph_id → topic_id, with labels)
        work/output/entity_edges.parquet  (graph edges with weights)

Three panels in the HTML:
  1. Treemap of the TOC, sized by paragraph count, coloured by dominant topic.
  2. Topic flow along the page axis: stacked area showing how topics
     dominate at different points in the 929-page text.
  3. Entity co-occurrence graph: persons + curated math concepts, edges =
     paragraph-level co-occurrence.
"""
from __future__ import annotations
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path("/Users/aminamouhadi/AlexGround")
SEG_PQ = ROOT / "work/data/segments.parquet"
OUT_HTML = ROOT / "work/output/thematic_map.html"
TOPIC_PQ = ROOT / "work/output/topics.parquet"
EDGE_PQ = ROOT / "work/output/entity_edges.parquet"

# ---------------------------------------------------------------------------
# 1. Topic modelling
# ---------------------------------------------------------------------------

def _preprocess_for_topics(text: str) -> str:
    """Strip standalone digits and very short tokens that pollute topic labels.

    The PDF leaves inline footnote numbers in the text; we keep them in the
    semantic embedding (they don't matter there) but remove them from the
    keyword extraction so that 'topic 0 = (11, 23, …)' doesn't happen.
    """
    text = re.sub(r"\b\d+\b", " ", text)
    text = re.sub(r"\b[a-zA-ZÀ-ÿ]{1,2}\b", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _french_stopwords() -> list[str]:
    """spaCy French stopwords + extra book-specific noise terms."""
    import spacy.lang.fr.stop_words as fr
    sw = set(fr.STOP_WORDS)
    # Book-specific high-frequency tokens that are not topical.
    sw |= {
        "moi","toi","lui","leur","leurs","mêmes","quelqu","quelque","quelques",
        "soi","sien","sienne","siens","siennes","mon","ton","ses","ce","cet",
        "cette","ces","cela","celui","celle","ceux","celles","quoi","dont",
        "donc","tant","chez","fois","façon","manière","chose","choses","sorte",
        "rien","autant","ailleurs","plutôt","ainsi","alors","cependant",
        "néanmoins","toutefois","aujourd","hui","autrefois","jamais","souvent",
        "parfois","toujours","encore","déjà","bien","mieux","mal","pire","peu",
        "beaucoup","trop","très","plus","moins","aussi","également","autre",
        "autres","même","mêmes","propre","propres","seul","seule","seuls","seules",
        "homme","femme","gens","monde","vie","temps","jour","jours","année","années",
        "moment","moments","point","points","sens","aspect","cas","cours","fait",
        "faits","passe","passé","peut","être","fût","était","était","étaient",
        "doit","doivent","va","vont","veut","veux","veulent","viens","vient",
        "viennent","sait","savoir","croit","croire","pense","penser","entend","voir",
        "voyant","voyait","voit","vu","vue","mis","mise","ouvrier","ouvre",
        "trois","quatre","cinq","six","sept","huit","neuf","dix","cent","mille",
        "celui","ci","là","y","en","si","oui","non","ne","pas","que","qu",
        "lorsqu","lorsque","puisque","afin","selon","grâce","parmi","entre","dans",
        "chez","pour","par","avec","sans","sous","sur","vers","depuis","jusque",
        "jusqu","avant","après","pendant","dès","outre","hormis","mois","heure",
        "ouvrage","oeuvre","oeuvres","livre","ans","ai","as","a","avons","avez",
        "ont","est","es","êtes","sommes","sont","ait","aies","aient","avait","avaient",
        "fais","faisais","faisait","faisaient","fasse","fassent","ferai","ferais",
        "ferait","fis","fit","firent","faut","fallait","fallait","fallu",
        "ans","an","tô","tt","ye","yt","ez","ix","tô","ow","io","es",
        "abord","tantôt","aussitôt","parfois","jamais","toujours","encore","ailleurs",
    }
    return sorted(sw)


def fit_topics(paragraphs: list[str]) -> tuple[list[int], dict[int, str]]:
    from sentence_transformers import SentenceTransformer
    from bertopic import BERTopic
    from sklearn.feature_extraction.text import CountVectorizer

    print("loading multilingual MiniLM sentence transformer (~50MB)…")
    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    print(f"embedding {len(paragraphs)} paragraphs…")
    embeddings = model.encode(paragraphs, batch_size=64, show_progress_bar=True,
                              convert_to_numpy=True, normalize_embeddings=True)

    # Pre-process the text used for TOPIC LABELS only — embeddings see the
    # original paragraphs.
    cleaned = [_preprocess_for_topics(p) for p in paragraphs]

    fr_stop = _french_stopwords()
    # NOTE: BERTopic feeds this vectoriser on TOPIC-level concatenations,
    # so min_df / max_df must make sense at that scale (~30 topics).
    vectorizer = CountVectorizer(
        stop_words=fr_stop, ngram_range=(1, 2),
        min_df=2, max_df=0.7,
        token_pattern=r"(?u)\b[a-zA-ZÀ-ÿ\-’']{3,}\b",
    )

    topic_model = BERTopic(
        embedding_model=model,
        vectorizer_model=vectorizer,
        min_topic_size=30,
        nr_topics=30,                 # explicit cap rather than 'auto'
        calculate_probabilities=False,
        verbose=False,
    )
    print("fitting BERTopic…")
    topics, _ = topic_model.fit_transform(cleaned, embeddings)

    info = topic_model.get_topic_info()
    labels: dict[int, str] = {}
    for _, row in info.iterrows():
        tid = int(row["Topic"])
        kws = topic_model.get_topic(tid)
        if not kws:
            labels[tid] = "outlier" if tid == -1 else f"topic{tid}"
            continue
        labels[tid] = ", ".join(w for w, _ in kws[:5] if w.strip())
        if not labels[tid]:
            labels[tid] = f"topic{tid}"
    return list(map(int, topics)), labels


# ---------------------------------------------------------------------------
# 2. Entity extraction (persons + math concepts)
# ---------------------------------------------------------------------------

# Curated list of mathematicians frequently mentioned (avoids spaCy false
# positives on French common nouns and idiomatic capitalisations).
PERSONS = [
    "Serre","Deligne","Cartan","Bourbaki","Mebkhout","Dieudonné","Schwartz",
    "Weil","Leray","Zariski","Tate","Verdier","Grothendieck","Krishnamurti",
    "Hironaka","Quillen","Hartshorne","Galois","Kronecker","Whitehead",
    "Kazhdan","Lusztig","Riemann","Hilbert","Hodge","Chevalley","Eilenberg",
    "Mac Lane","Lefschetz","Giraud","Gabriel","Sato","Manin","Drinfeld",
    "Faltings","Teichmüller",
]

MATH_CONCEPTS = {
    "schéma": ["schéma","schémas","schématique","schématiques"],
    "topos": ["topos"],
    "motif": ["motif","motifs","motivique","motiviques"],
    "cohomologie étale": ["cohomologie étale","étale","ℓ-adique","l-adique","l adique"],
    "cristal": ["cristal","cristaux","cristalline","cristallines","cristallin"],
    "six opérations": ["six opérations","catégorie dérivée","catégories dérivées",
                       "dualité","six variances"],
    "Riemann-Roch": ["Riemann-Roch","Riemann–Roch","K-théorie"],
    "topologie modérée": ["modérée","modérées","tempéré","tempérée","tempérées"],
    "anabélien": ["anabélien","anabélienne","Galois-Teichmüller","Galois–Teichmüller"],
    "champs": ["∞-champ","∞-champs","dérivateur","dérivateurs"],
    "polyèdres réguliers": ["polyèdre régulier","polyèdres réguliers","configuration régulière"],
    "produits tensoriels": ["produits tensoriels topologiques","espaces nucléaires","espace nucléaire"],
    "yoga": ["yoga"],
    "EGA/SGA": ["EGA","SGA","Eléments de géométrie algébrique","Séminaire de géométrie"],
    "site/descente": ["site","sites","descente"],
    "faisceau": ["faisceau","faisceaux"],
}


def build_entity_table(seg: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pid, text in zip(seg["paragraph_id"], seg["text"]):
        ents = set()
        for p in PERSONS:
            if re.search(rf"\b{re.escape(p)}\b", text):
                ents.add(("PER", p))
        for canon, variants in MATH_CONCEPTS.items():
            for v in variants:
                if re.search(rf"(?i)\b{re.escape(v)}\b", text):
                    ents.add(("CON", canon))
                    break
        for kind, name in ents:
            rows.append((pid, kind, name))
    return pd.DataFrame(rows, columns=["paragraph_id","kind","entity"])


def build_edges(ents: pd.DataFrame) -> pd.DataFrame:
    from itertools import combinations
    pair_counts: dict[tuple[str,str], int] = {}
    for _, group in ents.groupby("paragraph_id"):
        names = sorted(group["entity"].unique())
        for a, b in combinations(names, 2):
            pair_counts[(a, b)] = pair_counts.get((a, b), 0) + 1
    rows = [(a, b, w) for (a, b), w in pair_counts.items() if w >= 3]
    return pd.DataFrame(rows, columns=["source","target","weight"])


# ---------------------------------------------------------------------------
# 3. Plotly figures
# ---------------------------------------------------------------------------

def make_treemap(seg: pd.DataFrame, topics: pd.Series, topic_labels: dict[int,str]) -> go.Figure:
    df = seg.copy()
    df["topic"] = topics.values
    df["topic_label"] = df["topic"].map(topic_labels)
    df["part"] = df["part_title"].str.slice(0, 60)
    df["chapter"] = df["chapter_title"].str.slice(0, 60)
    df["section"] = df["section_title"].str.slice(0, 60)
    df["section_full"] = df["section_number"] + ". " + df["section_title"]

    grp = (
        df.groupby(["part","chapter","section_full"])
          .agg(paragraphs=("text","size"),
               words=("text", lambda s: sum(len(t.split()) for t in s)),
               dominant_topic=("topic_label", lambda s: s.mode().iat[0] if len(s.mode()) else "—"))
          .reset_index()
    )
    fig = go.Figure(go.Treemap(
        labels=grp["section_full"].fillna(""),
        parents=grp["chapter"].fillna(""),
        values=grp["words"],
        customdata=np.stack([grp["paragraphs"], grp["dominant_topic"]], axis=-1),
        hovertemplate=("<b>%{label}</b><br>"
                       "paragraphs: %{customdata[0]}<br>"
                       "words: %{value:,}<br>"
                       "dominant topic: %{customdata[1]}<extra></extra>"),
        maxdepth=3,
    ))
    fig.update_layout(title="Thematic skeleton (treemap, sized by word count, dominant topic in tooltip)",
                      margin=dict(l=10,r=10,t=40,b=10))
    return fig


def make_topic_flow(seg: pd.DataFrame, topics: pd.Series, topic_labels: dict[int,str], top_k=10) -> go.Figure:
    df = seg.copy()
    df["topic"] = topics.values
    counts = df["topic"].value_counts()
    top_topics = [t for t in counts.index if t != -1][:top_k]
    df["bucket"] = (df["page"] // 25) * 25
    pivot = (df[df["topic"].isin(top_topics)]
             .groupby(["bucket","topic"]).size().unstack(fill_value=0)
             .reindex(columns=top_topics))
    fig = go.Figure()
    for t in top_topics:
        fig.add_trace(go.Scatter(
            x=pivot.index, y=pivot[t], stackgroup="one",
            name=topic_labels.get(t, str(t)).split(",")[0]+f" (#{t})",
            hovertemplate="page %{x}<br>%{y} paragraphs<extra></extra>"))
    fig.update_layout(title="Topic flow along the 929-page text (top-10 topics, 25-page buckets)",
                      xaxis_title="page", yaxis_title="paragraphs in topic",
                      margin=dict(l=40,r=20,t=40,b=40))
    return fig


def make_entity_graph(edges: pd.DataFrame) -> go.Figure:
    import networkx as nx
    G = nx.Graph()
    for _, r in edges.iterrows():
        G.add_edge(r["source"], r["target"], weight=r["weight"])
    if not G.nodes:
        return go.Figure()
    pos = nx.spring_layout(G, k=0.7, iterations=80, seed=42, weight="weight")
    edge_x: list[float] = []
    edge_y: list[float] = []
    for u, v in G.edges:
        x0, y0 = pos[u]; x1, y1 = pos[v]
        edge_x += [x0, x1, None]
        edge_y += [y0, y1, None]
    deg = dict(G.degree(weight="weight"))
    nodes = list(G.nodes)
    nx_x = [pos[n][0] for n in nodes]
    ny_y = [pos[n][1] for n in nodes]
    color = ["#d62728" if n in PERSONS else "#1f77b4" for n in nodes]
    size = [10 + 1.4*deg[n]**0.6 for n in nodes]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=edge_x, y=edge_y, mode="lines",
        line=dict(color="rgba(120,120,120,0.35)", width=1),
        hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(
        x=nx_x, y=ny_y, mode="markers+text",
        marker=dict(size=size, color=color, line=dict(width=1, color="white")),
        text=nodes, textposition="top center",
        hovertemplate="<b>%{text}</b><br>weighted degree: %{marker.size:.1f}<extra></extra>",
        showlegend=False))
    fig.update_layout(
        title="Entity co-occurrence graph (red = mathematician, blue = math concept; edge weight ≥ 3)",
        margin=dict(l=10,r=10,t=40,b=10),
        xaxis=dict(showticklabels=False, zeroline=False, showgrid=False),
        yaxis=dict(showticklabels=False, zeroline=False, showgrid=False))
    return fig


# ---------------------------------------------------------------------------

def main():
    seg = pd.read_parquet(SEG_PQ)
    paragraphs = seg["text"].tolist()

    # --- topics ---
    topics, labels = fit_topics(paragraphs)
    topic_series = pd.Series(topics, index=seg.index, name="topic")
    topic_df = seg[["paragraph_id","page","part_title","chapter_title","section_number","section_title"]].copy()
    topic_df["topic"] = topics
    topic_df["topic_label"] = topic_df["topic"].map(labels)
    topic_df.to_parquet(TOPIC_PQ, index=False)
    print(f"topics.parquet → {TOPIC_PQ} (topics: {len(set(topics))})")

    # --- entities ---
    print("extracting entities…")
    ents = build_entity_table(seg)
    edges = build_edges(ents)
    edges.to_parquet(EDGE_PQ, index=False)
    print(f"entity_edges.parquet → {EDGE_PQ} (nodes: {pd.concat([edges.source,edges.target]).nunique()}, edges: {len(edges)})")

    # --- HTML output ---
    fig1 = make_treemap(seg, topic_series, labels)
    fig2 = make_topic_flow(seg, topic_series, labels)
    fig3 = make_entity_graph(edges)

    html_parts = [
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>",
        "<title>Récoltes et Semailles — Thematic Map</title>",
        "<style>body{font-family:-apple-system,Helvetica,Arial,sans-serif;",
        "max-width:1200px;margin:0 auto;padding:20px;background:#fafafa}",
        "h1{margin-bottom:6px}h2{margin-top:40px}",
        "p.lead{color:#444;line-height:1.5;margin-bottom:30px}</style></head><body>",
        "<h1>Récoltes et Semailles — Thematic Map</h1>",
        "<p class='lead'>An interactive cartography of Alexandre Grothendieck's ",
        "929-page <em>Récoltes et Semailles</em>. Three panels: (1) the TOC ",
        "skeleton sized by word count, (2) the topic flow along the spine of ",
        "the book, (3) the entity graph linking the mathematicians and the ",
        "core mathematical concepts that share paragraphs.</p>",
        "<h2>1 · Skeleton (treemap)</h2>",
        fig1.to_html(full_html=False, include_plotlyjs="cdn"),
        "<h2>2 · Topic flow</h2>",
        fig2.to_html(full_html=False, include_plotlyjs=False),
        "<h2>3 · Entity co-occurrence graph</h2>",
        fig3.to_html(full_html=False, include_plotlyjs=False),
        "</body></html>",
    ]
    OUT_HTML.write_text("\n".join(html_parts), encoding="utf-8")
    print(f"thematic_map.html → {OUT_HTML}")


if __name__ == "__main__":
    main()
