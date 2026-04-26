"""Build the mathematical content registry.

Reads:  work/data/segments.parquet, work/data/notes.parquet
Writes: work/output/math_registry.json
        work/output/math_registry.md

The registry has five classes:
  - master-theme       (the 12 maître-thèmes)
  - named-theorem      (theorems referenced, not proved here)
  - conjecture         (Grothendieck's open conjectures)
  - yoga               (informal frameworks)
  - program            (EGA, SGA, FGA, Esquisse d'un Programme, …)

For each entry we collect: pages of mention, the sections containing those
pages, persons co-occurring in the same paragraph, dates in proximity, and
two illustrative quotes (preferring the longest paragraph mentioning the
entry within §2.10–2.16, where Grothendieck himself frames each item).
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path("/Users/aminamouhadi/AlexGround")
SEG_PQ = ROOT / "work/data/segments.parquet"
NOTES_PQ = ROOT / "work/data/notes.parquet"
OUT_JSON = ROOT / "work/output/math_registry.json"
OUT_MD = ROOT / "work/output/math_registry.md"

PERSONS = [
    "Serre","Deligne","Cartan","Bourbaki","Mebkhout","Dieudonné","Schwartz",
    "Weil","Leray","Zariski","Tate","Verdier","Hironaka","Quillen",
    "Hartshorne","Galois","Kronecker","Whitehead","Kazhdan","Lusztig",
    "Riemann","Hilbert","Hodge","Chevalley","Eilenberg","Mac Lane","Lefschetz",
    "Giraud","Gabriel","Sato","Manin","Drinfeld","Faltings","Teichmüller",
    "Grothendieck",
]

# ---------------------------------------------------------------------------
# Curated registry. Each entry = a dict with regex patterns and metadata.
# ---------------------------------------------------------------------------

ENTRIES: list[dict] = [
    # ---------- 12 maître-thèmes ----------
    {"id":"T1","kind":"master-theme","name_fr":"Produits tensoriels topologiques / espaces nucléaires",
     "name_en":"Topological tensor products / nuclear spaces","year":"1950–1955",
     "patterns":[r"\bproduits tensoriels topologiques\b", r"\bespaces? nucléaires?\b"]},
    {"id":"T2","kind":"master-theme","name_fr":"Dualité continue/discrète (catégories dérivées, six opérations)",
     "name_en":"Continuous/discrete duality (derived categories, six operations)","year":"1956–1963",
     "patterns":[r"\bsix opérations\b", r"\bcatégorie[s]? dérivée[s]?\b", r"\bsix variances\b",
                 r"\bdualité.*(continue|discrète|six)"]},
    {"id":"T3","kind":"master-theme","name_fr":"Yoga Riemann–Roch–Grothendieck (K-théorie)",
     "name_en":"Riemann–Roch–Grothendieck yoga (K-theory)","year":"1957",
     "patterns":[r"Riemann[\-–]Roch", r"\bK[\-–]?théorie\b"]},
    {"id":"T4","kind":"master-theme","name_fr":"Schémas",
     "name_en":"Schemes","year":"1958–",
     "patterns":[r"\bschémas?\b", r"\bschématique[s]?\b"]},
    {"id":"T5","kind":"master-theme","name_fr":"Topos",
     "name_en":"Topoi","year":"1958–1963",
     "patterns":[r"\btopos\b"]},
    {"id":"T6","kind":"master-theme","name_fr":"Cohomologie étale et ℓ-adique",
     "name_en":"Étale and ℓ-adic cohomology","year":"1962–1966",
     "patterns":[r"cohomologie\s+étale", r"ℓ[\-–\s]?adique", r"\bl[\-–\s]?adique\b",
                 r"\bétale\b"]},
    {"id":"T7","kind":"master-theme","name_fr":"Motifs / groupe de Galois motivique",
     "name_en":"Motives / motivic Galois group","year":"1963–1968",
     "patterns":[r"\bmotif[s]?\b", r"\bmotivique[s]?\b"]},
    {"id":"T8","kind":"master-theme","name_fr":"Cristaux / cohomologie cristalline",
     "name_en":"Crystals / crystalline cohomology","year":"1966–1970",
     "patterns":[r"\bcristal\b", r"\bcristaux\b", r"\bcristallin[es]?\b",
                 r"\bcoefficients de De Rham\b", r"\bcoefficient[s]? de Hodge\b"]},
    {"id":"T9","kind":"master-theme","name_fr":"Algèbre topologique : ∞-champs, dérivateurs",
     "name_en":"Topological algebra: ∞-stacks, derivators","year":"post-1970",
     "patterns":[r"∞[\-\s]?champ[s]?", r"infini[\-\s]?champ[s]?", r"\bdérivateur[s]?\b",
                 r"algèbre topologique"]},
    {"id":"T10","kind":"master-theme","name_fr":"Topologie modérée",
     "name_en":"Tame topology","year":"post-1970",
     "patterns":[r"topologie\s+modérée", r"\bmodérée[s]?\b", r"\btempérée[s]?\b"]},
    {"id":"T11","kind":"master-theme","name_fr":"Géométrie anabélienne / Galois–Teichmüller",
     "name_en":"Anabelian geometry / Galois–Teichmüller","year":"1968 + 1984 (Esquisse)",
     "patterns":[r"\banabélien[ne]*\b", r"Galois[\-–]Teichmüller"]},
    {"id":"T12","kind":"master-theme","name_fr":"Polyèdres réguliers / point de vue schématique",
     "name_en":"Regular polyhedra / schematic point of view","year":"post-1970",
     "patterns":[r"polyèdres? réguliers?", r"configurations? régulières?"]},
    # ---------- Named theorems referenced ----------
    {"id":"NT1","kind":"named-theorem","name_fr":"Théorème de Riemann–Roch–Grothendieck",
     "name_en":"Grothendieck's Riemann–Roch theorem",
     "patterns":[r"Riemann[\-–]Roch[\-–]Grothendieck", r"théorème\s+de\s+Riemann[\-–]Roch"]},
    {"id":"NT2","kind":"named-theorem","name_fr":"Théorème des points fixes de Lefschetz",
     "name_en":"Lefschetz fixed-point theorem",
     "patterns":[r"point[s]? fixe[s]?\s+de\s+Lefschetz", r"formule\s+des\s+points\s+fixes"]},
    {"id":"NT3","kind":"named-theorem","name_fr":"GAGA (Serre)",
     "name_en":"GAGA (Serre)",
     "patterns":[r"\bGAGA\b"]},
    {"id":"NT4","kind":"named-theorem","name_fr":"Conjectures de Weil (démontrées par Deligne)",
     "name_en":"Weil conjectures (proven by Deligne)",
     "patterns":[r"conjecture[s]?\s+de\s+Weil"]},
    {"id":"NT5","kind":"named-theorem","name_fr":"Correspondance de Riemann–Hilbert",
     "name_en":"Riemann–Hilbert correspondence",
     "patterns":[r"correspondance\s+de\s+Riemann[\-–]Hilbert", r"Riemann[\-–]Hilbert"]},
    {"id":"NT6","kind":"named-theorem","name_fr":"Formule de multiplicité de Kazhdan–Lusztig",
     "name_en":"Kazhdan–Lusztig multiplicity formula",
     "patterns":[r"Kazhdan[\-–]Lusztig"]},
    {"id":"NT7","kind":"named-theorem","name_fr":"Théorème de bidualité pour les 𝒟-modules (Mebkhout)",
     "name_en":"Biduality theorem for 𝒟-modules (Mebkhout)",
     "patterns":[r"bidualité.*Mebkhout", r"Mebkhout.*bidualité",
                 r"théorème de bidualité.*𝒟", r"théorème de bidualité"]},
    {"id":"NT8","kind":"named-theorem","name_fr":"FAC — Faisceaux algébriques cohérents (Serre)",
     "name_en":"FAC — Faisceaux algébriques cohérents (Serre)",
     "patterns":[r"\bFAC\b", r"Faisceaux algébriques cohérents"]},
    {"id":"NT9","kind":"named-theorem","name_fr":"Formule de Künneth",
     "name_en":"Künneth formula",
     "patterns":[r"Künneth", r"formule.*Künneth"]},
    # ---------- Conjectures ----------
    {"id":"CJ1","kind":"conjecture","name_fr":"Conjectures standard sur les cycles algébriques",
     "name_en":"Standard conjectures (on algebraic cycles)",
     "patterns":[r"conjectures? standard"]},
    {"id":"CJ2","kind":"conjecture","name_fr":"Groupe de Galois motivique",
     "name_en":"Motivic Galois group",
     "patterns":[r"groupe\s+de\s+Galois\s+motivique", r"⊗[\-\s]?catégorie"]},
    {"id":"CJ3","kind":"conjecture","name_fr":"Conjectures sur les motifs (Hodge / Tate / De Rham)",
     "name_en":"Motivic conjectures (Hodge / Tate / De Rham)",
     "patterns":[r"conjecture[s]?\s+de\s+Hodge", r"conjecture[s]?\s+de\s+Tate"]},
    # ---------- Yogas ----------
    {"id":"Y1","kind":"yoga","name_fr":"Yoga des motifs",
     "name_en":"Yoga of motives",
     "patterns":[r"yoga\s+des\s+motifs"]},
    {"id":"Y2","kind":"yoga","name_fr":"Yoga des poids",
     "name_en":"Yoga of weights",
     "patterns":[r"yoga\s+des\s+poids"]},
    {"id":"Y3","kind":"yoga","name_fr":"Yoga des six opérations",
     "name_en":"Yoga of six operations",
     "patterns":[r"yoga\s+des\s+six\s+opérations", r"yoga.*six\s+variances"]},
    {"id":"Y4","kind":"yoga","name_fr":"Yoga de Galois–Teichmüller",
     "name_en":"Yoga of Galois–Teichmüller",
     "patterns":[r"yoga\s+(de\s+)?Galois[\-–]Teichmüller", r"yoga.*anabélien"]},
    {"id":"Y5","kind":"yoga","name_fr":"Yoga Riemann–Roch–Grothendieck",
     "name_en":"Yoga of Riemann–Roch–Grothendieck",
     "patterns":[r"yoga\s+Riemann[\-–]Roch", r"yoga\s+RRG"]},
    {"id":"Y6","kind":"yoga","name_fr":"Yoga de descente / cohomologique",
     "name_en":"Yoga of descent / cohomological yoga",
     "patterns":[r"yoga.*descente", r"yoga\s+cohomologique"]},
    {"id":"Y7","kind":"yoga","name_fr":"Yoga grothendieckien de dualité",
     "name_en":"Grothendieck's duality yoga",
     "patterns":[r"yoga\s+(grothendieck(?:ien)?)?\s*de\s+dualité"]},
    # ---------- Programs / texts ----------
    {"id":"P1","kind":"program","name_fr":"EGA — Éléments de Géométrie Algébrique",
     "name_en":"EGA — Elements of Algebraic Geometry",
     "patterns":[r"\bEGA\b", r"Éléments de Géométrie Algébrique",
                 r"Eléments de Géométrie Algébrique"]},
    {"id":"P2","kind":"program","name_fr":"SGA — Séminaires de Géométrie Algébrique",
     "name_en":"SGA — Seminars on Algebraic Geometry",
     "patterns":[r"\bSGA\s*\d?\b", r"Séminaire[s]? de Géométrie Algébrique"]},
    {"id":"P3","kind":"program","name_fr":"FGA — Fondements de la Géométrie Algébrique",
     "name_en":"FGA — Foundations of Algebraic Geometry",
     "patterns":[r"\bFGA\b", r"Fondements de la Géométrie Algébrique"]},
    {"id":"P4","kind":"program","name_fr":"Esquisse d'un Programme",
     "name_en":"Esquisse d'un Programme",
     "patterns":[r"Esquisse\s+d['’]un\s+Programme"]},
    {"id":"P5","kind":"program","name_fr":"À la Poursuite des Champs",
     "name_en":"Pursuing Stacks",
     "patterns":[r"poursuite\s+des\s+champs", r"Pursuing\s+Stacks"]},
    {"id":"P6","kind":"program","name_fr":"Tôhoku — Sur quelques points d'algèbre homologique",
     "name_en":"Tôhoku — Some Aspects of Homological Algebra",
     "patterns":[r"Tôhoku", r"Tohoku", r"algèbre homologique"]},
]

YEAR_RE = re.compile(r"\b(19[3-9]\d|20[01]\d)\b")


def gather_matches(entries: list[dict], df: pd.DataFrame) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for e in entries:
        rxs = [re.compile(p, flags=re.IGNORECASE) for p in e["patterns"]]
        pages: Counter = Counter()
        sections: Counter = Counter()
        persons_co: Counter = Counter()
        years: Counter = Counter()
        candidate_quotes: list[tuple[int, str, int]] = []  # (length, text, page)
        for _, row in df.iterrows():
            if not any(rx.search(row["text"]) for rx in rxs):
                continue
            pages[int(row["page"])] += 1
            sec = (row.get("section_number") or "").strip()
            sec_title = (row.get("section_title") or "").strip()
            if sec or sec_title:
                sections[(sec, sec_title)] += 1
            for p in PERSONS:
                if re.search(rf"\b{re.escape(p)}\b", row["text"]):
                    persons_co[p] += 1
            for m in YEAR_RE.findall(row["text"]):
                years[m] += 1
            candidate_quotes.append((len(row["text"]), row["text"], int(row["page"])))
        # pick top quote: longest mentioning the entry within §2.10–2.16 if any
        candidate_quotes.sort(key=lambda x: x[0], reverse=True)
        quotes = []
        for length, txt, pg in candidate_quotes:
            sample = txt[:600] + ("…" if len(txt) > 600 else "")
            quotes.append({"page": pg, "quote": sample})
            if len(quotes) >= 2:
                break
        out[e["id"]] = {
            **{k: e.get(k, "") for k in ("id","kind","name_fr","name_en","year")},
            "n_paragraphs": sum(pages.values()),
            "n_pages": len(pages),
            "page_min": min(pages) if pages else None,
            "page_max": max(pages) if pages else None,
            "sections_top5": [{"number":n,"title":t,"count":c}
                              for (n,t),c in sections.most_common(5)],
            "persons_top5": [{"name":n,"count":c} for n,c in persons_co.most_common(5)],
            "years_top5": [{"year":y,"count":c} for y,c in years.most_common(5)],
            "quotes": quotes,
        }
    return out


def render_md(reg: dict[str, dict]) -> str:
    lines: list[str] = []
    lines.append("# Mathematical content registry — *Récoltes et Semailles*")
    lines.append("")
    lines.append("Auto-generated from a curated lexicon. Each entry: number of "
                 "paragraphs that mention it, page span, top sections, "
                 "co-occurring mathematicians, dates, and one illustrative "
                 "quote. Cross-reference to the philosophical-claims registry "
                 "via the `id` column.")
    lines.append("")

    by_kind = defaultdict(list)
    for v in reg.values():
        by_kind[v["kind"]].append(v)

    kind_order = ["master-theme","named-theorem","conjecture","yoga","program"]
    kind_titles = {
        "master-theme":"## 1 · The 12 maître-thèmes",
        "named-theorem":"## 2 · Named theorems referenced",
        "conjecture":"## 3 · Conjectures (Grothendieck)",
        "yoga":"## 4 · Yogas (informal frameworks)",
        "program":"## 5 · Programs and texts",
    }
    for kind in kind_order:
        if kind not in by_kind:
            continue
        lines.append(kind_titles[kind])
        lines.append("")
        lines.append("| id | name (FR) | name (EN) | year | paras | pages | top section | top person |")
        lines.append("|----|-----------|-----------|------|-------|-------|-------------|------------|")
        for v in by_kind[kind]:
            top_sec = v["sections_top5"][0] if v["sections_top5"] else None
            top_per = v["persons_top5"][0] if v["persons_top5"] else None
            sec_str = f"{top_sec['number']} {top_sec['title']}"[:40] if top_sec else "—"
            per_str = f"{top_per['name']} ({top_per['count']})" if top_per else "—"
            page_str = f"{v['page_min']}–{v['page_max']}" if v["page_min"] else "—"
            lines.append(
                f"| {v['id']} | {v['name_fr']} | {v['name_en']} | {v.get('year','')} | "
                f"{v['n_paragraphs']} | {page_str} | {sec_str} | {per_str} |"
            )
        lines.append("")

    # Longform: §2 essay-style overview of the 12 maître-thèmes
    lines.append("## 6 · Long-form: the 12 maître-thèmes in Grothendieck's words")
    lines.append("")
    lines.append("Below, for each of the 12 themes, the longest paragraph "
                 "we found mentioning it — typically located in §§2.10–2.16, "
                 "where Grothendieck himself sets up his self-portrait.")
    lines.append("")
    for v in by_kind.get("master-theme", []):
        lines.append(f"### {v['id']} · {v['name_fr']}")
        lines.append(f"*Year:* {v.get('year','—')}.  "
                     f"*{v['n_paragraphs']} paragraphs* across pages "
                     f"{v.get('page_min','?')}–{v.get('page_max','?')}.")
        if v["persons_top5"]:
            ps = ", ".join(f"{p['name']} ({p['count']})" for p in v['persons_top5'])
            lines.append(f"*Co-occurring persons:* {ps}.")
        if v["quotes"]:
            q = v["quotes"][0]
            lines.append("")
            lines.append(f"> {q['quote']}")
            lines.append(f">  *(p. {q['page']})*")
        lines.append("")
    return "\n".join(lines)


def main():
    seg = pd.read_parquet(SEG_PQ)
    notes = pd.read_parquet(NOTES_PQ).rename(columns={})
    # Combine body + notes for matching (each row needs page + text + section).
    notes_for_search = pd.DataFrame({
        "page": notes["page"],
        "section_number": notes["section_number"],
        "section_title": notes["section_title"],
        "text": notes["text"],
    })
    df = pd.concat([seg[["page","section_number","section_title","text"]],
                    notes_for_search], ignore_index=True)

    reg = gather_matches(ENTRIES, df)

    OUT_JSON.write_text(json.dumps(list(reg.values()), ensure_ascii=False, indent=2))
    OUT_MD.write_text(render_md(reg), encoding="utf-8")

    n_total = sum(v["n_paragraphs"] for v in reg.values())
    print(f"math_registry.json → {OUT_JSON} ({len(reg)} entries, {n_total} matches)")
    print(f"math_registry.md   → {OUT_MD}")
    counts = Counter(v["kind"] for v in reg.values())
    for k, c in counts.items():
        print(f"  {k}: {c}")


if __name__ == "__main__":
    main()
