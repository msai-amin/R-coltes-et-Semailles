"""Build the philosophical / methodological / sociological claims registry.

Reads:  work/data/segments.parquet, work/data/notes.parquet
Writes: work/output/phil_registry.json
        work/output/phil_registry.md

Five classes:
  - methodological  (how mathematical research should proceed)
  - ethical         (respect, mépris, the duty to acknowledge others)
  - sociological    ("burial" thesis, snobisme, the math community)
  - psychological   (fatuité, fear of play, solitude, désir)
  - poetic          (Mother, Child, Dreamer, the lit à deux places, …)

Same pipeline as 03_math_registry.py: regex+lexicon → page counts, sections,
co-occurring persons, top quotes.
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
OUT_JSON = ROOT / "work/output/phil_registry.json"
OUT_MD = ROOT / "work/output/phil_registry.md"

# Cross-references to math registry IDs (manually curated)
LINK_MATH = {
    "M1":  ["T4","T5","T6"],   # innocence + childlike → schémas, topos, étale
    "M2":  ["T4","T5"],        # listening to structure → schémas, topos
    "M3":  ["T7"],             # vision over manipulation → motifs
    "S1":  ["T7","T8","T9","T10","T11","T12"],  # the burial → orphans
    "S2":  ["NT4","NT7","Y1"], # mépris → Mebkhout/D-modules + motives + yoga
    "P_C": ["T13"],
}

ENTRIES: list[dict] = [
    # ---------------- methodological ----------------
    {"id":"M1","kind":"methodological","statement_fr":"L'innocence est le pouvoir rénovateur",
     "statement_en":"Innocence is the renewing power",
     "patterns":[r"\binnocence\b", r"\binnocent[es]?\b",
                 r"jeu d'enfant", r"bébête"]},
    {"id":"M2","kind":"methodological",
     "statement_fr":"La belle maison reflète la structure cachée des choses",
     "statement_en":"The beautiful house faithfully reflects the hidden structure of things",
     "patterns":[r"structure cachée", r"belle maison",
                 r"écoute des choses", r"voix des choses"]},
    {"id":"M3","kind":"methodological",
     "statement_fr":"Primauté de la vision sur la manipulation",
     "statement_en":"Primacy of vision over manipulation",
     "patterns":[r"\bvision\b", r"point de vue", r"voir et sentir"]},
    {"id":"M4","kind":"methodological",
     "statement_fr":"Nommer les choses, premier moyen de les appréhender",
     "statement_en":"To name things is the first way to grasp them",
     "patterns":[r"nommer les choses", r"donner un nom",
                 r"appréhender", r"appréhension"]},
    {"id":"M5","kind":"methodological",
     "statement_fr":"Découverte plutôt qu'invention",
     "statement_en":"Discovery rather than invention",
     "patterns":[r"découvrir.*plutôt que.*inventer",
                 r"découverte.*invention",
                 r"\bdécouverte\b", r"\bdécouvrir\b"]},
    # ---------------- ethical ----------------
    {"id":"E1","kind":"ethical","statement_fr":"L'éthique du mathématicien",
     "statement_en":"The ethics of the mathematician",
     "patterns":[r"éthique du mathématicien",
                 r"éthique.*mathématicien",
                 r"\béthique\b"]},
    {"id":"E2","kind":"ethical","statement_fr":"Le devoir de respect",
     "statement_en":"The duty of respect",
     "patterns":[r"\brespect\b", r"acte de respect",
                 r"respect.*ouvrier", r"respect.*paternité"]},
    {"id":"E3","kind":"ethical","statement_fr":"Critique du mépris",
     "statement_en":"Critique of contempt",
     "patterns":[r"\bmépris\b", r"\bmépriser\b", r"\bdédain\b",
                 r"hauteur"]},
    {"id":"E4","kind":"ethical","statement_fr":"Reconnaissance de la paternité",
     "statement_en":"Acknowledging authorship / paternity",
     "patterns":[r"paternité.*théorème", r"escamoter.*paternité",
                 r"escroquerie.*paternité", r"sans mention de l['’]ouvrier"]},
    # ---------------- sociological ----------------
    {"id":"S1","kind":"sociological",
     "statement_fr":"L'enterrement : le travail enseveli par les héritiers",
     "statement_en":"The Burial: the work entombed by the heirs",
     "patterns":[r"\benterrement\b", r"\benterrer?\b", r"\benseveli[es]?\b",
                 r"obsèques", r"funèbre"]},
    {"id":"S2","kind":"sociological",
     "statement_fr":"Consensus déontologique et contrôle de l'information",
     "statement_en":"Deontological consensus and control of information",
     "patterns":[r"consensus déontologique",
                 r"contrôle de l['’]information",
                 r"contrôle de l[' ’]information"]},
    {"id":"S3","kind":"sociological","statement_fr":"Le snobisme des jeunes",
     "statement_en":"The snobbism of the young",
     "patterns":[r"snobisme", r"snob[s]?", r"défenseurs de la pureté"]},
    {"id":"S4","kind":"sociological",
     "statement_fr":"La 'communauté mathématique' : fiction et réalité",
     "statement_en":"The 'mathematical community': fiction and reality",
     "patterns":[r"communauté mathématique", r"monde mathématique",
                 r"corps des mathématiciens"]},
    {"id":"S5","kind":"sociological","statement_fr":"L'esprit du temps",
     "statement_en":"The spirit of the times",
     "patterns":[r"esprit du temps", r"\bgangrène\b", r"esprit de l['’]époque"]},
    {"id":"S6","kind":"sociological","statement_fr":"Pouvoir et création",
     "statement_en":"Power and creation",
     "patterns":[r"\bpouvoir\b.*\bcréation\b", r"\bcréation\b.*\bpouvoir\b",
                 r"pouvoir de décourager", r"pouvoir et mépris"]},
    # ---------------- psychological ----------------
    {"id":"P1","kind":"psychological","statement_fr":"La fatuité, obstacle au pouvoir créateur",
     "statement_en":"Fatuité (vanity), obstacle to creative power",
     "patterns":[r"\bfatuité\b", r"\bfat[se]\b"]},
    {"id":"P2","kind":"psychological","statement_fr":"La peur de jouer",
     "statement_en":"The fear of playing",
     "patterns":[r"peur de jouer", r"crainte de jouer", r"\bcrainte\b"]},
    {"id":"P3","kind":"psychological","statement_fr":"L'importance d'être seul / solitude créatrice",
     "statement_en":"The importance of being alone / creative solitude",
     "patterns":[r"\bsolitude\b", r"\bsolitaire[s]?\b",
                 r"être seul", r"l[' ’]importance d[' ’]être seul"]},
    {"id":"P4","kind":"psychological","statement_fr":"Désir et émerveillement",
     "statement_en":"Desire and wonder",
     "patterns":[r"\bdésir\b", r"\bémerveillement\b",
                 r"émerveillé", r"fascinations? mathématiques?"]},
    {"id":"P5","kind":"psychological","statement_fr":"Renouvellement intérieur",
     "statement_en":"Inner renewal",
     "patterns":[r"renouvellement intérieur", r"renouvellement",
                 r"\brenouveler\b", r"pulsion de retour"]},
    # ---------------- poetic / personal figures ----------------
    {"id":"PO1","kind":"poetic","statement_fr":"L'enfant et la mère",
     "statement_en":"The Child and the Mother",
     "patterns":[r"l['’]enfant et la mère", r"l['’]enfant et la m\\[èe]re",
                 r"enfant.*mère", r"\bla Mère\b"]},
    {"id":"PO2","kind":"poetic","statement_fr":"Le rêve et le rêveur",
     "statement_en":"The Dream and the Dreamer",
     "patterns":[r"\brêveur\b", r"le rêve et le rêveur",
                 r"rêve.*démonstration"]},
    {"id":"PO3","kind":"poetic","statement_fr":"Tous les chevaux du roi",
     "statement_en":"All the king's horses",
     "patterns":[r"tous les chevaux du roi", r"chevaux du roi"]},
    {"id":"PO4","kind":"poetic","statement_fr":"Le lit à deux places (les épousailles)",
     "statement_en":"The double bed (the marriage of number and magnitude)",
     "patterns":[r"lit à deux places", r"épousailles",
                 r"épousailles du nombre"]},
    {"id":"PO5","kind":"poetic","statement_fr":"L'éventail magique",
     "statement_en":"The magic fan",
     "patterns":[r"éventail magique", r"\béventail\b"]},
    {"id":"PO6","kind":"poetic","statement_fr":"Yin et Yang",
     "statement_en":"Yin and Yang",
     "patterns":[r"\bYin\b", r"\bYang\b", r"Yin et Yang", r"Yin et le Yang"]},
    {"id":"PO7","kind":"poetic","statement_fr":"Récoltes et semailles (la métaphore-titre)",
     "statement_en":"Harvest and sowing (the title metaphor)",
     "patterns":[r"\brécoltes? et semailles?\b", r"\brécolter\b", r"\bsemer\b",
                 r"\bsemence[s]?\b"]},
]

PERSONS = [
    "Serre","Deligne","Cartan","Bourbaki","Mebkhout","Dieudonné","Schwartz",
    "Weil","Leray","Zariski","Tate","Verdier","Hironaka","Quillen",
    "Hartshorne","Galois","Kronecker","Whitehead","Kazhdan","Lusztig",
    "Riemann","Hilbert","Hodge","Chevalley","Eilenberg","Mac Lane","Lefschetz",
    "Giraud","Gabriel","Sato","Manin","Drinfeld","Faltings","Teichmüller",
    "Krishnamurti","Grothendieck",
]


def gather_matches(entries: list[dict], df: pd.DataFrame) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for e in entries:
        rxs = [re.compile(p, flags=re.IGNORECASE) for p in e["patterns"]]
        pages: Counter = Counter()
        sections: Counter = Counter()
        persons_co: Counter = Counter()
        candidate_quotes: list[tuple[int, str, int]] = []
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
            candidate_quotes.append((len(row["text"]), row["text"], int(row["page"])))
        candidate_quotes.sort(key=lambda x: x[0], reverse=True)
        quotes = []
        for length, txt, pg in candidate_quotes[:2]:
            sample = txt[:600] + ("…" if len(txt) > 600 else "")
            quotes.append({"page": pg, "quote": sample})
        out[e["id"]] = {
            **{k: e.get(k, "") for k in ("id","kind","statement_fr","statement_en")},
            "linked_math_ids": LINK_MATH.get(e["id"], []),
            "n_paragraphs": sum(pages.values()),
            "n_pages": len(pages),
            "page_min": min(pages) if pages else None,
            "page_max": max(pages) if pages else None,
            "sections_top5": [{"number":n,"title":t,"count":c}
                              for (n,t),c in sections.most_common(5)],
            "persons_top5": [{"name":n,"count":c} for n,c in persons_co.most_common(5)],
            "quotes": quotes,
        }
    return out


def render_md(reg: dict[str, dict]) -> str:
    lines: list[str] = ["# Philosophical-claims registry — *Récoltes et Semailles*", ""]
    lines.append("Auto-generated from a curated lexicon of Grothendieck's "
                 "non-mathematical claims. Five classes: methodological, "
                 "ethical, sociological, psychological, poetic. The "
                 "`linked_math_ids` column points back to the mathematical "
                 "registry where the claim has a structural counterpart.")
    lines.append("")

    by_kind = defaultdict(list)
    for v in reg.values():
        by_kind[v["kind"]].append(v)

    titles = {
        "methodological":"## 1 · Methodological claims (how research proceeds)",
        "ethical":"## 2 · Ethical claims (respect, mépris, paternity)",
        "sociological":"## 3 · Sociological claims (the 'Burial', community)",
        "psychological":"## 4 · Psychological claims (fatuité, fear, solitude)",
        "poetic":"## 5 · Poetic figures (mother, dreamer, Yin/Yang…)",
    }
    order = ["methodological","ethical","sociological","psychological","poetic"]
    for kind in order:
        if kind not in by_kind:
            continue
        lines.append(titles[kind])
        lines.append("")
        lines.append("| id | claim (FR) | claim (EN) | paras | pages | top section | top person | math links |")
        lines.append("|----|------------|------------|-------|-------|-------------|------------|------------|")
        for v in by_kind[kind]:
            top_sec = v["sections_top5"][0] if v["sections_top5"] else None
            top_per = v["persons_top5"][0] if v["persons_top5"] else None
            sec_str = f"{top_sec['number']} {top_sec['title']}"[:36] if top_sec else "—"
            per_str = f"{top_per['name']} ({top_per['count']})" if top_per else "—"
            page_str = f"{v['page_min']}–{v['page_max']}" if v["page_min"] else "—"
            ml = ", ".join(v["linked_math_ids"]) or "—"
            lines.append(
                f"| {v['id']} | {v['statement_fr']} | {v['statement_en']} | "
                f"{v['n_paragraphs']} | {page_str} | {sec_str} | {per_str} | {ml} |"
            )
        lines.append("")

    # Long-form: the burial thesis essay
    lines.append("## 6 · Long-form: the Burial thesis in Grothendieck's words")
    lines.append("")
    lines.append("Below, the longest paragraphs we found for each sociological "
                 "claim — together they sketch what Grothendieck calls "
                 "*l'Enterrement*: the sociological mechanism by which a "
                 "creative œuvre is occulted while continuing to be exploited "
                 "by its inheritors.")
    lines.append("")
    for v in by_kind.get("sociological", []):
        lines.append(f"### {v['id']} · {v['statement_fr']}")
        lines.append(f"*{v['n_paragraphs']} paragraphs* across pages "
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
    notes = pd.read_parquet(NOTES_PQ)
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

    counts = Counter(v["kind"] for v in reg.values())
    n_total = sum(v["n_paragraphs"] for v in reg.values())
    print(f"phil_registry.json → {OUT_JSON} ({len(reg)} entries, {n_total} matches)")
    print(f"phil_registry.md   → {OUT_MD}")
    for k, c in counts.items():
        print(f"  {k}: {c}")


if __name__ == "__main__":
    main()
