"""Benchmark V3.1 : conversion du benchmark enrichi (JSONL, schéma 2.0) au format du bench.

Le fichier enrichi reprend les 171 questions historiques (``legacy``) et ajoute, pour
la V3.1 : la question éventuellement reformulée, la réponse de référence, les citations
du PDF (page, extrait exact, lecture de la cellule) et l'évolution depuis la V2.0.

On en tire :

- ``benchmark.json`` (même format que ``donnees/benchmark.json``, ``réponse`` = réponse
  V3.1 notable automatiquement) avec, en plus, ``reference``, ``comportement``,
  ``evolution``, ``reponse_v2`` et ``sources`` (citations V3.1) ;
- ``verite.json`` : lignes de l'arbre V3.1 retrouvées à partir des citations
  (statut « proposé », à valider dans l'onglet Résultats) ; les entrées déjà
  « validé » ne sont pas écrasées.

Réponse V3.1 attendue :

- QCM : ``proposed.mcq_correct_option`` ;
- ouverte : la réponse historique (vocabulaire de l'arbre : « Amoxicilline/Clavulanate »,
  « Pas d'antibioprophylaxie »…), sauf quand la V3.1 change la molécule (``CHANGEMENTS``,
  relevés dans ``reference_answer.short_answer``) ;
- ``expected_behavior = ask_clarification`` (11 questions : il manque l'âge, le geste…) :
  ``comportement = "precision"``, pas de réponse unique, exclues de la note par défaut.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from sfar_arbre.arbre import charger, ecrire

# Questions ouvertes dont la molécule attendue change en V3.1 (question reformulée ou
# référentiel modifié) ; valeur = réponse dans le vocabulaire de l'arbre.
CHANGEMENTS = {
    "Q20": "Céfazoline",  # DVE néonatale
    "Q28": "Clindamycine",  # enfant, plus de triméthoprime/sulfaméthoxazole
    "Q37": "Céfuroxime",  # chirurgie combinée : schéma de la cataracte (intracamérulaire)
    "Q42": "Amoxicilline/Clavulanate",  # maxillo-faciale pédiatrique
    "Q58": "Céfazoline",  # reprise rhinologique
    "Q131": "Céfazoline",  # cathétérisme interventionnel avec matériel prothétique
}

META = {
    "id": "sfar-antibioprophylaxie-v3.1",
    "version": "2.0",
    "source": "RFE SFAR antibioprophylaxie V3.1 (juillet 2026), Champs 2 adultes et 3 pédiatrie",
    "scope": "171 questions historiques, réponses et citations revues pour la V3.1",
}


# ----------------------------------------------------------------------------- questions
def _sources(e: dict) -> dict:
    tc = e.get("table_coordinates") or {}
    return {
        "id": e["evidence_id"],
        "page": e.get("pdf_page"),
        "page_imprimee": e.get("printed_page"),
        "section": e.get("section_path") or [],
        "ligne_tableau": tc.get("row"),
        "role": e.get("evidence_role"),
        "lecture": e.get("cell_reading_fr") or tc.get("cell_reading_fr"),
        "citation": e.get("exact_quote"),
    }


def question(x: dict) -> dict:
    p, ref, leg = x["proposed"], x["reference_answer"], x["legacy"]
    qid = x["legacy_id"]
    precision = p.get("expected_behavior") == "ask_clarification"
    if precision:
        attendu = None
    elif p["format"] == "mcq":
        attendu = p.get("mcq_correct_option")
    else:
        attendu = CHANGEMENTS.get(qid, leg["answer"])
    vc = x.get("version_comparison") or {}
    q = {
        "id": qid,
        "titre": leg.get("title", ""),
        "type": p["format"],
        "question": p["question"],
        "réponse": attendu,
        "comportement": "precision" if precision else "reponse",
        "reference": ref.get("short_answer"),
        "reference_detaillee": (x.get("answers_by_version") or {}).get("V3.1", {}).get("answer_fr") or ref.get("narrative_fr"),
        "reponse_v2": leg["answer"],
        "question_modifiee": p.get("question_edit_status") != "unchanged",
        "evolution": vc.get("v2_to_current"),
        "evolution_resume": vc.get("clinical_change_summary_fr"),
        "population": (x.get("classification") or {}).get("adult_or_pediatric"),
        "categorie": (x.get("classification") or {}).get("primary_category"),
        "difficulte": (x.get("classification") or {}).get("difficulty"),
        "sources": [_sources(e) for e in x.get("evidence_current") or []],
        "id_enrichi": x["question_id"],
    }
    if p["format"] == "mcq":
        q["choices"] = p.get("choices") or leg.get("choices")
    return q


# ----------------------------------------------------------------------------- vérité
def _n(s: str | None) -> str:
    return re.sub(r"[^\w/+]+", " ", (s or "").lower()).strip()


def _mots(s: str | None) -> set[str]:
    return {w for w in _n(s).split() if len(w) > 3}


def actes_cites(x: dict, actes: list[dict], texte: list[str]) -> list[str]:
    """Lignes de l'arbre correspondant aux citations : la cellule citée est retrouvée dans
    l'export texte, puis on garde l'acte voisin dont le libellé ressemble le plus à la
    ligne du tableau citée (Jaccard des mots ≥ 0,3)."""
    trouves: list[str] = []
    for e in x.get("evidence_current") or []:
        lignes: set[int] = set()
        for fr in e.get("exact_fragments") or []:
            for brut in fr["text"].split("\n"):
                cellule = _n(re.split(r"\s{2,}", brut.strip())[0])
                if len(cellule) >= 10:
                    lignes |= {i + 1 for i, t in enumerate(texte) if cellule in t}
        if not lignes:
            continue
        ref = _mots((e.get("table_coordinates") or {}).get("row")) or _mots((e.get("exact_quote") or "").split("\n")[0])
        meilleurs, score = [], 0.0
        for a in actes:
            lo, hi = (a.get("source") or {}).get("lignes") or (None, None)
            lt = _mots(a["libelle"])
            if lo is None or not lt or not ref or not any(lo - 15 <= l <= hi + 15 for l in lignes):  # noqa: E741
                continue
            s = len(lt & ref) / len(lt | ref)
            if s > score + 1e-9:
                meilleurs, score = [a["id"]], s
            elif abs(s - score) < 1e-9:
                meilleurs.append(a["id"])
        if score >= 0.3:
            trouves += [m for m in meilleurs if m not in trouves]
    return trouves


# ----------------------------------------------------------------------------- conversion
def lire_jsonl(chemin: Path) -> list[dict]:
    return [json.loads(l) for l in chemin.read_text(encoding="utf-8").splitlines() if l.strip()]  # noqa: E741


def convertir(enrichi: Path, dossier: Path, systeme: str | None = None) -> dict:
    """Écrit ``benchmark.json`` et complète ``verite.json`` dans ``dossier``."""
    xs = lire_jsonl(enrichi)
    if systeme is None:
        ancien = dossier.parent / "donnees" / "benchmark.json"
        systeme = charger(ancien, {}).get("system_prompt") if ancien.exists() else None
    qs = [question(x) for x in xs]
    ecrire(dossier / "benchmark.json", {**META, "system_prompt": systeme, "questions": qs})

    arbre = charger(dossier / "arbre_sfar.json", None) or charger(dossier / "arbre_auto.json")
    actes = [a for p in arbre["parties"] for t in p["tableaux"] for s in t["sections"] for a in s["actes"]]
    txt = sorted(dossier.glob("RFE-*.txt"))
    texte = [_n(l) for l in txt[0].read_text(encoding="utf-8").splitlines()] if txt else []  # noqa: E741
    v = charger(dossier / "verite.json", {"version": 1, "questions": {}})
    v.setdefault("description", "Source de vérité par question : ligne(s) de l'arbre qui justifient la réponse attendue. "
                 "statut = proposé (automatique, à vérifier) ou validé (relu).")
    n_ver = 0
    for x in xs:
        qid = x["legacy_id"]
        if (v["questions"].get(qid) or {}).get("statut") == "validé":
            continue
        ids = actes_cites(x, actes, texte)
        if ids:
            v["questions"][qid] = {"actes": ids, "statut": "proposé", "origine": "citations du benchmark V3.1 (automatique)", "commentaire": ""}
            n_ver += 1
    ecrire(dossier / "verite.json", v)
    return {
        "questions": len(qs),
        "notables": sum(1 for q in qs if q["comportement"] == "reponse"),
        "precision": sum(1 for q in qs if q["comportement"] == "precision"),
        "verite_proposee": n_ver,
    }


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    print(json.dumps(convertir(Path(argv[0]), Path(argv[1] if len(argv) > 1 else "donnees-v3.1")), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
