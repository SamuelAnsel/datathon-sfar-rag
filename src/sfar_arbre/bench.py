"""Benchmark local : 171 questions SFAR, pipeline LLM -> arbre -> LLM.

Deux jeux de questions : ``donnees/benchmark.json`` (réponses V2.0) et
``donnees-v3.1/benchmark.json`` (réponses et citations V3.1, voir
``benchmark_enrichi``). En V3.1, les 11 questions où la bonne conduite est de
demander une précision (``comportement = "precision"``) n'ont pas de réponse
unique : elles sont exclues de la notation.

Règles de notation reprises à l'identique du dépôt ``llm_benchmark``
(``OpenScorer`` / ``QCMScorer``) :

- question ouverte « molécules » : chaque molécule attendue (séparée par ``+``)
  doit apparaître dans la réponse normalisée ;
- « Pas d'antibioprophylaxie » / « Hors périmètre » : sous-chaîne normalisée ;
- QCM : première lettre A–D isolée == lettre attendue.

La note **officielle** est calculée sur la réponse seule (sans le bloc source,
pour qu'un libellé d'acte cité en source ne puisse pas « donner » la bonne
molécule). La note **stricte** exige l'égalité exacte de la réponse normalisée
(ouvertes) : elle mesure si le LLM recopie fidèlement la ligne de l'arbre.

Les résultats sont écrits au fil de l'eau dans ``reponses.jsonl`` : relancer
la même commande reprend là où le bench s'est arrêté.
"""

from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from sfar_arbre.llm import ClientLLM
from sfar_arbre.pipeline import Pipeline

BASELINES = {"GPT-4o sans document (dépôt llm_benchmark, réponses V2.0)": 0.71}


# ----------------------------------------------------------------------------- notation
def normaliser(texte: str) -> str:
    texte = texte.lower().strip()
    texte = re.sub(r"\s+", " ", texte)
    return texte.rstrip(".").strip()


def noter(q: dict, reponse: str) -> dict:
    attendu = q["réponse"]
    if q["type"] == "mcq":
        m = re.search(r"\b([A-D])\b", reponse.upper())
        ok = (m.group(1) if m else None) == attendu.strip().upper()
        return {"officiel": ok, "strict": ok}
    na, ne = normaliser(reponse), normaliser(attendu)
    if ne in ("pas d'antibioprophylaxie", "hors périmètre"):
        ok = ne in na
    else:
        ok = all(normaliser(m) in na for m in attendu.split("+"))
    return {"officiel": ok, "strict": na == ne}


def notable(q: dict) -> bool:
    """Question à réponse unique (exclut les questions V3.1 « demander une précision »)."""
    return q.get("comportement", "reponse") == "reponse" and bool(q.get("réponse"))


def pages_attendues(q: dict) -> list[int]:
    return sorted({s["page"] for s in q.get("sources") or [] if s.get("page")})


# ----------------------------------------------------------------------------- exécution
def charger_questions(chemin: Path, ids: list[str] | None = None, type_: str | None = None, limite: int | None = None) -> list[dict]:
    qs = [q for q in json.loads(chemin.read_text(encoding="utf-8"))["questions"] if notable(q)]
    if ids:
        voulu = set(ids)
        qs = [q for q in qs if q["id"] in voulu]
    if type_:
        qs = [q for q in qs if q["type"] == type_]
    return qs[:limite] if limite else qs


def _traiter(pipeline: Pipeline, q: dict) -> dict:
    t0 = time.perf_counter()
    ligne = {"id": q["id"], "type": q["type"], "titre": q.get("titre", ""), "question": q["question"], "attendu": q["réponse"], "options": q.get("choices")}
    if q.get("reference"):
        ligne.update(reference=q["reference"], pages_attendues=pages_attendues(q), evolution=q.get("evolution"))
    try:
        r = pipeline.repondre(q["question"], q.get("choices"))
        ligne.update(reponse=r.reponse, texte=r.texte, sources=r.sources, trace=r.trace, erreur=None)
    except Exception as e:  # noqa: BLE001 — une question en échec ne doit pas arrêter le bench
        ligne.update(reponse="", texte="", sources=[], trace={}, erreur=f"{type(e).__name__}: {e}")
    ligne["duree_s"] = round(time.perf_counter() - t0, 2)
    ligne.update(noter(q, ligne["reponse"]))
    return ligne


def executer(
    pipeline: Pipeline,
    questions: list[dict],
    sortie: Path,
    paralleles: int = 1,
    reprendre: bool = True,
    afficher=print,
) -> list[dict]:
    sortie.mkdir(parents=True, exist_ok=True)
    fichier = sortie / "reponses.jsonl"
    faites: dict[str, dict] = {}
    if reprendre and fichier.exists():
        for l in fichier.read_text(encoding="utf-8").splitlines():  # noqa: E741
            if l.strip():
                d = json.loads(l)
                if not d.get("erreur"):
                    faites[d["id"]] = d
    elif fichier.exists():
        fichier.unlink()
    a_faire = [q for q in questions if q["id"] not in faites]
    if faites:
        afficher(f"Reprise : {len(faites)} réponses déjà présentes, {len(a_faire)} à calculer.")
    verrou = threading.Lock()
    n = len(a_faire)
    with ThreadPoolExecutor(max_workers=max(1, paralleles)) as ex, fichier.open("a", encoding="utf-8") as f:
        futurs = {ex.submit(_traiter, pipeline, q): q for q in a_faire}
        for i, fu in enumerate(as_completed(futurs), 1):
            ligne = fu.result()
            with verrou:
                f.write(json.dumps(ligne, ensure_ascii=False) + "\n")
                f.flush()
                faites[ligne["id"]] = ligne
            etat = "ERREUR" if ligne["erreur"] else ("ok " if ligne["officiel"] else "FAUX")
            afficher(f"[{i:>3}/{n}] {ligne['id']:<5} {etat:<6} {ligne['duree_s']:>6.1f}s  {ligne['reponse'][:60]!r}  (attendu {ligne['attendu']!r})")
    ordre = {q["id"]: i for i, q in enumerate(questions)}
    return sorted((faites[q["id"]] for q in questions if q["id"] in faites), key=lambda d: ordre[d["id"]])


# ----------------------------------------------------------------------------- synthèse
def _taux(lignes: list[dict], cle: str) -> dict:
    n = len(lignes)
    ok = sum(1 for d in lignes if d.get(cle))
    return {"corrects": ok, "total": n, "taux": round(ok / n, 4) if n else None}


def _centile(valeurs: list[float], q: float) -> float | None:
    if not valeurs:
        return None
    v = sorted(valeurs)
    i = (len(v) - 1) * q
    a, b = int(i), min(int(i) + 1, len(v) - 1)
    return round(v[a] + (v[b] - v[a]) * (i - a), 2)


def latences(lignes: list[dict], seuil: float = 30.0) -> dict:
    """Latence par question et par étape, usage et coût de la réflexion."""
    ok = [d for d in lignes if not d.get("erreur")]
    tot = [d["duree_s"] for d in ok]
    mes = [(d.get("trace") or {}).get("mesures") or {} for d in ok]
    dec = [m.get("decision") or {} for m in mes]
    avec = [d for d, m in zip(ok, dec) if m.get("reflexion")]
    sans = [d for d, m in zip(ok, dec) if not m.get("reflexion")]
    signes: dict[str, int] = {}
    for m in mes:
        for r in m.get("signes_incertitude") or []:
            signes[r] = signes.get(r, 0) + 1
    moy = lambda xs: round(sum(xs) / len(xs), 2) if xs else None  # noqa: E731
    return {
        "mediane_s": _centile(tot, 0.5),
        "p90_s": _centile(tot, 0.9),
        "p95_s": _centile(tot, 0.95),
        "max_s": max(tot) if tot else None,
        "seuil_s": seuil,
        "sous_seuil": sum(1 for t in tot if t <= seuil),
        "total": len(tot),
        "formalisation_moy_s": moy([(m.get("formalisation") or {}).get("duree_s", 0) for m in mes]),
        "decision_moy_s": moy([d.get("duree_s", 0) for d in dec]),
        "avec_reflexion": len(avec),
        "avec_reflexion_mediane_s": _centile([d["duree_s"] for d in avec], 0.5),
        "avec_reflexion_corrects": sum(1 for d in avec if d["officiel"]),
        "sans_reflexion_mediane_s": _centile([d["duree_s"] for d in sans], 0.5),
        "sans_reflexion_corrects": sum(1 for d in sans if d["officiel"]),
        "sans_reflexion": len(sans),
        "coupures": sum(1 for m in dec if m.get("coupure")),
        "signes_incertitude": signes,
    }


def resume(lignes: list[dict], llm: ClientLLM | None = None) -> dict:
    ouv = [d for d in lignes if d["type"] == "open"]
    qcm = [d for d in lignes if d["type"] == "mcq"]
    res = {
        cle: {"global": _taux(lignes, cle), "ouvertes": _taux(ouv, cle), "qcm": _taux(qcm, cle)}
        for cle in ("officiel", "strict")
    }
    res["erreurs_execution"] = sum(1 for d in lignes if d.get("erreur"))
    res["officiel_hors_erreurs"] = _taux([d for d in lignes if not d.get("erreur")], "officiel")
    res["sources_citees"] = sum(1 for d in lignes if d.get("sources"))
    res["duree_moyenne_s"] = round(sum(d["duree_s"] for d in lignes) / len(lignes), 2) if lignes else None
    res["latence"] = latences(lignes)
    if llm is not None:
        res["llm"] = {
            "fournisseur": llm.fournisseur,
            "projet": llm.projet,
            "base_url": llm.base_url,
            "modele": llm.modele,
            "temperature": llm.temperature,
            "raisonnement": llm.raisonnement,
            "temperature_raisonnement": llm.temperature_raisonnement,
            "budget_reflexion_s": llm.budget_reflexion,
            **llm.compteurs,
        }
    return res


def _pct(t: dict) -> str:
    return "–" if t["taux"] is None else f"{100 * t['taux']:.1f} % ({t['corrects']}/{t['total']})"


def rapport(lignes: list[dict], res: dict) -> str:
    o, s = res["officiel"], res["strict"]
    info = res.get("llm", {})
    ou = f"LDH {info.get('projet')}" if info.get("fournisseur") == "ldh" else info.get("base_url", "?")
    out = [
        "# Benchmark SFAR – pipeline LLM + arbre de décision",
        "",
        f"Modèle : `{res.get('llm', {}).get('modele', '?')}` sur `{ou}`, "
        f"raisonnement : {res.get('llm', {}).get('raisonnement', 'non')}  ",
        f"Appels LLM : {res.get('llm', {}).get('appels', '?')}, tokens entrée/sortie : "
        f"{res.get('llm', {}).get('tokens_entree', '?')} / {res.get('llm', {}).get('tokens_sortie', '?')}  ",
        *([f"Pipeline : plan `{res['pipeline'].get('plan')}`, k = {res['pipeline'].get('k')}  "] if res.get("pipeline") else []),
        f"Erreurs d'exécution : {res['erreurs_execution']}",
        "",
        "| | Global | Ouvertes | QCM |",
        "|---|---|---|---|",
        f"| Officiel (règles du dépôt) | {_pct(o['global'])} | {_pct(o['ouvertes'])} | {_pct(o['qcm'])} |",
        f"| Strict (réponse exacte) | {_pct(s['global'])} | {_pct(s['ouvertes'])} | {_pct(s['qcm'])} |",
    ]
    if res["erreurs_execution"]:
        out.append(f"| Officiel, hors erreurs d'exécution | {_pct(res['officiel_hors_erreurs'])} | | |")
    for nom, v in BASELINES.items():
        out.append(f"| {nom} | {100 * v:.0f} % | | |")
    la = res.get("latence") or {}
    if la.get("total"):
        llm = res.get("llm", {})
        out += [
            "",
            "## Temps de réponse",
            "",
            f"Mode réflexion : `{llm.get('raisonnement', '?')}`, budget {llm.get('budget_reflexion_s', '?')} s. "
            f"Mesuré avec `--paralleles {res.get('paralleles', '?')}` (requêtes simultanées : les temps sont plus longs qu'en usage seul).",
            "",
            "| Médiane | p90 | p95 | Max | ≤ 30 s |",
            "|---|---|---|---|---|",
            f"| {la['mediane_s']} s | {la['p90_s']} s | {la['p95_s']} s | {la['max_s']:.1f} s | "
            f"{la['sous_seuil']}/{la['total']} ({100 * la['sous_seuil'] / la['total']:.0f} %) |",
            "",
            f"- Étapes (moyenne) : formalisation {la['formalisation_moy_s']} s, décision {la['decision_moy_s']} s",
            f"- Sans réflexion : {la['sans_reflexion']} questions, médiane {la['sans_reflexion_mediane_s']} s, "
            f"{la['sans_reflexion_corrects']} correctes",
            f"- Avec réflexion : {la['avec_reflexion']} questions, médiane {la['avec_reflexion_mediane_s']} s, "
            f"{la['avec_reflexion_corrects']} correctes, dont {la['coupures']} coupées au budget (conclusion forcée)",
        ]
        if la.get("signes_incertitude"):
            out.append("- Signes d'incertitude relevés : " + ", ".join(f"{k} ({v})" for k, v in la["signes_incertitude"].items()))
    fautes = [d for d in lignes if not d["officiel"]]
    out += ["", f"## Réponses fausses ({len(fautes)})", ""]
    if fautes:
        out += ["| Id | Question | Attendu | Réponse | Source / erreur |", "|---|---|---|---|---|"]
        for d in fautes:
            src = d.get("erreur") or " ; ".join(d.get("sources", []))
            cell = lambda x: str(x).replace("|", "/").replace("\n", " ")  # noqa: E731
            pages = f" (p. {', '.join(map(str, d['pages_attendues']))})" if d.get("pages_attendues") else ""
            out.append(f"| {d['id']} | {cell(d['question'])[:140]} | {cell(d['attendu'])}{pages} | {cell(d['reponse'])} | {cell(src)[:200]} |")
    return "\n".join(out) + "\n"


def ecrire_synthese(
    lignes: list[dict], sortie: Path, llm: ClientLLM | None = None, paralleles: int | None = None, pipeline: dict | None = None
) -> dict:
    res = resume(lignes, llm)
    res["paralleles"] = paralleles
    if pipeline:
        res["pipeline"] = pipeline
    (sortie / "resume.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    (sortie / "rapport.md").write_text(rapport(lignes, res), encoding="utf-8")
    return res
