"""Ligne de commande ``sfar-arbre``.

    sfar-arbre verifier-llm                 # la passerelle LDH (ou le serveur LLM) répond-elle ?
    sfar-arbre demander "Question ?"        # une question, avec la trace
    sfar-arbre bench --paralleles 4         # les 171 questions
    sfar-arbre revue                        # interface web de revue/correction
    sfar-arbre fusionner                    # arbre_auto + corrections -> arbre_sfar
    sfar-arbre extraire                     # (optionnel) ré-extrait l'arbre du PDF
    sfar-arbre extraire-texte ref.txt       # arbre depuis un export texte (V3.x : Champs 2 et 3)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from sfar_arbre.chemins import NOM_PDF, dossier_donnees, fichier_benchmark, referentiel


def _options_llm(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("LLM (passerelle LibreDataHub via ldh_llm, ou serveur compatible OpenAI)")
    g.add_argument(
        "--fournisseur",
        choices=["ldh", "http"],
        default=os.environ.get("SFAR_LLM_FOURNISSEUR", "ldh"),
        help="ldh = ldh_llm.client(projet) sur LibreDataHub ; http = serveur local (--url) ; défaut %(default)s (ou SFAR_LLM_FOURNISSEUR)",
    )
    g.add_argument("--projet", default=os.environ.get("LDH_LLM_PROJECT"), help="projet LDH facturé (défaut : LDH_LLM_PROJECT, sinon le premier projet)")
    g.add_argument(
        "--modele",
        default=os.environ.get("SFAR_LLM_MODELE"),
        help="modèle (ou SFAR_LLM_MODELE) ; défaut : premier modèle de chat du projet LDH, « local » en http",
    )
    g.add_argument("--url", default=os.environ.get("SFAR_LLM_URL", "http://127.0.0.1:8080/v1"), help="fournisseur http : défaut %(default)s (ou SFAR_LLM_URL)")
    g.add_argument("--cle-api", default=os.environ.get("SFAR_LLM_CLE"), help="fournisseur http : optionnelle (ou SFAR_LLM_CLE)")
    g.add_argument("--temperature", type=float, default=0.0)
    g.add_argument("--max-tokens", type=int, default=1024, help="appels sans réflexion (défaut %(default)s)")
    g.add_argument(
        "--raisonnement",
        nargs="?",
        const="auto",
        default="non",
        choices=["non", "auto", "decision", "tout"],
        help="réflexion du modèle (Qwen3, DeepSeek…). `--raisonnement` seul = auto : à la décision, seulement si "
        "la question paraît incertaine (plusieurs requêtes, QCM, contexte clinique, candidats proches) ; "
        "`decision` = toujours à la décision ; `tout` = aux deux étapes ; défaut : aucune",
    )
    g.add_argument(
        "--budget-reflexion",
        type=float,
        default=20.0,
        help="secondes de réflexion avant d'interrompre et de forcer la conclusion (défaut %(default)s ; 0 = illimité)",
    )
    g.add_argument("--max-tokens-raisonnement", type=int, default=8192, help="appels avec réflexion (défaut %(default)s)")
    g.add_argument(
        "--temperature-raisonnement",
        type=float,
        default=0.6,
        help="température des appels avec réflexion (défaut %(default)s, + top_p 0.95, top_k 20) ; 0 favorise les boucles",
    )
    g.add_argument("--timeout", type=float, default=300.0)
    g.add_argument(
        "--format-json",
        choices=["schema", "json", "libre"],
        default="schema",
        help="schema = response_format json_schema ; json = json_object ; libre = aucune contrainte "
        "(si le modèle refuse un format, le client passe automatiquement au suivant)",
    )
    p.add_argument("-k", type=int, default=6, help="lignes candidates par requête (défaut 6)")
    p.add_argument(
        "--plan",
        choices=["sections", "tableaux", "parties"],
        default=os.environ.get("SFAR_PLAN", "tableaux"),
        help="profondeur du plan de l'arbre envoyé à la formalisation : sections (~4 500 tokens en V3.1), "
        "tableaux (~1 500, défaut) ou parties (~400) ; ou SFAR_PLAN",
    )
    p.add_argument("--sans-r1", action="store_true", help="ne pas fournir les recommandations générales R1.x au LLM")


def _donnees(p: argparse.ArgumentParser) -> None:
    p.add_argument("--donnees", default=None, help="dossier des données (défaut SFAR_DONNEES, sinon ./donnees-v3.1, sinon ./donnees)")


def _client(a):
    from sfar_arbre.llm import ClientLLM

    return ClientLLM(
        fournisseur=a.fournisseur,
        projet=a.projet,
        base_url=a.url,
        modele=a.modele,
        api_key=a.cle_api,
        temperature=a.temperature,
        max_tokens=a.max_tokens,
        timeout=a.timeout,
        format_json=a.format_json,
        raisonnement=a.raisonnement,
        max_tokens_raisonnement=a.max_tokens_raisonnement,
        temperature_raisonnement=a.temperature_raisonnement,
        budget_reflexion=a.budget_reflexion,
    )


def _pipeline(a, llm):
    from sfar_arbre.pipeline import Pipeline, charger_arbre

    d = dossier_donnees(a.donnees)
    from sfar_arbre.arbre import construire

    construire(d)  # toujours à jour avec arbre_auto.json + corrections.json
    source = None if a.sans_r1 else referentiel(d)  # PDF (V2.0) ou export texte (V3.x) : R1.x du Champ 1
    return Pipeline(charger_arbre(d / "arbre_sfar.json"), llm, source, k=a.k, plan=a.plan)


def cmd_verifier(a) -> int:
    from sfar_arbre.llm import ErreurLLM

    try:
        llm = _client(a)
        print("LLM :", llm.description)
        try:
            print("Modèles :", ", ".join(llm.modeles()) or "(aucun)")
        except (OSError, ValueError) as e:
            print(f"(liste des modèles indisponible : {e})")
        # même forme de schéma que le pipeline (enum avec null, motif regex) : les replis éventuels sont visibles
        from sfar_arbre.pipeline import texte_court

        schema = {
            "type": "object",
            "properties": {"ok": {"type": "boolean"}, "zone": {"enum": ["P1", "E1", None]}, "mot": texte_court(40)},
            "required": ["ok", "zone", "mot"],
        }
        consigne = 'Réponds {"ok": true, "zone": "P1", "mot": "bonjour"}'
        print("Test JSON :", llm.json([{"role": "user", "content": consigne}], schema, "test"))
    except (ErreurLLM, OSError, ValueError) as e:
        print(f"Échec : {e}", file=sys.stderr)
        return 1
    if llm.retraits:
        print("Paramètres refusés par le modèle, retirés automatiquement :", ", ".join(sorted(llm.retraits)))
    print("LLM opérationnel.")
    return 0


def cmd_demander(a) -> int:
    llm = _client(a)
    pipe = _pipeline(a, llm)
    options = None
    if a.option:
        options = {chr(65 + i): o for i, o in enumerate(a.option)}
    r = pipe.repondre(a.question, options)
    if a.trace:
        print(json.dumps(r.trace, ensure_ascii=False, indent=2))
        print()
    print(r.texte)
    return 0


def cmd_bench(a) -> int:
    from sfar_arbre.bench import charger_questions, ecrire_synthese, executer

    d = dossier_donnees(a.donnees)
    llm = _client(a)
    pipe = _pipeline(a, llm)
    qs = charger_questions(Path(a.questions) if a.questions else fichier_benchmark(d), a.ids.split(",") if a.ids else None, a.type, a.limite)
    sortie = Path(a.sortie or f"resultats/{time.strftime('%Y%m%d-%H%M%S')}")
    print(f"{len(qs)} questions -> {sortie}/  (LLM {llm.description}, {a.paralleles} en parallèle, raisonnement : {llm.raisonnement})")
    lignes = executer(pipe, qs, sortie, a.paralleles, reprendre=not a.recommencer)
    res = ecrire_synthese(lignes, sortie, llm, a.paralleles, {"plan": a.plan, "k": a.k, "sans_r1": a.sans_r1})
    o, s = res["officiel"], res["strict"]
    print()
    print(f"Officiel : {o['global']['corrects']}/{o['global']['total']} = {100 * (o['global']['taux'] or 0):.1f} %"
          f"  (ouvertes {o['ouvertes']['corrects']}/{o['ouvertes']['total']}, QCM {o['qcm']['corrects']}/{o['qcm']['total']})")
    print(f"Strict   : {s['global']['corrects']}/{s['global']['total']} = {100 * (s['global']['taux'] or 0):.1f} %")
    la = res.get("latence") or {}
    if la.get("total"):
        print(f"Temps    : médiane {la['mediane_s']} s, p95 {la['p95_s']} s, ≤ 30 s {la['sous_seuil']}/{la['total']}, "
              f"réflexion {la['avec_reflexion']} (coupées {la['coupures']})")
    print(f"Rapport  : {sortie / 'rapport.md'}")
    return 0


def cmd_revue(a) -> int:
    from sfar_arbre.revue.serveur import lancer

    options_llm = {
        "fournisseur": a.fournisseur,
        "projet": a.projet,
        "base_url": a.url,
        "modele": a.modele,
        "api_key": a.cle_api,
        "temperature": a.temperature,
        "max_tokens": a.max_tokens,
        "max_tokens_raisonnement": a.max_tokens_raisonnement,
        "temperature_raisonnement": a.temperature_raisonnement,
        "budget_reflexion": a.budget_reflexion,
        "timeout": a.timeout,
        "format_json": a.format_json,
        "raisonnement": a.raisonnement,
        "k": a.k,
        "sans_r1": a.sans_r1,
        "plan": a.plan,
    }
    lancer(dossier_donnees(a.donnees), a.hote, a.port, a.resultats, options_llm)
    return 0


def cmd_fusionner(a) -> int:
    from sfar_arbre.arbre import construire

    d = dossier_donnees(a.donnees)
    arbre = construire(d)
    n = sum(len(s["actes"]) for p in arbre["parties"] for t in p["tableaux"] for s in t["sections"])
    print(f"{d / 'arbre_sfar.json'} : {n} actes")
    return 0


def cmd_extraire(a) -> int:
    from sfar_arbre.extraction import main as extraire

    d = Path(a.donnees or os.environ.get("SFAR_DONNEES") or "donnees").resolve()
    pdf = Path(a.pdf) if a.pdf else d / NOM_PDF
    extraire([str(pdf), str(d / "arbre_auto.json")])
    print("Pensez à lancer `sfar-arbre fusionner` pour réappliquer corrections.json.")
    return 0


def cmd_extraire_texte(a) -> int:
    import shutil

    from sfar_arbre.extraction_texte import main as extraire

    d = Path(a.donnees or os.environ.get("SFAR_DONNEES") or "donnees-v3.1").resolve()
    d.mkdir(parents=True, exist_ok=True)
    src = Path(a.texte).resolve()
    if src.parent != d:
        shutil.copy(src, d / src.name)  # le texte source reste à côté de l'arbre (affichage des sources)
    extraire([str(d / src.name), str(d / "arbre_auto.json")])
    print("Pensez à lancer `sfar-arbre fusionner` pour réappliquer corrections.json.")
    return 0


def cmd_importer_benchmark(a) -> int:
    from sfar_arbre.benchmark_enrichi import convertir

    d = Path(a.donnees or os.environ.get("SFAR_DONNEES") or "donnees-v3.1").resolve()
    r = convertir(Path(a.fichier), d)
    print(f"{d / 'benchmark.json'} : {r['questions']} questions, {r['notables']} notées, {r['precision']} « demander une précision »")
    print(f"{d / 'verite.json'} : {r['verite_proposee']} sources de vérité proposées (à valider dans l'onglet Résultats)")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="sfar-arbre", description="Arbre de décision SFAR antibioprophylaxie + LLM (LibreDataHub ou local)")
    sp = p.add_subparsers(dest="cmd", required=True)

    s = sp.add_parser("verifier-llm", help="vérifie que le LLM répond (et sait produire du JSON) ; liste les modèles du projet")
    _options_llm(s)
    s.set_defaults(f=cmd_verifier)

    s = sp.add_parser("demander", help="pose une question au pipeline")
    s.add_argument("question")
    s.add_argument("--option", action="append", help="option de QCM (répéter : A, B, C, D dans l'ordre)")
    s.add_argument("--trace", action="store_true", help="affiche formalisation, candidats et décision")
    _options_llm(s)
    _donnees(s)
    s.set_defaults(f=cmd_demander)

    s = sp.add_parser("bench", help="lance le benchmark (reprend automatiquement)")
    s.add_argument("--paralleles", type=int, default=1, help="questions traitées en parallèle (LDH : rester sous le quota du projet ; local : aligner sur llama-server -np)")
    s.add_argument("--sortie", help="dossier de résultats (défaut resultats/<date>) ; réutiliser pour reprendre")
    s.add_argument("--recommencer", action="store_true", help="ignore les réponses déjà présentes dans --sortie")
    s.add_argument("--ids", help="sous-ensemble, ex. Q01,Q15,Q139")
    s.add_argument("--type", choices=["open", "mcq"])
    s.add_argument("--limite", type=int)
    s.add_argument("--questions", help="autre fichier de questions (défaut : benchmark.json du dossier de données, V3.1 ou V2.0)")
    _options_llm(s)
    _donnees(s)
    s.set_defaults(f=cmd_bench)

    s = sp.add_parser("revue", help="interface web : arbre, résultats de bench, inférence")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--hote", default="127.0.0.1")
    s.add_argument("--resultats", default="resultats", help="dossier des benchmarks (défaut ./resultats)")
    _options_llm(s)
    _donnees(s)
    s.set_defaults(f=cmd_revue)

    s = sp.add_parser("fusionner", help="reconstruit arbre_sfar.json (arbre_auto + corrections)")
    _donnees(s)
    s.set_defaults(f=cmd_fusionner)

    s = sp.add_parser("extraire", help="(optionnel) ré-extrait arbre_auto.json depuis le PDF")
    s.add_argument("--pdf")
    _donnees(s)
    s.set_defaults(f=cmd_extraire)

    s = sp.add_parser("extraire-texte", help="construit arbre_auto.json depuis un export texte du référentiel (V3.x)")
    s.add_argument("texte", help="fichier .txt (copie du PDF, Champs 2 adultes et 3 pédiatrie)")
    _donnees(s)
    s.set_defaults(f=cmd_extraire_texte)

    s = sp.add_parser("importer-benchmark", help="convertit le benchmark enrichi (JSONL, réponses et citations V3.1) en benchmark.json + verite.json")
    s.add_argument("fichier", help="questions enrichies .jsonl (ex. donnees-v3.1/benchmark_enrichi.jsonl)")
    _donnees(s)
    s.set_defaults(f=cmd_importer_benchmark)

    a = p.parse_args(argv)
    return a.f(a) or 0


if __name__ == "__main__":
    raise SystemExit(main())
