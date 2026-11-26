"""Tests sans vrai LLM : un faux serveur compatible OpenAI répond aux deux étapes."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from sfar_arbre.bench import charger_questions, ecrire_synthese, executer, noter
from sfar_arbre.llm import ClientLLM, extraire_json
from sfar_arbre.pipeline import Pipeline, charger_arbre

DONNEES = Path(__file__).resolve().parents[1] / "donnees"


class FauxServeur(BaseHTTPRequestHandler):
    """Formalisation : recopie la question ; décision : 1er candidat.

    Avec réflexion (enable_thinking) la réponse est envoyée en streaming SSE ; si la
    question contient BOUCLE, la réflexion ne s'arrête jamais (test du budget de temps).
    """

    def _json(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):  # noqa: N802
        corps = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = corps["messages"][1]["content"]
        dernier = corps["messages"][-1]["content"]
        reflechit = corps["chat_template_kwargs"]["enable_thinking"]
        assert reflechit == ("response_format" not in corps)
        assert reflechit == bool(corps.get("stream"))
        if "Transforme la question" in prompt:
            q = prompt.split("Question :\n", 1)[1].split("\n", 1)[0]
            if not reflechit:
                zones = corps["response_format"]["json_schema"]["schema"]["properties"]["requetes"]["items"]["properties"]["zone"]["enum"]
                assert "P7.T1" in zones and None in zones
            sortie = {"requetes": [{"option": None, "zone": None, "acte": q}], "allergie": False, "contexte": ""}
        else:
            assert "[C1]" in prompt
            canon = prompt.split("[C1]", 1)[1].split("réponse : ", 1)[1].split("\n", 1)[0]
            rep = "B" if "Options :" in prompt else canon
            sortie = {"lignes": ["C1"], "justification": "conclusion" if "Conclus MAINTENANT" in dernier else "test", "reponse": rep}
        texte = "```json\n" + json.dumps(sortie, ensure_ascii=False) + "\n```"
        if not reflechit:
            self._json({"choices": [{"message": {"content": texte}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}})
            return
        assert corps["temperature"] == 0.6 and corps["top_k"] == 20
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def ev(delta, fin=None):
            self.wfile.write(("data: " + json.dumps({"choices": [{"delta": delta, "finish_reason": fin}]}) + "\n\n").encode())
            self.wfile.flush()

        try:
            if "BOUCLE" in prompt:
                for _ in range(400):
                    ev({"reasoning_content": "hmm "})
                    time.sleep(0.01)
            else:
                ev({"reasoning_content": "je "})
                ev({"reasoning_content": "réfléchis"})
                ev({"content": texte}, "stop")
                self.wfile.write(b"data: [DONE]\n\n")
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *a):
        pass


@pytest.fixture(scope="module")
def pipeline():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FauxServeur)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    llm = ClientLLM(f"http://127.0.0.1:{srv.server_port}/v1", essais=1)
    yield Pipeline(charger_arbre(DONNEES / "arbre_sfar.json"), llm, None)
    srv.shutdown()


def test_extraire_json():
    assert extraire_json('<think>{"x":1}</think> bla {"a": {"b": 2}} fin') == {"a": {"b": 2}}


def test_noter():
    assert noter({"type": "open", "réponse": "Céfazoline"}, "Céfazoline.")["strict"]
    assert noter({"type": "open", "réponse": "Céfazoline + Gentamicine"}, "céfazoline et gentamicine")["officiel"]
    assert not noter({"type": "open", "réponse": "Céfazoline + Gentamicine"}, "céfazoline")["officiel"]
    assert noter({"type": "mcq", "réponse": "B"}, "B")["officiel"]


def test_question_pth(pipeline):
    r = pipeline.repondre("Quelle est la recommandation d'antibioprophylaxie pour une prothèse totale de hanche ?")
    assert r.sources and "p." in r.sources[0]
    assert r.trace["candidats"][0]


def test_bench_reprise(pipeline, tmp_path):
    qs = charger_questions(DONNEES / "benchmark.json", limite=6)
    lignes = executer(pipeline, qs, tmp_path, paralleles=3, afficher=lambda *_: None)
    assert len(lignes) == 6 and not any(d["erreur"] for d in lignes)
    lignes2 = executer(pipeline, qs, tmp_path, afficher=lambda *_: None)
    assert [d["id"] for d in lignes2] == [d["id"] for d in lignes]
    res = ecrire_synthese(lignes2, tmp_path, pipeline.llm)
    assert res["officiel"]["global"]["total"] == 6
    assert (tmp_path / "rapport.md").exists()


def test_raisonnement_decision(pipeline):
    pipeline.llm.raisonnement = "decision"
    try:
        r = pipeline.repondre("Quelle est la recommandation d'antibioprophylaxie pour une craniotomie ?")
    finally:
        pipeline.llm.raisonnement = "non"
    assert r.reponse == "Céfazoline"
    assert r.trace["decision_reflexion"].startswith("je réfléchis")
    assert "formalisation_reflexion" not in r.trace


def test_renvois_resolus():
    arbre = charger_arbre(DONNEES / "arbre_auto.json")
    actes = [a for p in arbre["parties"] for t in p["tableaux"] for s in t["sections"] for a in s["actes"]]
    renvois = [(a, k) for a in actes for k in a.get("renvois", [])]
    assert len(renvois) > 90
    assert all(k in a.get("renvois_notes", {}) for a, k in renvois)


def test_budget_de_reflexion(pipeline):
    pipeline.llm.raisonnement = "decision"
    pipeline.llm.budget_reflexion = 0.3
    try:
        t0 = time.monotonic()
        r = pipeline.repondre("BOUCLE : quelle antibioprophylaxie pour une craniotomie ?")
        duree = time.monotonic() - t0
    finally:
        pipeline.llm.raisonnement = "non"
        pipeline.llm.budget_reflexion = 20.0
    assert duree < 2.5  # la réflexion infinie (4 s) a été coupée
    assert r.reponse == "Céfazoline"
    m = r.trace["mesures"]["decision"]
    assert m["coupure"] == "temps" and m["reflexion"]
    assert r.trace["decision"]["justification"] == "conclusion"  # conclusion forcée
    assert r.trace["decision_reflexion"].startswith("hmm")


def test_auto_declenche_sur_qcm(pipeline):
    pipeline.llm.raisonnement = "auto"
    try:
        simple = pipeline.repondre("Quelle est la recommandation d'antibioprophylaxie pour une craniotomie ?")
        qcm = pipeline.repondre("Quelle molécule pour une craniotomie ?", {"A": "Céfazoline", "B": "Vancomycine"})
    finally:
        pipeline.llm.raisonnement = "non"
    assert "QCM" in qcm.trace["mesures"]["signes_incertitude"]
    assert qcm.trace["mesures"]["decision"]["reflexion"]
    assert not simple.trace["mesures"]["decision"]["reflexion"] or simple.trace["mesures"]["signes_incertitude"]


def test_recalage_typographique(pipeline):
    assert pipeline.recaler("Pas d’antibioprophylaxie.", []) == "Pas d'antibioprophylaxie"
    assert pipeline.recaler("hors périmètre", []) == "Hors périmètre"
    assert pipeline.recaler("Céfazoline puis rien", []) == "Céfazoline puis rien"


def test_question_brute_ajoutee(pipeline):
    cands = pipeline.rechercher([{"option": None, "zone": "P5.T1", "acte": "Chirurgie de la tête et du cou"}], "thyroïdectomie totale")
    assert any("Thyroïdectomie" in c.acte["libelle"] for c in cands[0])


# --- fournisseur ldh : ldh_llm simulé, client openai sur le faux serveur -------------------------


@pytest.fixture()
def faux_ldh(monkeypatch):
    openai = pytest.importorskip("openai")
    import sys
    import types

    srv = ThreadingHTTPServer(("127.0.0.1", 0), FauxServeur)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    appels = []
    m = types.ModuleType("ldh_llm")
    m.projects = lambda: ["rag_sfar", "autre"]
    m.models = lambda projet: ["bge-m3", "qwen3:8b", "mistral-small"]

    def client(projet):
        appels.append(projet)
        return openai.OpenAI(base_url=f"http://127.0.0.1:{srv.server_port}/v1", api_key="cle-" + projet)

    m.client = client
    monkeypatch.setitem(sys.modules, "ldh_llm", m)
    monkeypatch.delenv("LDH_LLM_PROJECT", raising=False)
    yield appels
    srv.shutdown()


def test_ldh_defauts(faux_ldh, monkeypatch):
    llm = ClientLLM(fournisseur="ldh", essais=1)
    assert (llm.projet, llm.modele) == ("rag_sfar", "qwen3:8b")  # premier projet, premier modèle de chat
    monkeypatch.setenv("LDH_LLM_PROJECT", "autre")
    assert ClientLLM(fournisseur="ldh", modele="mistral-small").projet == "autre"
    assert faux_ldh == ["rag_sfar", "autre"]
    assert llm.modeles() == ["bge-m3", "qwen3:8b", "mistral-small"]


def test_ldh_pipeline_et_reflexion(faux_ldh):
    llm = ClientLLM(fournisseur="ldh", projet="rag_sfar", essais=1)
    pipe = Pipeline(charger_arbre(DONNEES / "arbre_sfar.json"), llm, None)
    r = pipe.repondre("Quelle est la recommandation d'antibioprophylaxie pour une craniotomie ?")
    assert r.reponse == "Céfazoline"
    llm.raisonnement, llm.budget_reflexion = "decision", 0.3
    t0 = time.monotonic()
    r = pipe.repondre("BOUCLE : quelle antibioprophylaxie pour une craniotomie ?")
    assert time.monotonic() - t0 < 2.5
    assert r.trace["mesures"]["decision"]["coupure"] == "temps"
    assert r.reponse == "Céfazoline"
    assert llm.compteurs["appels"] >= 4


class ServeurStrict(BaseHTTPRequestHandler):
    """Passerelle qui refuse chat_template_kwargs/top_k et json_schema (comme certains modèles cloud)."""

    recus: list = []

    def do_POST(self):  # noqa: N802
        corps = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        ServeurStrict.recus.append(corps)
        if "chat_template_kwargs" in corps:
            code, obj = 400, {"error": {"message": "Unrecognized request argument supplied: chat_template_kwargs"}}
        elif corps.get("response_format", {}).get("type") == "json_schema":
            code, obj = 400, {"error": {"message": "Invalid schema for response_format 'sortie'"}}
        else:
            code, obj = 200, {"choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}], "usage": {}}
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.mark.parametrize("fournisseur", ["http", "ldh"])
def test_parametres_refuses_retires(fournisseur, monkeypatch):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), ServeurStrict)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}/v1"
    try:
        if fournisseur == "ldh":
            openai = pytest.importorskip("openai")
            import sys
            import types

            m = types.ModuleType("ldh_llm")
            m.projects, m.models = (lambda: ["p"]), (lambda p: ["gpt-x"])
            m.client = lambda p: openai.OpenAI(base_url=url, api_key="k")
            monkeypatch.setitem(sys.modules, "ldh_llm", m)
            llm = ClientLLM(fournisseur="ldh", essais=1)
        else:
            llm = ClientLLM(url, essais=1)
        ServeurStrict.recus.clear()
        schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
        assert llm.json([{"role": "user", "content": "x"}], schema)["ok"] is True
        assert llm.retraits == {"etendus", "json_schema"}
        assert len(ServeurStrict.recus) == 3
        ServeurStrict.recus.clear()
        llm.json([{"role": "user", "content": "x"}], schema)  # retraits mémorisés : un seul appel
        assert len(ServeurStrict.recus) == 1 and ServeurStrict.recus[0]["response_format"] == {"type": "json_object"}
    finally:
        srv.shutdown()


# --- référentiel V3.1 (export texte, Champs 2 adultes et 3 pédiatrie) ----------------------------

V31 = Path(__file__).resolve().parents[1] / "donnees-v3.1"


def test_v31_par_defaut_et_benchmark(monkeypatch):
    from sfar_arbre.chemins import dossier_donnees, fichier_benchmark, referentiel

    monkeypatch.delenv("SFAR_DONNEES", raising=False)
    monkeypatch.chdir(V31.parent)
    d = dossier_donnees()
    assert d == V31
    assert referentiel(d).name == "RFE-antibioprophylaxie-V3.1.txt"
    assert fichier_benchmark(d) == V31 / "benchmark.json"  # benchmark V3.1 (réponses et citations revues)
    assert referentiel(DONNEES).suffix == ".pdf"


def test_v31_pipeline(pipeline):
    from sfar_arbre.chemins import referentiel
    from sfar_arbre.pipeline import IndexChamp1, structure_arbre

    arbre = charger_arbre(V31 / "arbre_sfar.json")
    structure, zones = structure_arbre(arbre)
    assert "E9" in zones and "[nouveau-né]" in structure and "[adulte]" in structure
    assert [i for i, _ in IndexChamp1(referentiel(V31)).blocs][:2] == ["R1.1", "R1.2"]
    pipe = Pipeline(arbre, pipeline.llm, referentiel(V31))
    assert pipe.referentiel == "RFE SFAR V3.1" and "parties E" in pipe.consigne_population
    r = pipe.repondre("Quelle est la recommandation d'antibioprophylaxie pour une craniotomie ?")
    assert r.reponse == "Céfazoline"
    assert r.sources[0].startswith("RFE SFAR V3.1, P1 ") and "(ligne " in r.sources[0]


def test_v31_extrait_texte():
    from sfar_arbre.revue.serveur import lire_texte

    r = lire_texte(V31, {"debut": ["1552"], "fin": ["1560"], "contexte": ["2"]})
    assert r["debut"] == 1550 and r["fin"] == 1562
    assert any("Craniotomie" in t for _, t in r["lignes"])
    assert lire_texte(DONNEES, {"debut": ["1"]})["erreur"]


class ServeurVllm(BaseHTTPRequestHandler):
    """vLLM derrière LiteLLM : HTTP 500 opaque quand la grammaire (motifs regex) ne compile pas."""

    recus: list = []

    def do_POST(self):  # noqa: N802
        corps = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        ServeurVllm.recus.append(corps)
        if '"pattern"' in json.dumps(corps.get("response_format", {})):
            code, obj = 500, {"error": {"message": "litellm.InternalServerError: Hosted_vllmException - Internal server error"}}
        else:
            code, obj = 200, {"choices": [{"message": {"content": '{"ok": true, "mot": "x"}'}, "finish_reason": "stop"}], "usage": {}}
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.mark.parametrize("fournisseur", ["http", "ldh"])
def test_erreur_500_grammaire(fournisseur, monkeypatch):
    from sfar_arbre.pipeline import texte_court

    srv = ThreadingHTTPServer(("127.0.0.1", 0), ServeurVllm)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}/v1"
    try:
        if fournisseur == "ldh":
            openai = pytest.importorskip("openai")
            import sys
            import types

            m = types.ModuleType("ldh_llm")
            m.projects, m.models = (lambda: ["p"]), (lambda p: ["qwen"])
            m.client = lambda p: openai.OpenAI(base_url=url, api_key="k")
            monkeypatch.setitem(sys.modules, "ldh_llm", m)
            llm = ClientLLM(fournisseur="ldh", essais=1)
        else:
            llm = ClientLLM(url, essais=1)
        schema = {"type": "object", "properties": {"ok": {"type": "boolean"}, "mot": texte_court(20)}, "required": ["ok", "mot"]}
        assert llm.json([{"role": "user", "content": "x"}], schema)["ok"] is True
        assert llm.retraits == {"pattern"}  # seul le motif regex est retiré
        dernier = ServeurVllm.recus[-1]
        assert dernier["chat_template_kwargs"] == {"enable_thinking": False}  # la réflexion reste coupée
        assert dernier["response_format"]["type"] == "json_schema"
    finally:
        srv.shutdown()


def test_benchmark_v31():
    from sfar_arbre.benchmark_enrichi import lire_jsonl, question

    qs = json.loads((V31 / "benchmark.json").read_text(encoding="utf-8"))["questions"]
    assert len(qs) == 171 and len({q["id"] for q in qs}) == 171
    notees = charger_questions(V31 / "benchmark.json")
    assert len(notees) == 160 and all(q["réponse"] for q in notees)
    assert sum(1 for q in qs if q["comportement"] == "precision") == 11
    par_id = {q["id"]: q for q in qs}
    assert par_id["Q01"]["réponse"] == "Céfazoline" and par_id["Q01"]["sources"][0]["page"] == 73
    assert par_id["Q158"]["réponse"] == "A" and par_id["Q158"]["choices"]  # réponse QCM changée en V3.1
    assert par_id["Q20"]["réponse"] == "Céfazoline"  # DVE néonatale
    assert all(q["sources"] for q in notees)
    # le fichier converti correspond au JSONL enrichi versionné
    xs = lire_jsonl(V31 / "benchmark_enrichi.jsonl")
    assert [question(x) for x in xs] == qs
    v = json.loads((V31 / "verite.json").read_text(encoding="utf-8"))["questions"]
    arbre = json.loads((V31 / "arbre_sfar.json").read_text(encoding="utf-8"))
    ids = {a["id"] for p in arbre["parties"] for t in p["tableaux"] for s in t["sections"] for a in s["actes"]}
    assert len(v) >= 150 and all(i in ids for e in v.values() for i in e["actes"])


class ServeurQuota(BaseHTTPRequestHandler):
    """Répond 429 (quota LiteLLM) aux deux premiers appels, puis normalement."""

    n = 0

    def do_POST(self):  # noqa: N802
        self.rfile.read(int(self.headers["Content-Length"]))
        ServeurQuota.n += 1
        if ServeurQuota.n <= 2:
            code, obj = 429, {"error": {"message": "Rate limit exceeded for model_per_team. Limit type: tokens. Limit resets at: 2000-01-01 00:00:00 UTC"}}
        else:
            code, obj = 200, {"choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}], "usage": {}}
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


def test_attente_quota():
    from sfar_arbre.llm import attente_quota

    msg = "Rate limit exceeded ... Limit resets at: 2026-11-26 16:41:04 UTC"
    import datetime as dt

    t = dt.datetime(2026, 11, 26, 16, 40, 34, tzinfo=dt.timezone.utc).timestamp()
    assert attente_quota(msg, maintenant=t) == 32  # 30 s + 2 s de marge
    assert attente_quota(msg, maintenant=t + 3600) == 3  # déjà passé : minimum
    assert attente_quota("autre", "7") == 7
    assert attente_quota("autre") == 30


def test_ldh_429_attend_le_quota(monkeypatch):
    openai = pytest.importorskip("openai")
    import sys
    import types

    from sfar_arbre import llm as module_llm

    srv = ThreadingHTTPServer(("127.0.0.1", 0), ServeurQuota)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    attentes = []
    monkeypatch.setattr(module_llm.time, "sleep", lambda s: attentes.append(s))
    try:
        m = types.ModuleType("ldh_llm")
        m.projects, m.models = (lambda: ["p"]), (lambda p: ["qwen"])
        # max_retries=0 : seules les attentes de sfar-arbre sont testées
        m.client = lambda p: openai.OpenAI(base_url=f"http://127.0.0.1:{srv.server_port}/v1", api_key="k", max_retries=0)
        monkeypatch.setitem(sys.modules, "ldh_llm", m)
        llm = ClientLLM(fournisseur="ldh", essais=1)
        assert llm.json([{"role": "user", "content": "x"}], {"type": "object", "properties": {"ok": {"type": "boolean"}}})["ok"] is True
        assert attentes == [3.0, 3.0]
    finally:
        srv.shutdown()


def test_plans_de_formalisation():
    from sfar_arbre.pipeline import structure_arbre

    arbre = charger_arbre(V31 / "arbre_sfar.json")
    tailles = {}
    for plan in ("sections", "tableaux", "parties"):
        texte, zones = structure_arbre(arbre, plan)
        tailles[plan] = len(texte)
        assert "E9" in zones and "[nouveau-né]" in texte and "Antibioprophylaxie en" not in texte
        assert ("P7.T1.S1" in zones) == (plan == "sections") and ("P7.T1" in zones) == (plan != "parties")
        assert all(z in zones for z in __import__("re").findall(r"\b[PE]\d+(?:\.T\d+)?(?:\.S\d+)?\b", texte))
    assert tailles["parties"] < tailles["tableaux"] < tailles["sections"] / 2
