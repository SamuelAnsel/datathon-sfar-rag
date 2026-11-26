"""Serveur local (stdlib) de l'interface de revue humaine de l'arbre SFAR.

Usage ::

    sfar-arbre revue                 # http://127.0.0.1:8765
    sfar-arbre revue --port 9000

Routes :

- ``GET /``                  interface (``index.html``)
- ``GET /api/arbre``         arbre fusionné (extraction + corrections)
- ``GET /api/page/<n>.png``  rendu de la page ``n`` du PDF (pypdfium2, mis en cache)
- ``POST /api/acte/<id>``    enregistre une revue ``{statut, modifs, commentaire, auteur}``
  dans ``corrections.json`` puis reconstruit ``arbre_sfar.json``
- ``GET /resultats.html``    revue des résultats de benchmark (prédiction vs vérité dans le PDF)
- ``GET /inference.html``    poser une question au pipeline
- ``GET /api/pdf``           le PDF source (``/api/pdf#page=N`` l'ouvre à la page N), 404 en V3.x
- ``GET /api/texte?debut=a&fin=b``  lignes ``a`` à ``b`` de l'export texte (V3.x, sans PDF)
- ``GET /api/runs``          benchmarks présents dans le dossier de résultats
- ``GET /api/run/<nom>``     réponses d'un benchmark (+ options des QCM)
- ``GET /api/verite``        source de vérité par question (``verite.json``)
- ``POST /api/verite/<qid>`` enregistre ``{actes, statut, commentaire}``
- ``GET /api/llm``           configuration du LLM utilisé par l'onglet Inférence
- ``POST /api/demander``     ``{question, options}`` -> réponse, sources, trace

Les fichiers HTML/JS sont relus à chaque requête : on peut les modifier sans
relancer le serveur. Le code Python (pipeline, prompts) est rechargé à chaque
question de l'onglet Inférence.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from sfar_arbre.arbre import CHAMPS_EDITABLES, charger, construire, ecrire

ICI = Path(__file__).parent
from sfar_arbre.chemins import dossier_donnees, fichier_benchmark, pdf_source, referentiel  # noqa: E402

VERROU = threading.Lock()
STATIQUES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/resultats.html": ("resultats.html", "text/html; charset=utf-8"),
    "/inference.html": ("inference.html", "text/html; charset=utf-8"),
    "/commun.js": ("commun.js", "text/javascript; charset=utf-8"),
    "/commun.css": ("commun.css", "text/css; charset=utf-8"),
}
NOM_RUN = re.compile(r"[\w.\-]+")


def lister_runs(dossier: Path) -> list[dict]:
    runs = []
    if not dossier.is_dir():
        return runs
    for d in sorted(dossier.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if (d / "reponses.jsonl").exists():
            res = charger(d / "resume.json", {})
            runs.append({"nom": d.name, "date": d.stat().st_mtime, "resume": res})
    return runs


def lire_run(dossier: Path, nom: str, questions: dict) -> dict:
    if not NOM_RUN.fullmatch(nom) or not (dossier / nom / "reponses.jsonl").exists():
        raise FileNotFoundError(nom)
    lignes = []
    for l in (dossier / nom / "reponses.jsonl").read_text(encoding="utf-8").splitlines():  # noqa: E741
        if l.strip():
            d = json.loads(l)
            q = questions.get(d["id"], {})
            d.setdefault("options", q.get("choices"))
            if q.get("reference"):
                d.setdefault("reference", q["reference"])
                d["citations"] = q.get("sources") or []
                d.setdefault("evolution", q.get("evolution"))
            lignes.append(d)
    ordre = {k: i for i, k in enumerate(questions)}
    lignes.sort(key=lambda d: ordre.get(d["id"], 1e9))
    return {"nom": nom, "lignes": lignes, "resume": charger(dossier / nom / "resume.json", {})}


def enregistrer_verite(dossier: Path, qid: str, corps: dict) -> dict:
    if not re.fullmatch(r"[\w\-]+", qid):
        raise ValueError("identifiant invalide")
    statut = corps.get("statut") or "validé"
    if statut not in ("proposé", "validé"):
        raise ValueError(f"statut invalide : {statut!r}")
    actes = [str(a) for a in corps.get("actes") or []]
    with VERROU:
        v = charger(dossier / "verite.json", {"version": 1, "questions": {}})
        if actes:
            v["questions"][qid] = {
                "actes": actes,
                "statut": statut,
                "origine": corps.get("origine") or "revue",
                "commentaire": corps.get("commentaire") or "",
            }
        else:
            v["questions"].pop(qid, None)
        ecrire(dossier / "verite.json", v)
        return v["questions"].get(qid) or {}


class Inference:
    """Pipeline pour l'onglet Inférence ; modules rechargés à chaque question (hotswap)."""

    def __init__(self, dossier: Path, options_llm: dict | None) -> None:
        self.dossier = dossier
        self.options_llm = options_llm

    def config(self) -> dict:
        if self.options_llm is None:
            return {"actif": False}
        return {"actif": True, **{k: v for k, v in self.options_llm.items() if k not in ("api_key",)}}

    def demander(self, question: str, options: dict | None, raisonnement: str | None = None) -> dict:
        if self.options_llm is None:
            raise ValueError("Inférence désactivée (lancer `sfar-arbre revue` avec les options LLM).")
        import importlib

        import sfar_arbre.llm as m_llm
        import sfar_arbre.pipeline as m_pipeline
        import sfar_arbre.recherche as m_recherche

        for m in (m_llm, m_recherche, m_pipeline):
            importlib.reload(m)
        o = dict(self.options_llm)
        k = o.pop("k", 6)
        sans_r1 = o.pop("sans_r1", False)
        plan = o.pop("plan", "tableaux")
        if raisonnement in ("non", "auto", "decision", "tout"):
            o["raisonnement"] = raisonnement
        llm = m_llm.ClientLLM(**o)
        pdf = None if sans_r1 else referentiel(self.dossier)
        pipe = m_pipeline.Pipeline(m_pipeline.charger_arbre(self.dossier / "arbre_sfar.json"), llm, pdf, k=k, plan=plan)
        r = pipe.repondre(question, options or None)
        return {"reponse": r.reponse, "texte": r.texte, "sources": r.sources, "trace": r.trace, "llm": llm.compteurs}
_cache_pages: dict[int, bytes] = {}
_cache_textes: dict[str, list[str]] = {}


def lire_texte(dossier: Path, q: dict) -> dict:
    """Extrait de l'export texte (référentiel V3.x) : lignes ``debut``…``fin`` (1-indexées), avec contexte."""
    src = referentiel(dossier)
    if not src or src.suffix.lower() != ".txt":
        return {"erreur": "pas d'export texte pour ce référentiel", "lignes": []}
    if str(src) not in _cache_textes:
        _cache_textes[str(src)] = src.read_text(encoding="utf-8", errors="replace").splitlines()
    tout = _cache_textes[str(src)]
    try:
        debut = max(1, int(q.get("debut", ["1"])[0]))
        fin = max(debut, int(q.get("fin", [str(debut)])[0]))
        ctx = min(max(0, int(q.get("contexte", ["6"])[0])), 60)
    except ValueError:
        return {"erreur": "paramètres invalides", "lignes": []}
    de, a = max(1, debut - ctx), min(len(tout), fin + ctx)
    return {"fichier": src.name, "debut": de, "fin": a, "lignes": [[n, tout[n - 1]] for n in range(de, a + 1)]}


_VERROU_PDF = threading.Lock()  # PDFium n'est pas utilisable depuis plusieurs threads à la fois
_documents: dict[str, object] = {}


def rendre_page(numero: int, pdf: Path, echelle: float = 2.0) -> bytes:
    """PNG de la page ``numero`` (1-indexée) du PDF source, mis en cache.

    Le serveur est multi-thread (l'onglet Résultats demande plusieurs pages en même
    temps) : tout accès à PDFium est sérialisé et le document n'est ouvert qu'une fois.
    """
    if numero in _cache_pages:
        return _cache_pages[numero]
    with _VERROU_PDF:
        if numero not in _cache_pages:
            import pypdfium2 as pdfium

            cle = str(pdf)
            if cle not in _documents:
                _documents[cle] = pdfium.PdfDocument(cle)
            doc = _documents[cle]
            image = doc[numero - 1].render(scale=echelle).to_pil()  # type: ignore[index]
            tampon = io.BytesIO()
            image.save(tampon, format="PNG", optimize=True)
            _cache_pages[numero] = tampon.getvalue()
    return _cache_pages[numero]


def enregistrer_revue(dossier: Path, id_acte: str, revue: dict) -> dict:
    """Ajoute ou remplace la revue d'un acte dans ``corrections.json``."""
    statut = revue.get("statut")
    if statut not in ("validé", "corrigé", "rejeté"):
        raise ValueError(f"statut invalide : {statut!r}")
    modifs = {k: v for k, v in (revue.get("modifs") or {}).items() if k in CHAMPS_EDITABLES}
    with VERROU:
        corrections = charger(
            dossier / "corrections.json", {"actes": {}, "ajouts": [], "tableaux": {}}
        )
        precedent = corrections["actes"].get(id_acte, {})
        # une validation après correction conserve les modifications
        fusion = {**precedent.get("modifs", {}), **modifs}
        corrections["actes"][id_acte] = {
            "modifs": fusion,
            "statut": statut,
            "auteur": revue.get("auteur") or "relecteur",
            "date": revue.get("date") or "",
            "commentaire": revue.get("commentaire") or precedent.get("commentaire", ""),
        }
        ecrire(dossier / "corrections.json", corrections)
        return construire(dossier)


class Gestionnaire(BaseHTTPRequestHandler):
    dossier: Path = Path("donnees-v3.1")
    resultats: Path = Path("resultats")
    inference: Inference | None = None

    def _envoyer(self, code: int, corps: bytes, type_: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", type_)
        self.send_header("Content-Length", str(len(corps)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(corps)

    def _json(self, donnees, code: int = 200) -> None:
        self._envoyer(
            code,
            json.dumps(donnees, ensure_ascii=False).encode(),
            "application/json; charset=utf-8",
        )

    def do_GET(self) -> None:  # noqa: N802
        chemin = unquote(self.path.split("?")[0])
        if chemin in STATIQUES:
            nom, type_ = STATIQUES[chemin]
            self._envoyer(200, (ICI / nom).read_bytes(), type_)
        elif chemin == "/api/pdf":
            pdf = pdf_source(self.dossier)
            if pdf:
                self._envoyer(200, pdf.read_bytes(), "application/pdf")
            else:
                self._envoyer(404, "Pas de PDF pour ce référentiel (export texte).".encode(), "text/plain; charset=utf-8")
        elif chemin == "/api/texte":
            self._json(lire_texte(self.dossier, parse_qs(urlsplit(self.path).query)))
        elif chemin == "/api/runs":
            self._json(lister_runs(self.resultats))
        elif m := re.fullmatch(r"/api/run/(.+)", chemin):
            try:
                self._json(lire_run(self.resultats, m.group(1), self._questions()))
            except FileNotFoundError:
                self._json({"erreur": "benchmark introuvable"}, 404)
        elif chemin == "/api/verite":
            self._json(charger(self.dossier / "verite.json", {"version": 1, "questions": {}}))
        elif chemin == "/api/questions":
            self._json(list(self._questions().values()))
        elif chemin == "/api/llm":
            self._json(self.inference.config() if self.inference else {"actif": False})
        elif chemin == "/api/arbre":
            arbre = charger(self.dossier / "arbre_sfar.json") or construire(self.dossier)
            self._json(arbre)
        elif m := re.fullmatch(r"/api/page/(\d+)\.png", chemin):
            try:
                self._envoyer(200, rendre_page(int(m.group(1)), pdf_source(self.dossier)), "image/png")
            except Exception as e:  # noqa: BLE001 — une page illisible ne doit pas casser l'interface
                print(f"Rendu de la page {m.group(1)} impossible : {type(e).__name__}: {e}")
                self._envoyer(500, str(e).encode(), "text/plain; charset=utf-8")
        else:
            self._envoyer(404, b"introuvable", "text/plain")

    def _questions(self) -> dict:
        d = charger(fichier_benchmark(self.dossier), {"questions": []})
        return {q["id"]: q for q in d["questions"]}

    def _corps(self) -> dict:
        longueur = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(longueur) or b"{}")

    def do_POST(self) -> None:  # noqa: N802
        chemin = unquote(self.path.split("?")[0])
        if m := re.fullmatch(r"/api/verite/(.+)", chemin):
            try:
                self._json(enregistrer_verite(self.dossier, m.group(1), self._corps()))
            except (ValueError, json.JSONDecodeError) as e:
                self._json({"erreur": str(e)}, 400)
            return
        if chemin == "/api/demander":
            try:
                c = self._corps()
                q = str(c.get("question") or "").strip()
                if not q:
                    raise ValueError("question vide")
                opts = {k: v for k, v in (c.get("options") or {}).items() if str(v).strip()} or None
                self._json(self.inference.demander(q, opts, c.get("raisonnement")))  # type: ignore[union-attr]
            except Exception as e:  # noqa: BLE001 — on renvoie l'erreur à l'interface
                self._json({"erreur": f"{type(e).__name__}: {e}"}, 500)
            return
        m = re.fullmatch(r"/api/acte/([\w\-]+)", chemin)
        if not m:
            self._envoyer(404, b"introuvable", "text/plain")
            return
        longueur = int(self.headers.get("Content-Length", 0))
        try:
            revue = json.loads(self.rfile.read(longueur) or b"{}")
            self._json(enregistrer_revue(self.dossier, m.group(1), revue))
        except (ValueError, json.JSONDecodeError) as e:
            self._json({"erreur": str(e)}, 400)

    def log_message(self, fmt, *args) -> None:  # silence
        pass


def _decrire(o: dict | None) -> str:
    if not o:
        return "désactivé"
    if o.get("fournisseur") == "ldh":
        return f"LDH {o.get('projet') or 'projet par défaut'} · {o.get('modele') or 'modèle par défaut'}"
    return o.get("base_url", "?")


def lancer(
    dossier: Path,
    hote: str = "127.0.0.1",
    port: int = 8765,
    resultats: Path | str = "resultats",
    options_llm: dict | None = None,
) -> None:
    Gestionnaire.dossier = Path(dossier)
    Gestionnaire.resultats = Path(resultats).resolve()
    Gestionnaire.inference = Inference(Gestionnaire.dossier, options_llm)
    construire(Gestionnaire.dossier)
    print(f"Arbre      : http://{hote}:{port}/")
    print(f"Résultats  : http://{hote}:{port}/resultats.html   (dossier {Gestionnaire.resultats})")
    print(f"Inférence  : http://{hote}:{port}/inference.html   (LLM {_decrire(options_llm)})")
    print("Ctrl+C pour arrêter.")
    ThreadingHTTPServer((hote, port), Gestionnaire).serve_forever()


def main() -> None:
    p = argparse.ArgumentParser(description="Interface de revue de l'arbre SFAR")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--hote", default="127.0.0.1")
    p.add_argument("--donnees", default=None)
    a = p.parse_args()
    lancer(dossier_donnees(a.donnees), a.hote, a.port)


if __name__ == "__main__":
    main()
