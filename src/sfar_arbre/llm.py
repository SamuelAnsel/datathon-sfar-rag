"""Client LLM : passerelle LibreDataHub (``ldh_llm``) ou serveur compatible OpenAI.

Deux fournisseurs :

- ``ldh`` (défaut) : tous les appels passent par le helper ``ldh_llm`` de
  LibreDataHub (``ldh_llm.client(projet)``, un ``openai.OpenAI`` facturé sur le
  projet). Projet : ``projet``, sinon ``LDH_LLM_PROJECT``, sinon le premier de
  ``ldh_llm.projects()``. Modèle : ``modele``, sinon le premier modèle de chat
  de ``ldh_llm.models(projet)``.
- ``http`` : serveur local compatible OpenAI (llama-server, vLLM…), appelé avec
  ``urllib`` (aucune dépendance) ; utilisé hors plateforme et par les tests.

- Sans réflexion : la sortie JSON est contrainte par ``response_format``
  (``json_schema`` par défaut, que llama-server traduit en grammaire).
- Avec réflexion : la réponse est lue en streaming. Si la réflexion dépasse
  ``budget_reflexion`` secondes (ou ``max_tokens_raisonnement``), la connexion
  est coupée et le modèle doit **conclure** à partir de sa réflexion partielle,
  dans un second appel court, sans réflexion et contraint par la grammaire.
"""

from __future__ import annotations

import json
import re
import threading
import time
import os
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field

_VERROU = threading.Lock()
MODES = ("non", "auto", "decision", "tout")
FOURNISSEURS = ("ldh", "http")
# paramètres propres aux serveurs locaux (llama-server, vLLM) : retirés si la passerelle les refuse
_PARAMS_ETENDUS = ("chat_template_kwargs", "top_k")
_MOTS_NON_CHAT = ("embed", "rerank", "whisper", "tts", "bge", "e5-", "minilm")


def modele_de_chat(modeles: list[str]) -> str | None:
    """Premier modèle de la liste qui sait discuter (les modèles d'embedding sont écartés)."""
    for m in modeles:
        if not any(x in m.lower() for x in _MOTS_NON_CHAT):
            return m
    return None


def _ldh():
    try:
        import ldh_llm  # fourni par LibreDataHub (Jupyter, Code-server, Terminal)
    except ImportError as e:
        raise ErreurLLM(
            "Module ldh_llm introuvable : lancer depuis une app LibreDataHub, sans venv "
            "(pip install --user -e .), ou utiliser --fournisseur http hors plateforme."
        ) from e
    return ldh_llm


class ErreurLLM(RuntimeError):
    pass


class ErreurTronquee(ErreurLLM):
    """Réflexion interrompue (temps ou tokens) ; porte la réflexion partielle."""

    def __init__(self, message: str, reflexion: str, tokens: int, duree: float, cause: str) -> None:
        super().__init__(message)
        self.reflexion, self.tokens, self.duree, self.cause = reflexion, tokens, duree, cause


CONSIGNE_CONCLUSION = (
    "Le temps de réflexion est écoulé. Conclus MAINTENANT à partir de ta réflexion ci-dessus, "
    "sans la reprendre : renvoie uniquement l'objet JSON demandé."
)


@dataclass
class ClientLLM:
    base_url: str = "http://127.0.0.1:8080/v1"  # fournisseur http seulement
    modele: str | None = None  # None : premier modèle de chat du projet (ldh) ou "local" (http)
    api_key: str | None = None  # fournisseur http seulement (ldh : clé du projet, gérée par ldh_llm)
    fournisseur: str = "http"
    projet: str | None = None  # projet LDH facturé (défaut : LDH_LLM_PROJECT ou le premier projet)
    temperature: float = 0.0
    max_tokens: int = 1024
    timeout: float = 300.0
    format_json: str = "schema"  # schema | json | libre
    # non : jamais de réflexion ; auto : réflexion à la décision si le pipeline la juge utile ;
    # decision : toujours à la décision ; tout : aux deux étapes
    raisonnement: str = "non"
    max_tokens_raisonnement: int = 8192
    # Les modèles à réflexion bouclent en décodage glouton (température 0) : réglages
    # recommandés pour Qwen3 en mode réflexion (0,6 / top_p 0,95 / top_k 20).
    temperature_raisonnement: float = 0.6
    budget_reflexion: float = 20.0  # secondes de réflexion avant conclusion forcée (0 = illimité)
    essais: int = 3
    # HTTP 429 (quota de tokens de la passerelle LDH) : nombre d'attentes de la remise à zéro
    attentes_quota: int = 20
    compteurs: dict = field(default_factory=lambda: {"appels": 0, "tokens_entree": 0, "tokens_sortie": 0})
    # paramètres refusés par le serveur (HTTP 400), retirés des appels suivants
    retraits: set = field(default_factory=set)

    def __post_init__(self) -> None:
        if self.fournisseur not in FOURNISSEURS:
            raise ValueError(f"fournisseur inconnu : {self.fournisseur!r} (attendu : {', '.join(FOURNISSEURS)})")
        self._client = None
        if self.fournisseur == "http":
            self.modele = self.modele or "local"
            return
        ldh = _ldh()
        if not self.projet:
            self.projet = os.environ.get("LDH_LLM_PROJECT") or next(iter(ldh.projects() or []), None)
        if not self.projet:
            raise ErreurLLM("Aucun projet LDH : préciser --projet ou LDH_LLM_PROJECT.")
        client = ldh.client(self.projet)
        # les relances sont faites ici (essais) ; le timeout s'applique à chaque appel
        self._client = client.with_options(timeout=self.timeout, max_retries=max(self.essais - 1, 0))
        self.base_url = str(client.base_url)
        if not self.modele:
            self.modele = modele_de_chat(list(ldh.models(self.projet) or []))
            if not self.modele:
                raise ErreurLLM(f"Aucun modèle de chat pour le projet LDH {self.projet!r} : préciser --modele.")

    @property
    def description(self) -> str:
        return f"LDH {self.projet} · {self.modele}" if self.fournisseur == "ldh" else f"{self.modele} sur {self.base_url}"

    # --- adaptation aux serveurs qui refusent un paramètre -------------------------------------

    def _appliquer_retraits(self, corps: dict) -> dict:
        corps = dict(corps)
        if "etendus" in self.retraits:
            for k in _PARAMS_ETENDUS:
                corps.pop(k, None)
        if "response_format" in corps:
            if "pattern" in self.retraits and corps["response_format"]["type"] == "json_schema":
                rf = corps["response_format"]
                corps["response_format"] = {**rf, "json_schema": {**rf["json_schema"], "schema": _sans_pattern(rf["json_schema"]["schema"])}}
            if "json_schema" in self.retraits and corps["response_format"]["type"] == "json_schema":
                corps["response_format"] = {"type": "json_object"}
            if "json_object" in self.retraits:
                corps.pop("response_format")
        if "max_tokens" in self.retraits and "max_tokens" in corps:
            corps["max_completion_tokens"] = corps.pop("max_tokens")
        for k in ("temperature", "top_p"):
            if k in self.retraits:
                corps.pop(k, None)
        return corps

    def _adapter(self, corps: dict, message: str, serveur: bool = False) -> bool:
        """Après un HTTP 400 (ou 500 persistant), retient le paramètre à retirer. ``False`` si rien à essayer.

        Sans indice dans le message, ordre de repli après un 400 : paramètres locaux
        (chat_template_kwargs, top_k), motifs regex du schéma, json_schema -> json_object, puis
        aucune contrainte (le JSON est alors extrait du texte). Après un 500 (``serveur``, vLLM
        renvoie « Internal server error » quand la grammaire ne compile pas), la contrainte
        JSON est assouplie d'abord, et chat_template_kwargs (qui coupe la réflexion de Qwen3)
        n'est retiré qu'en dernier recours.
        """
        m = message.lower()
        avant = set(self.retraits)
        rf = (corps.get("response_format") or {}).get("type")
        if any(k in corps for k in _PARAMS_ETENDUS) and any(k in m for k in (*_PARAMS_ETENDUS, "enable_thinking", "extra")):
            self.retraits.add("etendus")
        elif "response_format" in corps and any(k in m for k in ("response_format", "json_schema", "json_object", "schema")):
            self.retraits.add("json_object" if corps["response_format"]["type"] == "json_object" else "json_schema")
        elif "max_tokens" in corps and "max_tokens" in m:
            self.retraits.add("max_tokens")
        elif "temperature" in corps and "temperature" in m:
            self.retraits.add("temperature")
        elif "top_p" in corps and "top_p" in m:
            self.retraits.add("top_p")
        else:
            for etape in (("schema", "etendus", "format") if serveur else ("etendus", "schema", "format")):
                if etape == "etendus" and any(k in corps for k in _PARAMS_ETENDUS):
                    self.retraits.add("etendus")
                elif etape == "schema" and rf == "json_schema" and "pattern" not in self.retraits and _a_pattern(corps["response_format"]["json_schema"]["schema"]):
                    self.retraits.add("pattern")
                elif etape == "schema" and rf == "json_schema":
                    self.retraits.add("json_schema")
                elif etape == "format" and rf == "json_object":
                    self.retraits.add("json_object")
                else:
                    continue
                break
        nouveaux = self.retraits - avant
        if nouveaux:
            print(f"[sfar-arbre] {message[:160]!r} -> nouvel essai sans : {', '.join(sorted(nouveaux))}", file=sys.stderr)
        return bool(nouveaux)

    # --- transports ----------------------------------------------------------------------------

    def _chat(self, corps: dict) -> dict:
        """Appel non streamé ; renvoie la réponse au format JSON OpenAI."""
        while True:
            c = self._appliquer_retraits(corps)
            try:
                return self._post("/chat/completions", c) if self._client is None else self._chat_ldh(c)
            except _ErreurParam as e:
                if not self._adapter(c, str(e), serveur=isinstance(e, _Erreur500)):
                    raise ErreurLLM(str(e)) from None

    def _chat_ldh(self, corps: dict) -> dict:
        import openai

        std, extra = _separer(corps)
        try:
            rep = self._avec_quota(lambda: self._client.chat.completions.create(**std, extra_body=extra or None))
        except openai.BadRequestError as e:
            raise _Erreur400(f"HTTP 400 (passerelle LDH, projet {self.projet}) : {_message(e)}") from e
        except openai.InternalServerError as e:  # après les relances du client openai
            raise _Erreur500(f"HTTP {e.status_code} (passerelle LDH, projet {self.projet}) : {_message(e)}") from e
        except openai.APIStatusError as e:
            raise ErreurLLM(f"HTTP {e.status_code} (passerelle LDH, projet {self.projet}) : {_message(e)}") from e
        except openai.APIError as e:
            raise ErreurLLM(f"Passerelle LDH injoignable (projet {self.projet}) : {e}") from e
        return rep.model_dump()

    def _avec_quota(self, appel):
        """Relance l'appel après un HTTP 429 (quota de tokens par minute de la passerelle LDH),
        en attendant l'heure de remise à zéro indiquée dans le message."""
        import openai

        for i in range(self.attentes_quota + 1):
            try:
                return appel()
            except openai.RateLimitError as e:
                if i == self.attentes_quota:
                    raise
                attente = attente_quota(_message(e), e.response.headers.get("retry-after") if e.response is not None else None)
                print(f"[sfar-arbre] quota LDH atteint (429), attente {attente:.0f} s ({i + 1}/{self.attentes_quota})", file=sys.stderr)
                time.sleep(attente)
        raise AssertionError("inatteignable")

    def _flux_ldh(self, corps: dict):
        import openai

        std, extra = _separer({**corps, "stream": True, "stream_options": {"include_usage": True}})
        try:
            flux = self._avec_quota(lambda: self._client.chat.completions.create(**std, extra_body=extra or None))
        except openai.BadRequestError as e:
            raise _Erreur400(f"HTTP 400 (passerelle LDH, projet {self.projet}) : {_message(e)}") from e
        except openai.InternalServerError as e:  # après les relances du client openai
            raise _Erreur500(f"HTTP {e.status_code} (passerelle LDH, projet {self.projet}) : {_message(e)}") from e
        except openai.APIStatusError as e:
            raise ErreurLLM(f"HTTP {e.status_code} (passerelle LDH, projet {self.projet}) : {_message(e)}") from e
        except openai.APIError as e:
            raise ErreurLLM(f"Passerelle LDH injoignable (projet {self.projet}) : {e}") from e

        def evenements():
            try:
                for morceau in flux:
                    yield morceau.model_dump()
            except openai.APIError as e:
                raise ErreurLLM(f"Flux interrompu (passerelle LDH) : {e}") from e
            finally:
                flux.close()  # fermer la connexion arrête la génération côté serveur

        return evenements()

    def _post(self, chemin: str, corps: dict) -> dict:
        url = self.base_url.rstrip("/") + chemin
        entetes = {"Content-Type": "application/json"}
        if self.api_key:
            entetes["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(url, json.dumps(corps).encode(), entetes, method="POST")
        derniere = None
        for i in range(self.essais):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read().decode())
            except urllib.error.HTTPError as e:
                msg = f"HTTP {e.code} sur {url} : {e.read().decode(errors='replace')[:500]}"
                if e.code == 400:
                    raise _Erreur400(msg) from None
                derniere = (_Erreur500 if e.code >= 500 else ErreurLLM)(msg)
                if e.code < 500 and e.code != 429:
                    break
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                derniere = ErreurLLM(f"Serveur LLM injoignable ({url}) : {e}")
            time.sleep(2 * (i + 1))
        raise derniere  # type: ignore[misc]

    def _compter(self, usage: dict) -> None:
        with _VERROU:
            self.compteurs["appels"] += 1
            self.compteurs["tokens_entree"] += usage.get("prompt_tokens", 0) or 0
            self.compteurs["tokens_sortie"] += usage.get("completion_tokens", 0) or 0

    def _evenements_http(self, corps: dict):
        url = self.base_url.rstrip("/") + "/chat/completions"
        entetes = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        if self.api_key:
            entetes["Authorization"] = f"Bearer {self.api_key}"
        corps = {**corps, "stream": True, "stream_options": {"include_usage": True}}
        req = urllib.request.Request(url, json.dumps(corps).encode(), entetes, method="POST")
        try:
            r = urllib.request.urlopen(req, timeout=self.timeout)
        except urllib.error.HTTPError as e:
            msg = f"HTTP {e.code} sur {url} : {e.read().decode(errors='replace')[:500]}"
            raise (_Erreur400 if e.code == 400 else _Erreur500 if e.code >= 500 else ErreurLLM)(msg) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            raise ErreurLLM(f"Serveur LLM injoignable ({url}) : {e}") from e

        def evenements():
            try:
                with r:  # fermer la connexion arrête la génération côté serveur
                    for brut in r:
                        ligne = brut.decode("utf-8", errors="replace").strip()
                        if not ligne.startswith("data:"):
                            continue
                        donnee = ligne[5:].strip()
                        if donnee == "[DONE]":
                            break
                        yield json.loads(donnee)
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                raise ErreurLLM(f"Flux interrompu ({url}) : {e}") from e

        return evenements()

    def _flux(self, corps: dict, budget: float) -> tuple[str, str, str | None, dict, str | None, float]:
        """Appel en streaming. Renvoie ``(texte, reflexion, finish_reason, usage, coupure, duree)``.

        ``coupure`` vaut ``"temps"`` si la réflexion a été interrompue au bout de ``budget`` s.
        """
        t0 = time.monotonic()
        while True:
            c = self._appliquer_retraits(corps)
            try:
                flux = self._evenements_http(c) if self._client is None else self._flux_ldh(c)
                break
            except _ErreurParam as e:
                if not self._adapter(c, str(e), serveur=isinstance(e, _Erreur500)):
                    raise ErreurLLM(str(e)) from None
        texte, reflexion, fin, usage, coupure, morceaux = "", "", None, {}, None, 0
        try:
            for ev in flux:
                usage = ev.get("usage") or usage
                for ch in ev.get("choices") or []:
                    d = ch.get("delta") or {}
                    # reasoning_content : llama-server, vLLM, DeepSeek ; reasoning : Ollama, OpenRouter
                    reflexion += d.get("reasoning_content") or d.get("reasoning") or ""
                    texte += d.get("content") or ""
                    fin = ch.get("finish_reason") or fin
                    morceaux += 1
                en_reflexion = (not texte.strip() and reflexion) or ("<think>" in texte and "</think>" not in texte)
                if budget and en_reflexion and time.monotonic() - t0 > budget:
                    coupure = "temps"
                    break
        finally:
            flux.close()
        usage.setdefault("completion_tokens", morceaux)
        return texte, reflexion, fin, usage, coupure, time.monotonic() - t0

    def reflechit(self, etape: str | None, auto: bool = False) -> bool:
        r = {True: "tout", False: "non"}.get(self.raisonnement, self.raisonnement)  # type: ignore[call-overload]
        return r == "tout" or (etape == "decision" and (r == "decision" or (r == "auto" and auto)))

    def discuter(
        self,
        messages: list[dict],
        schema: dict | None = None,
        nom: str = "sortie",
        etape: str | None = None,
        sans_reflexion: bool = False,
        auto: bool = False,
    ) -> tuple[str, str]:
        """Renvoie ``(texte, reflexion)``.

        Avec réflexion, aucune contrainte de grammaire n'est envoyée (elle empêcherait
        le bloc de réflexion) : le JSON est demandé par le prompt puis extrait du texte.
        Lève ``ErreurTronquee`` si la réflexion dépasse le budget (temps ou tokens).
        """
        reflechir = self.reflechit(etape, auto) and not sans_reflexion
        max_tokens = self.max_tokens_raisonnement if reflechir else self.max_tokens
        corps: dict = {
            "model": self.modele,
            "messages": messages,
            "temperature": self.temperature_raisonnement if reflechir else self.temperature,
            "max_tokens": max_tokens,
            # Qwen3, GLM, DeepSeek… : active ou coupe le bloc de réflexion (llama-server --jinja, vLLM)
            "chat_template_kwargs": {"enable_thinking": reflechir},
        }
        if reflechir:
            corps.update(top_p=0.95, top_k=20)
        if schema is not None and not reflechir and self.format_json == "schema":
            corps["response_format"] = {"type": "json_schema", "json_schema": {"name": nom, "schema": schema, "strict": True}}
        elif schema is not None and not reflechir and self.format_json == "json":
            corps["response_format"] = {"type": "json_object"}

        if reflechir:
            texte, reflexion, fin, u, coupure, duree = self._flux(corps, self.budget_reflexion)
        else:
            t0 = time.monotonic()
            rep = self._chat(corps)
            duree = time.monotonic() - t0
            u = rep.get("usage") or {}
            coupure = None
            try:
                choix = rep["choices"][0]
                texte = choix["message"].get("content") or ""
                reflexion = choix["message"].get("reasoning_content") or choix["message"].get("reasoning") or ""
                fin = choix.get("finish_reason")
            except (KeyError, IndexError) as e:
                raise ErreurLLM(f"Réponse inattendue : {json.dumps(rep)[:500]}") from e
        self._compter(u)
        # réflexion laissée dans le texte (serveur sans --reasoning-format) : on la sépare
        m = re.search(r"<think>(.*?)(?:</think>|$)", texte, re.S)
        if m:
            reflexion = (reflexion + "\n" + m.group(1)).strip()
            texte = texte[: m.start()] + texte[m.end():]
        tokens = u.get("completion_tokens", 0) or 0
        if coupure or fin == "length":
            cause = coupure or "tokens"
            if reflechir:
                raise ErreurTronquee(
                    f"Réflexion interrompue ({cause}) après {duree:.1f} s / {tokens} tokens",
                    reflexion, tokens, duree, cause,
                )
            raise ErreurLLM(
                f"Sortie tronquée à max_tokens={max_tokens} ({tokens} tokens générés"
                + (f", dont {len(reflexion)} caractères de réflexion" if reflexion else "")
                + f"). Fin du texte : {(texte or reflexion)[-300:]!r}"
            )
        return texte, reflexion

    def json(self, messages: list[dict], schema: dict, nom: str = "sortie", etape: str | None = None, auto: bool = False) -> dict:
        """Appel qui doit renvoyer un objet JSON ; une relance si l'analyse échoue.

        Clés ajoutées : ``_reflexion`` (texte de réflexion), ``_mesures`` (durée, réflexion,
        coupure). Si la réflexion est interrompue, le modèle conclut à partir de sa
        réflexion partielle (appel court, sans réflexion, avec la grammaire).
        """
        t0 = time.monotonic()
        mesures: dict = {"reflexion": self.reflechit(etape, auto)}
        try:
            texte, reflexion = self.discuter(messages, schema, nom, etape, auto=auto)
        except ErreurTronquee as e:
            mesures.update(coupure=e.cause, reflexion_s=round(e.duree, 2), reflexion_tokens=e.tokens)
            reflexion = e.reflexion
            suite = messages + [
                {"role": "assistant", "content": "Réflexion (interrompue) :\n" + e.reflexion[-6000:]},
                {"role": "user", "content": CONSIGNE_CONCLUSION},
            ]
            texte, _ = self.discuter(suite, schema, nom, etape, sans_reflexion=True)
        try:
            res = extraire_json(texte)
        except ValueError:
            relance = messages + [
                {"role": "assistant", "content": texte},
                {"role": "user", "content": "Ta réponse n'était pas un objet JSON valide. Renvoie UNIQUEMENT l'objet JSON demandé."},
            ]
            texte, _ = self.discuter(relance, schema, nom, etape, sans_reflexion=True)
            res = extraire_json(texte)
            mesures["relance_json"] = True
        mesures["duree_s"] = round(time.monotonic() - t0, 2)
        if reflexion:
            res["_reflexion"] = reflexion
        res["_mesures"] = mesures
        return res

    def modeles(self) -> list[str]:
        if self.fournisseur == "ldh":
            return list(_ldh().models(self.projet) or [])
        url = self.base_url.rstrip("/") + "/models"
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {self.api_key}"} if self.api_key else {})
        with urllib.request.urlopen(req, timeout=10) as r:
            d = json.loads(r.read().decode())
        return [m.get("id", "?") for m in d.get("data", [])]


class _ErreurParam(ErreurLLM):
    """Requête refusée, peut-être à cause d'un paramètre : on le retire et on réessaie."""


class _Erreur400(_ErreurParam):
    """HTTP 400 : souvent un paramètre non pris en charge."""


class _Erreur500(_ErreurParam):
    """HTTP 5xx persistant (après relances) : vLLM renvoie 500 quand la grammaire JSON ne compile pas."""


def _a_pattern(schema) -> bool:
    if isinstance(schema, dict):
        return "pattern" in schema or any(_a_pattern(v) for v in schema.values())
    if isinstance(schema, list):
        return any(_a_pattern(v) for v in schema)
    return False


def _sans_pattern(schema):
    """Schéma sans motifs regex (``pattern``) : les enum et la structure restent contraints."""
    if isinstance(schema, dict):
        return {k: _sans_pattern(v) for k, v in schema.items() if k != "pattern"}
    if isinstance(schema, list):
        return [_sans_pattern(v) for v in schema]
    return schema


# paramètres acceptés tels quels par openai.chat.completions.create ; le reste passe en extra_body
_PARAMS_OPENAI = {
    "model", "messages", "temperature", "top_p", "max_tokens", "max_completion_tokens",
    "response_format", "stream", "stream_options", "seed", "stop",
}


def _separer(corps: dict) -> tuple[dict, dict]:
    std = {k: v for k, v in corps.items() if k in _PARAMS_OPENAI}
    extra = {k: v for k, v in corps.items() if k not in _PARAMS_OPENAI}
    return std, extra


def attente_quota(message: str, retry_after: str | None = None, maintenant: float | None = None) -> float:
    """Secondes à attendre après un 429 : « Limit resets at: 2026-11-26 16:41:04 UTC » (LiteLLM),
    sinon l'en-tête Retry-After, sinon 30 s ; bornées à [3, 120] s, avec 2 s de marge."""
    import datetime as dt

    maintenant = time.time() if maintenant is None else maintenant
    m = re.search(r"resets at:?\s*(\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d)", message or "")
    if m:
        t = dt.datetime.fromisoformat(m.group(1).replace(" ", "T")).replace(tzinfo=dt.timezone.utc).timestamp()
        s = t - maintenant + 2
    elif retry_after and retry_after.replace(".", "", 1).isdigit():
        s = float(retry_after)
    else:
        s = 30.0
    return min(max(s, 3.0), 120.0)


def _message(e) -> str:
    corps = getattr(e, "body", None)
    if isinstance(corps, dict):
        err = corps.get("error", corps)
        return str(err.get("message", err) if isinstance(err, dict) else err)[:500]
    return str(e)[:500]


def extraire_json(texte: str) -> dict:
    """Premier objet JSON du texte (ignore ``<think>…</think>`` et les blocs ```)."""
    t = re.sub(r"<think>.*?</think>", "", texte, flags=re.S)
    t = re.sub(r"```(?:json)?", "", t)
    debut = t.find("{")
    while debut != -1:
        prof = 0
        for i in range(debut, len(t)):
            if t[i] == "{":
                prof += 1
            elif t[i] == "}":
                prof -= 1
                if prof == 0:
                    try:
                        return json.loads(t[debut : i + 1])
                    except json.JSONDecodeError:
                        break
        debut = t.find("{", debut + 1)
    raise ValueError(f"Aucun objet JSON valide ({len(texte)} caractères) : début {texte[:200]!r} … fin {texte[-200:]!r}")
