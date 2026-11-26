"""Pipeline de réponse : LLM -> arbre -> LLM.

1. **Formalisation** (LLM) : la question devient une ou plusieurs requêtes
   d'acte rédigées avec le vocabulaire de l'arbre (le LLM voit la liste des
   parties, tableaux et sections), plus l'allergie et le contexte clinique.
2. **Recherche** dans l'arbre : pour chaque requête, les ``k`` lignes les plus
   proches (BM25 + trigrammes, sans règle propre au benchmark).
3. **Revue et réponse** (LLM) : le LLM reçoit la question et les lignes
   candidates complètes (réponse canonique, molécules, doses, règle allergie,
   notes) ainsi que les recommandations générales R1.x les plus proches. Il
   choisit la ou les lignes pertinentes et rédige la réponse.
4. **Sortie** : réponse + source (partie, tableau, section, libellé, page).

Aucune analyse « sur mesure » des questions : tout le raisonnement est fait par
le LLM, l'arbre sert de base de connaissances vérifiée.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from sfar_arbre.llm import ClientLLM
from sfar_arbre.recherche import IndexActes, jetons

# ----------------------------------------------------------------------------- prompts
SYSTEME = (
    "Tu es un expert en antibioprophylaxie chirurgicale. Tu t'appuies exclusivement sur les "
    "recommandations formalisées d'experts SFAR, structurées en arbre "
    "Partie > Tableau > Section > Acte. Tu réponds en JSON strict."
)

PROMPT_FORMALISATION = """Plan de l'arbre de décision SFAR (identifiant puis titre ; P = partie, T = tableau, S = section) :
{structure}
{consigne_population}
Question :
{question}
{options}
Transforme la question en requêtes pour retrouver les lignes de l'arbre. Réponds par un objet JSON compact.
- "requetes" : une requête par acte à retrouver. Si les options d'un QCM sont des actes ou des situations \
différentes, une requête par option ("option" = la lettre). Si les options sont des molécules ou des conduites \
pour un même acte, une seule requête (option = null). Si la question décrit plusieurs gestes, une requête par geste.
- "zone" : l'IDENTIFIANT le plus précis du plan ci-dessus qui contient l'acte (ex. {exemple_zone}), ou null si \
incertain. Uniquement l'identifiant, jamais le titre.
- "acte" : le geste tel que la question le décrit, avec ses propres mots (sigles développés, qualificatifs \
discriminants conservés : avec/sans matériel ou prothèse, voie d'abord, durée, stade, facteurs de risque). \
Ne remplace JAMAIS le geste par un titre de section ou de tableau : la section va dans "zone". Pas de phrase.
- "allergie" : true si le patient est allergique aux bêtalactamines ou aux pénicillines.
- "contexte" : éléments cliniques utiles (antibiothérapie en cours, BLSE, polytraumatisme…) en quelques mots, \
ou "".
"""

PROMPT_DECISION = """Question :
{question}
{options}
Lignes candidates de l'arbre SFAR (identifiant entre crochets) :
{candidats}

Recommandations générales (Champ 1) potentiellement utiles :
{champ1}

Réponds par un objet JSON compact, sans texte autour :
{{"lignes": ["C<n>", …], "justification": "…", "reponse": "…"}}
- "lignes" : les identifiants (C1, C2…) des lignes qui s'appliquent à la situation, une par requête au plus. \
Le libellé d'une ligne peut être formulé autrement que la question, ou couvrir l'acte de façon plus générale \
(regroupement, « toutes voies d'abord », « quel que soit… ») : la ligne s'applique quand même. [] seulement si \
aucune ligne candidate ne concerne l'acte.
- "justification" : une phrase courte.
- "reponse" :
{consigne_reponse}
"""

CONSIGNE_OUVERTE = """   recopie EXACTEMENT la « réponse » de la ligne retenue (ou « si allergie » si le patient est allergique), \
par exemple « Céfazoline », « Amoxicilline/Clavulanate », « Clindamycine + Gentamicine » ou \
« Pas d'antibioprophylaxie ». Si plusieurs gestes, la prescription qui couvre l'ensemble. « Hors périmètre » \
seulement si aucune ligne candidate ne concerne l'acte. Aucune explication."""

CONSIGNE_QCM = """   la lettre seule (A, B, C ou D) de l'option correcte. Attention aux négations \
(« ne nécessite PAS », « INCORRECTE »)."""


CONSIGNE_POPULATION = """Les parties P concernent l'adulte, les parties E l'enfant (E9 : nouveau-né). Choisis la zone selon \
l'âge du patient décrit ; sans précision d'âge, l'adulte.
"""


def texte_court(n: int) -> dict:
    """Chaîne sans guillemet, antislash ni retour à la ligne, longueur bornée (grammaire llama-server)."""
    return {"type": "string", "pattern": f"^[^\"\\\\\\n]{{0,{n}}}$"}


def schema_formalisation(zones: list[str], lettres: list[str] | None) -> dict:
    return {
        "type": "object",
        "properties": {
            "requetes": {
                "type": "array",
                "minItems": 1,
                "maxItems": 6,
                "items": {
                    "type": "object",
                    "properties": {
                        "option": {"enum": [*(lettres or []), None]},
                        "zone": {"enum": [*zones, None]},
                        "acte": texte_court(160),
                    },
                    "required": ["option", "zone", "acte"],
                },
            },
            "allergie": {"type": "boolean"},
            "contexte": texte_court(160),
        },
        "required": ["requetes", "allergie", "contexte"],
    }


def schema_decision(etiquettes: list[str], lettres: list[str] | None) -> dict:
    reponse = {"enum": lettres} if lettres else texte_court(120)
    return {
        "type": "object",
        "properties": {
            "lignes": {"type": "array", "maxItems": 6, "items": {"enum": etiquettes}},
            "justification": texte_court(250),
            "reponse": reponse,
        },
        "required": ["lignes", "justification", "reponse"],
    }


# ----------------------------------------------------------------------------- utilitaires
PLANS = ("sections", "tableaux", "parties")


def _titre_court(t: str) -> str:
    """« Antibioprophylaxie en chirurgie X » -> « Chirurgie X » (le préfixe est commun à tout l'arbre)."""
    t = re.sub(r"^antibioprophylaxie\s+(?:en|dans|pour)\s+(?:la |le |les |l')?", "", (t or "").strip(), flags=re.I)
    return t[:1].upper() + t[1:]


def structure_arbre(arbre: dict, plan: str = "sections") -> tuple[str, list[str]]:
    """Plan de l'arbre pour la formalisation, et la liste des identifiants proposés comme zone.

    ``plan`` : profondeur du plan envoyé au LLM (et des zones possibles) : ``sections`` (le plus
    précis, ~4 500 tokens en V3.1), ``tableaux`` (~1 500) ou ``parties`` (~400). La zone n'est
    qu'un bonus de la recherche : un plan moins profond coûte moins de tokens à chaque question.
    Une ligne par tableau ; tableau ou section omis quand son titre répète celui du niveau au-dessus.
    """
    if plan not in PLANS:
        raise ValueError(f"plan inconnu : {plan!r} (attendu : {', '.join(PLANS)})")
    lignes, ids = [], []
    for p in arbre["parties"]:
        pop = f" [{p['population']}]" if p.get("population") else ""
        tp = _titre_court(p["titre"])
        lignes.append(f"{p['id']} {tp}{pop}")
        ids.append(p["id"])
        if plan == "parties":
            continue
        for t in p["tableaux"]:
            tt = _titre_court(t["titre"])
            ids.append(t["id"])
            titre = "" if len(p["tableaux"]) == 1 and tt.lower() == tp.lower() else f" {tt}"
            secs = []
            if plan == "sections":
                ids += [s["id"] for s in t["sections"]]
                secs = [f"{s['id']} {_titre_court(s['titre'])}" for s in t["sections"]
                        if not (len(t["sections"]) == 1 and _titre_court(s["titre"]).lower() == tt.lower())]
            if titre or secs:
                lignes.append(f" {t['id']}{titre}" + (" : " + " ; ".join(secs) if secs else ""))
    return "\n".join(lignes), ids


def chemin_acte(a: dict) -> str:
    return f"{a['_partie']['id']} {a['_tableau']['titre']} › {a['_section']['titre']} › « {a['libelle']} »"


def a_plusieurs_populations(arbre: dict) -> bool:
    return len({p.get("population") for p in arbre["parties"]} - {None}) > 1


def localisation(a: dict) -> str:
    s = a.get("source") or {}
    if s.get("page"):
        return f"p. {s['page']}"
    return f"ligne {s['ligne']}" if s.get("ligne") else "?"


def source_acte(a: dict, referentiel: str = "RFE SFAR 2024") -> str:
    return f"{referentiel}, {chemin_acte(a)} ({localisation(a)})"


def nom_referentiel(arbre: dict) -> str:
    """« RFE SFAR 2024 » (V2.0) ou « RFE SFAR V3.1 », d'après le nom du document source."""
    m = arbre.get("meta") or {}
    v = re.search(r"[vV](\d+(?:\.\d+)?)", str(m.get("texte") or m.get("pdf") or ""))
    return f"RFE SFAR V{v.group(1)}" if v and not v.group(1).startswith("2") else "RFE SFAR 2024"


def fiche_acte(a: dict, etiquette: str) -> str:
    """Ligne de l'arbre rendue pour le LLM (toutes les informations utiles)."""
    roles = ", ".join(f"{m['nom']} ({m['role'].replace('_', ' ')})" for m in a.get("molecules", []))
    al = a.get("allergie") or {}
    morceaux = [
        f"[{etiquette}] {a['_section']['id']} {a['_tableau']['titre']} › {a['_section']['titre']} › {a['libelle']}",
        f"    réponse : {a.get('reponse_canonique') or '?'}",
    ]
    if a.get("population"):
        morceaux.insert(1, f"    population : {a['population']}")
    if a.get("population") and a["population"] != "adulte":
        for c in a["_partie"].get("consignes") or []:
            morceaux.append(f"    consigne de la partie : {(c.get('texte') if isinstance(c, dict) else str(c))[:300]}")
    if roles:
        morceaux.append(f"    molécules : {roles}")
    if a.get("dose") or a.get("reinjection"):
        morceaux.append(f"    dose : {a.get('dose', '').replace(chr(10), ' / ')} ; réinjection : {a.get('reinjection', '').replace(chr(10), ' ')}")
    if al.get("reponse_canonique") and al.get("origine") != "sans objet":
        cond = "".join(f" ; si {c['si']} : {c['reponse_canonique']}" for c in al.get("conditions", []))
        morceaux.append(f"    si allergie aux bêtalactamines : {al['reponse_canonique']}{cond}")
    for n in a.get("notes", []):
        morceaux.append(f"    note : {n}")
    for k in a.get("renvois", []):
        note = (a.get("renvois_notes") or {}).get(k) or (a["_tableau"].get("notes") or {}).get(k)
        if note:
            morceaux.append(f"    renvoi {k} : {note['texte'][:400]}")
    return "\n".join(morceaux)


def formater_options(options: dict | None) -> str:
    if not options:
        return ""
    return "Options :\n" + "\n".join(f"{k}. {v}" for k, v in options.items()) + "\n"


class IndexChamp1:
    """Recommandations générales R1.x (texte), pour le contexte de décision."""

    def __init__(self, chemin_source: str | Path | None) -> None:
        """``chemin_source`` : PDF V2.0 (pages 15 à 36) ou export texte V3.x (entre CHAMP 1 et CHAMP 2)."""
        self.blocs: list[tuple[str, str]] = []
        if not chemin_source or not Path(chemin_source).exists():
            return
        if Path(chemin_source).suffix.lower() == ".txt":
            texte = Path(chemin_source).read_text(encoding="utf-8", errors="replace")
            debut = re.search(r"^CHAMP 1\.", texte, re.M)
            fin = re.search(r"^CHAMP 2\.", texte, re.M)
            texte = texte[debut.start() if debut else 0 : fin.start() if fin else None]
        else:
            import pdfplumber

            with pdfplumber.open(str(chemin_source)) as pdf:
                texte = "\n".join((pdf.pages[i].extract_text() or "") for i in range(14, 36))
        for m in re.finditer(r"(R1\.[\d.]+)\s*[–-]\s*(.+?)(?=\n\s*(?:GRADE|Avis d)|\nR1\.)", texte, re.S):
            self.blocs.append((m.group(1), re.sub(r"\s+", " ", m.group(2)).strip()))

    def chercher(self, texte: str, k: int = 2) -> list[tuple[str, str]]:
        q = set(jetons(texte))
        notes = []
        for ident, bloc in self.blocs:
            d = set(jetons(bloc))
            notes.append((len(q & d) / ((len(q) * len(d)) ** 0.5 or 1), ident, bloc))
        return [(i, b) for _, i, b in sorted(notes, reverse=True)[:k]]


# ----------------------------------------------------------------------------- pipeline
@dataclass
class Resultat:
    reponse: str
    texte: str  # réponse + sources (ce qui est noté)
    sources: list[str]
    trace: dict = field(default_factory=dict)


class Pipeline:
    def __init__(
        self,
        arbre: dict,
        llm: ClientLLM,
        chemin_pdf: str | Path | None = None,
        k: int = 6,
        seuil_proches: float = 0.05,
        plan: str = "sections",
    ) -> None:
        self.arbre = arbre
        self.seuil_proches = seuil_proches
        self.llm = llm
        self.k = k
        self.index = IndexActes(arbre)
        self.plan = plan
        self.structure, self.zones = structure_arbre(arbre, plan)
        self.exemple_zone = {"sections": '"P7.T1.S8", ou "P7.T1", ou "P7"', "tableaux": '"P7.T1", ou "P7"', "parties": '"P7"'}[plan]
        self.champ1 = IndexChamp1(chemin_pdf)  # PDF (V2.0) ou export texte (V3.x)
        self.referentiel = nom_referentiel(arbre)
        self.consigne_population = CONSIGNE_POPULATION if a_plusieurs_populations(arbre) else ""

    def formaliser(self, question: str, options: dict | None) -> dict:
        prompt = PROMPT_FORMALISATION.format(
            structure=self.structure,
            consigne_population=self.consigne_population,
            question=question,
            options=formater_options(options),
            exemple_zone=self.exemple_zone,
        )
        return self.llm.json(
            [{"role": "system", "content": SYSTEME}, {"role": "user", "content": prompt}],
            schema_formalisation(self.zones, list(options) if options else None),
            "formalisation",
            etape="formalisation",
        )

    def rechercher(self, requetes: list[dict], question: str = "") -> list[list]:
        """k candidats par requête (texte de l'acte + zone). Avec une seule requête, on ajoute les
        3 meilleurs candidats pour la question brute : une formalisation infidèle ne fait pas
        disparaître l'acte demandé."""
        res = [self.index.chercher(r.get("acte") or "", self.k, zone=r.get("zone")) for r in requetes]
        if question and len(requetes) == 1:
            vus = {c.acte["id"] for c in res[0]}
            res[0] += [c for c in self.index.chercher(question, 3) if c.acte["id"] not in vus]
        return res

    def recaler(self, reponse: str, retenus: list[dict]) -> str:
        """Remplace la réponse par le libellé canonique quand elle n'en diffère que par la typographie
        (apostrophe ’, casse, espaces, point final). Aucun changement de sens."""
        def norm(t: str) -> str:
            t = t.replace("’", "'").replace("‘", "'").replace("«", "").replace("»", "")
            return re.sub(r"\s+", " ", t).strip().rstrip(".").strip().lower()

        cible = norm(reponse)
        libelles = ["Hors périmètre"] + [
            x for a in retenus + self.index.actes for x in (a.get("reponse_canonique"), (a.get("allergie") or {}).get("reponse_canonique")) if x
        ]
        for lib in libelles:
            if norm(lib) == cible:
                return lib
        return reponse

    def raisons_reflexion(self, options: dict | None, forme: dict, candidats: list[list]) -> list[str]:
        """Signes d'incertitude qui déclenchent la réflexion en mode ``auto`` (aucune règle métier)."""
        raisons = []
        if len(forme["requetes"]) > 1:
            raisons.append("plusieurs requêtes")
        if options:
            raisons.append("QCM")
        if (forme.get("contexte") or "").strip():
            raisons.append("contexte clinique")
        for cs in candidats:
            if len(cs) >= 2 and cs[0].score - cs[1].score < self.seuil_proches and (
                cs[0].acte.get("reponse_canonique") != cs[1].acte.get("reponse_canonique")
            ):
                raisons.append("candidats proches aux réponses différentes")
                break
        return raisons

    def decider(
        self, question: str, options: dict | None, forme: dict, candidats: list[list], auto: bool = False
    ) -> tuple[dict, dict]:
        """Candidats renumérotés C1, C2… (dédoublonnés) ; renvoie la décision et la table étiquette -> acte."""
        table: dict[str, dict] = {}
        par_id: dict[str, str] = {}
        blocs = []
        for i, (r, cands) in enumerate(zip(forme["requetes"], candidats)):
            tete = f"Requête {i + 1} : {r.get('acte')}" + (f" (option {r['option']})" if r.get("option") else "")
            fiches = []
            for c in cands:
                ident = c.acte["id"]
                if ident not in par_id:
                    par_id[ident] = f"C{len(table) + 1}"
                    table[par_id[ident]] = c.acte
                    fiches.append(fiche_acte(c.acte, par_id[ident]))
                else:
                    fiches.append(f"[{par_id[ident]}] (déjà listée)")
            blocs.append(tete + "\n" + "\n".join(fiches))
        if forme.get("allergie"):
            blocs.append("Le patient est ALLERGIQUE aux bêtalactamines.")
        if forme.get("contexte"):
            blocs.append(f"Contexte : {forme['contexte']}")
        champ1 = "\n".join(f"{i} – {b[:600]}" for i, b in self.champ1.chercher(question + " " + forme.get("contexte", ""))) or "(aucune)"
        prompt = PROMPT_DECISION.format(
            question=question,
            options=formater_options(options),
            candidats="\n\n".join(blocs),
            champ1=champ1,
            consigne_reponse=CONSIGNE_QCM if options else CONSIGNE_OUVERTE,
        )
        decision = self.llm.json(
            [{"role": "system", "content": SYSTEME}, {"role": "user", "content": prompt}],
            schema_decision(list(table), list(options) if options else None),
            "decision",
            etape="decision",
            auto=auto,
        )
        return decision, table

    def repondre(self, question: str, options: dict | None = None) -> Resultat:
        t0 = time.monotonic()
        forme = self.formaliser(question, options)
        reflexion_f = forme.pop("_reflexion", "")
        mesures_f = forme.pop("_mesures", {})
        if not forme.get("requetes"):
            forme["requetes"] = [{"option": None, "zone": None, "acte": question}]
        t1 = time.monotonic()
        candidats = self.rechercher(forme["requetes"], question)
        recherche_s = time.monotonic() - t1
        raisons = self.raisons_reflexion(options, forme, candidats)
        decision, table = self.decider(question, options, forme, candidats, auto=bool(raisons))
        reflexion_d = decision.pop("_reflexion", "")
        mesures_d = decision.pop("_mesures", {})
        lignes = decision.get("lignes") or []
        decision["lignes"] = [e for e in (lignes if isinstance(lignes, list) else [lignes]) if e in table]
        reponse = str(decision.get("reponse", "")).strip()
        if options:
            m = re.search(r"\b([A-D])\b", reponse.upper())
            reponse = m.group(1) if m else reponse
        retenus = [table[e] for e in dict.fromkeys(decision.get("lignes") or []) if e in table]
        if not options:
            reponse = self.recaler(reponse, retenus)
        sources = [source_acte(a, self.referentiel) for a in retenus]
        texte = reponse + ("\nSource : " + " ; ".join(sources) if sources else "")
        trace = {
            "formalisation": forme,
            "candidats": [[{"id": c.acte["id"], "libelle": c.acte["libelle"], "score": round(c.score, 3)} for c in cs] for cs in candidats],
            "decision": decision,
            "lignes_retenues": {e: table[e]["id"] for e in decision.get("lignes") or [] if e in table},
            "mesures": {
                "total_s": round(time.monotonic() - t0, 2),
                "formalisation": mesures_f,
                "recherche_s": round(recherche_s, 3),
                "decision": mesures_d,
                "mode_reflexion": self.llm.raisonnement,
                "signes_incertitude": raisons,
            },
        }
        if reflexion_f:
            trace["formalisation_reflexion"] = reflexion_f
        if reflexion_d:
            trace["decision_reflexion"] = reflexion_d
        return Resultat(reponse, texte, sources, trace)


def charger_arbre(chemin: str | Path) -> dict:
    return json.loads(Path(chemin).read_text(encoding="utf-8"))
