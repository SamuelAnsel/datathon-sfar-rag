"""Rapprochement d'un libellé d'acte libre avec les actes de l'arbre.

Recherche hybride sans dépendance externe :

- **BM25** sur des jetons normalisés (sans accents, racinisation légère,
  sigles développés, négation « sans X » marquée ``sans_x``) ;
- **similarité floue** par trigrammes de caractères (fautes, variantes) ;
- **bonus de contexte** quand la spécialité extraite de la question correspond
  à la partie ou au tableau de l'acte.

Le marquage de négation est essentiel : « avec mise en place de matériel » et
« sans mise en place de matériel » partagent presque tous leurs mots mais
mènent à des réponses opposées.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

# Sigles courants (en plus de ceux extraits automatiquement des libellés « (DVP) »).
SIGLES = {
    "pth": "prothese de hanche",
    "ptg": "prothese de genou",
    "pte": "prothese d epaule",
    "rtup": "resection trans urethrale de prostate",
    "rtuv": "resection trans urethrale de vessie",
    "tavi": "bioprothese valve aortique voie arterielle transcutanee",
    "cpre": "cholangio pancreatographie retrograde endoscopique",
    "dpc": "duodeno pancreatectomie cephalique",
    "dpt": "duodeno pancreatectomie totale",
    "dve": "derivation ventriculaire externe",
    "dle": "derivation lombaire externe",
    "dvp": "derivation ventriculo peritoneale",
    "dva": "derivation ventriculo atriale",
    "cec": "circulation extracorporelle",
    "ecmo": "assistance circulatoire courte duree ecmo",
    "lvad": "assistance circulatoire gauche",
    "fav": "fistule arterio veineuse",
    "ivg": "evacuation uterus gravide aspiration avortement",
    "pma": "procreation medicalement assistee",
    "ebus": "echo endoscopie bronchique ponction trans bronchique",
    "fogd": "fibroscopie oeso gastro duodenale",
    "lba": "lavage broncho alveolaire",
    "nlpc": "nephrolithotomie percutanee",
    "lec": "lithotritie extra corporelle",
    "jj": "sonde jj",
    "fop": "foramen ovale permeable",
    "cia": "communication interatriale",
    "tips": "shunt porto systemique intra hepatique transjugulaire",
    "pacemaker": "stimulateur cardiaque",
    "pace": "stimulateur",
}
# Pas de table de synonymes « sur mesure » : c'est le LLM qui reformule la
# question avec le vocabulaire de l'arbre. On ne garde que les sigles médicaux.
SYNONYMES: dict[str, str] = {}
MOTS_VIDES = set(
    """a au aux de des du d l la le les un une en et ou pour par sur dans avec chez est qui que quel quelle
    quelles quels ce cette son sa ses leur y il elle on se s n ne pas plus moins tres patient patients patiente
    recommandation recommandee recommande antibioprophylaxie chirurgie chirurgical chirurgicale intervention
    interventions acte actes geste gestes pose mise place realisation cas etc type ayant presentant""".split()
)


def normaliser(texte: str) -> str:
    t = unicodedata.normalize("NFD", texte.lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    t = t.replace("œ", "oe").replace("æ", "ae")
    t = re.sub(r"[’'`]", " ", t)
    return re.sub(r"[^a-z0-9<>≤≥+\-/| ]+", " ", t)


def raciner(mot: str) -> str:
    """Racinisation française minimale (pluriels, féminins, quelques suffixes)."""
    for suf in ("ectomies", "ectomie", "otomies", "otomie", "ostomie", "plasties", "plastie"):
        if mot.endswith(suf) and len(mot) > len(suf) + 2:
            return mot[: -len(suf)] + suf.rstrip("s")[:5]
    if mot.endswith("aux") and len(mot) > 5:
        mot = mot[:-3] + "al"
    elif mot.endswith(("ales", "ale")) and len(mot) > 5:
        mot = mot[: mot.rfind("al") + 2]
    for suf in ("iques", "ique", "elles", "elle", "ees", "ee", "es", "e", "s", "x"):
        if mot.endswith(suf) and len(mot) - len(suf) >= 4:
            return mot[: -len(suf)]
    return mot


def jetons(texte: str, sigles: dict[str, str] | None = None) -> list[str]:
    """Jetons normalisés ; les mots qui suivent « sans » sont préfixés ``sans_``."""
    sigles = {**SIGLES, **(sigles or {})}
    # la ponctuation (« : », « , », parenthèses) clôt la portée d'une négation
    texte = re.sub(r"[:;,()\[\]]", " | ", texte)
    brut = normaliser(texte).replace("/", " ").replace("-", " ").split()
    res: list[str] = []
    nego = 0
    les_deux = 0
    for i, m in enumerate(brut):
        # « avec ou sans X » / « sans ou avec X » : X vaut dans les deux sens
        if m == "sans" and i >= 2 and brut[i - 2] == "avec" and brut[i - 1] == "ou":
            les_deux = 4
            continue
        if m == "sans" and brut[i + 1 : i + 3] == ["ou", "avec"]:
            les_deux = 6
            continue
        if m in ("sans", "hors", "aucun", "aucune", "non"):
            nego = 4
            continue
        if m in ("avec", "et", "ou", "+", "dont", "y", "|"):
            nego = 0
            if m == "|":
                les_deux = 0
        if m in sigles:
            exp = sigles[m].split()
        else:
            exp = [m] + SYNONYMES.get(m, "").split()
        for e in exp:
            if e in MOTS_VIDES or len(e) < 2 or e == "|":
                continue
            r = raciner(e)
            res.append(("sans_" + r) if nego > 0 else r)
            if les_deux > 0 and nego == 0:
                res.append("sans_" + r)
        if nego > 0 and m not in MOTS_VIDES and m != "|":
            nego -= 1
        if les_deux > 0 and m not in MOTS_VIDES and m not in ("ou", "avec", "|"):
            les_deux -= 1
    return res


def trigrammes(texte: str) -> Counter:
    t = " " + re.sub(r"\s+", " ", normaliser(texte)).strip() + " "
    return Counter(t[i : i + 3] for i in range(len(t) - 2))


def cosinus(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    num = sum(v * b.get(k, 0) for k, v in a.items())
    return num / (
        math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
    )


@dataclass
class Candidat:
    acte: dict
    score: float
    detail: dict = field(default_factory=dict)


class IndexActes:
    """Index hybride BM25 + trigrammes sur les actes de l'arbre."""

    def __init__(self, arbre: dict, k1: float = 1.4, b: float = 0.6) -> None:
        self.actes: list[dict] = []
        self.sigles: dict[str, str] = {}
        for p in arbre["parties"]:
            for t in p["tableaux"]:
                for s in t["sections"]:
                    for a in s["actes"]:
                        a = dict(a)
                        a["_partie"], a["_tableau"], a["_section"] = p, t, s
                        self.actes.append(a)
                        for m in re.finditer(r"\(([A-Z]{2,6})\)", a["libelle"]):
                            avant = a["libelle"][: m.start()]
                            self.sigles.setdefault(m.group(1).lower(), normaliser(avant[-80:]))
        self.k1, self.b = k1, b
        self.docs = [self._jetons_acte(a) for a in self.actes]
        self.tri = [trigrammes(a["libelle"]) for a in self.actes]
        self.longueur_moy = sum(len(d) for d in self.docs) / len(self.docs)
        df: Counter = Counter()
        for d in self.docs:
            df.update(set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def _jetons_acte(self, a: dict) -> list[str]:
        # le libellé compte double ; section et tableau donnent le contexte
        lib = jetons(a["libelle"] + " " + " ".join(a.get("synonymes", [])), self.sigles)
        ctx = jetons(a["_section"]["titre"] + " " + a["_tableau"]["titre"], self.sigles)
        return lib + lib + ctx

    def _bm25(self, q: list[str], i: int) -> float:
        d = self.docs[i]
        tf = Counter(d)
        s = 0.0
        for t in set(q):
            if t not in tf:
                continue
            f = tf[t]
            s += (
                self.idf.get(t, 0)
                * f
                * (self.k1 + 1)
                / (f + self.k1 * (1 - self.b + self.b * len(d) / self.longueur_moy))
            )
        # pénalité si la requête nie un terme que l'acte affirme (ou l'inverse)
        for t in set(q):
            if t.startswith("sans_") and t[5:] in tf and t not in tf:
                s -= 1.5 * self.idf.get(t[5:], 1)
            elif not t.startswith("sans_") and ("sans_" + t) in tf and t not in tf:
                s -= 1.5 * self.idf.get("sans_" + t, 1)
        return s

    def chercher(self, requete: str, k: int = 5, specialite: str | None = None, zone: str | None = None) -> list[Candidat]:
        """``zone`` : identifiant court (P7, P7.T1, P7.T1.S8) ; bonus aux actes qu'elle contient."""
        q = jetons(requete, self.sigles)
        tq = trigrammes(requete)
        spec = set(jetons(specialite, self.sigles)) if specialite else set()
        bruts = []
        for i, a in enumerate(self.actes):
            bm = self._bm25(q, i)
            fz = cosinus(tq, self.tri[i])
            ctx = 0.0
            if zone:
                ids = (a["_partie"]["id"], a["_tableau"]["id"], a["_section"]["id"])
                ctx = 1.0 if zone in ids else 0.0
            elif spec:
                titres = set(
                    jetons(
                        a["_partie"]["titre"]
                        + " "
                        + a["_tableau"]["titre"]
                        + " "
                        + a["_section"]["titre"],
                        self.sigles,
                    )
                )
                ctx = len(spec & titres) / len(spec)
            bruts.append((bm, fz, ctx, i))
        max_bm = max((x[0] for x in bruts), default=1) or 1
        res = []
        for bm, fz, ctx, i in bruts:
            score = 0.65 * bm / max_bm + 0.35 * fz + (0.25 if zone else 0.15) * ctx
            res.append(
                Candidat(
                    self.actes[i],
                    score,
                    {"bm25": round(bm, 3), "flou": round(fz, 3), "contexte": round(ctx, 2)},
                )
            )
        res.sort(key=lambda c: -c.score)
        return res[:k]
