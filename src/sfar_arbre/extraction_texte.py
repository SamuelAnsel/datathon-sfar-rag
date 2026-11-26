"""Construction de l'arbre à partir d'un export TEXTE du référentiel (V3.x).

Le référentiel V3.1 est fourni sous forme de texte brut (copie du PDF) : les
tableaux y sont aplatis ligne à ligne. Ce module reconstruit le même arbre que
``extraction.py`` (``Partie > Tableau > Section > Acte``) sans géométrie :

- **champs** : ``CHAMP 2`` (adultes, parties ``P1``…``P9``) et ``CHAMP 3``
  (pédiatrie et néonatalogie, parties ``E1``…``E9``) ; chaque partie porte
  ``champ`` et ``population`` ;
- **tableaux** : un titre en capitales, la règle « En cas d'allergie aux
  bêtalactamines… » qui le précède, puis l'en-tête « Actes chirurgicaux ou
  interventionnels / Molécules / Dose / Réinjections / Force » (l'ancienne
  colonne « Nomenclature » est ignorée : codes CCAM retirés) ;
- **lignes** : chaque acte commence par ``§`` ; la cellule molécule commence au
  premier nom de molécule (ou « PAS D'ANTIBIOPROPHYLAXIE », « Au choix »…) sur
  la ligne ou les suivantes, puis viennent dose(s) et réinjection ; la ligne se
  ferme sur la ou les forces ``◉``. Plusieurs ``§`` avant la même molécule =
  cellule fusionnée (même prescription) ;
- **sections** : ligne courte sans ``§`` entre deux lignes du tableau ;
- **renvois** ``*``/``#`` : notes collectées dans tout le tableau (elles sont
  souvent intercalées au milieu, au changement de page) et résolues par
  marqueur, d'abord dans le tableau, puis dans la partie ;
- **encadrés** (« En cas d'allergie …, rajouter … », « Considérer … ») :
  rattachés à la ligne qui les précède dans le texte, avec une alerte, car le
  texte ne dit pas quelle ligne ils recouvrent ;
- **remarques** : paragraphe pleine largeur sous un tableau, rattaché au
  tableau.

La source d'un acte est sa plage de lignes dans le texte (``source.ligne``) ;
la page reste ``None`` tant que le PDF V3.1 n'est pas fourni.

Usage ::

    sfar-arbre extraire-texte referentiel.txt donnees/arbre_auto.json
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from sfar_arbre.extraction import (
    MOLECULES,
    PAS_ATB,
    casse_phrase,
    libelle_canonique,
    sans_accents,
    signaler_anomalies,
    iter_actes,
)

POPULATIONS = {2: "adulte", 3: "enfant"}
PREFIXES = {2: "P", 3: "E"}

_NOMS = sorted({n.split("/")[0].split("-")[0] for n, _ in MOLECULES} | {"Cefoxitine", "Cefazoline"}, key=len, reverse=True)
DEBUT_CELLULE = re.compile(
    r"PAS D.ANTIBIOPROPHYLAXIE|(?:(?<=\s)|^)(?:"
    + "|".join(re.escape(n) for n in _NOMS)
    + r"|PAS D.ANTIBIOPROPHYLAXIE|Pas d.antibioprophylaxie|Au choix|La veille|Alternative\s*:"
    r"|Antibioprophylaxie adaptée|Modalités de l.antibioprophylaxie|Triméthoprime|Lors de la chirurgie|Compte tenu de l.absence)\b"
)
RE_DOSE = re.compile(r"^\d+(?:[.,]\d+)?\s*(?:(?:à|-)\s*\d+(?:[.,]\d+)?\s*)?(?:g|mg|UI)\b")
RE_REINJ = re.compile(r"\bsi\b|puis|toutes|durée|jusqu|réinj|dose unique|fin de", re.I)
RE_NOTE = re.compile(r"^(\*{1,6}|#{1,3})\s*(\S.*)$")
RE_PARTIE = re.compile(r"^PARTIE\s+(\d+)\s*:\s*(.*)$")
RE_CHAMP = re.compile(r"^CHAMP\s+(\d)\b")
RE_ENCADRE = re.compile(
    r"^(En cas d|Pour (la|les) |Considérer|Si portage|Spectre à élargir|Injection de l|Antibiothérapie curative)"
)
MOTS_ENTETE = set(
    "nomenclature actes chirurgicaux ou interventionnels molécules dose initiale réinjections "
    "et durée force de la recommandation".split()
)


def normaliser(t: str) -> str:
    t = t.replace("’", "'").replace(" ", " ").replace("\t", " ")
    return re.sub(r" {2,}", " ", t).strip()


def cle(t: str) -> str:
    """Clé de comparaison : minuscules, sans accents ni ponctuation ni renvois."""
    t = sans_accents(t.lower()).replace("œ", "oe")
    for a, b in (("≤", " infeg "), ("≥", " supeg "), ("<", " inf "), (">", " sup "), ("+", " plus ")):
        t = t.replace(a, b)
    t = re.sub(r"[*#]+", " ", t)
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def est_titre_capitales(t: str) -> bool:
    lettres = [c for c in t if c.isalpha()]
    if len(lettres) < 8 or len(t.split()) < 2:
        return False
    if re.match(r"^PAS D.ANTIBIO", t) or t.startswith(("EXPERTS", "§")):
        return False
    return sum(c.isupper() for c in lettres) / len(lettres) > 0.9


def est_entete(t: str) -> bool:
    if "Actes chirurgicaux ou" in t:
        return True
    mots = re.findall(r"[a-zéèêàç]+", t.lower())
    return bool(mots) and all(m in MOTS_ENTETE for m in mots)


def est_force(t: str) -> bool:
    return t.startswith("◉") or bool(re.match(r"^[◉◎]{3}", t))


def couper_force(t: str) -> tuple[str, str]:
    """Sépare « … ◉◎◎ (Avis d'experts) » en (avant, force)."""
    m = re.search(r"\s*([◉◎]{3}.*)$", t)
    if not m or t.lstrip().startswith("("):
        return t, ""
    return t[: m.start()].rstrip(), m.group(1).strip()


def couper_cellule(t: str) -> tuple[str, str]:
    """Sépare un texte d'acte de la cellule molécule qui le suit sur la même ligne."""
    m = DEBUT_CELLULE.search(t)
    if not m:
        return t, ""
    return t[: m.start()].rstrip(), t[m.start():].strip()


def _ventiler(lignes: list[str]) -> tuple[str, str, str]:
    """(molecule_brute, dose, reinjection) d'une cellule en un seul temps."""
    mol, dose, reinj = [], [], []
    for lg in lignes:
        if reinj:
            reinj.append(lg)
            continue
        if RE_DOSE.match(lg) and not RE_REINJ.search(lg):
            dose.append(lg)
            continue
        if RE_DOSE.match(lg) or (dose and not DEBUT_CELLULE.match(lg) and lg not in ("+", "ou")):
            reinj.append(lg)
            continue
        # molécule suivie de sa dose sur la même ligne : « Céfazoline 2g IVL »
        m = re.search(r"\s(\d+(?:[.,]\d+)?\s*(?:(?:à|-)\s*\d+\s*)?(?:g|mg|UI)\b.*)$", lg)
        if m and (DEBUT_CELLULE.match(lg) or re.match(r"(?i)clavulanate|tazobactam", lg)):
            suite = m.group(1).strip()
            r = re.search(
                r"\s((?:Dose unique|dose unique|[Pp]as de réinj|\d+(?:[.,]\d+)?\s*(?:g|mg)(?:/kg)?\s+si\b).*)$", suite
            ) or re.search(r"\s(\d+(?:[.,]\d+)?\s*(?:g|mg)\b.*)$", suite)
            if r and RE_REINJ.search(r.group(1)) and not RE_REINJ.search(suite[: r.start()]):
                mol.append(lg[: m.start()].strip())
                dose.append(suite[: r.start()].strip())
                reinj.append(r.group(1).strip())
            elif not RE_REINJ.search(suite):
                mol.append(lg[: m.start()].strip())
                dose.append(suite)
            else:
                mol.append(lg)
        else:
            mol.append(lg)
    return "\n".join(mol), "\n".join(dose), "\n".join(reinj)


def ventiler_cellule(lignes: list[str]) -> tuple[str, str, str]:
    """(molecule_brute, dose, reinjection) à partir des lignes de la cellule.

    Cellule en deux temps (« La veille soir : … / Lors de la chirurgie : … ») : chaque temps
    est ventilé séparément puis recollé, le libellé du temps restant dans la molécule.
    """
    temps, courant = [], []
    for lg in lignes:
        if lg.startswith("Lors de la chirurgie") and courant:
            temps.append(courant)
            courant = []
        courant.append(lg)
    temps.append(courant)
    parts = [_ventiler(t) for t in temps if t]
    return tuple("\n".join(x[i] for x in parts if x[i]) for i in range(3))  # type: ignore[return-value]


def identifiant(prefixe: str, libelle: str, vus: set[str]) -> str:
    base = f"{prefixe}-{hashlib.sha1(cle(libelle).encode()).hexdigest()[:6]}"
    ident, n = base, 2
    while ident in vus:
        ident, n = f"{base}-{n}", n + 1
    vus.add(ident)
    return ident


class Lecteur:
    """Automate ligne à ligne : prose / tableau."""

    def __init__(self, lignes: list[str]):
        self.lignes = [normaliser(lg) for lg in lignes]
        self.brutes = lignes
        self.parties: list[dict] = []
        self.champ = 0
        self.partie = self.tableau = self.section = None
        self.ligne_ouverte: dict | None = None  # ligne de tableau en cours
        self.mode = "prose"
        self.titre_attente: list[str] = []
        self.ids: set[str] = set()
        self.synthese: dict | None = None
        self.ignorees: list[tuple[int, str]] = []
        self.parent: str | None = None  # « § Acte : » suivi de sous-cas « o … »
        self.sous_parent: str | None = None

    # -- structure ---------------------------------------------------------
    def nouvelle_partie(self, num: int, titre: str, ln: int):
        self.fermer_ligne()
        self.partie = {
            "id": f"{PREFIXES[self.champ]}{num}",
            "numero": num,
            "champ": self.champ,
            "population": "nouveau-né" if re.search(r"n[ée]onat", titre, re.I) else POPULATIONS[self.champ],
            "titre": titre,
            "consignes": [],
            "source": {"ligne": ln},
            "page": None,
            "tableaux": [],
        }
        self.parties.append(self.partie)
        self.tableau = self.section = None

    def nouveau_tableau(self, titre: str, ln: int):
        self.fermer_ligne()
        self.tableau = {
            "id": f"{self.partie['id']}.T{len(self.partie['tableaux']) + 1}",
            "titre": titre,
            "page": None,
            "source": {"ligne": ln},
            "allergie": None,
            "notes": {},
            "remarques": [],
            "sections": [],
            "_lignes": [],
        }
        self.partie["tableaux"].append(self.tableau)
        self.section = None

    def nouvelle_section(self, titre: str, ln: int):
        self.fermer_ligne()
        if self.tableau is None:
            self.nouveau_tableau(self.partie["titre"], ln)
        self.section = {
            "id": f"{self.tableau['id']}.S{len(self.tableau['sections']) + 1}",
            "titre": titre,
            "page": None,
            "source": {"ligne": ln},
            "_lignes": [],
            "actes": [],
        }
        self.tableau["sections"].append(self.section)
        self.parent = self.sous_parent = None

    def titre_tableau(self) -> str:
        t = " ".join(self.titre_attente).strip()
        self.titre_attente = []
        return casse_phrase(t) if t else self.partie["titre"]

    # -- lignes de tableau -------------------------------------------------
    def ligne_courante(self, ln: int) -> dict:
        if self.ligne_ouverte is None or self.ligne_ouverte["forces"]:
            self.fermer_ligne()
            if self.section is None:
                titre = self.tableau["titre"] if self.tableau else self.partie["titre"]
                self.nouvelle_section(titre, ln)
            self.ligne_ouverte = {"actes": [], "cellule": [], "forces": [], "encadres": [], "debut": ln, "fin": ln}
        return self.ligne_ouverte

    def fermer_ligne(self):
        lo, self.ligne_ouverte = self.ligne_ouverte, None
        if lo and self.section is not None and (lo["actes"] or lo["cellule"]):
            self.section["_lignes"].append(lo)
            self.tableau["_lignes"].append(lo)

    def ajouter_acte(self, texte: str, ln: int):
        lo = self.ligne_courante(ln)
        lo["actes"].append([texte, ln])
        lo["fin"] = ln

    def ajouter_cellule(self, texte: str, ln: int):
        lo = self.ligne_courante(ln)
        lo["cellule"].append(texte)
        lo["fin"] = ln

    def ajouter_force(self, texte: str, ln: int):
        if self.ligne_ouverte is None:
            # force orpheline : rattachée à la dernière ligne fermée de la section
            if self.section and self.section["_lignes"]:
                self.section["_lignes"][-1]["forces"].append(texte)
            return
        self.ligne_ouverte["forces"].append(texte)
        self.ligne_ouverte["fin"] = ln

    # -- lecture -----------------------------------------------------------
    def bloc_jusqua_force(self, i: int, max_lignes: int = 10) -> tuple[list[str], int]:
        """Lignes depuis i jusqu'à celle qui contient une force ◉ (incluse)."""
        bloc = []
        j = i
        while j < len(self.lignes) and j < i + max_lignes:
            t = self.lignes[j]
            if not t or (j > i and (t.startswith("§") or est_entete(t) or RE_NOTE.match(t))):
                break
            bloc.append(t)
            j += 1
            if "◉" in t:
                break
        return bloc, j

    def paragraphe(self, i: int, seuil: int = 74) -> tuple[list[str], int]:
        """Paragraphe pleine largeur : continue tant que la ligne précédente est longue."""
        bloc = [self.lignes[i]]
        j = i + 1
        while j < len(self.lignes):
            t = self.lignes[j]
            prec = self.lignes[j - 1]
            suite_forcee = bool(t) and (prec.endswith(":") or t.startswith("(◉"))
            if not suite_forcee and (
                not t
                or len(self.brutes[j - 1].rstrip("\r\n")) < seuil
                or t.startswith("§")
                or RE_NOTE.match(t)
                or est_entete(t)
                or est_titre_capitales(t)
                or est_force(t)
                or RE_PARTIE.match(t)
            ):
                break
            bloc.append(t)
            j += 1
        return bloc, j

    def lire(self):
        i, n = 0, len(self.lignes)
        while i < n:
            t, ln = self.lignes[i], i + 1
            if not t or re.fullmatch(r"[.,;:]+", t):
                i += 1
                continue
            m = RE_CHAMP.match(t)
            if m:
                self.fermer_ligne()
                self.champ = int(m.group(1))
                self.partie = self.tableau = self.section = None
                self.mode = "prose"
                i += 1
                continue
            if self.champ not in (2, 3):
                i += 1
                continue
            # synthèse des posologies pédiatriques (introduction du Champ 3)
            if self.champ == 3 and self.partie is None and t.startswith("Synthèse"):
                bloc = [t]
                j = i + 1
                while j < n and self.lignes[j] and not self.lignes[j].startswith("Incitation"):
                    bloc.append(self.lignes[j])
                    j += 1
                self.synthese = {"titre": t, "texte": "\n".join(bloc[1:]), "source": {"ligne": ln}}
                i = j
                continue
            m = RE_PARTIE.match(t)
            if m:
                titre = [m.group(2)]
                j = i + 1
                while j < n and (est_titre_capitales(self.lignes[j]) or re.fullmatch(r"[A-ZÉÈÀÇ'’ -]{6,}", self.lignes[j])):
                    titre.append(self.lignes[j])
                    j += 1
                self.nouvelle_partie(int(m.group(1)), casse_phrase(" ".join(titre).strip()), ln)
                self.mode = "prose"
                i = j
                continue
            if self.partie is None:
                i += 1
                continue
            if est_titre_capitales(t):
                self.fermer_ligne()
                bloc = [t]
                j = i + 1
                while j < n and est_titre_capitales(self.lignes[j]):
                    bloc.append(self.lignes[j])
                    j += 1
                self.titre_attente = bloc
                self.nouveau_tableau(self.titre_tableau(), ln)
                self.mode = "prose"
                i = j
                continue
            if re.match(r"^Les posologies de ce tableau|^La posologie unitaire", t):
                self.partie["consignes"].append(t)
                i += 1
                continue
            if re.match(r"^En cas d.allergie", t):
                bloc, j = self.bloc_jusqua_force(i)
                texte = "\n".join(bloc)
                generale = re.search(r"si antibioprophylaxie indiquée", t)
                if generale and self.tableau is not None and self.tableau["allergie"] is not None and self.tableau["sections"]:
                    # nouvelle règle après des lignes : nouveau tableau (même titre)
                    self.nouveau_tableau(self.tableau["titre"], ln)
                if self.tableau is None:
                    self.nouveau_tableau(self.partie["titre"], ln)
                if generale and self.tableau["allergie"] is None:
                    self.tableau["allergie"] = {"texte": texte, "page": None, "ligne": ln}
                else:
                    self.encadre(texte, ln)
                i = j
                continue
            if est_entete(t):
                self.fermer_ligne() if self.ligne_ouverte and self.ligne_ouverte["forces"] else None
                if getattr(self, "attente", None) is not None:
                    self.fermer_ligne()
                    self.tableau, self.attente, self.section = self.attente, None, None
                if self.tableau is None:
                    self.nouveau_tableau(self.partie["titre"], ln)
                self.tableau["_entete"] = True
                self.mode = "tableau"
                i += 1
                continue
            mn = RE_NOTE.match(t)
            if mn and self.tableau is not None:
                bloc, j = self.paragraphe(i, seuil=70)
                texte = " ".join(bloc)
                marque = mn.group(1)
                self.tableau["notes"].setdefault(
                    marque, {"texte": RE_NOTE.match(texte).group(2), "page": None, "ligne": ln}
                )
                i = j
                continue
            if self.mode != "tableau":
                if t.startswith("§") and self.tableau is not None and not self.tableau.get("_entete"):
                    idx = self.partie["tableaux"].index(self.tableau)
                    if idx > 0:
                        # titre de tableau placé au milieu du précédent par la mise en page
                        self.attente = self.tableau
                        self.tableau = self.partie["tableaux"][idx - 1]
                        self.section = self.tableau["sections"][-1] if self.tableau["sections"] else None
                        self.mode = "tableau"
                        continue
                i += 1
                continue
            i = self.lire_tableau(i)

    def encadre(self, texte: str, ln: int):
        cible = self.ligne_ouverte or (self.section["_lignes"][-1] if self.section and self.section["_lignes"] else None)
        if cible is None:
            self.tableau["remarques"].append({"texte": texte, "ligne": ln})
        else:
            cible["encadres"].append(texte)

    def lire_tableau(self, i: int) -> int:
        t, ln = self.lignes[i], i + 1
        lo = self.ligne_ouverte
        puce_o = bool(re.match(r"^o\s+\S", t)) or (
            bool(re.match(r"^-\s+\S", t)) and self.parent is not None and self.sous_parent is None
        )
        sous_sous = (
            self.sous_parent is not None
            and not t.startswith("§")
            and not puce_o
            and bool(re.match(r"^[≤≥<>]|^\d|^-\s", t))
            and not RE_DOSE.match(t)
        )
        if t.startswith("§") or puce_o or sous_sous:
            corps = re.sub(r"^(§|o|-)\s*", "", t).strip()
            corps, force = couper_force(corps)
            acte, cellule = couper_cellule(corps)
            if t.startswith("§"):
                self.parent = self.sous_parent = None
            suivante = self.lignes[i + 1] if i + 1 < len(self.lignes) else ""
            sous_cas = bool(re.match(r"^(o|-)\s+\S|^[≤≥<>]", suivante))
            if acte.rstrip(" *#").endswith(":") and not cellule and not force and sous_cas:
                base = re.sub(r"\s*:$", "", acte.rstrip(" *#").rstrip())
                if t.startswith("§"):
                    self.parent = base
                else:
                    self.sous_parent = (f"{self.parent} — {base}" if self.parent else base)
                if lo is not None and lo["forces"]:
                    self.fermer_ligne()
                return i + 1
            if sous_sous:
                acte = f"{self.sous_parent} : {acte}"
            elif puce_o:
                self.sous_parent = None
                if not self.parent and lo is not None and lo["actes"] and not lo["cellule"] and not lo["forces"]:
                    # « § Abdominoplastie » sans deux-points, suivi de sous-cas « o … »
                    self.parent = lo["actes"].pop()[0].strip()
                if self.parent:
                    acte = f"{self.parent} — {acte}"
            if lo is not None and lo["cellule"] and cellule and not lo["forces"]:
                self.fermer_ligne()  # ligne précédente sans force : on la ferme
            self.ajouter_acte(acte, ln)
            if cellule:
                self.ajouter_cellule(cellule, ln)
            if force:
                self.ajouter_force(force, ln)
            return i + 1
        if est_force(t):
            self.ajouter_force(t, ln)
            return i + 1
        if t.startswith("(") and (lo is None or lo["forces"]):
            # fragment de cellule déplacé par la mise en page (ex. « (1g/6h …) # »)
            self.ignorees.append((ln, t))
            return i + 1
        if t.startswith("Lors de la chirurgie") or (re.match(r"^Alternative\s*:", t) and (lo is None or lo["forces"])):
            # deuxième temps d'une même cellule (« La veille soir : … / Lors de la chirurgie : … »)
            prec = lo if lo is not None else (self.section["_lignes"][-1] if self.section and self.section["_lignes"] else None)
            if prec is not None:
                if lo is None:
                    self.section["_lignes"].pop()
                    self.tableau["_lignes"].pop()
                prec["forces_avant"] = prec.get("forces_avant", []) + prec["forces"]
                prec["forces"] = []
                self.ligne_ouverte = prec
                self.ajouter_cellule(t, ln)
                return i + 1
        if t == "ANNEXE":
            j = i + 1
            while j < len(self.lignes) and self.lignes[j] and not self.lignes[j].startswith("§"):
                j += 1
            return j
        if t.startswith("•") and (lo is None or lo["forces"]):
            if self.tableau["remarques"]:
                self.tableau["remarques"][-1]["texte"] += "\n" + t
            else:
                self.tableau["remarques"].append({"texte": t, "ligne": ln})
            return i + 1
        if RE_ENCADRE.match(t) and (lo is None or lo["forces"] or not lo["cellule"] and not lo["actes"]):
            bloc, j = self.bloc_jusqua_force(i)
            self.encadre(" ".join(bloc), ln)
            return j
        corps, force = couper_force(t)
        en_ligne = lo is not None and not lo["forces"]
        if en_ligne:
            if lo["cellule"]:
                self.ajouter_cellule(corps, ln)
            else:
                acte, cellule = couper_cellule(corps)
                if DEBUT_CELLULE.match(corps) or RE_DOSE.match(corps) or corps in ("+",):
                    self.ajouter_cellule(corps, ln)
                elif not lo["actes"]:
                    self.ajouter_cellule(corps, ln)
                else:
                    if acte:
                        lo["actes"][-1][0] += " " + acte
                    if cellule:
                        self.ajouter_cellule(cellule, ln)
            if force:
                self.ajouter_force(force, ln)
            return i + 1
        # hors d'une ligne : remarque pleine largeur, ou titre de section
        if len(self.brutes[i].rstrip()) >= 80 and not force:
            bloc, j = self.paragraphe(i)
            self.fermer_ligne()
            texte = " ".join(bloc)
            if self.section is not None and not self.section["_lignes"] and lo is None:
                # section sans ligne suivie d'un paragraphe : le paragraphe est la conduite
                corps_r, force_r = couper_force(texte)
                self.ligne_ouverte = {"actes": [[self.section["titre"], self.section["source"]["ligne"]]],
                                      "cellule": [corps_r], "forces": [force_r] if force_r else [],
                                      "encadres": [], "debut": self.section["source"]["ligne"], "fin": j}
                self.fermer_ligne()
                return j
            self.tableau["remarques"].append({"texte": texte, "ligne": ln})
            return j
        if DEBUT_CELLULE.match(corps) or RE_DOSE.match(corps):
            prec = lo if lo is not None else (self.section["_lignes"][-1] if self.section and self.section["_lignes"] else None)
            if prec is not None and prec["forces"] and len(prec["actes"]) > len(prec["forces"]):
                # la cellule des derniers actes de la ligne précédente arrive après ses forces
                reste = prec["actes"][len(prec["forces"]):]
                del prec["actes"][len(prec["forces"]):]
                self.fermer_ligne()
                for a_texte, a_ln in reste:
                    self.ajouter_acte(a_texte, a_ln)
                self.ajouter_cellule(corps, ln)
                if force:
                    self.ajouter_force(force, ln)
                return i + 1
            self.ignorees.append((ln, t))
            return i + 1
        titre = [corps]
        j = i + 1
        while (
            j < len(self.lignes)
            and self.lignes[j]
            and self.lignes[j][:1].islower()
            and not DEBUT_CELLULE.match(self.lignes[j])
        ):
            titre.append(self.lignes[j])
            j += 1
        self.nouvelle_section(" ".join(titre), ln)
        if force:
            self.ignorees.append((ln, force))
        return j

    # -- matérialisation ---------------------------------------------------
    def materialiser(self) -> list[dict]:
        self.fermer_ligne()
        for partie in self.parties:
            regle = None
            notes_partie: dict[str, dict] = {}
            for t in partie["tableaux"]:
                for k, v in t["notes"].items():
                    notes_partie.setdefault(k, v)
            for tableau in partie["tableaux"]:
                if tableau["allergie"] is None:
                    tableau["allergie"] = regle
                else:
                    regle = tableau["allergie"]
                for section in tableau["sections"]:
                    for lo in section.pop("_lignes"):
                        self.actes_de_ligne(partie, tableau, section, lo, notes_partie)
                tableau.pop("_lignes", None)
                tableau["sections"] = [s for s in tableau["sections"] if s["actes"]]
            partie["tableaux"] = [t for t in partie["tableaux"] if t["sections"]]
        return [p for p in self.parties if p["tableaux"]]

    def actes_de_ligne(self, partie, tableau, section, lo, notes_partie):
        mol, dose, reinj = ventiler_cellule(lo["cellule"])
        canon, molecules = libelle_canonique(mol)
        if " + " in canon and len(set(canon.split(" + "))) == 1:
            # même molécule empilée pour deux lignes voisines (« Céfazoline / Céfazoline »)
            canon = canon.split(" + ")[0]
            molecules = [{"nom": canon, "role": "premiere_intention"}]
        if not mol and section["actes"]:
            # pas de cellule propre : cellule fusionnée avec la ligne précédente
            prec = section["actes"][-1]
            mol, dose, reinj = prec["molecule_brute"], prec["dose"], prec["reinjection"]
            canon, molecules = prec["reponse_canonique"], prec["molecules"]
        forces = lo.get("forces_avant", []) + lo["forces"]
        actes = lo["actes"] or [[section["titre"], lo["debut"]]]
        for k, (texte, ln) in enumerate(actes):
            force = forces[k] if len(forces) == len(actes) and len(actes) > 1 else "\n".join(forces)
            libelle = re.sub(r"\s*[*#]+", "", texte).strip(" ,;")
            etoiles = sorted(set(re.findall(r"\*+|#+", " ".join([texte, mol, dose, reinj, force, *lo["encadres"]]))))
            renvois_notes = {}
            for m in etoiles:
                if m in tableau["notes"]:
                    renvois_notes[m] = tableau["notes"][m]
                elif m in notes_partie:
                    renvois_notes[m] = notes_partie[m]
            section["actes"].append(
                {
                    "id": identifiant(partie["id"].lower(), f"{section['titre']}|{libelle}", self.ids),
                    "libelle": libelle,
                    "reponse_canonique": canon,
                    "molecules": molecules,
                    "molecule_brute": mol,
                    "dose": dose,
                    "reinjection": reinj,
                    "force": force,
                    "notes": list(lo["encadres"]),
                    "renvois": etoiles,
                    "renvois_notes": renvois_notes,
                    "population": partie["population"],
                    "source": {"page": None, "bbox": None, "ligne": ln, "lignes": [lo["debut"], lo["fin"]]},
                    "statut": "auto",
                    "alertes": (
                        ["forces différentes pour une même cellule : vérifier la molécule"]
                        if len(actes) > 1 and len(forces) == len(actes) and len(set(forces)) > 1 and " — " in texte + (self.parent or "")
                        else []
                    ),
                }
            )


def construire_arbre_texte(chemin: str | Path, version: str = "") -> dict:
    brut = Path(chemin).read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    lignes = brut.split("\n")
    lecteur = Lecteur(lignes)
    lecteur.lire()
    parties = lecteur.materialiser()
    if not version:
        m = re.search(r"V\d+\.\d+[^\n]*", brut[:5000])
        version = m.group(0).strip() if m else ""
    arbre = {
        "meta": {
            "source": f"RFE SFAR/SPILF Antibioprophylaxie {version} — Champs 2 (adultes) et 3 (pédiatrie)",
            "texte": Path(chemin).name,
            "pdf": None,
            "genere_le": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "extracteur": "texte",
            "synthese_pediatrique": lecteur.synthese,
            "lignes_ignorees": [{"ligne": a, "texte": b} for a, b in lecteur.ignorees],
        },
        "parties": parties,
    }
    signaler_anomalies(arbre)
    for p in parties:
        for t in p["tableaux"]:
            for s in t["sections"]:
                for a in s["actes"]:
                    if a["notes"]:
                        a["alertes"] = [x if x != "encadré à vérifier" else "encadré à vérifier (rattaché d'après le texte)" for x in a["alertes"]]
    return arbre


def main(argv: list[str] | None = None) -> None:
    argv = argv if argv is not None else sys.argv[1:]
    src, sortie = argv[0], Path(argv[1])
    arbre = construire_arbre_texte(src)
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie.write_text(json.dumps(arbre, ensure_ascii=False, indent=1), encoding="utf-8")
    n = sum(1 for _ in iter_actes(arbre))
    print(f"{len(arbre['parties'])} parties, {n} actes -> {sortie}")


if __name__ == "__main__":
    main()
