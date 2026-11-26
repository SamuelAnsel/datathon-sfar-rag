"""Construction hors ligne de l'arbre de décision à partir du PDF des RFE SFAR.

Parcourt les pages du Champ 2 (tableaux par discipline) avec ``pdfplumber`` et
produit un arbre JSON ``Partie > Tableau > Section > Acte``. Chaque acte porte
la molécule, la dose, la réinjection, la force de recommandation, les notes
(``*``, ``**``), la règle allergie applicable et sa source (page + bbox).

Points délicats gérés :

- **cellules fusionnées** : pdfplumber renvoie la cellule fusionnée sur la
  première ligne et ``None`` sur les suivantes ; on propage donc la valeur
  vers le bas (« fill-down ») tant qu'on reste dans la même section ;
- **encadrés superposés** (notes « En cas de … ») : détectés comme petits
  tableaux contenus dans le tableau principal, ils sont retirés du texte des
  cellules et rattachés comme note à l'acte qu'ils recouvrent ;
- **titres en petites capitales** : reconstruits à partir des caractères de
  grande taille triés par abscisse ;
- **règle allergie** : bloc « En cas d'allergie aux bêtalactamines … » placé
  avant chaque tableau.

Usage ::

    sfar-arbre extraire          # donnees/RFE…pdf -> donnees/arbre_auto.json
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pdfplumber

PREMIERE_PAGE = 37
DERNIERE_PAGE = 90
PUCE = ""

COLONNES = ("acte", "molecule", "dose", "reinjection", "force")
ENTETES = {"Molécules": "molecule", "Dose": "dose", "Réinjections": "reinjection", "Force": "force"}

# Libellés canoniques utilisés par le benchmark (ordre = priorité de détection).
MOLECULES = [
    ("Amoxicilline/Clavulanate", r"amoxicilline\s*/\s*(acide\s*)?clavulan"),
    ("Pipéracilline/Tazobactam", r"pip[ée]racilline\s*[/+]\s*tazobactam"),
    ("Triméthoprime/Sulfaméthoxazole", r"trim[ée]thoprime\s*/\s*sulfam[ée]thoxazole"),
    ("Fosfomycine-trométamol", r"fosfomycine"),
    ("Céfazoline", r"c[ée]fazoline"),
    ("Céfoxitine", r"c[ée]foxitine"),
    ("Céfuroxime", r"c[ée]furoxime"),
    ("Ceftriaxone", r"ceftriaxone"),
    ("Ceftazidime", r"ceftazidime"),
    ("Céfotaxime", r"c[ée]fotaxime"),
    ("Ertapénème", r"ertap[ée]n[èe]me"),
    ("Amoxicilline", r"amoxicilline(?!\s*/)"),
    ("Vancomycine", r"vancomycine"),
    ("Teicoplanine", r"teicoplanine"),
    ("Clindamycine", r"clindamycine"),
    ("Gentamicine", r"gentamicine"),
    ("Tobramycine", r"tobramycine"),
    ("Métronidazole", r"m[ée]tronidazole"),
    ("Moxifloxacine", r"moxifloxacine"),
    ("Ciprofloxacine", r"ciprofloxacine"),
    ("Lévofloxacine", r"l[ée]vofloxacine"),
    ("Ofloxacine", r"(?<![a-z])ofloxacine"),
    ("Néomycine", r"n[ée]omycine"),
    ("Érythromycine", r"[ée]rythromycine"),
    ("Doxycycline", r"doxycycline"),
    ("Azithromycine", r"azithromycine"),
    ("Pénicilline", r"p[ée]nicilline"),
]
PAS_ATB = "Pas d'antibioprophylaxie"
AVIS = "Antibioprophylaxie individualisée (avis spécialisé)"


def nettoyer(texte: str | None) -> str:
    """Normalise espaces, apostrophes et puces d'un texte extrait."""
    if not texte:
        return ""
    texte = texte.replace("’", "'").replace(PUCE, "•")
    texte = re.sub(r"[ \t]+", " ", texte)
    return "\n".join(lg.strip() for lg in texte.split("\n") if lg.strip()).strip()


def sans_accents(texte: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", texte) if unicodedata.category(c) != "Mn"
    )


def detecter_molecules(texte: str) -> list[str]:
    """Liste ordonnée (par position) des molécules citées dans ``texte``."""
    trouvees: list[tuple[int, str]] = []
    bas = texte.lower()
    for nom, motif in MOLECULES:
        for m in re.finditer(motif, bas):
            # éviter « amoxicilline » à l'intérieur de « amoxicilline/clavulanate »
            if any(
                debut <= m.start() < debut + 30
                and nom in ("Amoxicilline",)
                and n == "Amoxicilline/Clavulanate"
                for debut, n in trouvees
            ):
                continue
            trouvees.append((m.start(), nom))
    vus, res = set(), []
    for _, nom in sorted(trouvees):
        if nom not in vus:
            vus.add(nom)
            res.append(nom)
    return res


def libelle_canonique(molecule_brute: str) -> tuple[str, list[dict]]:
    """Déduit le libellé canonique et la liste structurée des molécules.

    Returns
    -------
    tuple[str, list[dict]]
        Libellé canonique (ex. ``"Céfazoline"``, ``"Clindamycine + Gentamicine"``,
        ``"Pas d'antibioprophylaxie"``) et liste ``[{"nom", "role"}]``.
    """
    texte = molecule_brute or ""
    if re.search(r"pas d.?antibioprophylaxie", texte, re.I) and not detecter_molecules(
        texte.split("\n")[0]
    ):
        return PAS_ATB, []
    # On ne garde que la partie « principale » (avant une note / un « si … »)
    lignes = re.sub(r"\s*([+/])\s*\n\s*", r" \1 ", texte).split("\n")
    principal, alternative, mode = [], [], "principal"
    au_choix = bool(re.search(r"au choix", texte, re.I))
    veille: list[str] = []
    for ligne in lignes:
        if re.match(r"^la veille", ligne, re.I):
            mode = "veille"
            continue
        if re.match(r"^lors de la chirurgie", ligne, re.I):
            mode = "principal"
            continue
        if re.match(r"^\*|^en cas d|^[-•]?\s*si |^possibilit|^sauf\b", ligne, re.I):
            break
        if re.search(r"\bSAUF\b", ligne):
            (principal if mode == "principal" else alternative).extend(detecter_molecules(ligne.split("SAUF")[0]))
            break
        if mode == "veille":
            veille.extend(detecter_molecules(ligne))
            continue
        if re.match(r"^alternative", ligne, re.I):
            mode = "alternative"
            ligne = re.sub(r"^alternative\s*:?", "", ligne, flags=re.I)
        (principal if mode == "principal" else alternative).extend(detecter_molecules(ligne))
    if not principal and re.search(
        r"à discuter|adaptée à la flore|avis infectiologique|pas possible de recommander", texte, re.I
    ):
        return AVIS, []
    if au_choix:
        roles = [{"nom": m, "role": "au_choix"} for m in principal]
        canon = " ou ".join(principal) + " (au choix)" if len(principal) > 1 else "".join(principal)
    else:
        roles = [
            {"nom": m, "role": "association" if len(principal) > 1 else "premiere_intention"}
            for m in principal
        ]
        canon = " + ".join(principal)
    roles += [{"nom": m, "role": "alternative"} for m in alternative]
    roles = [{"nom": m, "role": "per_os_veille"} for m in veille] + roles
    return canon, roles


@dataclass
class Titre:
    texte: str
    top: float
    taille: float


SIGLES = ("ORL", "BLSE", "PMA")


def casse_phrase(texte: str) -> str:
    """« CHIRURGIE ORL, OPHTALMOLOGIQUE » -> « Chirurgie ORL, ophtalmologique »."""
    t = texte.lower()
    t = t[:1].upper() + t[1:]
    for s in SIGLES:
        t = re.sub(rf"\b{s.lower()}\b", s, t)
    return t


def titres_page(page) -> list[Titre]:
    """Reconstruit les titres en petites capitales (caractères > 15 pt)."""
    gros = [c for c in page.chars if c["size"] > 15]
    if not gros:
        return []
    gros.sort(key=lambda c: c["top"])
    bandes: list[list[dict]] = []
    for c in gros:
        if bandes and abs(c["top"] - bandes[-1][0]["top"]) < 8:
            bandes[-1].append(c)
        else:
            bandes.append([c])
    lignes = []
    for b in bandes:
        b.sort(key=lambda c: c["x0"])
        txt, prec = "", None
        for c in b:
            if prec is not None and c["x0"] - prec["x1"] > 1.5:
                txt += " "
            txt += c["text"]
            prec = c
        lignes.append((b[0]["top"], re.sub(r"\s+", " ", txt).strip()))
    # regrouper les lignes proches (titres sur deux lignes)
    titres: list[Titre] = []
    for top, txt in lignes:
        if not txt.strip(" ,-"):
            continue
        if titres and top - titres[-1].top < 70:
            titres[-1].texte += " " + txt
        else:
            titres.append(Titre(txt, top, 0))
    for t in titres:
        t.texte = re.sub(r"\s+", " ", t.texte.replace(" ,", ",")).strip(" ,")
        t.texte = re.sub(r"\s*-\s*", "-", t.texte)
    return titres


def regles_allergie(page) -> list[tuple[float, str]]:
    """Blocs « En cas d'allergie aux bêtalactamines … » placés hors tableaux."""
    lignes = page.extract_text_lines()
    res = []
    i = 0
    while i < len(lignes):
        t = lignes[i]["text"].replace("’", "'")
        if re.match(r"\s*En cas d'allergie aux b[êe]talactamines, si antibioprophylaxie indiqu", t):
            bloc, top = [t], lignes[i]["top"]
            j = i + 1
            while j < len(lignes) and len(bloc) < 8:
                tj = lignes[j]["text"].replace("’", "'")
                if lignes[j]["top"] - lignes[j - 1]["bottom"] > 30:
                    break
                bloc.append(tj)
                j += 1
                if "(Avis d" in tj or "GRADE" in tj:
                    break
            res.append((top, nettoyer("\n".join(bloc))))
            i = j
        else:
            i += 1
    return res


def notes_page(page, tables: list[tuple], encadres: list[tuple]) -> dict[str, str]:
    """Toutes les notes ``*``/``**``/``***`` de la page, où qu'elles soient.

    - hors tableau (bas de page ou entre deux tableaux) : la ligne qui commence
      par les astérisques, plus les lignes suivantes en petite police ;
    - dans un encadré superposé au tableau : le texte de l'encadré à partir de
      l'astérisque.
    Une note inscrite dans une cellule ordinaire reste dans la cellule.
    """
    notes: dict[str, str] = {}
    courant = None
    bas_prec = 0.0
    lignes = page.extract_text_lines()
    for lg in lignes:
        t = nettoyer(lg["text"])
        cx, cy = (lg["x0"] + lg["x1"]) / 2, (lg["top"] + lg["bottom"]) / 2
        dans_table = any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in tables)
        m = re.match(r"^(\*{1,6})\s*(\S.*)", t)
        if dans_table:
            courant = None
            if m:
                enc = next((e for e in encadres if e[0] - 1 <= lg["x0"] and lg["x1"] <= e[2] + 1 and e[1] - 1 <= cy <= e[3] + 1), None)
                if enc is not None:
                    try:
                        txt = nettoyer(page.crop(enc, strict=False).extract_text())
                    except ValueError:
                        txt = ""
                    i = txt.find(m.group(1))
                    if i >= 0:
                        notes.setdefault(m.group(1), re.sub(r"\s*\n\s*", " ", txt[i + len(m.group(1)):]).strip())
            continue
        if m:
            courant = m.group(1)
            if courant in notes:  # symbole déjà vu sur la page : on garde la première note
                courant = None
                continue
            notes[courant] = m.group(2)
        elif courant and lg["chars"][0]["size"] < 11.5 and lg["top"] - bas_prec < 8:
            notes[courant] += " " + t
        else:
            courant = None
        bas_prec = lg["bottom"]
    return notes


def contenu(b1, b2, marge=2) -> bool:
    return (
        b1[0] >= b2[0] - marge
        and b1[1] >= b2[1] - marge
        and b1[2] <= b2[2] + marge
        and b1[3] <= b2[3] + marge
    )


def roles_colonnes(page, prec: dict[str, float] | None) -> dict[str, float] | None:
    """Abscisse de début de chaque colonne d'après les en-têtes de la page."""
    mots = page.extract_words()
    pos = {}
    for w in mots:
        if w["text"] in ENTETES and ENTETES[w["text"]] not in pos:
            pos[ENTETES[w["text"]]] = w["x0"]
    if len(pos) >= 3:
        pos["acte"] = 0
        return pos
    return prec


def role_cellule(bbox, pos: dict[str, float]) -> str:
    centre = bbox[0] + 4  # le début de cellule suffit
    ordre = sorted(pos.items(), key=lambda kv: kv[1])
    role = "acte"
    for nom, x in ordre:
        if centre >= x - 12:
            role = nom
    return role


def _centre_dans(o, bbox, marge=0.5) -> bool:
    cx = (o.get("x0", 0) + o.get("x1", 0)) / 2
    cy = (o.get("top", 0) + o.get("bottom", 0)) / 2
    return bbox[0] - marge <= cx <= bbox[2] + marge and bbox[1] - marge <= cy <= bbox[3] + marge


_CENTRES_MOTS: dict[int, dict[tuple, tuple[float, float]]] = {}


def _centre_mot(page, c) -> tuple[float, float]:
    """Centre du mot auquel appartient le caractère ``c`` (cache par page).

    Le texte d'une colonne commence souvent 2-3 pt avant le trait vertical :
    on affecte donc les caractères à une cellule selon le centre de leur mot.
    """
    cle = page.page_number
    if cle not in _CENTRES_MOTS:
        table = {}
        for w in page.extract_words(return_chars=True):
            # le texte commence ~2-3 pt avant le trait de sa colonne : on
            # repère le mot par son centre décalé de 3 pt vers la droite
            centre = ((w["x0"] + w["x1"]) / 2 + 3, (w["top"] + w["bottom"]) / 2)
            for ch in w["chars"]:
                table[(round(ch["x0"], 2), round(ch["top"], 2), ch["text"])] = centre
        _CENTRES_MOTS[cle] = table
    return _CENTRES_MOTS[cle].get(
        (round(c["x0"], 2), round(c["top"], 2), c["text"]),
        ((c["x0"] + c["x1"]) / 2, (c["top"] + c["bottom"]) / 2),
    )


def texte_zone(page, bbox) -> str:
    """Texte des mots dont le centre tombe dans ``bbox``."""
    if bbox is None:
        return ""

    def garder(o):
        if o.get("object_type") != "char":
            return True
        x, y = _centre_mot(page, o)
        return bbox[0] - 0.5 <= x <= bbox[2] + 0.5 and bbox[1] - 0.5 <= y <= bbox[3] + 0.5

    sous = page.filter(garder)
    try:
        return nettoyer(sous.crop(bbox, strict=False).extract_text())
    except ValueError:
        return ""


def _couvrante(cells, x, y):
    """Plus petite cellule contenant le point (x, y)."""
    cands = [c for c in cells if c[0] - 1 <= x <= c[2] + 1 and c[1] - 1 <= y <= c[3] + 1]
    if not cands:
        return None
    return min(cands, key=lambda c: (c[2] - c[0]) * (c[3] - c[1]))


def decouper_actes(texte: str, parent: str | None = None) -> tuple[list[str], str | None]:
    """Découpe le texte « Actes » d'une unité en actes individuels.

    ``•`` introduit un acte, ``o`` un sous-cas (ex. « Durée ≤ 2h ») qui est
    préfixé par l'acte parent (éventuellement hérité de l'unité précédente).

    Returns
    -------
    tuple[list[str], str | None]
        Les actes et le dernier acte parent (pour l'unité suivante).
    """
    principaux: list[list] = []  # [libelle, [sous-cas]]
    for ligne in texte.split("\n"):
        ligne = ligne.strip()
        if not ligne:
            continue
        if ligne.startswith("•"):
            principaux.append([ligne.lstrip("• ").strip(), []])
        elif re.match(r"^o\s", ligne):
            if not principaux:
                principaux.append([parent or "", []])
            principaux[-1][1].append(ligne[1:].strip())
        elif principaux and principaux[-1][1]:
            principaux[-1][1][-1] += " " + ligne
        elif principaux:
            principaux[-1][0] += " " + ligne
        else:
            principaux.append([ligne, []])
    actes = []
    for lib, sous in principaux:
        lib = re.sub(r"\s+", " ", lib).strip()
        if sous:
            base = lib.rstrip(" :")
            actes += [
                f"{base} — {re.sub(chr(92) + 's+', ' ', s).strip()}".strip(" —") for s in sous
            ]
        elif lib:
            actes.append(lib)
        parent = lib.rstrip(" :") or parent
    return actes, parent


def _fusionner_suites(page, unites: list[dict]) -> list[dict]:
    """Regroupe les cellules « Molécules » successives d'un même acte quand la
    seconde prolonge la première (« Lors de la chirurgie », « Alternative »,
    « Si allergie », « ou » d'un choix multiple)."""
    res: list[dict] = []
    for u in unites:
        prec = res[-1] if res else None
        if (
            u["type"] == "unite"
            and prec is not None
            and prec["type"] == "unite"
            and prec["cellules"]["acte"] == u["cellules"]["acte"]
        ):
            debut = texte_zone(page, u["cellules"]["molecule"])
            if (
                re.match(
                    r"^(lors de la chirurgie|alternative|si allergie|ou\b|céf|amox)", debut, re.I
                )
                and not re.match(r"^PAS D", texte_zone(page, prec["cellules"]["molecule"]))
                and (
                    re.match(r"^(lors|alternative|si allergie|ou\b)", debut, re.I)
                    or re.search(r"au choix", texte_zone(page, prec["cellules"]["molecule"]), re.I)
                )
            ):
                prec["y1"] = u["y1"]
                prec.setdefault("molecules_suite", []).append(u["cellules"]["molecule"])
                for r, cs in u["toutes"].items():
                    for c in cs:
                        if c not in prec["toutes"].setdefault(r, []):
                            prec["toutes"][r].append(c)
                continue
        res.append(u)
    return res


def _scinder_unite(page, u: dict) -> list[dict]:
    """Scinde une unité dont la cellule « Molécules » contient à la fois
    « PAS D'ANTIBIOPROPHYLAXIE » et une molécule à des hauteurs différentes
    (sous-cas « o Durée ≤ 2h / o Durée > 2h » sans trait horizontal)."""
    if u["type"] != "unite":
        return [u]
    mol = u["cellules"]["molecule"]
    y0, y1 = max(mol[1], u["y0"]), min(mol[3], u["y1"])
    zone = page.filter(
        lambda o: o.get("object_type") != "char" or _centre_dans(o, (mol[0], y0, mol[2], y1))
    )
    ancres = []
    for lg in zone.crop((mol[0], y0, mol[2], y1), strict=False).extract_text_lines():
        t = lg["text"].replace("’", "'")
        if re.match(r"^\s*PAS D'A", t, re.I):
            ancres.append(((lg["top"] + lg["bottom"]) / 2, "pas"))
        elif re.match(r"^\s*alternative", t, re.I):
            ancres.append(((lg["top"] + lg["bottom"]) / 2, "alt"))
        elif detecter_molecules(t) and re.match(r"^\s*[A-ZÉ]", t):
            ancres.append(((lg["top"] + lg["bottom"]) / 2, "mol"))
    types = [a[1] for a in ancres if a[1] != "alt"]
    if "pas" not in types or "mol" not in types:
        return [u]
    coupes, prec, dernier_y = [], None, 0.0
    for y, genre in ancres:
        if genre == "alt":
            prec = "mol"
            continue
        if prec is not None and genre != prec:
            coupes.append((dernier_y + y) / 2)
        prec, dernier_y = genre, y
    bornes = [u["y0"], *coupes, u["y1"]]
    res = []
    for a, b in zip(bornes, bornes[1:]):
        v = dict(u)
        v["y0"], v["y1"], v["clip"] = a, b, (a, b)
        res.append(v)
    return res


def unites_table(page, page_filtree, table, pos_col, encadres) -> list[dict]:
    """Découpe un tableau en lignes-titres (sections) et unités de prescription.

    Une unité = suite de lignes de la grille partageant la même cellule
    « Molécules » (gère les cellules fusionnées dans les deux sens).
    """
    cells = [tuple(c) for c in table.cells]
    x_droite = table.bbox[2]
    sondes = {
        r: (table.bbox[0] + 3 if r == "acte" else pos_col[r] + 3)
        for r in COLONNES
        if r == "acte" or r in pos_col
    }
    sortie: list[dict] = []
    courant = None
    bords = sorted({round(c[1], 1) for c in cells} | {round(c[3], 1) for c in cells})
    bandes = [(a, b) for a, b in zip(bords, bords[1:]) if b - a > 1.5]
    for y0, y1 in bandes:
        y = (y0 + y1) / 2
        cov = {r: _couvrante(cells, x, y) for r, x in sondes.items()}
        acte = cov.get("acte")
        if acte is None:
            continue
        if acte[2] >= x_droite - 5:  # cellule pleine largeur : titre / en-tête / vide
            txt = texte_zone(page_filtree, (acte[0], y0, acte[2], y1))
            courant = None
            if txt and not re.search(r"Actes chirurgicaux|GRADE|Avis d|IVL", txt):
                sortie.append({"type": "section", "titre": re.sub(r"\s*\n\s*", " ", txt)})
            continue
        mol = cov.get("molecule")
        if mol is None or mol == acte:
            continue
        if courant is not None and courant["cellules"]["molecule"] == mol:
            courant["y1"] = y1
            for r, c in cov.items():
                if c is not None and c not in courant["toutes"].setdefault(r, []):
                    courant["toutes"][r].append(c)
            continue
        courant = {
            "type": "unite",
            "y0": y0,
            "y1": y1,
            "x_acte": (acte[0], acte[2]),
            "cellules": cov,
            "toutes": {r: [c] for r, c in cov.items() if c is not None},
        }
        sortie.append(courant)
    sortie = _fusionner_suites(page_filtree, sortie)
    sortie = [v for u in sortie for v in _scinder_unite(page_filtree, u)]
    # entête du tableau (lignes « Actes chirurgicaux … ») -> ignorées
    res = []
    for u in sortie:
        if u["type"] == "section":
            res.append(u)
            continue
        bbox_u = (table.bbox[0], u["y0"], table.bbox[2], u["y1"])
        texte_acte = texte_zone(page_filtree, (u["x_acte"][0], u["y0"], u["x_acte"][1], u["y1"]))
        if re.search(r"Actes chirurgicaux|^Nomenclature$", texte_acte):
            continue
        mol_cell = u["cellules"]["molecule"]
        clip = u.get("clip")

        def _t(c):
            if clip:
                c = (c[0], max(c[1], clip[0]), c[2], min(c[3], clip[1]))
            return texte_zone(page_filtree, c)

        vals = {
            "molecule": "\n".join([_t(mol_cell)] + [_t(c) for c in u.get("molecules_suite", [])])
        }
        for r in ("dose", "reinjection", "force"):
            morceaux = []
            for c in u["toutes"].get(r, []):
                if c == mol_cell or c == u["cellules"]["acte"] or c in u.get("molecules_suite", []):
                    continue
                t = _t(c)
                if t and t not in morceaux:
                    morceaux.append(t)
            vals[r] = "\n".join(morceaux)
        if (
            clip
            and "dose" in pos_col
            and mol_cell[2] > pos_col["dose"] + 5
            and not re.match(r"^PAS D", vals["molecule"])
        ):
            # cellule large (molécule + dose + réinjection sans séparateur) : découpe par colonnes
            xs = [
                mol_cell[0],
                pos_col["dose"] - 2,
                pos_col.get("reinjection", pos_col["dose"] + 40) - 2,
                mol_cell[2],
            ]
            for r, (a, b) in zip(("molecule", "dose", "reinjection"), zip(xs, xs[1:])):
                t = texte_zone(page_filtree, (a, clip[0], b, clip[1]))
                if t:
                    vals[r] = t
        notes = [
            re.sub(r"\s*\n\s*", " ", nettoyer(page.crop(e, strict=False).extract_text()))
            for e in encadres
            if bbox_u[1] - 2 <= (e[1] + e[3]) / 2 <= bbox_u[3] + 2
        ]
        if vals["molecule"].startswith("Molécules"):
            continue
        if (
            "•" not in texte_acte
            and not detecter_molecules(vals["molecule"])
            and not vals["force"]
            and not re.match(r"^PAS D", vals["molecule"])
        ):
            # titre de section découpé en plusieurs cellules
            titre = " ".join(
                t for t in (texte_acte, vals["molecule"], vals["dose"], vals["reinjection"]) if t
            )
            res.append({"type": "section", "titre": re.sub(r"\s+", " ", titre)})
            continue
        res.append(
            {"type": "unite", "acte": texte_acte, "bbox": list(bbox_u), "notes": notes, **vals}
        )
    return res


def identifiant_acte(page: int, libelle: str, vus: set[str]) -> str:
    """Identifiant stable (page + empreinte du libellé) pour rattacher les
    corrections humaines même après une ré-extraction."""
    cle = re.sub(r"[^a-z0-9]+", " ", sans_accents(libelle.lower())).strip()
    base = f"p{page}-{hashlib.sha1(cle.encode()).hexdigest()[:6]}"
    ident, n = base, 2
    while ident in vus:
        ident, n = f"{base}-{n}", n + 1
    vus.add(ident)
    return ident


def construire_arbre(chemin_pdf: str | Path) -> dict:
    pdf = pdfplumber.open(str(chemin_pdf))
    parties: list[dict] = []
    partie = tableau = section = None
    pos_col = None
    compteur = 0
    ids_vus: set[str] = set()
    notes_par_page: dict[int, dict[str, str]] = {}

    def nouveau_tableau(titre: str, page: int):
        nonlocal tableau, section
        tableau = {
            "id": f"{partie['id']}.T{len(partie['tableaux']) + 1}",
            "titre": titre,
            "page": page,
            "allergie": None,
            "notes": {},
            "sections": [],
        }
        partie["tableaux"].append(tableau)
        section = None

    def nouvelle_section(titre: str, page: int):
        nonlocal section
        if tableau is None:
            nouveau_tableau(partie["titre"], page)
        section = {
            "id": f"{tableau['id']}.S{len(tableau['sections']) + 1}",
            "titre": titre,
            "page": page,
            "actes": [],
        }
        tableau["sections"].append(section)

    for num in range(PREMIERE_PAGE, DERNIERE_PAGE + 1):
        page = pdf.pages[num - 1]
        # --- événements de la page, triés verticalement -------------------
        evenements: list[tuple[float, str, object]] = []
        for t in titres_page(page):
            if t.texte.startswith("CHAMP"):
                continue
            evenements.append((t.top, "titre", t.texte))
        for top, regle in regles_allergie(page):
            evenements.append((top, "allergie", regle))

        tables = page.find_tables()
        principales = [
            t for t in tables if not any(o is not t and contenu(t.bbox, o.bbox) for o in tables)
        ]
        encadres = [t.bbox for t in tables if t not in principales]
        # encadrés dessinés (rectangles tracés non remplis) superposés au tableau
        for r in page.rects:
            bb = (r["x0"], r["top"], r["x1"], r["bottom"])
            if r["stroke"] and not r["fill"] and r["width"] > 80 and 8 < r["height"] < 120:
                if any(contenu(bb, t.bbox) for t in principales) and not any(
                    contenu(bb, e, 1) for e in encadres
                ):
                    encadres.append(bb)
        for t in principales:
            evenements.append((t.bbox[1], "table", t))
        evenements.sort(key=lambda e: e[0])

        bbox_enc = list(encadres)
        page_filtree = page.filter(
            lambda o: (
                not any(
                    contenu(
                        (o.get("x0", 0), o.get("top", 0), o.get("x1", 0), o.get("bottom", 0)), b, 0
                    )
                    for b in bbox_enc
                )
            )
        )
        notes_par_page[num] = notes_page(page, [t.bbox for t in principales], encadres)

        for _, genre, objet in evenements:
            if genre == "titre":
                m = re.match(r"PARTIE (\d+)\s*:\s*(.*)", objet)
                if m:
                    partie = {
                        "id": f"P{m.group(1)}",
                        "numero": int(m.group(1)),
                        "titre": casse_phrase(m.group(2).strip()),
                        "page": num,
                        "tableaux": [],
                    }
                    parties.append(partie)
                    tableau = section = None
                elif partie is not None:
                    nouveau_tableau(casse_phrase(objet.strip()), num)
            elif genre == "allergie" and partie is not None:
                if tableau is None or tableau["sections"]:
                    # règle placée avant le tableau : rattachée au tableau courant
                    # s'il n'a pas encore de lignes, sinon à un nouveau tableau
                    if tableau is None:
                        nouveau_tableau(partie["titre"], num)
                tableau["allergie"] = {"texte": objet, "page": num}
            elif genre == "table" and partie is not None:
                pos_col = roles_colonnes(page, pos_col)
                if pos_col is None:
                    continue
                for u in unites_table(page, page_filtree, objet, pos_col, encadres):
                    if u["type"] == "section":
                        nouvelle_section(u["titre"], num)
                        continue
                    if section is None:
                        nouvelle_section(tableau["titre"] if tableau else partie["titre"], num)
                    u["page"] = num
                    section.setdefault("_unites", []).append(u)
        if tableau is not None:
            for k, v in notes_par_page[num].items():
                tableau["notes"].setdefault(k, {"texte": v, "page": num})

    # --- matérialisation des actes ------------------------------------------
    for partie in parties:
        regle_partie = next((t["allergie"] for t in partie["tableaux"] if t["allergie"]), None)
        for tableau in partie["tableaux"]:
            if tableau["allergie"] is None:
                tableau["allergie"] = regle_partie
            else:
                regle_partie = tableau["allergie"]
            for section in tableau["sections"]:
                parent = None
                for u in section.pop("_unites", []):
                    canon, molecules = libelle_canonique(u["molecule"])
                    actes, parent = decouper_actes(u["acte"], parent)
                    for libelle in actes:
                        compteur += 1
                        libelle_net = re.sub(r"\s*\*+", "", libelle).strip()
                        ident = identifiant_acte(u["page"], libelle_net, ids_vus)
                        # renvois : astérisques du libellé et de toutes les colonnes de l'unité
                        etoiles = sorted(set(re.findall(
                            r"\*+",
                            " ".join([libelle, u["molecule"], u["dose"], u["reinjection"], u["force"], *u["notes"]]),
                        )))
                        renvois_notes = {}
                        for k in etoiles:
                            # note de la même page, sinon des deux pages suivantes (fin du tableau)
                            for pg in (u["page"], u["page"] + 1, u["page"] + 2):
                                if k in notes_par_page.get(pg, {}):
                                    renvois_notes[k] = {"texte": notes_par_page[pg][k], "page": pg}
                                    break
                        section["actes"].append(
                            {
                                "id": ident,
                                "libelle": libelle_net,
                                "reponse_canonique": canon,
                                "molecules": molecules,
                                "molecule_brute": u["molecule"],
                                "dose": u["dose"],
                                "reinjection": u["reinjection"],
                                "force": u["force"],
                                "notes": u["notes"],
                                "renvois": etoiles,
                                "renvois_notes": renvois_notes,
                                "source": {
                                    "page": u["page"],
                                    "bbox": [round(x, 1) for x in u["bbox"]],
                                },
                                "statut": "auto",
                                "alertes": [],
                            }
                        )
            tableau["sections"] = [s for s in tableau["sections"] if s["actes"]]
        partie["tableaux"] = [t for t in partie["tableaux"] if t["sections"]]

    arbre = {
        "meta": {
            "source": "RFE SFAR Antibioprophylaxie V2.0 (22/05/2024) — Champ 2",
            "pdf": Path(chemin_pdf).name,
            "genere_le": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "extracteur": "pdfplumber",
        },
        "parties": parties,
    }
    signaler_anomalies(arbre)
    return arbre


def signaler_anomalies(arbre: dict) -> None:
    """Ajoute des alertes sur les actes suspects, pour guider la revue humaine."""
    for acte in iter_actes(arbre):
        a = acte["alertes"]
        if not acte["reponse_canonique"]:
            a.append("molécule non reconnue")
        if acte["reponse_canonique"] != PAS_ATB and not acte["dose"]:
            a.append("dose manquante")
        if len(acte["libelle"]) < 6:
            a.append("libellé très court")
        if re.search(r"\b\w{1,2}\b \w{1,2}\b \w{1,2}\b", acte["molecule_brute"]):
            a.append("texte possiblement fragmenté")
        if acte["notes"]:
            a.append("encadré à vérifier")
        if acte["molecules"] and any(m["role"] == "alternative" for m in acte["molecules"]):
            a.append("alternative")
        manquants = [k for k in acte.get("renvois", []) if k not in acte.get("renvois_notes", {})]
        if manquants:
            a.append("renvoi sans note : " + " ".join(manquants))


def iter_actes(arbre: dict):
    for p in arbre["parties"]:
        for t in p["tableaux"]:
            for s in t["sections"]:
                yield from s["actes"]


def main(argv: list[str] | None = None) -> None:
    argv = argv if argv is not None else sys.argv[1:]
    pdf, sortie = argv[0], Path(argv[1])
    arbre = construire_arbre(pdf)
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie.write_text(json.dumps(arbre, ensure_ascii=False, indent=1), encoding="utf-8")
    n = sum(1 for _ in iter_actes(arbre))
    print(f"{len(arbre['parties'])} parties, {n} actes -> {sortie}")


if __name__ == "__main__":
    main()
