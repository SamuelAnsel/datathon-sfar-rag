"""Assemblage de l'arbre final : extraction automatique + corrections humaines.

``arbre_auto.json`` (sortie de :mod:`extraction`) n'est jamais modifié à la main.
Les corrections (interface de revue ou pré-revue) sont stockées dans
``corrections.json``, indexées par l'identifiant stable de l'acte, puis
fusionnées ici pour produire ``arbre_sfar.json``. On peut ainsi ré-extraire le
PDF sans perdre la revue humaine.

Format de ``corrections.json`` ::

    {
      "actes": {
        "p38-1a2b3c": {
          "modifs": {"reponse_canonique": "Céfazoline", "dose": "2g IVL"},
          "statut": "validé" | "corrigé" | "rejeté",
          "auteur": "…", "date": "…", "commentaire": "…"
        }
      },
      "ajouts": [{"section_id": "P4.T1.S9", "acte": {…}}],
      "tableaux": {"P2.T1": {"titre": "…", "allergie": "…"}}
    }
"""

from __future__ import annotations

import copy
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from sfar_arbre.extraction import AVIS, PAS_ATB, detecter_molecules, iter_actes

CHAMPS_EDITABLES = (
    "libelle",
    "reponse_canonique",
    "molecule_brute",
    "dose",
    "reinjection",
    "force",
    "notes",
    "allergie_canonique",
    "synonymes",
)
LIBELLES_SPECIAUX = (PAS_ATB, AVIS)


def charger(chemin: str | Path, defaut=None):
    p = Path(chemin)
    if not p.exists():
        return copy.deepcopy(defaut)
    return json.loads(p.read_text(encoding="utf-8"))


def ecrire(chemin: str | Path, donnees) -> None:
    p = Path(chemin)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(donnees, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(p)


# --------------------------------------------------------------------------- allergie
def _ligne_molecules(texte: str) -> str:
    mols = detecter_molecules(texte)
    if not mols:
        return ""
    if re.search(r"\bou\b", texte) and not re.search(r"\+", texte):
        return mols[0]  # « vancomycine ou teicoplanine » : première citée
    return " + ".join(mols)


def regle_allergie(acte: dict, tableau: dict, section: dict) -> dict:
    """Déduit l'antibioprophylaxie en cas d'allergie aux bêtalactamines.

    Ordre de priorité : encadré propre à l'acte, puis règle du tableau
    (« Si céfazoline : … », « Pour les fractures fermées : … »), puis règle
    générale du tableau.
    """
    canon = acte.get("reponse_canonique", "")
    if canon in LIBELLES_SPECIAUX or not canon:
        return {"reponse_canonique": canon, "origine": "sans objet", "texte": "", "conditions": []}
    regle = (tableau.get("allergie") or {}).get("texte", "")
    lignes = [lg.strip() for lg in regle.split("\n")[1:] if lg.strip() and "◉" not in lg]
    base, texte_base = "", ""
    premiere = canon.split(" + ")[0].lower()
    # 1) règle conditionnelle « Si <molécule> : … »
    for lg in lignes:
        m = re.match(r"^si ([^:]+):\s*(.*)", lg, re.I)
        if m and premiere.split("/")[0] in m.group(1).lower():
            base, texte_base = _ligne_molecules(m.group(2)), lg
            break
    # 2) règle par contexte (« Pour les fractures fermées : … »)
    if not base:
        for lg in lignes:
            m = re.match(r"^pour (les )?([^:]+):\s*(.*)", lg, re.I)
            if not m:
                continue
            ctx = m.group(2).lower()
            cible = (section.get("titre", "") + " " + acte.get("libelle", "")).lower()
            if ("fermée" in ctx and "fermée" in cible) or (
                "ouverte" in ctx and ("ouverte" in cible or "plaie" in cible)
            ):
                base, texte_base = _ligne_molecules(m.group(3)), lg
                break
    # 3) règle générale (première ligne portant une molécule)
    if not base:
        for lg in lignes:
            if re.match(r"^si |^pour ", lg, re.I):
                continue
            if detecter_molecules(lg):
                base, texte_base = _ligne_molecules(lg), lg
                break
    origine = "tableau" if base else "inconnue"
    conditions = []
    for note in acte.get("notes", []):
        n = note.replace("’", "'")
        if not re.search(r"allergi", n, re.I):
            continue
        if re.search(r"rajouter gentamicine", n, re.I) and base:
            if "Gentamicine" not in base:
                base = base + " + Gentamicine"
            texte_base += " | " + n
            origine = "encadré"
        elif re.search(r"voie antérieure", n, re.I):
            conditions.append(
                {
                    "si": "voie antérieure",
                    "reponse_canonique": _ligne_molecules(n.split(":")[-1]),
                    "texte": n,
                }
            )
        elif re.search(r"allergie vraie", n, re.I) or re.match(r"^en cas d'allergie", n, re.I):
            alt = _ligne_molecules(n)
            if alt:
                base, texte_base, origine = alt, n, "encadré"
    if acte.get("allergie_canonique"):
        base, origine = acte["allergie_canonique"], "correction"
    return {
        "reponse_canonique": base,
        "origine": origine,
        "texte": texte_base,
        "conditions": conditions,
    }


# --------------------------------------------------------------------------- alertes
def alertes(acte: dict) -> list[str]:
    a = []
    canon = acte.get("reponse_canonique", "")
    if not canon:
        a.append("molécule non reconnue")
    if canon not in LIBELLES_SPECIAUX and canon and not acte.get("dose"):
        a.append("dose manquante")
    if len(acte.get("libelle", "")) < 6:
        a.append("libellé très court")
    if re.search(
        r"(\b\w{1,2}\b ){3}", acte.get("molecule_brute", "") + " " + acte.get("reinjection", "")
    ):
        a.append("texte possiblement fragmenté")
    if acte.get("notes"):
        a.append("encadré à vérifier")
    if any(m.get("role") == "alternative" for m in acte.get("molecules", [])):
        a.append("alternative")
    if acte.get("allergie", {}).get("origine") == "inconnue":
        a.append("règle allergie non résolue")
    return a


# --------------------------------------------------------------------------- fusion
def fusionner(auto: dict, corrections: dict) -> dict:
    arbre = copy.deepcopy(auto)
    corr_actes = corrections.get("actes", {})
    corr_tab = corrections.get("tableaux", {})
    ajouts = copy.deepcopy(corrections.get("ajouts", []))
    for partie in arbre["parties"]:
        for tableau in partie["tableaux"]:
            ct = corr_tab.get(tableau["id"], {})
            if "titre" in ct:
                tableau["titre"] = ct["titre"]
            if "allergie" in ct:
                tableau["allergie"] = {
                    "texte": ct["allergie"],
                    "page": (tableau.get("allergie") or {}).get("page"),
                }
            for aj in ajouts:
                if aj.get("tableau_id") == tableau["id"] and aj.get("section_titre"):
                    if not any(s["titre"] == aj["section_titre"] for s in tableau["sections"]):
                        tableau["sections"].append(
                            {
                                "id": f"{tableau['id']}.S{len(tableau['sections']) + 1}",
                                "titre": aj["section_titre"],
                                "page": aj["acte"].get("source", {}).get("page"),
                                "actes": [],
                            }
                        )
                    aj["section_id"] = next(
                        s["id"] for s in tableau["sections"] if s["titre"] == aj["section_titre"]
                    )
            for section in tableau["sections"]:
                for aj in ajouts:
                    if aj.get("section_id") == section["id"]:
                        nouvel = {
                            "molecules": [],
                            "molecule_brute": "",
                            "dose": "",
                            "reinjection": "",
                            "force": "",
                            "notes": [],
                            "renvois": [],
                            "source": {"page": section["page"], "bbox": None},
                            **aj["acte"],
                        }
                        nouvel.setdefault("statut", "ajouté")
                        section["actes"].append(nouvel)
                gardes = []
                for acte in section["actes"]:
                    c = corr_actes.get(acte["id"])
                    if c:
                        for k, v in c.get("modifs", {}).items():
                            acte[k] = v
                        acte["statut"] = c.get("statut", "corrigé")
                        acte["revue"] = {
                            k: c.get(k) for k in ("auteur", "date", "commentaire") if c.get(k)
                        }
                        if "reponse_canonique" in c.get("modifs", {}) and "molecules" not in c.get(
                            "modifs", {}
                        ):
                            rc = acte["reponse_canonique"]
                            acte["molecules"] = [
                                {
                                    "nom": m,
                                    "role": "association" if " + " in rc else "premiere_intention",
                                }
                                for m in rc.split(" + ")
                                if rc not in LIBELLES_SPECIAUX
                            ]
                    if acte.get("statut") == "rejeté":
                        continue
                    acte["section"] = section["titre"]
                    acte["allergie"] = regle_allergie(acte, tableau, section)
                    acte["alertes"] = alertes(acte)
                    gardes.append(acte)
                section["actes"] = gardes
    arbre["meta"]["fusionne_le"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    arbre["meta"]["stats"] = statistiques(arbre)
    return arbre


def statistiques(arbre: dict) -> dict:
    actes = list(iter_actes(arbre))
    par_statut: dict[str, int] = {}
    for a in actes:
        par_statut[a.get("statut", "auto")] = par_statut.get(a.get("statut", "auto"), 0) + 1
    return {
        "actes": len(actes),
        "par_statut": par_statut,
        "avec_alertes": sum(1 for a in actes if a.get("alertes")),
    }


def construire(dossier: str | Path) -> dict:
    d = Path(dossier)
    auto = charger(d / "arbre_auto.json")
    corrections = charger(d / "corrections.json", {"actes": {}, "ajouts": [], "tableaux": {}})
    arbre = fusionner(auto, corrections)
    ecrire(d / "arbre_sfar.json", arbre)
    return arbre


if __name__ == "__main__":
    from sfar_arbre.chemins import dossier_donnees

    a = construire(dossier_donnees(sys.argv[1] if len(sys.argv) > 1 else None))
    print(json.dumps(a["meta"]["stats"], ensure_ascii=False))
