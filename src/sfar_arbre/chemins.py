"""Emplacement des données (référentiel source, arbre, corrections, benchmark).

Deux jeux de données :

- ``donnees-v3.1/`` (défaut) : référentiel V3.1, arbre extrait de l'export texte
  ``RFE-antibioprophylaxie-V3.1.txt`` (Champs 2 adultes et 3 pédiatrie), et le
  benchmark V3.1 (171 questions, réponses et citations revues) ;
- ``donnees/`` : référentiel V2.0 (PDF), et le benchmark historique (réponses V2.0).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

NOM_PDF = "RFE-antibioprophylaxie-SFAR-v2.0.pdf"
DOSSIERS_DEFAUT = ("donnees-v3.1", "donnees")
NOM_BENCH = "benchmark.json"


def dossier_donnees(explicite: str | Path | None = None) -> Path:
    """``--donnees`` > variable ``SFAR_DONNEES`` > ``./donnees-v3.1`` > ``./donnees``."""
    if explicite or os.environ.get("SFAR_DONNEES"):
        d = Path(explicite or os.environ["SFAR_DONNEES"]).resolve()
    else:
        d = next((Path(n).resolve() for n in DOSSIERS_DEFAUT if (Path(n) / "arbre_auto.json").exists()), Path(DOSSIERS_DEFAUT[0]).resolve())
    if not (d / "arbre_auto.json").exists():
        raise SystemExit(f"Dossier de données introuvable ou incomplet : {d} (arbre_auto.json manquant)")
    return d


def meta(d: Path) -> dict:
    for nom in ("arbre_sfar.json", "arbre_auto.json"):
        if (d / nom).exists():
            return json.loads((d / nom).read_text(encoding="utf-8")).get("meta") or {}
    return {}


def referentiel(d: Path) -> Path | None:
    """Document source du dossier : le PDF s'il existe, sinon l'export texte (V3.x)."""
    m = meta(d)
    for nom in (m.get("pdf"), NOM_PDF, m.get("texte")):
        if nom and (d / Path(nom).name).exists():
            return d / Path(nom).name
    txt = sorted(d.glob("RFE-*.txt"))
    return txt[0] if txt else None


def pdf_source(d: Path) -> Path | None:
    r = referentiel(d)
    return r if r and r.suffix.lower() == ".pdf" else None


def fichier_benchmark(d: Path) -> Path:
    """Questions du benchmark : celles du dossier de données, sinon celles de ``donnees/`` (V2.0)."""
    if (d / NOM_BENCH).exists():
        return d / NOM_BENCH
    for base in (d.parent, Path.cwd()):
        if (base / "donnees" / NOM_BENCH).exists():
            return base / "donnees" / NOM_BENCH
    return d / NOM_BENCH
