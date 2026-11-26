# Référentiel V3.1 (juillet 2026) : arbre structuré

- `RFE-antibioprophylaxie-V3.1.txt` : export texte du PDF V3.1, sans les codes CCAM (source).
- `arbre_auto.json` : arbre extrait automatiquement avec `sfar-arbre extraire-texte`.
- `arbre_sfar.json` : arbre fusionné avec `corrections.json` (vide pour l'instant), avec les règles d'allergie résolues.

Structure : Partie > Tableau > Section > Acte, comme en V2.0. Nouveaux champs :

- partie : `champ` (2 ou 3), `population` (`adulte`, `enfant`, `nouveau-né`) et `consignes`
  (par exemple « posologies pour l'enfant de moins de 50 kg ; au-delà, se référer au tableau adulte ») ;
- identifiants de partie : `P1`…`P9` pour les adultes, `E1`…`E9` pour la pédiatrie (E9 = néonatalogie) ;
- acte : `population`, et `source.ligne` / `source.lignes` (lignes dans le .txt) ; `source.page` vaut `null`
  tant que le PDF V3.1 n'est pas fourni ;
- tableau : `remarques` (paragraphes pleine largeur sous un tableau) ;
- meta : `synthese_pediatrique` (tableau de synthèse des posologies pour les moins de 50 kg) et
  `lignes_ignorees` (fragments de mise en page non rattachés, à relire).

Régénérer : `sfar-arbre extraire-texte RFE-antibioprophylaxie-V3.1.txt --donnees donnees-v3.1`,
puis `sfar-arbre fusionner --donnees donnees-v3.1`.
