# sfar-arbre

Arbre de décision des RFE SFAR/SPILF « Antibioprophylaxie », **référentiel V3.1
par défaut** (Champ 2 adultes et Champ 3 pédiatrie, tableaux par spécialité ;
la V2.0 de 2024 reste disponible), interrogé par un **LLM de la passerelle LibreDataHub** (via le
helper `ldh_llm`, facturé au projet) ou, hors plateforme, par un LLM local
(llama-server ou tout serveur compatible OpenAI), avec une **interface web de revue/correction** de l'arbre
et un **benchmark** sur les 171 questions.

Deux arbres sont fournis déjà construits : **aucune extraction n'est
nécessaire** pour démarrer.

| Dossier | Référentiel | Actes | Source affichée |
|---|---|---|---|
| `donnees-v3.1/` (**défaut**) | V3.1, Champs 2 (adultes, parties `P1`–`P9`) et 3 (pédiatrie `E1`–`E8`, néonatalogie `E9`) | 723, à relire | export texte, ligne par ligne |
| `donnees/` | V2.0 (2024), Champ 2 | 430, relus | PDF, page par page |

Choisir l'autre : `--donnees donnees` (ou `export SFAR_DONNEES=donnees`).
Chaque dossier a son **benchmark** (les mêmes 171 questions) :
`donnees-v3.1/benchmark.json` a des réponses revues pour la V3.1 et les citations
du PDF V3.1. `donnees/benchmark.json` garde les réponses V2.0 d'origine.

### Benchmark V3.1

Il est tiré du benchmark enrichi (`donnees-v3.1/benchmark_enrichi.jsonl`, schéma 2.0 :
questions éventuellement reformulées, réponse de référence, citations exactes du PDF
V3.1, évolution depuis la V2.0) par `sfar-arbre importer-benchmark` :

- **160 questions notées** (129 ouvertes, 31 QCM). La réponse attendue (`réponse`) est
  écrite dans le vocabulaire de l'arbre (« Amoxicilline/Clavulanate », « Pas
  d'antibioprophylaxie »…). Elle diffère de la V2.0 pour Q20, Q28, Q37, Q42, Q58, Q131
  (ouvertes) et Q158 (QCM B → A).
- **11 questions « demander une précision »** (`comportement = "precision"` : âge,
  geste ou contexte manquant). Elles n'ont pas de réponse unique et sont exclues de
  la notation. Elles restent dans le fichier avec leur référence.
- Champs ajoutés par question : `reference` (réponse courte) et
  `reference_detaillee`, `reponse_v2`, `question_modifiee`, `evolution`
  (`unchanged`, `editorial_only`, `clinically_changed`…), `population`, `categorie`,
  `difficulte` et `sources` (page du PDF, section, ligne du tableau, lecture de la
  cellule, citation exacte).
- `verite.json` : 156 questions pré-remplies en **proposé**. Les lignes de l'arbre
  sont retrouvées à partir des citations, dans l'export texte puis par ressemblance
  du libellé. Une entrée déjà **validée** n'est jamais écrasée par une
  réimportation.

```bash
sfar-arbre importer-benchmark donnees-v3.1/benchmark_enrichi.jsonl   # régénère benchmark.json + verite.json
sfar-arbre bench --donnees donnees            # ancien benchmark (réponses V2.0) sur l'arbre V2.0
```

Le rapport et l'onglet **Résultats** affichent, pour chaque question, la
référence V3.1 et les citations du PDF (pages).

## Principe

```
question ──► (1) LLM : formalisation ──► requêtes d'acte au vocabulaire de l'arbre
                                           (+ spécialité, allergie, contexte)
          ──► (2) recherche dans l'arbre ──► k lignes candidates par requête
                                           (BM25 + trigrammes, aucune règle métier)
          ──► (3) LLM : revue des candidats ──► choix des lignes + réponse
          ──► (4) réponse + source (partie › tableau › section › acte, page)
```

Le LLM ne désigne jamais un élément de l'arbre par son texte : à l'étape 1 il
donne la zone par **identifiant court** (`P7`, `P7.T1`, `P7.T1.S8`), à
l'étape 3 il choisit les lignes par **étiquette** (`C1`, `C2`…). Ces champs
sont des `enum` dans le schéma JSON, donc contraints par la grammaire de
llama-server ou par le `json_schema` de la passerelle. Les champs texte sont courts et ne peuvent contenir ni
guillemet, ni antislash, ni retour à la ligne : le modèle ne peut donc pas
glisser du JSON dans une chaîne. Si la sortie est
quand même tronquée (`max_tokens` atteint), l'erreur le dit explicitement.

Deux garde-fous génériques, sans règle métier : quand la question ne donne
qu'une requête, les 3 meilleurs candidats pour la question brute sont ajoutés
à ceux de la requête formalisée (une reformulation infidèle ne fait pas
disparaître l'acte) ; une réponse ouverte qui ne diffère d'un libellé
canonique que par la typographie (apostrophe ’, casse, point final) est
remplacée par ce libellé.

Aucune analyse « sur mesure » des questions ni des réponses : le LLM fait
tout le raisonnement, l'arbre sert de base de connaissances vérifiée. Les
prompts sont dans `src/sfar_arbre/pipeline.py` (en tête de fichier).

À l'étape 3, le LLM voit pour chaque ligne : la réponse canonique, les
molécules et leur rôle, dose/réinjection, la conduite en cas d'allergie aux
bêtalactamines (avec ses conditions), les notes et renvois du tableau. Il
reçoit aussi les 2 recommandations générales R1.x (Champ 1) les plus proches
de la question (désactivable avec `--sans-r1`), lues dans le PDF (V2.0) ou
dans l'export texte (V3.1).

Avec la V3.1, l'arbre montré au LLM indique la population de chaque partie
(`[adulte]`, `[enfant]`, `[nouveau-né]`) et le prompt de formalisation précise
que les parties `E` concernent l'enfant (sans précision d'âge : l'adulte).
Chaque ligne candidate porte sa population et, en pédiatrie, les consignes
de la partie (posologies pour moins de 50 kg, dose maximale). La source citée
devient « RFE SFAR V3.1, P1 … (ligne N) ».

## Installation sur LibreDataHub (datathon)

Python 3.13 (celui de Jupyter, Code-server et Terminal). Pas de venv : le
module `ldh_llm` est fourni par la plateforme et ne serait pas visible depuis
un environnement virtuel. On installe donc avec `pip install --user`, qui
persiste entre les redémarrages.

```bash
cd ~/datathon_ldh_rag-sfar/public/samuel_rag
unzip sfar-arbre-ldh-v3.1.zip && cd sfar-arbre
pip install --user -e ".[dev]"        # ".[dev]" ajoute pytest
```

**`sfar-arbre: command not found` ?** pip installe les commandes dans
`~/.local/bin`, qui n'est pas dans le `PATH` par défaut. Au choix :

```bash
export PATH="$HOME/.local/bin:$PATH"                          # pour ce terminal
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc      # pour les suivants
python -m sfar_arbre verifier-llm                             # sans toucher au PATH
```

`python -m sfar_arbre …` accepte exactement les mêmes sous-commandes que
`sfar-arbre …` (y compris dans une cellule Jupyter : `!python -m sfar_arbre …`).

Dépendances : `pdfplumber` (qui apporte `pypdfium2` et `Pillow`), pour les
pages du PDF dans l'interface de revue et les R1.x, et `openai` (le client
renvoyé par `ldh_llm`, déjà présent sur la plateforme). Aucun paquet système
(`apt`) n'est nécessaire.

Les commandes se lancent depuis le dossier du projet (les dossiers `donnees-v3.1/` puis `donnees/`
sont trouvés automatiquement). Ailleurs : `--donnees /chemin/donnees` ou
`export SFAR_DONNEES=/chemin/donnees`.

Tests (sans appel LLM, la passerelle est simulée) : `python -m pytest -q`.

### Hors plateforme

Python ≥ 3.10, venv possible, mais `ldh_llm` n'existe pas : utiliser un
serveur local avec `--fournisseur http` (voir plus bas).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
export SFAR_LLM_FOURNISSEUR=http
```

## 1. Le LLM : passerelle LibreDataHub (`ldh_llm`)

Par défaut (`--fournisseur ldh`), **tous les appels LLM** passent par
`ldh_llm.client(projet)`, un client `openai.OpenAI` branché sur la passerelle
de LibreDataHub et facturé au projet, avec ses quotas.

- **Projet facturé** : `--projet <projet>`, sinon la variable
  `LDH_LLM_PROJECT`, sinon le premier de `ldh_llm.projects()`.
- **Modèle** : `--modele <nom>` (ou `SFAR_LLM_MODELE`), sinon le premier
  modèle de chat de `ldh_llm.models(projet)` (les modèles d'embedding sont
  écartés).

```bash
python -c "import ldh_llm; print(ldh_llm.projects())"            # vos projets
python -c "import ldh_llm; print(ldh_llm.models('rag-sfar'))"    # modèles d'un projet (nom à adapter)

sfar-arbre verifier-llm                                  # projet et modèle par défaut
sfar-arbre verifier-llm --projet rag-sfar --modele qwen3:8b
export LDH_LLM_PROJECT=rag-sfar SFAR_LLM_MODELE=qwen3:8b # pour toutes les commandes suivantes
```

`verifier-llm` affiche le projet, le modèle, la liste des modèles du projet
et fait un appel JSON de test.

**Compatibilité des modèles.** Le pipeline envoie des paramètres utiles aux
modèles locaux (`chat_template_kwargs` pour couper ou activer la réflexion,
`top_k`, `response_format: json_schema`). Si le modèle choisi les refuse
(HTTP 400, fréquent sur les modèles cloud), le client les retire
automatiquement, dans l'ordre : paramètres locaux, puis `json_schema` →
`json_object` → JSON extrait du texte ; `max_tokens` → `max_completion_tokens`.
Le retrait est mémorisé pour les appels suivants et `verifier-llm` l'affiche.

Un **HTTP 500 persistant** (`Hosted_vllmException - Internal server error`
derrière LiteLLM) est traité de la même façon : vLLM le renvoie quand la
grammaire JSON ne compile pas. Le client retire alors, dans l'ordre, les
motifs regex du schéma (`pattern`, les `enum` restent), puis passe en
`json_object` ; `chat_template_kwargs` (qui coupe la réflexion de Qwen3)
n'est retiré qu'en dernier. Chaque retrait est signalé sur la sortie
d'erreur (`[sfar-arbre] … -> nouvel essai sans : pattern`). `verifier-llm`
envoie un schéma de même forme que le pipeline, pour voir ces replis avant
de lancer le bench.

**Coûts et traces.** Chaque question coûte 2 appels (3 si la réflexion est
coupée) ; le benchmark complet en fait environ 350. Suivre la consommation
dans la tuile *LLM usage*. Chaque appel est enregistré comme trace MLflow
dans l'expérience `llm-gateway` du projet, **lisible par tous les membres**.
Le quota est en **tokens par minute pour toute l'équipe** (100 000 sur
`qwen3.8-27b` au datathon). Une question V3.1 consomme environ 3 000 tokens
avec le plan par défaut (`--plan tableaux`), et 5 000 avec `--plan sections`.

**Taille du contexte.** La formalisation reçoit le plan de l'arbre pour
choisir une « zone », qui donne ensuite un bonus de recherche aux actes
qu'elle contient. `--plan` règle la profondeur de ce plan :

| `--plan` | Formalisation V3.1 | Zone proposée |
|---|---|---|
| `sections` | ~12 000 caractères (~4 000 tokens) | partie, tableau ou section |
| `tableaux` (défaut) | ~4 800 caractères (~1 500 tokens) | partie ou tableau |
| `parties` | ~3 300 caractères (~1 000 tokens) | partie |

La décision fait environ 5 000 caractères (~1 700 tokens). `-k 4` (moins de
candidats) et `--sans-r1` (sans recommandations générales) la réduisent encore.
Le plan et `k` sont notés dans `resume.json` et `rapport.md` pour comparer les
runs. Sur un HTTP 429,
le bench attend l'heure de remise à zéro indiquée par la passerelle et
réessaie, jusqu'à 20 fois. Il ne marque donc plus la question en erreur. Avec
`--paralleles` élevé, le bench passe surtout son temps à attendre.

## 1 bis. Hors plateforme : LLM local (`--fournisseur http`)

Exemple avec llama.cpp :

```bash
llama-server -m /chemin/modele.gguf --port 8080 -c 16384 -np 4 --jinja
```

- `-c` : contexte **total**, partagé entre les `-np` slots. Chaque appel
  envoie environ 1 500 à 3 000 tokens (plus pour un QCM à 4 actes) ; prévoir
  4 096 tokens **par slot** au minimum (`-c 16384` avec `-np 4`), le double
  pour un modèle qui « réfléchit ».
- `-np` : nombre de requêtes simultanées ; à aligner avec `--paralleles` du bench.
- La sortie JSON est contrainte par `response_format: json_schema`, que
  llama-server convertit en grammaire. Si votre serveur ne le gère pas :
  `--format-json json` (json_object) ou `--format-json libre` (le JSON est
  alors extrait du texte, blocs `<think>` et ```` ``` ```` ignorés).
- Modèles qui « réfléchissent » (Qwen3, GLM, DeepSeek…) : chaque requête
  envoie `chat_template_kwargs: {"enable_thinking": …}` (pris en compte par
  llama-server lancé en `--jinja`, et par vLLM). Quatre réglages :

  | Option | Formalisation | Décision |
  |---|---|---|
  | (défaut, `non`) | sans réflexion | sans réflexion |
  | `--raisonnement` (= `auto`) | sans réflexion | réflexion **seulement si la question paraît incertaine** |
  | `--raisonnement decision` | sans réflexion | toujours avec réflexion |
  | `--raisonnement tout` | réflexion | réflexion |

  Signes d'incertitude du mode `auto` (aucune règle métier, seulement la forme
  de la question et la recherche) : plusieurs requêtes (plusieurs gestes, ou
  options de QCM qui sont des actes), QCM, contexte clinique non vide, ou deux
  meilleurs candidats à moins de 0,05 de score avec des réponses différentes.

  **Plafond de temps.** Un appel avec réflexion est lu en streaming. Au bout de
  `--budget-reflexion` secondes (20 par défaut), la connexion est coupée (le
  serveur arrête la génération) et le modèle reçoit sa réflexion partielle
  avec la consigne de conclure maintenant. Ce second appel est court, sans
  réflexion et contraint par la grammaire (1 à 2 s). `--max-tokens-raisonnement`
  (8192) reste un plafond en tokens, traité de la même façon.

  Avec réflexion, l'échantillonnage suit les réglages recommandés pour Qwen3
  en mode réflexion (`--temperature-raisonnement 0.6`, top_p 0.95, top_k 20) :
  en température 0, ces modèles bouclent. Le résultat n'est donc plus
  strictement reproductible d'un run à l'autre. Sans réflexion, la
  température reste 0 et la sortie est contrainte par la grammaire.

Vérification :

```bash
sfar-arbre verifier-llm --fournisseur http                       # défaut http://127.0.0.1:8080/v1
sfar-arbre verifier-llm --fournisseur http --url http://192.168.1.10:8080/v1
```

Options communes : `--fournisseur` (`ldh` par défaut, ou
`SFAR_LLM_FOURNISSEUR`), `--projet` (ou `LDH_LLM_PROJECT`), `--modele` (ou
`SFAR_LLM_MODELE`), `--temperature` (0 par défaut), `--max-tokens`,
`--timeout`, `-k` (candidats par requête, 6 par défaut). En `http` seulement :
`--url` (ou `SFAR_LLM_URL`) et `--cle-api` (ou `SFAR_LLM_CLE`).

Le mode réflexion (`--raisonnement`, `--budget-reflexion`) fonctionne aussi
via la passerelle LDH, avec un modèle qui renvoie sa réflexion
(`reasoning_content` ou `reasoning`, ex. Qwen3, DeepSeek-R1).

## 2. Poser une question

```bash
sfar-arbre demander "Quelle antibioprophylaxie pour une PTH chez un patient allergique à la pénicilline ?"
sfar-arbre demander "Quelle molécule en première intention pour une PTG ?" \
    --option "Amoxicilline/Clavulanate" --option "Céfazoline" --option "Clindamycine" --option "Vancomycine"
sfar-arbre demander "…" --trace      # affiche formalisation, candidats, décision
```

## 3. Benchmark

```bash
sfar-arbre bench --paralleles 4                    # 160 questions V3.1 -> resultats/<date>/
sfar-arbre bench --sortie resultats/qwen --paralleles 4
sfar-arbre bench --ids Q15,Q16,Q139                # sous-ensemble
sfar-arbre bench --type mcq --limite 10
sfar-arbre bench --raisonnement --sortie resultats/auto-20s --paralleles 2      # réflexion si incertain, 20 s max
sfar-arbre bench --raisonnement decision --budget-reflexion 15 --sortie resultats/decision-15s
```

- **Reprise** : les réponses sont écrites au fil de l'eau dans
  `<sortie>/reponses.jsonl`. Relancer la même commande avec la même
  `--sortie` ne recalcule que les questions manquantes ou en erreur
  (`--recommencer` pour tout refaire).
- Sorties : `reponses.jsonl` (réponse, sources, trace complète des deux appels
  LLM et des candidats, temps par étape), `resume.json`, `rapport.md` (scores,
  temps de réponse, liste des réponses fausses avec la source citée).
- Temps de réponse : médiane, p90, p95, maximum et part des questions en
  moins de 30 s ; temps moyen par étape ; nombre de questions avec réflexion,
  leur exactitude et le nombre de réflexions coupées. Les temps sont mesurés
  avec `--paralleles` requêtes simultanées : pour l'usage réel d'un praticien,
  mesurer aussi avec `--paralleles 1`.

Notation (identique au dépôt `llm_benchmark`, `OpenScorer`/`QCMScorer`) :

| | Règle |
|---|---|
| Ouverte, molécules | chaque molécule attendue (séparée par `+`) apparaît dans la réponse |
| « Pas d'antibioprophylaxie », « Hors périmètre » | contenu dans la réponse |
| QCM | première lettre A–D isolée = lettre attendue |

Le score **officiel** est calculé sur la réponse seule (pas sur le bloc
« Source », pour qu'un libellé d'acte ne puisse pas apporter la molécule).
Le score **strict** exige que la réponse normalisée soit exactement la réponse
attendue (mesure la fidélité de recopie de la ligne). Référence : GPT-4o sans
document, 71 %.

## 4. Interface web : arbre, résultats, inférence

```bash
sfar-arbre revue                                   # http://127.0.0.1:8765/
sfar-arbre revue --projet rag-sfar --resultats resultats
sfar-arbre revue --fournisseur http --url http://127.0.0.1:37000/v1   # hors plateforme
```

Sur LibreDataHub, l'interface écoute dans votre app : l'ouvrir via le
transfert de ports de Code-server (onglet *Ports*, port 8765). Les pages
utilisent des chemins relatifs et fonctionnent derrière ce proxy.

Elle prend les mêmes options LLM que `bench` (pour l'onglet Inférence) et
`--resultats` (dossier des benchmarks, défaut `./resultats`). L'onglet
Inférence est donc lui aussi facturé au projet LDH choisi. Trois onglets :

**Arbre**. Arbre (Partie › Tableau › Section › Acte) à gauche, fiche de
l'acte au centre, à droite la page du PDF (V2.0) ou l'extrait de l'export
texte (V3.1) avec la ligne surlignée. Pour chaque
acte : **Valider**, **Corriger** (édition des champs) ou **Rejeter**. Chaque
action est enregistrée dans `corrections.json` (dossier de données) et `arbre_sfar.json`
est reconstruit aussitôt : le pipeline utilise l'arbre corrigé dès la
question suivante.

**Résultats**. Choix d'un benchmark, filtres (fausses, erreurs, source ≠
vérité, sans vérité, vérité à valider), puis pour chaque question : réponse
vs attendu, options du QCM, **ligne citée par la prédiction** (bleu) et
**ligne de vérité** (vert) surlignées dans les pages du PDF, avec pour chacune
« Voir dans le PDF », « PDF page N ↗ » (ouvre le PDF à la page) et
« Ouvrir dans l'arbre ↗ ». La trace complète suit : requêtes formalisées,
zone choisie, candidats avec leur score (cliquer un candidat le montre dans
le PDF), lignes retenues et justification du LLM. Navigation clavier ↑/↓ ou
j/k ; l'URL (`resultats.html#<benchmark>/<Qxx>`) se partage.

Avec la V3.1, les lignes citées s'affichent dans l'export texte (numéros de
ligne) au lieu des pages du PDF.

La source de vérité est dans `verite.json` du dossier de données (question →
ligne(s) de l'arbre qui justifient la réponse attendue). En V2.0, 154 questions
sont pré-remplies en statut **proposé** (lignes trouvées par le prototype hors
ligne quand sa réponse était juste). En V3.1, 156 le sont à partir des
citations du benchmark. À confirmer avec **Valider**, remplacer par
**Prendre la prédiction comme vérité**, ou **Choisir les lignes…** (recherche
dans l'arbre). Le score « source = vérité » de l'en-tête en découle.

**Inférence**. Une question libre (avec options de QCM facultatives), la
réponse, la ligne retenue surlignée dans le PDF et la trace. Historique dans
le navigateur.

### Modifier sans réinstaller

L'installation `pip install --user -e .` est éditable : toute modification de
`src/sfar_arbre/*.py` est prise en compte à la prochaine commande. De plus,
dans `sfar-arbre revue`, les pages HTML/JS sont relues à chaque chargement
et `pipeline.py`, `recherche.py` et `llm.py` sont rechargés à chaque
question de l'onglet Inférence : on modifie un prompt, on repose la question,
sans redémarrer le serveur.

## Données

```
donnees-v3.1/                            référentiel V3.1 (défaut)
  RFE-antibioprophylaxie-V3.1.txt        export texte du PDF (source, sans codes CCAM)
  arbre_auto.json     extraction automatique (`extraire-texte`, ne pas éditer à la main)
  corrections.json    revues humaines (vide pour l'instant)
  arbre_sfar.json     arbre final = arbre_auto + corrections
  benchmark_enrichi.jsonl  benchmark enrichi (source : réponses, citations V3.1, évolution)
  benchmark.json      171 questions converties (160 notées), généré par `importer-benchmark`
  verite.json         source de vérité proposée à partir des citations
  LISEZMOI.md         structure et nouveaux champs (champ, population, consignes, remarques…)
donnees/                                 référentiel V2.0 et benchmark historique
  RFE-antibioprophylaxie-SFAR-v2.0.pdf   référentiel source
  arbre_auto.json, corrections.json, arbre_sfar.json   idem, V2.0
  verite.json         source de vérité par question (lignes de l'arbre V2.0), proposée ou validée
  benchmark.json      171 questions (138 ouvertes, 33 QCM), réponses V2.0
```

Les ids d'acte (`p<page>-<empreinte du libellé>`) sont stables : une
ré-extraction conserve les corrections. `arbre_sfar.json` est reconstruit
automatiquement à chaque `bench`, `demander` et `revue` : il suffit de
remplacer `arbre_auto.json` ou de modifier `corrections.json`.

Renvois (`*`, `**`, `***`…) : les astérisques sont relevés dans le libellé et
dans toutes les colonnes de la ligne (molécules, dose, réinjection, force)
ainsi que dans ses encadrés. La note correspondante est cherchée partout sur
la page (bas de page, entre deux tableaux, encadré qui commence par `*`),
puis sur les deux pages suivantes (notes placées en fin de tableau). Elle est
stockée dans l'acte (`renvois_notes`, avec sa page), montrée au LLM avec la
fiche de la ligne et affichée dans l'interface. Un renvoi sans note déclenche
l'alerte « renvoi sans note ».

```bash
sfar-arbre fusionner     # reconstruit arbre_sfar.json à partir de auto + corrections
sfar-arbre extraire-texte donnees-v3.1/RFE-antibioprophylaxie-V3.1.txt --donnees donnees-v3.1   # V3.x, depuis l'export texte
sfar-arbre extraire --donnees donnees      # V2.0, ré-extrait arbre_auto.json depuis le PDF
```

## Code

```
src/sfar_arbre/
  llm.py          client LLM : ldh_llm (passerelle LDH) ou urllib (local), JSON contraint, relances,
                  retrait automatique des paramètres refusés
  pipeline.py     prompts + formalisation -> recherche -> décision -> réponse sourcée
  recherche.py    index des actes (BM25 + trigrammes, sigles)
  bench.py        exécution parallèle, reprise, notation, rapport
  benchmark_enrichi.py  conversion du benchmark enrichi (JSONL) -> benchmark.json + verite.json (V3.1)
  cli.py          commande `sfar-arbre`
  arbre.py        fusion arbre_auto + corrections
  extraction.py   extraction des tableaux du PDF (pdfplumber, V2.0) + molécules et allergie
  extraction_texte.py  extraction depuis l'export texte (V3.x, Champs 2 et 3)
  chemins.py      dossier de données par défaut, document source, benchmark
  revue/          serveur + pages web (index = arbre, resultats, inference, commun.js/css)
tests/            tests avec un faux serveur LLM et un ldh_llm simulé (pytest)
```
