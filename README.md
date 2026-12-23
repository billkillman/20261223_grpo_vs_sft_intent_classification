# Un renforcement à récompense vérifiable (GRPO) bat-il un fine-tuning supervisé LoRA, à calcul comparable, pour classer des requêtes clientes en français avec un petit modèle ?

> **En bref.** Le renforcement ajouté au SFT n'apporte au mieux qu'un gain marginal, près du seuil et obtenu avec bien plus de calcul. Le SFT seul reste le choix raisonnable ; le GRPO seul est trop sous-entraîné pour être jugé. macro-F1 (test) : 0,89 [0,867 ; 0,911] pour SFT puis GRPO, contre 0,871 [0,847 ; 0,894] pour SFT LoRA (référence) (800 exemples de test, échelle complète).

## Sommaire

1. [La question](#la-question)
2. [Le protocole](#le-protocole)
3. [Les résultats](#les-résultats)
4. [Ce qu'il faut retenir](#ce-quil-faut-retenir)
5. [Rejouer l'expérience](#rejouer-lexpérience)
6. [Contenu du dépôt](#contenu-du-dépôt)
7. [Références](#références)
8. [Glossaire](#glossaire)

## La question

Cette expérience pose une question simple : pour apprendre à un petit modèle de langage ouvert à classer des demandes de clients en français, vaut-il mieux lui montrer les bonnes réponses (fine-tuning supervisé, SFT) ou le laisser proposer plusieurs réponses et le récompenser quand il tombe juste (renforcement GRPO) ? La récompense est vérifiable : on compare la réponse à l'étiquette connue, sans juge. On compare quatre variantes à budget de temps égal : modèle sans entraînement, SFT, GRPO seul, et SFT suivi de GRPO, sur les mêmes demandes de test. Si SFT puis GRPO gagne au moins 2 points de macro-F1 sans dégrader le format des réponses ni les intentions jamais vues, le renforcement se justifie. Sinon, le SFT, plus simple, suffit.

**Hypothèse testée.** Avec le même modèle de 0,5 Md de paramètres, les mêmes exemples et un calcul comparable, SFT puis GRPO gagne au moins 2 points de macro_f1 sur le SFT seul, sans hausse du taux de sorties invalides ni baisse de plus de 3 points d'exactitude sur les intentions exclues de l'entraînement.

| | Référence | Nouvelle approche |
|---|---|---|
| **Approche** | SFT LoRA du modèle de base | GRPO à récompense vérifiable (seul puis après SFT) |
| **Principe** | Fine-tuning supervisé LoRA d'un petit modèle d'instruction qui génère le nom de l'intention à partir de la requête et de la liste des intentions. | Optimisation de la politique par groupes (GRPO) avec récompense déterministe : 1 si l'intention générée est exacte, 0 sinon, avec petite pénalité de format invalide. |
| **Mise en œuvre** | transformers + peft, Qwen/Qwen2.5-0.5B-Instruct, LoRA r=16 sur les projections d'attention, perte sur les seuls tokens de la réponse, fp16 sur T4 ; durée d'entraînement égalée à celle de GRPO. | Boucle GRPO compacte en PyTorch sur adaptateur LoRA (peft) : 8 générations par requête, avantage normalisé par groupe, pénalité KL faible vers le modèle de départ, échantillonnage température 1 ; deux variantes : GRPO depuis le modèle de base et GRPO après le SFT de la référence. Récompense calculée par comparaison exacte à l'étiquette, jamais par un juge LLM. |
| **Modèles** | [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) |

## Le protocole

```mermaid
flowchart LR
    D["Jeu public<br/>DeepPavlov/banking77_fr"] --> S["Même découpage<br/>800 exemples de test"]
    S --> R["Référence<br/>SFT LoRA du modèle de base"]
    S --> N["Nouvelle approche<br/>GRPO à récompense vérifiable seul puis après SFT"]
    R --> M["Mêmes métriques<br/>macro-F1 test, exactitude test, taux de sorties invalides, rappel de…"]
    N --> M
    M --> C["Comparaison<br/>intervalles de confiance à 95 %"]
```

- **Données** : [`DeepPavlov/banking77_fr`](https://huggingface.co/datasets/DeepPavlov/banking77_fr) (configuration `default`), évaluation sur le découpage `test` (800 exemples). Requêtes clientes françaises courtes, intentions proches (cartes, virements, frais), récompense exactement vérifiable ; analogue de la classification et du routage.
- **Écarts avec des données réelles** : Traduction automatique, 20 classes d'entraînement seulement, pas de hiérarchie, pas d'agent multi-tours ni d'outils ; ne teste pas l'apport propre du RL agentique ; licence de la traduction non précisée ; contamination possible des modèles.
- **Déroulé** : Jeu public DeepPavlov/banking77_fr (demandes de clients traduites en français, 77 intentions, noms repris de mteb/banking77). À l'échelle complète, les intentions 0 à 19 sont apprises (50 demandes d'entraînement par intention, petit jeu de validation disjoint), le test porte sur toutes leurs demandes du split test, et les intentions 20 à 39 servent au contrôle hors tâche, chacune classée avec sa propre liste. Quatre bras partent de Qwen2.5-0.5B-Instruct : sans entraînement, SFT LoRA (r=16 sur l'attention, perte sur la réponse seule), GRPO depuis la base, et SFT puis GRPO (instantané du SFT à mi-budget, fusionné). Le budget d'horloge est commun (7 min par bras entraîné ; le SFT s'arrête aussi à 3 époques). GRPO tire 16 demandes × 8 réponses par pas, avec une récompense exacte 1/0/−0,1 et une pénalité KL de 0,02. Décodage glouton, sortie hors liste comptée invalide ; métriques : macro-F1 (principale), exactitude, taux d'invalides, rappel de la classe la plus rare, exactitude hors tâche, longueur des sorties, récompense moyenne, durée d'entraînement, avec intervalles à 95 % par bootstrap, tests de McNemar appariés et comparaison à un prédicteur trivial.
- **Deux échelles, un seul code** : l'échelle réduite (100 exemples, CPU, 6 min) valide la mécanique ; l'échelle complète (GPU T4 (Google Colab), 19 min) donne les résultats.

![À gauche](figures/data_overview.png)

*À gauche : demandes disponibles par intention apprise (en rouge, la classe critique, la plus rare). À droite : longueur des demandes en mots, entraînement et test.*

**Les métriques**

| Métrique | Ce qu'elle mesure | Meilleur si |
|---|---|---|
| macro-F1 (test) ★ | Moyenne, sur les intentions apprises, du score F1 qui combine précision et rappel ; chaque intention pèse autant, qu'elle soit rare ou fréquente. | plus haut |
| exactitude (test) | Part des demandes de test dont l'intention prédite est exactement la bonne. | plus haut |
| taux de sorties invalides | Part des réponses qui ne sont pas un nom de la liste d'intentions (comptées comme des erreurs). | plus bas |
| rappel de la classe critique | Part des demandes de l'intention la plus rare du vivier d'entraînement qui sont correctement reconnues. | plus haut |
| exactitude hors tâche | Exactitude sur des intentions exclues de l'entraînement, chacune classée avec sa propre liste : elle mesure ce que l'entraînement a fait perdre en généralité. | plus haut |
| longueur moyenne des sorties (jetons) | Nombre moyen de jetons générés par réponse, jeton de fin compris ; une hausse peut signaler un détournement de récompense. | — |
| récompense moyenne (test) | Moyenne sur le test de la récompense de GRPO : 1 si exacte, 0 si fausse, −0,1 si hors liste. | plus haut |
| durée d'entraînement (s) | Temps d'horloge consacré à l'entraînement, évaluations exclues ; sert à vérifier que le calcul est comparable entre bras (sans objet pour le modèle non entraîné). | — |

★ métrique principale : c'est elle qui tranche la question.

## Les résultats

| Approche | macro-F1 (test) ★ ↑ | exactitude (test) ↑ | taux de sorties invalides ↓ | rappel de la classe critique ↑ | exactitude hors tâche ↑ | longueur moyenne des sorties (jetons) | récompense moyenne (test) ↑ | durée d'entraînement (s) | Latence médiane (ms) ↓ |
|---|---|---|---|---|---|---|---|---|---|
| Modèle de base (sans entraînement) (référence) | 0,181 [0,157 ; 0,201] | 0,223 [0,193 ; 0,253] | 0,02 [0,0112 ; 0,03] | 0,35 [0,2 ; 0,512] | 0,269 [0,239 ; 0,299] | 6,56 [6,38 ; 6,75] | 0,221 [0,191 ; 0,251] | — | 208 |
| SFT LoRA (référence) (référence) | 0,871 [0,847 ; 0,894] | 0,87 [0,846 ; 0,895] | **0 [0 ; 0]** | 0,925 [0,824 ; 1] | 0,444 [0,409 ; 0,477] | 4,98 [4,88 ; 5,09] | 0,87 [0,846 ; 0,895] | 111 | 282 |
| GRPO depuis la base (nouvelle approche) | 0,287 [0,263 ; 0,308] | 0,389 [0,355 ; 0,422] | **0 [0 ; 0]** | 0,85 [0,73 ; 0,953] | 0,34 [0,307 ; 0,374] | 4,88 [4,77 ; 5] | 0,389 [0,355 ; 0,422] | 422 | 240 |
| SFT puis GRPO (nouvelle approche) | **0,89 [0,867 ; 0,911]** | **0,89 [0,868 ; 0,912]** | **0 [0 ; 0]** | **0,95 [0,863 ; 1]** | **0,446 [0,414 ; 0,48]** | 5,03 [4,92 ; 5,14] | **0,89 [0,868 ; 0,912]** | 425 | 268 |

★ métrique principale · ↑ plus haut = meilleur · ↓ plus bas = meilleur · entre crochets : intervalle de confiance à 95 % (bootstrap) · en gras : la meilleure valeur.

![Macro-F1, exactitude, exactitude hors tâche et taux de sorties invalides des quatre bras,…](figures/comparison.png)

*Macro-F1, exactitude, exactitude hors tâche et taux de sorties invalides des quatre bras, avec intervalles de confiance à 95 % (bootstrap sur les demandes de test).*

![Gauche](figures/learning_curves.png)

*Gauche : perte du SFT. Centre : récompense moyenne des tirages GRPO (moyenne glissante sur 3 pas). Droite : macro-F1 de validation des bras GRPO, comparée au SFT (tirets) et au modèle de base (pointillés).*

![F1 de chaque intention apprise pour le SFT](figures/per_class_f1.png)

*F1 de chaque intention apprise pour le SFT (référence) et pour SFT puis GRPO ; l'étoile marque la classe critique, la plus rare du vivier d'entraînement.*

**Lecture** (confiance moyenne). À l'échelle complète (GPU T4, 800 requêtes de test, 20 intentions), le SFT LoRA atteint une macro-F1 de 0,871 et SFT puis GRPO 0,890, soit +1,9 point (McNemar p=0,020, 29 contre 13 cas discordants). Ce gain est sous le seuil de 2 points et dans l'incertitude, avec une seule graine. Il a été obtenu avec environ quatre fois plus de calcul que le SFT seul (425 s contre 111 s), donc pas à calcul égal. Le GRPO depuis la base (0,287) est très en retrait, avec un entraînement trop court pour être jugé. Aucun détournement de récompense n'est observé (sorties valides, longueur stable, régression hors tâche nulle). En pratique, le SFT seul suffit sur cette tâche. Le GRPO apporte au mieux un petit gain marginal, non démontré à calcul égal. Les chiffres de la source (agent, étiquettes d'un autre modèle) ne sont pas comparables.

## Ce qu'il faut retenir

**Réserves**

- Le bras SFT puis GRPO a eu environ quatre fois plus de calcul d'entraînement que le SFT seul. Le gain observé n'est donc pas un gain à calcul égal, et il est probablement surestimé pour le GRPO.
- Le gain d'environ 2 points est à la limite du seuil et dans le bruit d'échantillonnage. On ne peut affirmer ni qu'il atteint 2 points ni qu'il est nul, et il vient d'une seule graine.
- Le faible score du GRPO depuis la base indique un entraînement trop court avec des réglages non explorés, pas une limite démontrée du renforcement. Il ne dit rien de l'écart réel entre RL et SFT.

**Limites**

- Tâche à une seule étape sur un jeu traduit automatiquement : l'expérience ne teste ni l'agent multi-tours, ni les outils, ni la récompense par imitation d'un autre modèle décrits dans le retour d'expérience qui l'inspire.
- Budget égalé en temps d'horloge, mais le SFT est plafonné à 3 époques pour éviter le sur-apprentissage : il peut consommer moins de calcul que GRPO, ce qui avantage plutôt GRPO.
- Une seule graine et une cinquantaine de pas de GRPO à l'échelle complète : le gain du renforcement peut être sous-estimé, et la variance entre exécutions n'est pas mesurée.
- La classe critique est définie comme l'intention la plus rare du vivier d'entraînement, faute de classes à enjeu désignées dans le jeu public. Le jeu public peut aussi être contaminé dans les données de pré-entraînement du modèle.
- Le modèle a été entraîné surtout sur de l'anglais et les noms d'intention sont en anglais : les résultats peuvent différer avec des intitulés en français dans les données internes.

**Pistes d'amélioration**

- L'absence de régression hors tâche et le rappel de la classe rare reposent sur des échantillons trop petits pour exclure une dégradation de quelques points.
- Ces résultats ne vérifient ni n'infirment les chiffres de la source : tâche, référence et métrique diffèrent. L'échelle réduite, trop courte, ne doit pas être lue comme un résultat.

## Rejouer l'expérience

```mermaid
flowchart LR
    A["1. Jeu public<br/>se faire une conviction"] --> B["2. Vos données<br/>même protocole, même code"]
    B --> C["3. Décision<br/>sur vos métriques métier"]
```

### Sur le jeu public

```bash
pip install -r requirements.txt
jupyter lab experiment.ipynb
```

Dans la cellule de paramètres : `PHASE = "public"`, puis `SCALE = "reduced"` (quelques minutes sur CPU, pour vérifier) ou `SCALE = "full"` (résultats publiés ; GPU T4 (Google Colab), 19 min). Les résultats sont écrits dans `outputs/results_public.json`, les figures dans `outputs/figures/` (les résultats publiés en sont une copie, dans `results/` et `figures/`).

### Sur vos données (environnement de services financiers)

Le même protocole, sur vos données, dans votre environnement : seule la cellule `PRIVATE_CONFIG` s'adapte. Le code de cette phase a été exécuté de bout en bout sur un jeu factice écrit comme un vrai export (dossier de fichiers, CSV « ; » en Windows-1252, colonnes à faire correspondre), contre un service simulé à la convention OpenAI (clé lue dans un fichier de secret), modèles chargés hors ligne.

**1. Préparer le jeu de données.** Colonnes attendues (les noms peuvent différer : on les fait correspondre dans `PRIVATE_CONFIG["columns"]`) :

| Colonne attendue | Type | Contenu |
|---|---|---|
| `text` | string | Texte du message ou de la demande client, anonymisé |
| `reason` | string | Motif étiqueté (vérité terrain) |
| `sub_reason` | string | Sous-motif étiqueté |
| `received_at` | datetime | Date de réception, pour le découpage temporel |

Volume conseillé : 5 000 à 20 000 textes étiquetés, au moins 30 par classe retenue, 20 à 60 classes.

**Conditions pour que la comparaison soit concluante**

- Au moins 30 textes par classe en entraînement et 15 en test, y compris pour les classes rares.
- Étiquettes issues d'une annotation humaine contrôlée (accord inter-annotateurs mesuré sur 10 % des textes).
- Découpage temporel : test sur la période la plus récente.
- Période couverte d'au moins 6 mois pour refléter la saisonnalité des motifs.
- Anonymiser noms, IBAN, numéros de carte et adresses avant extraction.
- Exclure les textes sans motif validé et les doublons exacts.
- Conserver un lot de classes tenues à l'écart pour le contrôle hors tâche.

**Constituer l'extraction.** Extraire les messages entrants d'un canal de contact avec leur motif validé, joindre l'étiquette de la hiérarchie en vigueur, filtrer les doublons et les textes vides, puis échantillonner par classe en conservant les fréquences réelles pour le test.

**2. Rendre les modèles disponibles hors ligne** (si l'environnement n'a pas accès à Internet) :

```bash
python download_models.py ./models --scale full   # sur un poste connecté
```

puis copier le dossier dans l'environnement et le désigner par `LOCAL_MODELS_DIR`. Les révisions téléchargées sont celles des résultats publiés.

**3. Configurer** l'environnement du notebook à partir de `private.env.example` (ou directement la cellule `PRIVATE_CONFIG`). Jamais de clé dans le notebook : une variable, un fichier de secret monté ou la saisie masquée.

| Variable | Rôle |
|---|---|
| `PRIVATE_DATA` | jeu de données : fichier ou dossier (csv, tsv, parquet, jsonl, json, xlsx) ; `fake` pour tester le code sur un jeu factice |
| `LOCAL_MODELS_DIR` | (facultatif) dossier des poids copiés localement (`org--nom/`), pour travailler sans Internet |
| `HTTPS_PROXY, SSL_CERT_FILE, PIP_INDEX_URL` | (facultatif) proxy, autorité de certification et miroir PyPI d'entreprise |
| `SERVICE_TIMEOUT_S, SERVICE_MAX_RETRIES` | (facultatif) délai (120 s) et tentatives (3) par appel de service |

**4. Lancer** avec `PHASE = "private"` (et `SCALE = "full"`). La cellule d'initialisation affiche une liste de contrôle (jeu, colonnes, modèles, services) et s'arrête sur ce qui manque, avant tout calcul. Les résultats sont écrits dans `outputs/results_private.json` (avec versions, machine, graine et empreinte des données).

**5. Interpréter.** Métriques métier à suivre : Macro-F1 et rappel des classes à enjeu (réclamation, opposition carte), taux d'orientation correcte vers la bonne file.

**Garde-fous.** Pas de récompense fondée sur un LLM juge ; surveiller les sorties hors liste, la longueur, et la régression sur des classes non entraînées ; modèles à poids ouverts utilisés en local uniquement. En phase `private`, le notebook refuse les services publics (OpenAI, Anthropic, Mistral, Hugging Face…) et le HTTP non chiffré, n'affiche aucune donnée brute et coupe la télémétrie des bibliothèques ; avec `LOCAL_MODELS_DIR`, il travaille sans accès à Internet.

## Contenu du dépôt

| Fichier | Contenu |
|---|---|
| `experiment.ipynb` | le notebook : question, données, deux approches, évaluation, analyse, bilan (sorties incluses) |
| `helpers.py` | fonctions communes : phases et échelles, services internes, lecture des données, mesures, figures |
| `results/results.json` | résultats publiés (échelle complète) : métriques, intervalles, latences, versions et machine |
| `results/results_reduced_scale.json` | résultats de l'échelle réduite (validation de la mécanique, CPU) |
| `figures/` | figures du notebook reprises dans ce README |
| `requirements.txt` | versions exactes des bibliothèques utilisées |
| `private.env.example` | variables d'environnement pour exécuter le notebook sur vos données |
| `download_models.py` | téléchargement des poids des modèles, pour un environnement sans Internet |

## Références

**Sources de l'approche**

- [Zuora closes the agent optimization loop (AWS Machine Learning Blog)](https://aws.amazon.com/blogs/machine-learning/zuora-closes-the-agent-optimization-loop-turning-production-traces-for-agentic-rl-with-amazon-bedrock-agentcore-and-amazon-sagemaker-ai/)
- [AgentCore RL Toolkit: Scalable and Portable Reinforcement Learning for Long-Horizon LLM Agents](https://arxiv.org/abs/2612.31645)

**Autres jeux de données examinés**

| Jeu | Accès | Intérêt | Pourquoi pas ici |
|---|---|---|---|
| [fuvty/tau-bench-synthetic](https://huggingface.co/datasets/fuvty/tau-bench-synthetic) | Hugging Face, libre | Tâches et trajectoires agentiques multi-tours, anglais, retail, Apache-2.0. | Exige un environnement d'outils et l'évaluation tau-bench d'origine, hors budget en 45 min. |
| [phamquiluan/RCAEval](https://huggingface.co/datasets/phamquiluan/RCAEval) | Hugging Face, libre | 735 cas de diagnostic d'incident avec vérité terrain. | Télémétrie sans traces d'agent, trop peu de cas pour du RL. |
| [6StringNinja/synthetic-servicenow-incidents](https://huggingface.co/datasets/6StringNinja/synthetic-servicenow-incidents) | Hugging Face, libre | 500 tickets d'incident avec urgence et impact. | Synthétique, anglais, trop petit. |
| [sammshen/taubench-sonnet-traces](https://huggingface.co/datasets/sammshen/taubench-sonnet-traces) | Hugging Face, libre | 165 sessions de traces d'agent. | Trop petit pour entraîner, anglais. |
| [cx-cmu/agent_trajectories](https://huggingface.co/datasets/cx-cmu/agent_trajectories) | accès restreint | Trajectoires multi-bancs avec récompenses. | Accès refusé (401). |

**Licences**

- Jeu de données `DeepPavlov/banking77_fr` : voir sa fiche
- `Qwen/Qwen2.5-0.5B-Instruct` : apache-2.0
- Vérifier la licence de chaque modèle avant tout usage au-delà de l'évaluation.

## Glossaire

| Terme | Définition |
|---|---|
| **SFT (fine-tuning supervisé)** | Entraînement où l'on montre au modèle la bonne réponse pour chaque exemple, afin qu'il apprenne à la reproduire. |
| **LoRA** | Méthode qui ajoute au modèle de petites matrices entraînables au lieu de modifier ses centaines de millions de paramètres ; rapide et peu gourmande en mémoire. |
| **GRPO** | Apprentissage par renforcement où le modèle produit plusieurs réponses à la même question et renforce celles qui obtiennent une meilleure note que la moyenne du groupe. |
| **Récompense vérifiable** | Note calculée par une règle exacte (ici, la comparaison avec l'étiquette), sans juge humain ni modèle juge. |
| **Avantage de groupe** | Écart entre la note d'une réponse et la moyenne des notes des réponses tirées pour la même demande, divisé par leur écart-type. |
| **Pénalité KL** | Terme qui empêche le modèle de trop s'éloigner de son point de départ pendant le renforcement. |
| **Macro-F1** | Moyenne, sur toutes les classes, du score F1 qui combine précision et rappel ; chaque classe compte autant. |
| **Bootstrap** | On retire au hasard des exemples de test avec remise et on recalcule la métrique de nombreuses fois, pour voir à quel point le chiffre dépend de l'échantillon. |
| **Test de McNemar** | Test qui compare deux modèles sur les mêmes exemples en regardant seulement ceux que l'un réussit et l'autre rate. |
| **Contrôle hors tâche** | Évaluation sur des intentions jamais vues à l'entraînement, pour détecter une perte de généralité. |
