# facet-fairness-cv

[![Tests](https://img.shields.io/badge/tests-268_passing-brightgreen.svg)](#tests)
[![Coverage](https://img.shields.io/badge/coverage-92%25-brightgreen.svg)](#tests)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)

Analyse empirique des compromis entre equite, interpretabilite et robustesse sur le jeu de donnees [FairFace](https://github.com/joojs/fairface), realisee dans le cadre du projet final **IADATA708 - Algorithmic Fairness, Interpretability and Robustness** (Telecom Paris, MSc AI & MLOps, IP Paris).

## Vue d'ensemble

Nous entrainons un classifieur multi-taches MobileNetV3-Large (race x genre x age) sur FairFace, puis comparons trois strategies d'attenuation des biais selon trois dimensions complementaires d'equite :

| Famille | Methode | Reference |
|---|---|---|
| Pre-traitement | Reequilibrage Kamiran-Calders intersectionnel | Kamiran & Calders (KAIS 2012) |
| In-processing | Debiaisage adversarial avec Gradient Reversal | Zhang, Lemoine, Mitchell (AIES 2018) |
| Post-traitement | Equalized Odds via fairlearn | Hardt, Price, Srebro (NeurIPS 2016) |

L'analyse est completee par une interpretation Grad-CAM stratifiee par race, une etude de robustesse sous cinq perturbations ImageNet-C, et deux metriques bonus (ratio worst-case intersectionnel, ECE par groupe).

## Resultats cles

Comparaison empirique sur le test set canonique FairFace (n=8 672) :

| Methode | Accuracy genre | Ecart race x genre | Accuracy race |
|---|---|---|---|
| Baseline | 0,861 [0,854; 0,869] | 0,106 [0,078; 0,134] | 0,554 |
| Reweighted (KC) | 0,860 | 0,139 (+30%) | 0,550 |
| Adversarial (GRL) | 0,861 | 0,132 (+25%) | **0,385 (-17 pp)** |
| Equalized Odds | 0,814 (-4,8 pp) | **0,030 (-72%)** | n/a (post-hoc) |

**Trois resultats scientifiques distincts**, chacun coherent avec la litterature :

1. **Equalized Odds** reduit l'ecart de 72% au prix de 4,8 pp d'accuracy globale.
2. **Le debiaisage adversarial** desapprend les features predictives de la race (-17 pp) mais ne reduit pas l'ecart sur la tache aval.
3. **L'ECE par groupe** identifie Indian comme la race la moins bien calibree, alors que Black est la pire en accuracy.

## Structure du depot

~~~
facet-fairness-cv/
├── src/facet_fairness/         # Bibliotheque principale
│   ├── data/                   # Module FairFace + transformations
│   ├── models/                 # MobileNetV3 + UnifiedHead
│   ├── training/               # Boucles baseline / reweighted / adversarial
│   ├── fairness/               # Bootstrap CI, equalized odds, reweighting
│   ├── interpretability/       # Grad-CAM
│   ├── robustness/             # 5 perturbations ImageNet-C
│   ├── metrics/                # Wilson CI, worst-case, ECE par groupe
│   ├── evaluation/             # Pipeline d'inference sur test set
│   ├── visualization/          # Helpers de plotting
│   └── utils/                  # Device, logging, seeds
├── scripts/                    # 10 points d'entree d'orchestration
├── tests/unit/                 # 268 tests unitaires, 92% couverture
├── notebooks/                  # Jupyter notebooks reproductibles
├── reports/                    # Livrables (note + figures)
├── outputs/                    # Checkpoints + evaluations par methode
├── data/                       # Cache du dataset et splits
└── pyproject.toml              # Dependances gerees par uv
~~~

## Installation

**Prerequis** : Python 3.11, [uv](https://docs.astral.sh/uv/), macOS avec Apple Silicon (ou Linux avec CUDA).

~~~bash
git clone https://github.com/tealamenta/facet-fairness-cv.git
cd facet-fairness-cv
uv sync
source .venv/bin/activate
pre-commit install
~~~

## Reproduction complete du pipeline

~~~bash
# Phase 1 - Audit du dataset

python scripts/eda_fairface.py

# Phase 2 - Baseline (~25 min sur M1 MPS)

python scripts/train_baseline.py --device mps
python scripts/evaluate_baseline.py --checkpoint outputs/baseline/<TS>/best.pt

# Phase 3 - Trois methodes d'equite (~8h sur CPU)

python scripts/train_reweighted.py --device cpu
python scripts/train_adversarial.py --device cpu
python scripts/apply_equalized_odds.py --checkpoint outputs/baseline/<TS>/best.pt
python scripts/evaluate_adversarial.py --checkpoint outputs/adversarial/<TS>/best.pt
python scripts/evaluate_baseline.py --checkpoint outputs/adversarial/<TS>/best_adapted.pt
python scripts/compare_fairness_methods.py

# Phase 4 - Grad-CAM (~5 min)

python scripts/run_gradcam.py --checkpoint outputs/baseline/<TS>/best.pt

# Phase 5 - Robustesse (~5 min)

python scripts/run_robustness.py --checkpoint outputs/baseline/<TS>/best.pt

# Phase 6 - ECE par groupe (~5 min)

python scripts/run_calibration_analysis.py --checkpoint outputs/baseline/<TS>/best.pt
~~~

Tous les scripts sont idempotents et produisent des repertoires horodatees sous `outputs/<phase>/<TS>/`. La meme graine aleatoire (42) est utilisee partout.

## Livrables

| Element | Chemin |
|---|---|
| Rapport final (LaTeX, 4 pages) | `reports/note/main.pdf` |
| Notebook reproductible | `notebooks/02_iadata708_final_report.ipynb` |
| Tableau de metriques maitre | `reports/comparison_table.json` |
| Resultats de calibration | `reports/calibration_results.json` |
| Figure Pareto | `reports/figures/pareto_front.png` |
| Grille Grad-CAM | `reports/figures/gradcam_per_race.png` |
| Heatmap robustesse | `reports/figures/robustness_heatmap.png` |
| Diagrammes de fiabilite | `reports/figures/reliability_diagrams_per_race.png` |

## Tests

~~~bash
pytest                                  # 268 tests
pytest --cov=src/facet_fairness         # Avec couverture
~~~

## Hooks pre-commit

18 controles qualite (ruff, black, mypy strict, nbstripout, bandit) sont executes a chaque commit.

~~~bash
pre-commit run --all-files
~~~

## Historique de developpement

L'historique complet du projet est preserve dans **44 commits** et **9 tags semantic-version** :

| Tag | Phase |
|---|---|
| v0.1.0-phase1 | Pipeline d'audit du dataset |
| v0.2.0-phase2 | Baseline entraine |
| v0.2.1-phase2-eval | Baseline evalue (bootstrap CI) |
| v0.3.0-fairness-modules | Modules 3.A-3.D crees |
| v0.4.0-phase3-complete | Tout le code Phase 3 termine |
| v0.5.0-phase4-complete | Module Grad-CAM + script |
| v0.6.0-phase5-complete | Analyse de robustesse |
| v0.7.0-phase6-complete | Worst-case + ECE par groupe |
| v0.8.0-all-methods-evaluated | Comparaison 4 methodes |

## References

Bibliographie complete (13 references) dans `reports/note/main.pdf`. Sources principales :

- Buolamwini & Gebru. Gender Shades. FAT* 2018.
- Hardt, Price & Srebro. Equality of Opportunity in Supervised Learning. NeurIPS 2016.
- Karkkainen & Joo. FairFace. WACV 2021.
- Pleiss et al. On Fairness and Calibration. NeurIPS 2017.
- Selvaraju et al. Grad-CAM. ICCV 2017.
- Zhang, Lemoine & Mitchell. Mitigating Unwanted Biases with Adversarial Learning. AIES 2018.

## License

Ce projet est publie sous la licence MIT - voir [LICENSE](LICENSE).
