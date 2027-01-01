# Arabic AES — ML Calibration

Research code for comparing direct score prediction, residual correction, and adaptive fusion of stored Arabic automated grading outputs. This is a research prototype, not a validated operational grading system.

## Study overview

The analysis uses 1,356 responses to six questions across two courses from ARAES, with two human grades per response and stored outputs from Qwen3-4B and ASL-4B-v1. The target is the mean normalized human grade. The 28 predictors comprise model scores, rubric-derived statistics, cross-model differences and response characteristics. No new language-model inference is required for the ML experiments.

## Planned repository layout

```text
Arabic-AES-ML-Calibration/
  ACG_Dataset.csv                         # authorized local copy required
  Arabic_AES_ML_Calibration_Reproducible.ipynb
  Config/RARL_Final_Protocol.json
  Source/rebuild_features.py
  Source/regenerate_figures.py
  Publication/Tables/
  Final_Figures/
  README.md
  REPRODUCIBILITY.md
  requirements.txt
  DATA_LICENSE.md
```

The layout is a release plan; data access and dependency files must be finalized before public release. Do not redistribute source essays, checkpoints or response-level outputs without confirming applicable permissions.

## Run the experiments

1. Obtain the authorized exact analysis dataset and locked protocol, placing them at the paths above.
2. Create a Python environment and install the finalized `requirements.txt` using `python -m pip install -r requirements.txt`.
3. Launch Jupyter from the repository root and open `Arabic_AES_ML_Calibration_Reproducible.ipynb`.
4. Run all cells in order. The notebook checks the input hashes and writes to `Reproduction_Run/`. For another run, select a new empty output directory with `RARL_OUTPUT`. Set `RARL_ROOT` if launching from elsewhere.
5. Allow several hours on CPU. No GPU, model downloads or API keys are needed for these experiments.

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for input hashes, evaluation design and verification criteria.

## Reported results

Cross-question pooled out-of-fold results, using full features and nested algorithm selection:

| Method | MAE | QWK |
|---|---:|---:|
| Static ensemble | 0.140261 | 0.770690 |
| Direct ML | 0.139739 | 0.755974 |
| Residual ML | 0.136792 | 0.762273 |
| Adaptive fusion | 0.132523 | 0.790497 |

The prespecified residual-learning comparison did not reach statistical significance (Holm-adjusted bootstrap p = 0.812919). Adaptive fusion improved MAE in the conditional response-cluster bootstrap analysis (adjusted p = 0.005399), but question-level sign-flip tests did not establish significance. All 18 nested ML strategy/feature-set combinations had higher pooled cross-course MAE than the static ensemble. These results do not establish generalization to arbitrary new courses or students.

## Release status

Feature reconstruction passed in the original environment (37,968 values, zero mismatches within 1e-8). The portable notebook still requires a clean-environment end-to-end test. Data redistribution permissions, final dependency pins, citation metadata and code license remain to be finalized. No publication or DOI is claimed for this study.
