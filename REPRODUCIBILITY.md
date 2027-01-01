# Reproducibility protocol

## Scope

Reproduce the ML experiments from the exact stored analysis dataset on CPU. A separate feature audit reconstructs predictors from stored LLM outputs. Neither workflow regenerates the original LLM outputs. The analysis dataset and original grading outputs are reused from earlier research; the present experiments evaluate score calibration rather than model-call routing.

## Required input integrity

| File | SHA-256 |
|---|---|
| `ACG_Dataset.csv` | `d9db4b3d3a2465f24865375732e5e6657de7bee2117689096b55c3a087a61dcc` |
| `Config/RARL_Final_Protocol.json` | `3ed869ee5c92346a423161eb778a327417ecc2f12946e262488fc3bb488978cd` |

Preserve original bytes, including line endings. The portable notebook checks both hashes. Do not regenerate the locked protocol to bypass a mismatch.

## Environment

Recorded original environment: Python 3.13.18, NumPy 2.4.6, pandas 2.2.3, SciPy 1.16.3, scikit-learn 1.6.1; random seed 42. These are recorded versions, not a claim that a fresh installation has been tested. Final dependency pins must include the plotting and notebook packages. Use an isolated environment and record actual versions.

## Evaluation design

- 1,356 responses, 95 dataset columns, 28 predictors, six questions, two courses.
- Primary evaluation: outer leave-one-question-out with inner leave-one-question-out hyperparameter and algorithm selection. Repeated response text and Group_Key overlap are checked and purged where necessary.
- Exploratory evaluation: leave-one-course-out with inner question-based selection.
- Strategies: direct prediction, residual correction relative to the static mean, and bounded adaptive weighted fusion.
- Candidate regressors: Ridge, Random Forest, Extra Trees and Gradient Boosting; 45 configurations per strategy and feature set. Fit preprocessing and select parameters using training data only. Clip final scores to [0,1].
- Six unique feature sets; two additional ablation labels alias existing sets and are not independent experiments.
- Primary endpoint: pooled MAE for nested-selected residual ML versus static ensemble. Secondary metrics include RMSE and QWK. Publication QWK uses rounding on a 0–100 scale; the legacy Step 03 descriptive outputs used a 0–20 scale.
- Paired bootstrap: 10,000 draws, Group_Key clusters within questions, fixed question weights; Holm adjustment within comparison families. Question-level sign flips are exploratory. Inference is conditional on the observed questions and fitted models. Student identifiers are unavailable; student-level independence cannot be established.

## Feature audit (optional separate workflow)

Use authorized copies of `Qwen_V2_checkpoint.csv`, `ASL_V2_checkpoint.csv`, `ARAES Dataset - Essays and Marks.csv`, and `ARAES Dataset - Question List & Rubric (Arabic).csv`.

```bash
python Source/rebuild_features.py --target ACG_Dataset.csv --qwen Qwen_V2_checkpoint.csv --asl ASL_V2_checkpoint.csv --essays "ARAES Dataset - Essays and Marks.csv" --rubrics "ARAES Dataset - Question List & Rubric (Arabic).csv" --output Feature_Reconstruction
```

The script uses the target dataset to identify and verify the selected cohort; it is not a complete raw-to-analysis dataset builder. Original audit: 1,356 × 28 = 37,968 matched values, zero mismatches, maximum absolute difference 1.1102230246251565e-16, absolute tolerance 1e-8. Both checkpoints contain 1,380 valid responses. Recorded model revisions:

- `Qwen/Qwen3-4B`: `1cfa9a7208912126459214e8b04321603b3df60c`
- `saai-sa/ASL-4B-v1`: `79e330632b368ad3d4b919085ab1d6ffaf6d8397`

These are checkpoint metadata, not independently verified remote model revisions.

## Clean-environment test

Run the portable notebook from a fresh environment and empty output directory. Confirm all stages complete, input hashes match, fold assignments and prediction keys agree, and the 18 publication tables reproduce the original numerical results. Compare numerical values with a documented tolerance (initial proposed absolute tolerance 1e-8); investigate discrepancies rather than silently accepting them. Runtime, environment metadata, archive timestamps and rendered image bytes need not match. Check prediction-level differences and report any algorithm-selection changes. Do not label the release fully reproduced until this test passes.

## Regenerate publication figures

```bash
python Source/regenerate_figures.py --tables Reproduction_Run/Publication/Tables --output Reproduction_Run/Final_Figures
```

The standalone script produces eight PNG figures at 300 DPI from publication tables. Original publication files and hashes remain unchanged. Review regenerated plots visually before release.

## Data and privacy

Data access and redistribution rights must be verified separately. Public code licensing does not license third-party datasets, essays, rubrics or model outputs. Keep private source audits, credentials, and unauthorized response-level artifacts out of the public repository. The full clean-environment run and release permission review are pending.
