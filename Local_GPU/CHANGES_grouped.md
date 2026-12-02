# NeuroDT_GPU_Grouped.ipynb: changes from `origin/master:Local_GPU/NeuroDT_GPU_Lab.ipynb`

Built by `tools/build.py`, which makes exact string edits and asserts that every match is found. All outputs and execution counts are cleared. A new markdown cell 0 summarises the changes and the run order, so the new notebook's indices are the source index + 1.

| Source cell | Title | Change |
|---|---|---|
| 2 | Cell 1 Install | CUDA PyTorch (`torch==2.4.1`, `torchvision==0.19.1`, cu121), `numpy<2.0`, `shap==0.46.0` |
| 4 | Cell 2 Imports | `StratifiedGroupKFold`. Azure ML and hmmlearn imports are optional. VRAM shown in GiB |
| 8 | Cell 4 Data | Manifest and bad-scans paths read from env. Prints the subject count. Shows only an aggregate `describe()`, no participant rows |
| 14 | Cell 7 Config | Env paths, `checkpoints_grouped` default, `NUM_WORKERS` 4 on Linux, new MLflow experiment, **`make_grouped_splits()` + `SPLIT_TAG`** with a no-overlap assert |
| 16 | Cell 8 Training | Grouped splits. Resume guard requires `split == SPLIT_TAG`. Checkpoints tagged. Reports sample and population SD. Sets `best_fold_num` |
| 18 | Cell 8B AUC-select | Grouped splits and tagged guard/checkpoints |
| 20 | Cell 9 Recovery | Env path, loads only tagged checkpoints, grouped splits |
| 22 | Cell 10 Selective retrain | Grouped splits and tagged checkpoints. Marked optional |
| 24 | Cell 11 Comparison | Sample SD; label reads "subject-grouped" |
| 26 | Cell 12 Ablation registry | `BDT_ABLATION` = `reduced` (A0, A1, A2) or `full` |
| 28, 30, 32, 34, 36 | Cells 13 / 14 / 14B / 15 / 16 | Grouped splits. `ABLATION_FOLD` = best grouped fold (fallback env `BDT_ABLATION_FOLD`). Labels updated |
| 40 | Cell 18 Eval + SHAP | SHAP rewritten (see below) |
| 48 | Cell 22 Markov | Subject-level bootstrap of P, P+ and P− (`BDT_N_BOOT`, default 200), saved in `markov_matrices.pkl` |
| 52 | Cell 24 NeuroDT | Exact propagation, `treat_matrix()`, bootstrap band, one shared `to_annual()` |
| 56 | Cell 26 What-if | Treatment scenarios on the APOE4+ matrix. Prints p0, recorded diagnosis and genotype. Labels fixed. Bootstrap band printed |
| 60 | Cell 28 Recovery | `splits[best_fold_num - 1]` |
| 62, 66, 70 | Cells 29 / 31 / 33 | Local `to_annual` copies removed |
| 64 | Cell 30 Age | Baseline-age note. Each patient uses their own APOE4 matrix |
| 66 | Cell 31 Population | 10 distinct subjects per class at random (seed 42). The selection rule is printed. Sample SD |
| 68 | Cell 32 Timing | Rewritten: exact propagation, APOE4+ MCI subject with untreated risk of 40–70%, bootstrap band |
| 70 | Cell 33 Single patient | Azure credentials, account URL and container from env (`AZURE_*`). Treatment scenarios on the APOE4+ matrix |

## Details and caveats

- **SHAP.** Each explained scan uses its own embedding from `best_model.cnn_backbone(img).flatten(1)`, the real forward path. The old code used `cnn_backbone.features` plus pooling, which skips the backbone's final layers, so its "frozen embedding" was not what the model sees. Aggregation is normalised to (samples, features, classes) for any `shap` version and asserted. 50 background training rows and 50 explained validation rows. With four features, KernelExplainer enumerates all coalitions. The per-class table is saved to `shap_mean_abs.csv`.
- **Bands.** They come from the subject-level bootstrap of the transition matrices. They show uncertainty in the transition estimates only, not classifier uncertainty. Without a bootstrap in the pickle, the band equals the mean.
- **Best-fold choice** for the ablation, SHAP, Grad-CAM and the simulations is still the fold with the highest validation AUC. That is optimistic; say so in the paper.
- **Not changed (flag in the paper or fix later):**
  - Class weights are still computed on the full dataset, not per training fold. The effect is negligible.
  - The Markov matrices are still estimated on the full cohort, including validation subjects.
  - Cell 29 (cognitive reserve) still uses the APOE4-negative matrix.
  - Grad-CAM is unchanged.
  - Cell 10 keeps its CosineAnnealing schedule.
- **Bug in the source notebook, fixed here.** Cell 32 on `origin/master` assigned the `(probs, image_available)` tuple to `diag_probs` and would have crashed.
- **Security.** Source Cell 33 on `origin/master` contains a hardcoded client-secret literal as the env-var default. It is removed here, but it is still in that repo's history. Purge it, and check that the secret is revoked.
- **Testing.** Static checks: JSON loads, every code cell parses, no `StratifiedKFold(`, no `np.percentile(traj`, no outputs, no hardcoded tenant/client/secret, one `to_annual`. The grouped splits, bootstrap and NeuroDT maths were also run on CPU against the 1,549-row manifest with the model stubbed:
  - fold sizes 310/310/309/310/310
  - bootstrap rows sum to 1
  - exact 30% cut
  - year-5 P(Dementia) 15.7% (APOE4−), 23.2% (APOE4+), 18.7% (APOE4+ with lecanemab-like) for p0 = 95.5% CN / 4.5% MCI

  Nothing was run on a GPU.
- **Runtime.** The bootstrap takes about 11 s per 30 draws for all three strata on CPU, so about 75 s at 200 draws.

## Expected T4 runtime (`Standard_NC4as_T4_v3`, rough)

The lab RTX 5070 Ti took about 1 h for 5 folds. A T4 is roughly 3–4× slower on 3D convolution with AMP.

| Step | Time |
|---|---|
| Grouped 5-fold training (Cell 8) | ~3–4 h |
| Reduced ablation: A0 and A2, ~40–50 min each; A1 a few minutes; B1–B4 seconds | ~1.5–2 h |
| Evaluation, SHAP, Grad-CAM, Markov bootstrap, simulations | ~15–20 min |
| **Total** | **~5–6 h** |
| Full ablation (`BDT_ABLATION=full`) | about +4 h |
