# Reproduction guide

Run the Full model commands from the repository root. Run each terrain analysis command from its own folder when indicated. Quote paths with spaces.

| Workflow | Entry point | Inputs |
| --- | --- | --- |
| Synthetic preprocessing | `python -B run.py demo` | Bundled image–mask pairs and expected labels. |
| Full training and Validation | `run.py full validation` | Training and Validation HDF5 pairs. |
| Full frozen Test | `run.py full test` | Test HDF5 pairs and the frozen Full artifacts from a single Validation run. |
| Full frozen-Test figures | `run.py visualize` | Test HDF5 pairs, the Full checkpoint, and the frozen threshold JSON. |
| Full terrain misregistration | `run_project2.py` | Complete historical registration source and audit evidence, with the verified Full artifacts and Test pairs. |
| Paired terrain-shift aggregation | `analyze_multiseed.py --split test` | Five matched `predictions_long.csv` tables. |

## Full model

Use the study's Landslide4Sense split and matching masks.

| Split | Images | Masks | Study size |
| --- | --- | --- | ---: |
| Training | `images/train/image_*.h5` | `annotations/train/mask_*.h5` | 3,799 |
| Validation | `images/validation/image_*.h5` | `annotations/validation/mask_*.h5` | 245 |
| Test | `images/test/image_*.h5` | `annotations/test/mask_*.h5` | 800 |

Use matching basenames such as `image_1.h5` and `mask_1.h5`, with HDF5 keys `img` and `mask`. The loader accepts HWC and CHW images. The network expects 14 channels at 128 × 128. The final two channels use the benchmark slope and DEM order. A raw mask value greater than 0.05 marks a positive pixel. The patch label is 1 when positive pixels cover more than 5% of the mask. The expected usable Test set contains 71 landslide patches and 729 normal patches.

```bash
python -B run.py full validation --data-root "local_data/landslide4sense" --run-dir "local_runs/full"
python -B run.py full test --data-root "local_data/landslide4sense" --run-dir "local_runs/full"
```

The training phase reads Training and Validation pairs. It pretrains the mask-assisted autoencoder on patches labeled normal, initializes the center using normal training patches, and uses both classes for hypersphere training. The source selects the hypersphere checkpoint using Validation ROC-AUC. It chooses the score threshold by minimizing Validation false-positive rate among operating points with recall at least 0.85, with a Youden-index fallback.

For a historical Test replay, copy these three files from the same Full Validation run to a working directory, then pass that directory as `--run-dir`.

- `best_deep_svdd.pth` stores the model and hypersphere center.
- `frozen_artifact.json` stores `fixed_validation_threshold` and run metadata.
- `VALIDATION_COMPLETE_DO_NOT_TUNE_ON_TEST.txt` is the Validation completion marker.

The command writes `FINAL_TEST_metrics.csv` and `FINAL_TEST_predictions.csv`. If the matching `validation_metrics.csv` is present, the command also writes `VALIDATION_AND_TEST_PROPOSED_FULL.csv`. The metrics column named `AUPRC` stores scikit-learn average precision. Keep the historical Test results in their archive and use a separate working directory for replay.

### Frozen-Test figures

```bash
python -B run.py visualize --data-root "local_data/landslide4sense" --run-dir "local_runs/full"
```

Use the same frozen Full checkpoint and JSON. When present, the matching `FINAL_TEST_predictions.csv` is used to verify labels, predictions, scores, and the threshold. Include `best_autoencoder_full.pth` from the same run for the reconstruction panels. Output goes to `FINAL_TEST_VISUALIZATIONS/`, which contains PNG and PDF panels, a figure manifest, metrics, per-patch predictions, and a feature cache.

## Full terrain displacement

Enter `Analyses/Terrain_Registration_ReadOnly/`. The analysis shifts the two terrain channels together by 1, 2, and 4 pixels in four directions. The spectral channels and frozen model settings are fixed. It compares each shifted run with the unshifted reference.

Run the array-level tests with the bundled code.

```bash
python -B -m unittest selftest_project2.ShiftTests
```

For historical replay, copy the original `evidence/` directory to this analysis folder. The SHA-256 manifest lists the nine evidence files expected by the code. You also need the matching original Full checkpoint, frozen JSON, per-patch Test predictions, and Test HDF5 pairs. The configuration script prompts for current locations if the paths recorded in the evidence have moved.

```bash
python -B configure_project2.py
python -B run_project2.py prepare
python -B run_project2.py run
python -B run_project2.py report
```

The workflow checks the original baseline and writes shift predictions, condition summaries, audit records, and `report.html` under a run directory in `analysis_outputs/`.

## Paired terrain displacement

Enter `Analyses/Project2B_MultiSeed_Redo/` for the bundled source and shift specification checks.

```bash
python -B selftest.py
```

To aggregate historical Test predictions, set `historical_seed42_shift_results` in `config.json` to the directory with the seed-42 `predictions_long.csv`. Place the archived tables for seeds 43–46 at `<output_root>/seed_<seed>/test/predictions_long.csv`. The tables must cover the same Test patches for both `AuxOn_matched` and `AuxOff_matched` across the unshifted condition and all 12 shifts.

```bash
python -B analyze_multiseed.py --split test
```

The result directory `<output_root>/analysis_test/` contains per-condition metrics, paired comparisons, coverage-stratified summaries, and figures. The included `manage.py` and `shift_eval.py` handle paired runs and frozen shift inference. Use the study data and matching run artifacts for those workflows. See `python -B manage.py --help` and `python -B shift_eval.py --help` for their arguments.
