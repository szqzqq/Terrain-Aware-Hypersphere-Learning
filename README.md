# Terrain-Aware Hypersphere Learning with Feature-Channel Attention for Patch-Level Landslide Identification

This repository contains the Full model and the terrain displacement experiments. The model uses multispectral images, slope, and elevation to score image patches by their squared distance from a saved hypersphere center.

## Installation and demo

Use Python 3.10. Install a CPU or CUDA build of PyTorch suited to your environment. [PyTorch installation](https://pytorch.org/get-started/locally/)

From the repository root, install the remaining dependencies and check the bundled examples.

```bash
python -m pip install -r requirements.txt
python -B run.py demo
```

The demo should assign label **0** to the patch with **3.125%** mask coverage and label **1** to the patch with **12.5%** coverage, followed by `PASS`.

## Full model

Arrange the study files as `images/<split>/image_*.h5` and `annotations/<split>/mask_*.h5`. Use the split names `train`, `validation`, and `test`. Obtain the matching study masks, including those for Validation and Test. [Landslide4Sense dataset record](https://doi.org/10.5281/zenodo.10463239)

Replace the example data path with your local path and use a new output directory when training.

```bash
python -B run.py full validation --data-root "local_data/landslide4sense" --run-dir "local_runs/full"
python -B run.py full test --data-root "local_data/landslide4sense" --run-dir "local_runs/full"
python -B run.py visualize --data-root "local_data/landslide4sense" --run-dir "local_runs/full"
```

The training command selects the checkpoint and decision threshold on Validation. The Test command uses the frozen checkpoint, hypersphere center, and threshold. The visualization command exports figures from frozen inference. The separate study label rule assigns the landslide class when positive pixels cover **more than 5%** of the patch mask.

## Terrain displacement

| Folder | Workflow |
| --- | --- |
| `Analyses/Terrain_Registration_ReadOnly/` | Applies 1-, 2-, and 4-pixel shifts in four directions to the terrain channels of the frozen Full model. Historical inference requires the matching evidence and frozen Test inputs. |
| `Analyses/Project2B_MultiSeed_Redo/` | Runs paired terrain-shift sensitivity workflows and aggregates saved predictions across five seeds. Historical aggregation requires matching per-seed prediction tables. |

The study data, trained weights, audit evidence, and historical predictions are obtained separately. See the [reproduction guide](docs/reproduce.md) for required files, self-tests, and experiment commands.

Additional code for the ablation studies, baseline comparisons, and terrain displacement experiments is available from the authors upon request.

## License

The source code and documentation are released under the [MIT License](LICENSE). Separately distributed data, checkpoints, and evidence follow their own terms.
