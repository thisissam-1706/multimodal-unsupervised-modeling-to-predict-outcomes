# modeling/oct: OCT + patient-data representation

Run with `/home/sampadram/miniconda3/envs/pip-env/bin/python` from anywhere. Paths live in `config.yaml`.

| step | command | needs |
|---|---|---|
| 1 | `python modeling/oct/check_env.py [--weights]` | HF login + access to the gated RETFound repo for `--weights` |
| 2 | `python modeling/oct/catalog.py --decode-check` | about 15 min (decodes all pixels) |
| 3 | `python modeling/oct/preprocess.py` | catalog.csv |
| 4 | `python modeling/oct/extract.py --limit-participants 1`, then without the flag; `python modeling/oct/aggregate.py` | GPU, weights |
| 5 | `python modeling/oct/clinical_embed.py` and `... --all-participants` | |
| 6 | `python modeling/oct/eval_oct.py` (also `--train-only`, `--region onh`) | embeddings |
| 7 | `python modeling/oct/eval_crossmodal.py` (same flags) | clinical.parquet, selected variant |
| 8 | `python modeling/oct/fuse.py`, `python modeling/oct/eval_fused.py` (same flags) | |
| 9 | `python modeling/oct/report_tables.py` | result CSVs |

`--debug-random-weights` (extract/aggregate/evals) writes to `outputs/debug_random/` using a randomly
initialised ViT: pipeline test only, never report those numbers.
Tests: `python -m pytest modeling/oct/tests`.
