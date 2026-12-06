# OCT + patient-data representation: implementation plan

Hand this file to Claude Code. Work through the steps in order. Each step ends with a
"Done when" check; do not start the next step until it passes. After each step, stop and
show the user the step's summary output, because the user runs the heavy steps on their
own laptop GPU and reviews results before continuing.

## 0. Goal and scope

Build a combined representation of **retinal OCT scans** and **patient data**
(clinical measurements, labs, survey/SDOH, demographics) for AI-READI participants, and
evaluate that representation.

This replaces the earlier clinical-only four-class modelling as the project's main line.
The clinical code in `modeling/` is reused only as the patient-data encoder (Step 5).

**What the data supports, and what it does not.** Only 13 participants have OCT. All
results involving OCT are exploratory, are reported with chance levels and permutation
p-values, and are never presented as clinical performance. The code must work unchanged
when more participants' scans are added later: no participant IDs, counts or device lists
are hard-coded.

## 1. Facts about the data (checked on 2026-12-06)

### Paths

All paths go in one config file (`modeling/oct/config.yaml`), never hard-coded in scripts.

- Repo: `/home/sampadram/Sampadram/IITH/SEM 7/Mini Project/ai_readi_clinical`
- OCT root: `/home/sampadram/Sampadram/IITH/SEM 7/Mini Project/Part_2/retinal_oct/structural_oct/`
- Patient-data table: `handoff/v2/features.csv`. It has one row per participant (1,067 rows) with columns `participant_id`, `split`, `study_group` and 79 features. Its schema is in `handoff/v2/feature_schema.json`.

Paths contain spaces, so quote them everywhere.

### OCT layout

- Layout: `<device>/<participant_id>/<participant_id>_<device>_<protocol>_..._<l|r>_<uid>.dcm`
- 324 DICOM files, about 8.8 GB, all `Ophthalmic Tomography Image Storage`, 8-bit grayscale.

| device folder | people | example macula volume (frames x rows x cols) | compression |
|---|---|---|---|
| `heidelberg_spectralis` | 12 | 61 x 496 x 768 | none |
| `topcon_maestro2` | 13 | 128 x 885 x 512 | JPEG baseline |
| `topcon_triton` | 13 | 320 x 992 x 320 | JPEG baseline |
| `zeiss_cirrus` | 13 | 128 x 1024 x 512 | JPEG 2000 |

Protocols seen for participant 1052:

| device | protocols |
|---|---|
| Spectralis | `ppol_mac_hr` (macula), `onh_rc_hr` (optic-nerve circle scan) |
| Maestro2 | `3d_macula`, `3d_wide`, `macula_6x6` |
| Triton | `3d_radial`, `macula_6x6`, `macula_12x12` |
| Cirrus | `mac_oct`, `disc_oct`, `macula_6x6_octa`, `disc_6x6_octa` (the last two are structural OCT acquired with OCTA) |

Each protocol is present for both eyes.

### Participants

- 13 participants: 1052, 1122, 1160, 1274, 4062, 4244, 4265, 4294, 7143, 7156, 7218, 7220, 7327. Participant 7156 has no Spectralis scans.
- All 13 are in `features.csv`: 11 are in the train split, 2 in val, none in test.
- Groups: 6 healthy, 4 pre-diabetes, 3 oral-medication. None is insulin-dependent.

### Hardware

The user's laptop is an ASUS TUF F15 FX506HC. It probably has an RTX 3050 laptop GPU with 4 GB of memory; confirm with `nvidia-smi`. The scripts must:

- run in fp16;
- choose the batch size automatically, backing off on out-of-memory errors;
- never fully fine-tune ViT-Large.

## 2. Rules

- **Fit nothing on test rows.** No OCT participant is in test, but the patient-data encoder must also be fitted on train rows only.
- **Identifiers are join keys only.** Never use `participant_id`, `split`, device name, file name, acquisition time or any UID as a model input. Device is used only for harmonisation and as an evaluation variable.
- **Leakage exclusions still apply to the patient-data encoder.** Use the existing exclusions in `contracts/forbidden_columns.txt` and the `A_clinical` / `C_clinical_survey_scores` feature-set logic in `modeling/src/features.py`.
- **Exception to the CLAUDE.md "never fit on val" rule.** The OCT analyses (Steps 6–8) use leave-one-person-out (LOPO) across all 13 OCT participants, including the 2 val participants. The user approves this exception by handing over this plan. Also report a sensitivity run on the 11 train participants only. If the user has not approved, use only the 11.
- **Put all new code under `modeling/oct/`** with its own tests in `modeling/oct/tests/`.
- **No changes to git state.** The user commits.
- **Keep the user's GPU in mind.** Every heavy step must support `--limit-participants N` and `--dry-run`, so it can be tried on 1 participant first.

## 3. Step 1: environment

1. Create `modeling/oct/requirements-oct.txt` with:
   - `torch` (CUDA build)
   - `timm`
   - `pydicom`
   - `pylibjpeg`, `pylibjpeg-libjpeg`, `pylibjpeg-openjpeg` (needed for the JPEG and JPEG 2000 files)
   - `huggingface_hub`
   - `numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`, `pyyaml`, `pyarrow`
2. Write `modeling/oct/check_env.py`. It prints:
   - GPU name and memory;
   - the torch and CUDA versions;
   - whether each of the 4 example files above decodes, and its pixel-array shape.
3. **Weights.** RETFound OCT weights (`RETFound_mae_natureOCT`, ViT-Large/16) are gated on Hugging Face. The user must register, accept the access form, and log in with `huggingface-cli login`.
   - The download step must fail with a clear message if access is missing.
   - Record the exact repo id, file name and file hash in `modeling/oct/outputs/weights_info.json`.
   - Use the official RETFound model definition (github.com/rmaphoh/RETFound_MAE, `models_vit.py`) or the equivalent timm `vit_large_patch16_224`.
   - Load the encoder weights with `strict=False` and **print the missing and unexpected keys**. Only the classification head and decoder keys may be missing or unexpected; anything else is an error.

**Done when:** `check_env.py` shows the GPU and decodes all 4 example files, and the weights load with only head/decoder keys missing or unexpected.

## 4. Step 2: catalogue and QC (CPU only, no weights needed)

Write `modeling/oct/catalog.py`. It walks the OCT root and writes `modeling/oct/outputs/catalog.csv` with one row per file.

**Columns:**

- `participant_id`: from the folder name. Also check it against the file-name prefix and the DICOM `PatientID`, if present; mismatch → QC fail.
- `device`: from the folder name. Cross-check with DICOM `Manufacturer` / `ManufacturerModelName`.
- `protocol`: the file-name token between the device and the laterality.
- `region`: one of `macula`, `onh`, `wide`, `radial`, mapped by a small explicit table in `config.yaml`. Fail loudly on an unknown protocol; never guess.
- `laterality`: from the DICOM `Laterality` / `ImageLaterality` tag, falling back to the file name. A disagreement between the two → QC fail.
- `frames`, `rows`, `cols`, `transfer_syntax`, `file_bytes`
- Pixel-spacing tags, if present.
- `decodes_ok`, plus simple intensity QC: mean, std and fraction of near-black frames.
- `qc_status` and `qc_reason`
- `split` and `study_group`: joined from `features.csv`, for reporting only.

Read headers with `stop_before_pixels=True` for speed. Fully decode only when `--decode-check` is given.

Also write `modeling/oct/outputs/catalog_summary.md` with:

- counts by device x region x laterality;
- people per device;
- missing combinations (for example, 7156 has no Spectralis scans);
- QC failures.

**Tests:** check the file-name parser on the real file-name patterns listed above, plus one unknown-protocol case that must fail.

**Done when:** the catalogue has 324 rows, every row has a participant, device, region and laterality, and the summary is shown to the user.

## 5. Step 3: B-scan preprocessing

Write `modeling/oct/preprocess.py`, with functions only and no output files yet.

- A volume is (frames, rows, cols). Each frame is one B-scan: depth x width.
- **Per B-scan:**
  1. convert to float;
  2. clip to the 1st–99th intensity percentile of that volume, then scale to [0, 1];
  3. resize to 224 x 224 (bilinear, no cropping, as in RETFound fine-tuning);
  4. repeat to 3 channels;
  5. normalise with the ImageNet mean and std, as RETFound expects.
- **Frame sampling:** `config.yaml` sets the B-scans per volume.
  - Default: all frames for volumes with at most 128 frames.
  - Larger volumes: an evenly spaced subset of 128 frames, keeping each kept frame's index.
- Keep a hook for a later optional retina-region crop, but leave it off by default.
- Save a QC figure, `outputs/figures/preprocess_examples.png`. For one participant, show raw and preprocessed middle B-scans for each device.

**Tests:**

- output shape is (N, 3, 224, 224);
- values are finite;
- frame indices are monotonic and within range.

**Done when:** the figure looks sensible to the user, with no all-black or flipped images.

## 6. Step 4: RETFound feature extraction (GPU, run by the user)

Write `modeling/oct/extract.py`.

- **Model:** load the RETFound encoder in eval mode, fp16, under `torch.inference_mode()`.
- **Embedding per B-scan:** the global-average-pooled patch tokens after the final norm, as the official RETFound `global_pool=True` path does. Optionally also save the CLS token. Both are 1024-d.
- **Processing:** stream one volume at a time, so the whole dataset never sits in memory. Run it in batches with an automatic batch size.
- **Outputs:** `modeling/oct/outputs/embeddings/bscan_<device>.parquet` (or `.npz`), with one row per B-scan: `participant_id`, `device`, `protocol`, `region`, `laterality`, `frame_index`, and the embedding.
- **Restartable:** skip volumes already done; `--force` redoes them.
- **Log:** write `outputs/extract_log.json` with runtime, number of volumes and B-scans, batch size used, peak GPU memory, weights hash and seed.

**Aggregation** (`modeling/oct/aggregate.py`, pure functions plus a script):

- volume vector = mean of its B-scan embeddings;
- eye vector per device = mean of that eye's **macula** volumes on that device (macula is the primary region because every device has it);
- person vector per device = mean of the two eyes;
- pooled person vector = mean over devices.

Save every level to `outputs/embeddings/{volume,eye,person}.parquet`, with a `n_contributing` column so gaps are visible. Repeat for the `onh` region as a secondary analysis.

**Done when:** `--limit-participants 1` runs end to end, the user then runs it on all 13, and the log is shown.

## 7. Step 5: patient-data representation

Write `modeling/oct/clinical_embed.py`.

- **Encoder:** reuse the existing clinical encoder code (`modeling/src/scarf.py` or `modeling/src/ae.py`; read `modeling/configs/scarf.yaml` and `ae.yaml`).
- **Training rows:** the train split only (747 rows), with feature set `C_clinical_survey_scores` and the existing train-only preprocessing.
- **Input exclusions:** no OCT participant's val row and no test row is used in fitting. No label is used.
- **Outputs:** the latent Z (64-d) for all 13 OCT participants, plus a baseline "raw" patient vector: the train-fitted imputed and scaled feature vector, without the autoencoder.
  - Save both to `outputs/embeddings/clinical.parquet`.
- **Glycemic ablation:** also produce versions without HbA1c and glucose (flag `--no-glycemic`). They are used in Step 8.

**Done when:** both representations exist for all 13 participants and the fit log confirms only train rows were used.

## 8. Step 6: OCT representation quality (device harmonisation)

Write `modeling/oct/eval_oct.py`. All learned pieces are fitted with LOPO: for each held-out person, fit on the other 12 and apply to the held-out one.

### Variants of the OCT person/eye vector

- **(a) raw:** the RETFound mean embedding, L2-normalised.
- **(b) device-centred:** subtract the per-device mean vector, fitted on the 12 training people, then L2-normalise.
- **(c) learned projection:** a small linear (or 1-hidden-layer, 256-d) projection on top of frozen RETFound features, trained with a contrastive loss (InfoNCE).
  - Positives: two volumes of the same eye and region from different devices.
  - Negatives: other people.
  - Tiny model, few epochs, fixed seed; it runs on CPU or GPU in seconds per fold.

### Evaluations

All three variants are evaluated, with chance levels shown.

- **E1, cross-device person retrieval.** For every ordered pair of devices (A, B), each held-out person's macula eye vector from A queries the 13 candidates' vectors from B. Report top-1 accuracy, top-3 accuracy and mean reciprocal rank (MRR).
  - Chance top-1 is 1/13 (1/12 when Spectralis is involved).
  - Permutation p-value: shuffle participant labels on the B side, 10,000 times.
- **E2, other-eye retrieval:** within one device, does a person's left eye retrieve their right eye?
- **E3, device leakage:** LOPO logistic regression predicting the device from the vector. Lower is better after harmonisation.
- **Figure:** a 2D PCA of the eye vectors, before and after harmonisation, coloured by device and marked by participant. PCA is fitted on all points, for visualisation only.

### Outputs

- `outputs/results/oct_quality.md`
- `outputs/results/oct_quality.csv`
- `outputs/figures/oct_pca_{raw,centred,projected}.png`

**Done when:** the tables include chance levels and p-values, and the user has picked the OCT variant to carry forward. The default is the best by mean E1 MRR; the report must state that this choice was made on these 13 people.

## 9. Step 7: OCT ↔ patient-data alignment

Write `modeling/oct/eval_crossmodal.py`, using the chosen OCT variant and both patient-data representations (raw, Z).

- **E4, representational similarity (RSA):** build the person-by-person cosine distance matrix in OCT space and in patient space. Report the Spearman correlation of their upper triangles, with a Mantel permutation test (10,000 permutations). No fitting involved.
- **E5, cross-modal retrieval (LOPO):**
  1. Reduce each modality with PCA to k components, fitted on the 12 training people (k in {2, 3, 5}, all reported).
  2. Fit CCA, or a ridge map from OCT to patient space, on the 12.
  3. Map the held-out person's OCT vector and rank all 13 patient vectors.
  4. Report top-1, top-3, MRR, chance and a permutation p-value.
- **E6, what OCT says about the patient (LOPO):** ridge regression from OCT PCA components to each of age, BMI, HbA1c, systolic BP and HDL.
  - Report Spearman correlation between predicted and true values, plus a permutation p-value.
  - Age is the positive control, because retinal images are known to carry age information.
  - Run the same with the glycemic-ablated patient representation where relevant.

**Outputs:** `outputs/results/crossmodal.md` and `.csv`, plus a scatter figure of predicted vs true age and HbA1c.

**Done when:** every number has its chance level or permutation p-value next to it.

## 10. Step 8: fused representation and evaluation

Write `modeling/oct/fuse.py` and `modeling/oct/eval_fused.py`.

### Fused vector per person

```
fused = [ w * z_patient_norm , (1 - w) * z_oct_norm , oct_available_mask ]
```

- Both parts are L2-normalised per modality before weighting.
- `w` is in {0.25, 0.5, 0.75}; all values are reported, and none is selected on results.
- For people without OCT, the OCT part is zeros and `oct_available = 0`. This lets the same function produce a fused table for all 1,067 people; save it to `outputs/embeddings/fused_all.parquet`.
- Variant: the CCA-aligned shared space from E5, fitted LOPO.

### Evaluations

Each is run with patient-only, OCT-only and fused representations, side by side.

- **E7, structure agreement:** for each person, compare their nearest neighbours in the fused space with their neighbours in each single modality. This shows which modality dominates the fused space at each `w`.
- **E8, group consistency (exploratory, 13 people, 3 classes present):**
  - LOPO 1-nearest-neighbour and 3-nearest-neighbour `study_group` agreement.
  - Report balanced accuracy, the chance level from label permutation, and the permutation p-value.
  - Report it as "do people of the same group sit closer together", never as a classifier result. Also run it without HbA1c and glucose.
- **E9, sensitivity:** repeat E5–E8 on the 11 train-only participants, and with the `onh` region instead of `macula`.

### Outputs

- `outputs/results/fused.md` and `.csv`
- `outputs/figures/fused_pca.png`: a PCA of the 13 people in patient-only, OCT-only and fused spaces, coloured by `study_group`, with the caption "exploratory, n = 13"

**Done when:** the patient-only, OCT-only and fused representations are compared on the same rows, and every metric has a chance level or permutation p-value.

## 11. Step 9: write-up

Write `report/section_oct_fusion.md`. The numbers come from the result CSVs via a small script; never type them by hand. It covers:

1. **Data:** what OCT exists (catalogue summary table) and QC results.
2. **Method:**
   - the preprocessing → RETFound → aggregation → harmonisation pipeline, as a diagram;
   - the patient encoder;
   - the fusion.
3. **Results:** E1–E8 tables with chance levels; the device-PCA figures; the age and HbA1c scatter plots.
4. **Limitations, stated plainly:**
   - n = 13, with no insulin-dependent participants;
   - 2 of the 13 are val participants (LOPO exception, with the train-only sensitivity run);
   - the projection variant and `w` were looked at on the same 13 people;
   - the data is cross-sectional;
   - large device effects;
   - no claims of clinical prediction, phenotypes or subtypes from these results.
5. **Scaling:** to add more participants' OCT, drop them into the OCT root and rerun Steps 2–8 unchanged. List the expected runtime per 1,000 B-scans from `extract_log.json`.

## 12. File map

```
modeling/oct/
  config.yaml
  requirements-oct.txt
  check_env.py
  catalog.py
  preprocess.py
  extract.py
  aggregate.py
  clinical_embed.py
  eval_oct.py
  eval_crossmodal.py
  fuse.py
  eval_fused.py
  report_tables.py
  tests/
  outputs/
    catalog.csv
    catalog_summary.md
    weights_info.json
    extract_log.json
    embeddings/
    results/
    figures/
```

`outputs/` is git-ignored except the `.md` result summaries.
