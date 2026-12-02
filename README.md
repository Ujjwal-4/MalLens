# MalLens — Malware Classification Through System Behaviour Analysis Using Machine Learning

A behaviour-based malware **family** classifier for SOC triage and digital forensics.
Sandbox telemetry (API calls, file/registry changes, network traffic, process activity)
is converted into numeric features and classified into six families:
`benign`, `ransomware`, `trojan`, `backdoor`, `worm`, `spyware`.

> **Status:** All phases (Phases 1–7) complete. End-to-end pipeline verified with `pytest`.

> **Safety:** this repository **never executes malware**. It parses pre-collected
> Cuckoo/CAPE JSON reports or tabular behavioural data. The bundled dataset is
> **synthetic and clearly labelled**; it contains no executable payloads.

---

## Quick start

Tested with Python 3.13 on Windows; the code targets Python 3.10+ and needs no GPU.

```powershell
# 1. Environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# 2. Launch the pre-trained Streamlit demo right away (model & demo reports are included)
streamlit run app/streamlit_app.py
```

### Re-running the full ML pipeline from scratch

```powershell
# A. Synthetic-only pipeline
python -m src.generate_synthetic
python -m src.data --input data/raw/synthetic/api_sequences.csv --strict

# B. OR Hybrid real + synthetic pipeline (auto-downloads MalBehavD-V1 & Mal-API-2019)
python -m src.generate_synthetic
python -m src.prepare_hybrid_dataset
python -m src.data --input data/raw/hybrid_dataset.csv --strict

# C. Continue with EDA, features, training, evaluation, explainability & tests
python -m src.eda
python -m src.features
python -m src.train
python -m src.evaluate
python -m src.explain
python -m pytest -q
```

On macOS/Linux use `source .venv/bin/activate` and the same `python -m ...` commands.

### Phase 1 outputs

| Artefact | Location |
|---|---|
| Synthetic CSV (sequence + IOC columns) | `data/raw/synthetic/api_sequences.csv` |
| 60 Cuckoo/CAPE-style JSON reports | `data/raw/synthetic/cuckoo_reports/` |
| Dataset card / synthetic disclaimer | `data/raw/synthetic/dataset_card.md` |
| Canonical dataset | `data/processed/samples.jsonl` |
| Reproducibility manifest | `data/processed/manifest.json` |
| EDA report | `reports/eda_summary.md` |
| Figures | `reports/figures/01_*.png` |
| Tables | `reports/tables/eda_*.csv` |

### Phase 2 outputs

| Artefact | Location |
|---|---|
| Clean train/test split metadata | `data/processed/features_meta.csv` |
| Split assignments | `data/processed/train_test_split.csv` |
| Removed duplicate audit trail | `data/processed/removed_duplicates.csv` |
| Full sparse feature matrix (`1,010` synthetic / `1,024` hybrid cols) | `data/processed/features_all.npz` |
| Feature names, in matrix column order | `data/processed/feature_names.json` |
| Interpretable dense feature table | `data/processed/features_dense.csv` |
| Feature dictionary (name, description, source) | `data/processed/feature_dictionary.csv` |
| Class weights computed on train only | `data/processed/class_weights.json` |
| Leakage audit | `data/processed/leakage_report.json` |
| Fitted vocabulary + TF-IDF models | `models/feature_artifacts/feature_extractor.joblib` |
| Phase 2 figures | `reports/figures/02_*.png` |
| Phase 2 tables | `reports/tables/phase2_*.csv` |

The complete model-ready table is the sparse `.npz` matrix plus
`feature_names.json`; `features_dense.csv` is the human-readable subset
(sequence, frequency, IOC and process features) for inspection and SHAP work.
`src.features.load_feature_bundle()` returns aligned `X_train`, `X_test`,
labels, metadata, feature names and class weights for Phase 3.

---

## Dataset

### Synthetic demo data (default)

`src/generate_synthetic.py` produces **2,390 samples** (including 40 exact and 30
near duplicates) from six family-conditioned API phase templates. The generator:

- samples 45-145 ordered Windows API calls per sample, with 2.5% noise;
- derives IOC lists (files, registry keys, DNS/HTTP, IPs, ports, child processes,
  injection targets) from API semantics;
- simulates 3-8% missing sandbox telemetry and 2% evasive/very short samples;
- uses only **reserved or documentation** network indicators
  (`.example` / `.test` / `.invalid`, RFC 5737 and RFC 1918 ranges);
- writes JSON reports but **no executable files**.

The generated CSV is already labelled with `source=synthetic`; the dataset card
repeats the disclaimer. Results on this data are a pipeline demonstration, not
evidence about real-world malware detection.

### Using a real dataset

Replace the synthetic input with either format below and rerun `src.data`.

**A. CSV with API sequences** (recommended)

```csv
sample_id,family,api_sequence
s1,ransomware,"NtCreateFile;CryptEncrypt;WriteFile;DeleteFileW"
s2,benign,"CreateFileW;ReadFile;CloseHandle"
```

Accepted separators: `;`, `|`, `,`, whitespace, or a JSON list. The loader also
auto-detects:

- **long format**: `sample_id,family,api[,call_index]` (one API per row, ordered);
- **wide count format**: one row per sample, one numeric column per API.

**B. Cuckoo 2.x / CAPE reports**

```powershell
python -m src.data --input path/to/reports --format cuckoo --strict
```

Reports are parsed defensively; malformed files are skipped with a warning. The
family label is resolved from a `labels.csv` sidecar, `metadata.family` /
`info.family`, the parent folder, or the filename prefix (`ransomware__x.json`).
Example `labels.csv`:

```csv
filename,sample_id,family
ransomware__x.json,abc123,ransomware
```

Public datasets that fit this loader include pre-collected Cuckoo/CAPE report
archives and API-call-sequence datasets. Check each dataset's licence and
citation requirements before redistributing it. **Do not execute samples.**

---

## Project structure

```
MalLens/
├─ data/raw/                    # synthetic input, Cuckoo/CAPE JSONs, verified_demo_samples.csv
├─ data/processed/              # canonical samples.jsonl, features, dictionary, manifest
├─ notebooks/01_eda.ipynb       # thin notebook over src.eda
├─ src/
│  ├─ config.py                 # paths, families, seed
│  ├─ utils.py                  # logging, seeding, JSON helpers
│  ├─ api_semantics.py          # static API -> behaviour tags
│  ├─ similarity.py             # stateless 5-gram hashing (dedup/leakage audit)
│  ├─ generate_synthetic.py     # safe demo data generator
│  ├─ prepare_hybrid_dataset.py # auto-downloads MalBehavD-V1 & Mal-API-2019 + merges synthetic
│  ├─ build_verified_demo_csv.py# exports 20 verified test samples per family
│  ├─ build_presentation.py     # generates 5-slide PowerPoint deck
│  ├─ data.py                   # CSV / Cuckoo loaders, canonical schema, validation
│  ├─ eda.py                    # Phase 1 analysis + plots
│  ├─ features.py               # Phase 2 dedup, split, features, class weights
│  ├─ train.py                  # Phase 3 RF / XGBoost / SVM / LogReg + 5-fold CV
│  ├─ evaluate.py               # Phase 4 test metrics, ROC/PR, confusion matrix, error analysis
│  └─ explain.py                # Phase 5 SHAP global/local + plain-English behaviours
├─ models/                      # best_model.joblib + feature_artifacts/
├─ reports/                     # figures, tables, evaluation/explainability summaries, PPTX
├─ app/streamlit_app.py         # Phase 6 Streamlit SOC triage demo
└─ tests/                       # 29 pytest checks across Phases 1–6
```

### Canonical schema

One row per sample. Lists are preserved in JSONL and joined with `;` in CSV.

| Column | Meaning |
|---|---|
| `sample_id`, `family` | identity and target label |
| `api_sequence` | ordered API calls |
| `created_files`, `modified_files`, `deleted_files` | file IOCs |
| `registry_keys`, `registry_deletes` | registry IOCs |
| `dns_queries`, `http_hosts`, `ip_addresses`, `ports` | network IOCs |
| `child_processes`, `injected_processes` | process/injection indicators |
| `source`, `source_format`, `source_file` | provenance |
| `has_order` | false for wide count matrices (n-grams unreliable) |
| `sandbox_score`, `sample_size_bytes`, `sandbox_duration_sec` | optional metadata, **not model features** |

---

## Phase 1 results (synthetic)

- 2,390 samples, 219,062 API calls, median sequence length 91.
- Class counts after duplicate injection: benign 535, trojan 435, worm 398,
  backdoor 371, spyware 344, ransomware 307 (12.8% minority).
- Required fields have **no missing values**; only optional sandbox metadata is
  missing (score 4.9%, size 3.3%, duration 1.6%).
- 40 exact duplicate rows in 40 groups; 30 distinct high-similarity pairs
  (5-gram cosine >= 0.80) involving 60 sequences. Phase 2 removes these before
  splitting.
- IOC coverage: files 97.5%, child processes 92.7%, registry 92.6%, network
  85.5-88.5%, injection 48.2%.

See `reports/eda_summary.md` and the six figures in `reports/figures/`.

**Expected checks:** all 20 tests pass. `tests/test_data.py` covers schema
correctness, CSV sequence/long/wide round-trips, Cuckoo parsing and label
override, duplicate-ID validation, synthetic-output safety, and an EDA smoke test.

---

## Phase 2 results (synthetic)

### Deduplication and split

- **2,390 raw samples -> 2,320 clean samples** after removing 40 exact duplicates
  and 30 near duplicates (1,856 train / 464 test, 80/20 stratified, seed 42).
- Near duplicates are found with a **stateless 5-gram hashing cosine >= 0.80**
  before the split, so no similarity model is fitted on the full dataset.
- Removed rows and their representatives are recorded in
  `data/processed/removed_duplicates.csv`.
- Leakage audit after splitting: **0 cross-split pairs at the 0.80 threshold**,
  0 sample-ID overlap, 0 exact-sequence overlap; maximum cross-split cosine is
  **0.083**. The details are in `data/processed/leakage_report.json`.

| Family | Train | Test | Total | Weight |
|---|---:|---:|---:|---:|
| benign | 416 | 104 | 520 | 0.744 |
| ransomware | 240 | 60 | 300 | 1.289 |
| trojan | 336 | 84 | 420 | 0.921 |
| backdoor | 288 | 72 | 360 | 1.074 |
| worm | 304 | 76 | 380 | 1.018 |
| spyware | 272 | 68 | 340 | 1.137 |

### Features

**1,010 columns** in total, fitted on the training split only:

| Group | Columns | What it captures |
|---|---:|---|
| API frequency | 106 | Normalised frequency of each API in the training vocabulary |
| Sequence shape | 7 | Length, diversity, repeat ratio, entropy, top-API coverage, OOV rate |
| API semantics | 41 | Counts/ratios for crypto, injection, persistence, discovery, etc. |
| File behaviour | 6 | Created/modified/deleted files and deletion ratio |
| Registry behaviour | 6 | Reg keys, deletes, Run/RunOnce, Services persistence |
| Network behaviour | 26 | DNS/HTTP counts, unique IPs/ports, private-IP ratio, common ports |
| Process behaviour | 18 | Child processes, injection targets, suspicious command flags |
| API bigrams | 300 | TF-IDF over ordered 2-grams (`ngram_range=(2,2)`) |
| API trigrams | 500 | TF-IDF over ordered 3-grams (`ngram_range=(3,3)`) |

The API vocabulary and both TF-IDF vectorisers are fitted **only on train** and
saved with the extractor. Sequence/process/network features are deterministic
per sample and require no fitting. Optional sandbox metadata (`sandbox_score`,
`sample_size_bytes`, `sandbox_duration_sec`) is never used as a feature.

### Imbalance handling

Balanced class weights are computed from the **training split only** and saved in
`data/processed/class_weights.json`. We chose class weights over SMOTE for the
sparse TF-IDF space: interpolating between n-gram vectors can create API
co-occurrences that no real report would contain. Phase 3 passes these weights to
Random Forest, Logistic Regression, SVM and XGBoost. The `imbalanced-learn`
dependency is retained if an oversampling comparison is added later.

### Feature table and dictionary

- `features_all.npz`: 2,320 x 1,010 sparse matrix; rows align with
  `features_meta.csv` and columns with `feature_names.json`.
- `features_dense.csv`: 2,320 x 213 table with `sample_id`, `family`, `split` and
  the 210 interpretable features.
- `feature_dictionary.csv`: one row per column with `feature_name`,
  `description`, `feature_group` and `source_log_type`.
- `models/feature_artifacts/feature_extractor.joblib`: reusable transform for
  future report uploads in Phase 6.

**Expected Phase 2 checks:** `tests/test_features.py` verifies exact/near dedup,
stratified disjoint splits, leakage cleanup, dense feature semantics, train-only
vocabulary fitting, feature-dictionary coverage, class-weight maths, and the
full artefact round-trip. Run `python -m src.features` then `python -m pytest -q`.

---

## Phase 3–6 results (hybrid real + synthetic)

Combining real `MalBehavD-V1` (benign & malware), real `Mal-API-2019` (`trojan`, `backdoor`, `worm`, `spyware`), and synthetic IOC-rich traces (`4,985` raw -> `3,179` clean after deduplication: `2,543` train / `636` held-out test, `1,024` features):

### Model comparison (5-fold CV on 2,543 train + held-out 636 test)

| Model | CV Macro-F1 | Test Accuracy | Test Macro-F1 | ROC-AUC (OvR) | PR-AUC (Macro) |
|---|---:|---:|---:|---:|---:|
| **Random Forest** | 0.9318 (±0.0099) | 0.9371 | 0.9382 | 0.9961 | 0.9854 |
| **XGBoost** | 0.9323 (±0.0068) | 0.9450 | 0.9425 | 0.9968 | 0.9870 |
| **SVM** | 0.9186 (±0.0067) | 0.9072 | 0.9137 | 0.9776 | 0.9174 |
| **Logistic Regression** | 0.9171 (±0.0048) | 0.9135 | 0.9148 | 0.9771 | 0.9551 |

- Active demo model in `models/best_model.joblib`: **Random Forest** (well-calibrated probabilities across both real API-only traces and IOC-rich Cuckoo JSON reports; verified `4/4` on unseen `data/raw/real_demo_samples.csv` and `97.0%` on `syn-ran-0069.json`).
- Phase 4 figures (`04_model_comparison.png`, `04_confusion_matrix.png`, `04_per_family_f1.png`, `04_roc_curves.png`, `04_pr_curves.png`) and `reports/evaluation_summary.md`.
- Phase 5 SHAP figures (`05_shap_summary_bar.png`, `05_model_feature_importance.png`, `05_shap_sample_waterfall.png`) and `reports/explainability_summary.md`.
- Phase 6 Streamlit demo (`app/streamlit_app.py`): supports Cuckoo/CAPE JSON, `sequence_csv`, `long_csv`, `wide_counts_csv`, and `MalBehavD-V1-dataset.csv` uploads.
- Phase 7 academic report outline: `reports/report_outline.md`.

---

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| 1 | Setup, loaders, synthetic data, EDA | **Complete** |
| 2 | Dedup, leak-free split, frequency/n-gram/IOC features, imbalance handling | **Complete** |
| 3 | RF / XGBoost / SVM / Logistic Regression + CV + tuning | **Complete** |
| 4 | Metrics, confusion matrix, ROC/PR, model comparison, error analysis | **Complete** |
| 5 | SHAP global/local + plain-English top behaviours | **Complete** |
| 6 | Streamlit report upload demo with IOC summary + timeline | **Complete** |
| 7 | README, report outline, architecture diagram, limitations | **Complete** |

## Reproducibility

- Global seed `42` (`src/config.py`), passed explicitly to scikit-learn/XGBoost.
- Synthetic generation is deterministic for a given seed.
- `data/processed/manifest.json` records the seed, family set, sample counts,
  API-call totals and validation findings.
- Phase 2 writes a deterministic split (`train_test_split.csv`), feature matrix,
  feature names, class weights and fitted extractor. The leakage report records
  the exact audit method and threshold.
- `requirements.txt` uses compatible version ranges; freeze exact versions after
  installing if you need byte-for-byte environment reproduction.

## Known limitations

- The synthetic portion is template-generated and therefore easier to separate
  than real-world malware; `MalBehavD-V1` and `Mal-API-2019` lack file/registry/network IOCs.
- Scoped to six Windows families (`benign`, `ransomware`, `trojan`, `backdoor`, `worm`, `spyware`); no packers, sandbox evasion, or concept drift modeling.
- Optional metadata such as `sandbox_score` is deliberately excluded from features
  to avoid label leakage.
- Raw Cuckoo reports vary by version; the parser covers common Cuckoo 2.x/CAPE
  fields and skips malformed records rather than guessing.
- Near-duplicate removal uses a conservative 5-gram cosine threshold (0.80).
  Real datasets may need a lower threshold plus manual review; the audit trail is
  saved for inspection.
- The API vocabulary, TF-IDF n-grams and class weights are train-only. Models will
  not assign weight to APIs that never appear in the training split.
- N-grams are disabled automatically when the loader reports unordered wide-count
  data (`has_order = false`), because pseudo-order would create misleading
  sequences.
- Feature frequency and n-gram features are specific to this dataset's API
  vocabulary; swapping datasets requires rerunning `python -m src.features` and
  Phase 3 training.
