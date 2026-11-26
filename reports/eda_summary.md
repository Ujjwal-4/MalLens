# Phase 1 - Exploratory Data Analysis

**Dataset:** Synthetic behavioural malware dataset

## Overview

- Samples: **2,390**
- Families: **6**
- Total API calls: **219,062**
- Median sequence length: **91** calls
- Source formats: sequence_csv

## Class distribution

| Family | Samples | Share |
|---|---:|---:|
| benign | 535 | 22.4% |
| ransomware | 307 | 12.8% |
| trojan | 435 | 18.2% |
| backdoor | 371 | 15.5% |
| worm | 398 | 16.6% |
| spyware | 344 | 14.4% |

## Sequence length

| Family | Mean | Median | Min | Max | p95 |
|---|---:|---:|---:|---:|---:|
| benign | 75.6 | 77 | 13 | 108 | 104 |
| ransomware | 109.5 | 111 | 18 | 147 | 143 |
| trojan | 84.8 | 85 | 14 | 117 | 115 |
| backdoor | 100.0 | 101 | 14 | 138 | 132 |
| worm | 94.4 | 96 | 15 | 128 | 125 |
| spyware | 97.2 | 97 | 16 | 133 | 129 |

## Missing values

| Column | Missing | Missing % |
|---|---:|---:|
| sandbox_score | 117 | 4.90% |
| sample_size_bytes | 78 | 3.26% |
| sandbox_duration_sec | 37 | 1.55% |

Required fields (`sample_id`, `family`, `api_sequence`) are complete; missingness is confined to optional sandbox metadata.

## Duplicates and leakage risk

- Unique API sequences: **2,350**
- Exact duplicate groups: **40**
- Extra duplicate rows: **40**
- Duplicate API bags (order-insensitive): **40**
- Distinct pairs with 5-gram cosine >= 0.80: **30**
- Unique sequences involved in near-duplicate pairs: **60**

Phase 2 removes duplicates **before** the train/test split to prevent leakage.

## IOC coverage

| Field | Coverage | Median items |
|---|---:|---:|
| created_files | 97.5% | 10.0 |
| modified_files | 97.5% | 9.0 |
| child_processes | 92.7% | 7.0 |
| registry_keys | 92.6% | 5.0 |
| ports | 88.5% | 2.0 |
| http_hosts | 85.8% | 3.0 |
| dns_queries | 85.6% | 4.0 |
| ip_addresses | 85.5% | 4.0 |
| deleted_files | 76.6% | 2.0 |
| registry_deletes | 48.4% | 1.0 |
| injected_processes | 48.2% | 1.0 |

## Most frequent APIs overall

| Rank | API | Count |
|---:|---|---:|
| 1 | `Sleep` | 13,704 |
| 2 | `WriteFile` | 10,038 |
| 3 | `RegSetValueExW` | 9,884 |
| 4 | `CreateFileW` | 9,184 |
| 5 | `CloseHandle` | 8,162 |
| 6 | `CopyFileW` | 6,902 |
| 7 | `CreateProcessW` | 5,749 |
| 8 | `FindFirstFileW` | 5,390 |
| 9 | `RegCreateKeyExW` | 4,722 |
| 10 | `ReadFile` | 4,257 |
| 11 | `RegCloseKey` | 4,111 |
| 12 | `FindNextFileW` | 3,779 |
| 13 | `GetSystemInfo` | 3,565 |
| 14 | `send` | 2,813 |
| 15 | `GetProcAddress` | 2,705 |

## Figures

- `reports/figures/01_class_distribution.png`
- `reports/figures/01_sequence_length_distribution.png`
- `reports/figures/01_top_apis_per_family.png`
- `reports/figures/01_missing_values.png`
- `reports/figures/01_duplicate_profile.png`
- `reports/figures/01_ioc_coverage.png`

## Next phase

Phase 2 deduplicates, splits before fitting, builds frequency/n-gram/IOC features,
and handles class imbalance on the training split only.
