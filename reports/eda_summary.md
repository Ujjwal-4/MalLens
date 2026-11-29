# Phase 1 - Exploratory Data Analysis

**Dataset:** Synthetic behavioural malware dataset

## Overview

- Samples: **4,985**
- Families: **6**
- Total API calls: **527,469**
- Median sequence length: **98** calls
- Source formats: sequence_csv

## Class distribution

| Family | Samples | Share |
|---|---:|---:|
| benign | 1,034 | 20.7% |
| ransomware | 307 | 6.2% |
| trojan | 1,331 | 26.7% |
| backdoor | 771 | 15.5% |
| worm | 798 | 16.0% |
| spyware | 744 | 14.9% |

## Sequence length

| Family | Mean | Median | Min | Max | p95 |
|---|---:|---:|---:|---:|---:|
| benign | 61.7 | 62 | 10 | 153 | 104 |
| ransomware | 109.5 | 111 | 18 | 147 | 143 |
| trojan | 93.6 | 84 | 10 | 180 | 180 |
| backdoor | 134.4 | 131 | 12 | 180 | 180 |
| worm | 130.4 | 122 | 10 | 180 | 180 |
| spyware | 131.3 | 125 | 16 | 180 | 180 |

## Missing values

| Column | Missing | Missing % |
|---|---:|---:|
| sandbox_score | 2,712 | 54.40% |
| sample_size_bytes | 2,673 | 53.62% |
| sandbox_duration_sec | 2,632 | 52.80% |

Required fields (`sample_id`, `family`, `api_sequence`) are complete; missingness is confined to optional sandbox metadata.

## Duplicates and leakage risk

- Unique API sequences: **4,424**
- Exact duplicate groups: **214**
- Extra duplicate rows: **561**
- Duplicate API bags (order-insensitive): **240**
- Distinct pairs with 5-gram cosine >= 0.80: **372,007**
- Unique sequences involved in near-duplicate pairs: **1,352**

Phase 2 removes duplicates **before** the train/test split to prevent leakage.

## IOC coverage

| Field | Coverage | Median items |
|---|---:|---:|
| created_files | 46.7% | 10.0 |
| modified_files | 46.7% | 9.0 |
| child_processes | 44.5% | 7.0 |
| registry_keys | 44.4% | 5.0 |
| ports | 42.4% | 2.0 |
| http_hosts | 41.1% | 3.0 |
| dns_queries | 41.0% | 4.0 |
| ip_addresses | 41.0% | 4.0 |
| deleted_files | 36.7% | 2.0 |
| registry_deletes | 23.2% | 1.0 |
| injected_processes | 23.1% | 1.0 |

## Most frequent APIs overall

| Rank | API | Count |
|---:|---|---:|
| 1 | `LdrGetProcedureAddress` | 118,041 |
| 2 | `NtAllocateVirtualMemory` | 18,102 |
| 3 | `NtClose` | 16,261 |
| 4 | `Sleep` | 13,704 |
| 5 | `GetSystemMetrics` | 10,187 |
| 6 | `RegSetValueExW` | 9,975 |
| 7 | `LoadStringA` | 9,603 |
| 8 | `WriteFile` | 9,050 |
| 9 | `LdrLoadDll` | 8,202 |
| 10 | `CloseHandle` | 8,162 |
| 11 | `CreateFileW` | 8,161 |
| 12 | `LdrGetDllHandle` | 7,682 |
| 13 | `Process32NextW` | 5,487 |
| 14 | `RegCloseKey` | 5,466 |
| 15 | `CreateProcessW` | 5,030 |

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
