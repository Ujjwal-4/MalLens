# Phase 5 — Explainability Summary

- **Explained model:** Random Forest
- **SHAP sample size:** 180 held-out test samples

## Top 10 Global Features (Mean |SHAP|)

| Rank | Feature | Mean |SHAP| | Plain-English Behaviour |
|---:|---|---:|---|
| 1 | `api_cat_ratio__network` | 0.06215 | Share of API calls in Cuckoo-style category 'network' |
| 2 | `api_freq__FindNextFileW` | 0.04362 | frequency of `FindNextFileW` API calls |
| 3 | `api_freq__FindFirstFileW` | 0.04222 | frequency of `FindFirstFileW` API calls |
| 4 | `proc_cmd__vssadmin` | 0.04146 | vssadmin was invoked (shadow-copy deletion signal) |
| 5 | `proc_cmd__bcdedit` | 0.04123 | bcdedit was invoked (boot/recovery tampering signal) |
| 6 | `api_freq__ReadFile` | 0.03616 | frequency of `ReadFile` API calls |
| 7 | `api_freq__GetLogicalDrives` | 0.03576 | frequency of `GetLogicalDrives` API calls |
| 8 | `api_tag_count__keylog` | 0.03503 | Number of API calls for the 'keylog' behaviour (captures keystrokes) |
| 9 | `file_total_unique` | 0.03489 | Unique paths across created, modified and deleted files |
| 10 | `api_cat_ratio__ui` | 0.03464 | Share of API calls in Cuckoo-style category 'ui' |

## Per-Family Sample Explanations (Top 5 Behaviours)

### benign (`mbd-ben-033b81744e0b` -> `benign`, confidence=99.38%)
- elevated frequency of `CoInitializeEx` API calls (value=0.025, SHAP=+0.068), which indicates benign
- absence of repetition rate of consecutive/repeated API calls (value=0, SHAP=+0.019), which indicates benign
- elevated frequency of `RegQueryValueExW` API calls (value=0.025, SHAP=+0.017), which indicates benign
- high Distinct APIs divided by sequence length (value=1, SHAP=+0.016), which indicates benign
- absence of Share of API calls in Cuckoo-style category 'network' (value=0, SHAP=+0.015), which indicates benign

### ransomware (`syn-ran-0004` -> `ransomware`, confidence=99.67%)
- high vssadmin was invoked (shadow-copy deletion signal) (value=1, SHAP=+0.055), which indicates ransomware
- high bcdedit was invoked (boot/recovery tampering signal) (value=1, SHAP=+0.052), which indicates ransomware
- high Unique paths across created, modified and deleted files (value=51, SHAP=+0.045), which indicates ransomware
- elevated Share of API calls for the 'crypto' behaviour (uses cryptographic APIs) (value=0.24, SHAP=+0.043), which indicates ransomware
- elevated frequency of `CryptEncrypt` API calls (value=0.104, SHAP=+0.042), which indicates ransomware

### trojan (`mal2019-tro-00022` -> `spyware`, confidence=30.67%)
- elevated Distinct APIs divided by sequence length (value=0.05, SHAP=+0.018), which indicates spyware
- elevated repetition rate of consecutive/repeated API calls (value=0.95, SHAP=+0.017), which indicates spyware
- high total length of the API call sequence (value=180, SHAP=+0.010), which indicates spyware
- high diversity (Shannon entropy) of API calls (value=3.01, SHAP=+0.008), which indicates spyware
- absence of Share of API calls in Cuckoo-style category 'network' (value=0, SHAP=+0.007), which indicates spyware

### backdoor (`mal2019-bac-00003` -> `worm`, confidence=38.04%)
- elevated repetition rate of consecutive/repeated API calls (value=0.989, SHAP=+0.021), which indicates worm
- elevated Distinct APIs divided by sequence length (value=0.0111, SHAP=+0.020), which indicates worm
- elevated TF-IDF weight of API bigram 'LdrLoadDll -> LdrGetProcedureAddress' in the training vocabulary (value=0.41, SHAP=+0.011), which indicates worm
- elevated diversity (Shannon entropy) of API calls (value=0.286, SHAP=+0.009), which indicates worm
- elevated frequency of `LdrGetProcedureAddress` API calls (value=0.95, SHAP=+0.009), which indicates worm

### worm (`mal2019-wor-00560` -> `worm`, confidence=29.94%)
- elevated TF-IDF weight of API bigram 'NtQueryValueKey -> NtClose' in the training vocabulary (value=0.426, SHAP=+0.011), which indicates worm
- elevated TF-IDF weight of API trigram 'NtOpenKey -> NtQueryValueKey -> NtClose' in the training vocabulary (value=0.159, SHAP=+0.010), which indicates worm
- elevated TF-IDF weight of API bigram 'NtClose -> NtClose' in the training vocabulary (value=0.8, SHAP=+0.010), which indicates worm
- elevated TF-IDF weight of API bigram 'NtOpenKey -> NtQueryValueKey' in the training vocabulary (value=0.423, SHAP=+0.009), which indicates worm
- absence of frequency of `CoInitializeEx` API calls (value=0, SHAP=+0.007), which indicates worm

### spyware (`mal2019-spy-01101` -> `worm`, confidence=29.39%)
- elevated Distinct APIs divided by sequence length (value=0.0222, SHAP=+0.017), which indicates worm
- elevated repetition rate of consecutive/repeated API calls (value=0.978, SHAP=+0.016), which indicates worm
- elevated frequency of `NtClose` API calls (value=0.228, SHAP=+0.012), which indicates worm
- high diversity (Shannon entropy) of API calls (value=1.57, SHAP=+0.008), which indicates worm
- absence of frequency of `CoInitializeEx` API calls (value=0, SHAP=+0.007), which indicates worm
