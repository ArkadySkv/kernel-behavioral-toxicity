# Paper 5 provenance

| quantity | file | key | value |
|---|---|---|---|
| binary random all-30 | d11_evaluation_results.json | `A_random_cv.binary_auc` | 0.998577 |
| binary grouped all-30 | d11_evaluation_results.json | `B_group_cv.binary_auc` | 0.993354 |
| binary grouped clean-26 | d12_results.json | `B_clean.binary_auc` | 0.921300 |
| binary clock-only | d12_results.json | `clock_only.binary_auc` | 0.998973 |
| binary unseen clean | d12_results.json | `C_clean.binary_auc` | 0.938846 |
| binary cross-session | d12_results.json | `D_clean_binary` | 0.350940 |
| multi grouped all-30 | d11_evaluation_results.json | `B_group_cv.multi_f1` | 0.884696 |
| multi grouped clean-26 | d12_results.json | `B_clean.multi_f1` | 0.475171 |
| multi clock-only grouped | d12_results.json | `clock_only.multi_f1_group` | 0.888249 |
| xruntime d3 | d3_statistical_results.json | `cross_runtime_auc` | 0.830180 |
| xruntime d4 unified | d4_unified_results.json | `transfer_v8_to_sm_auc` | 0.501700 |
| xruntime d4 unified p | d4_unified_results.json | `transfer_perm_p` | 0.461000 |
| SM within d4 | d4_unified_results.json | `sm_internal_cv_auc` | 0.511000 |
| xruntime d4 transfer | d4_transfer.json | `transfer_auc` | 0.673256 |
| xruntime d4 rigor kshot+coral | d4_rigor.json | `auc` | 0.872093 |
| xruntime d4 domainadapt best | d4_domain_adaptation_results.json | `best_auc` | 0.555000 |

clock-removal delta binary = 0.0721
clock-removal delta multiclass = 0.4095

## No archived source (removed or pending)
- binary 0.985 +- 0.014 (notebook re-run, unsaved)
- SM->V8 0.811 (no result file)
- confusion-matrix macro-F1 0.877 (unsaved)
- per-class F1 table (d11/d12 store only top_features)
- fig1/fig2/fig3/fig5: regenerate from the archived run