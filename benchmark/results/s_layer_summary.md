# LeakBench S stratum — results

- Tool: PipeAudit v0.1.0
- Cases: 400 (leaky + clean control each), seeds [0, 1, 2], wall 25.1 s with 4 worker(s)
- Case detection: 400/400 (recall 1.0000)
- Defect level: P=1.0000 R=1.0000 F1=1.0000
- Clean control: 0 flagged of 400 (FPR 0.0000)
- Magnitude vs clean-script reference: 380 comparable cases, exact 0.9974, within 1e-3 1.0000, mean |err| 0.000001

## Detection by pattern family

| family | cases | detected | case recall | P | R | F1 | static ok | clean flagged |
|---|---|---|---|---|---|---|---|---|
| duplicate_rows | 40 | 40 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 40/40 | 0 |
| full_data_decomposition | 20 | 20 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 20/20 | 0 |
| full_data_feature_selection | 80 | 80 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 80/80 | 0 |
| full_data_imputation | 60 | 60 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 60/60 | 0 |
| full_data_model_fit | 20 | 20 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 20/20 | 0 |
| full_data_scaling | 140 | 140 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 140/140 | 0 |
| target_encoding | 40 | 40 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 40/40 | 0 |

## Magnitude by pattern family (Delta_cf vs Delta_ref = S(leaky) - S(clean))

| family | comparable | mean Delta_ref | mean Delta_cf | mean abs err | exact | within 1e-3 |
|---|---|---|---|---|---|---|
| duplicate_rows | 20 | 0.02325 | 0.02325 | 0.00000 | 1.0000 | 1.0000 |
| full_data_decomposition | 20 | 0.00025 | 0.00025 | 0.00000 | 1.0000 | 1.0000 |
| full_data_feature_selection | 80 | 0.00518 | 0.00518 | 0.00000 | 1.0000 | 1.0000 |
| full_data_imputation | 60 | 0.00011 | 0.00012 | 0.00001 | 0.9833 | 1.0000 |
| full_data_model_fit | 20 | 0.03797 | 0.03797 | 0.00000 | 1.0000 | 1.0000 |
| full_data_scaling | 140 | 0.00922 | 0.00922 | 0.00000 | 1.0000 | 1.0000 |
| target_encoding | 40 | 0.03459 | 0.03459 | 0.00000 | 1.0000 | 1.0000 |

Not comparable with a clean-script reference (20 cases, resampling changes the evaluation rows): S-P16-breast_cancer, S-P16-wine, S-P16-iris, S-P16-digits, S-P16-syn_linear_easy, S-P16-syn_linear_hard ...
