# ADAPT-Wild: CCT Experimental Results

## 1. Experiment status

The CCT baseline experiment is frozen. The test split must not be regenerated,
the test results must not be modified, and no model tuning may use test labels.

- Dataset: Caltech Camera Traps
- Test split: test
- Test samples: 1730
- Classes: 11
- Random seed: 20260928
- Checkpoint validation accuracy: 0.9342

## 2. Baseline classifier

- Test accuracy: 0.9416
- Macro precision: 0.7725
- Macro recall: 0.7045
- Macro F1: 0.7228
- Weighted F1: 0.9399
- Recorded inference time: 462.20 seconds

## 3. Calibration results

The saved calibration report is included below as source material.
Its numerical claims should be checked against the associated metrics files
before final manuscript submission.

# ADAPT-Wild: CCT Temperature-Scaling Evaluation

## Experimental safeguards

- Test set: 1,730 frozen images across 11 classes.
- Temperature: 0.7324521763010854, fitted on validation data only.
- No test-based temperature fitting or test-split regeneration.

## Test metrics

| Metric | Original | Temperature-scaled |
|---|---:|---:|
| Accuracy | 0.941618 | 0.941618 |
| Macro F1 | 0.722761 | 0.722761 |
| NLL (lower is better) | 0.277195 | 0.227730 |
| Multiclass Brier (lower is better) | 0.095763 | 0.090446 |
| ECE, 15 equal-width bins (lower is better) | 0.082523 | 0.021854 |
| Mean maximum confidence | 0.866162 | 0.947145 |

## Paired bootstrap results

Differences are temperature-scaled minus original; negative values favor temperature scaling for NLL and Brier.

| Resampling unit | Metric difference | 95% CI |
|---|---|---|
| Image | NLL: -0.049465 | [-0.058739, -0.039788] |
| Image | Brier: -0.005316 | [-0.007808, -0.002742] |
| Sequence | NLL: -0.049465 | [-0.059177, -0.039350] |
| Sequence | Brier: -0.005316 | [-0.007863, -0.002696] |

## Interpretation

Temperature scaling improved NLL and multiclass Brier score while preserving classification accuracy. The paired bootstrap confidence intervals for the differences exclude zero under both image-level and sequence-level resampling. These intervals quantify resampling uncertainty and should not be presented as a substitute for a prespecified hypothesis test.

## Reproducibility

- Test metrics: `/content/drive/MyDrive/ADAPT-Wild/experiments/CCT_complete_experiment/calibration/test_temperature_scaling_v1/test_calibration_metrics.csv`
- Image-level bootstrap: `/content/drive/MyDrive/ADAPT-Wild/experiments/CCT_complete_experiment/calibration/test_temperature_scaling_v1/paired_bootstrap_comparison_v1/paired_bootstrap_summary.csv`
- Sequence-level bootstrap: `/content/drive/MyDrive/ADAPT-Wild/experiments/CCT_complete_experiment/calibration/test_temperature_scaling_v1/sequence_bootstrap_v2/sequence_bootstrap_summary.csv`


## 4. Selective prediction results

The saved selective-prediction report is included below as source material.

# CCT Selective Prediction — Final Report

## Dataset and method

- Dataset: Caltech Camera Traps (CCT)
- Frozen test images: 1730
- Unique sequences: 1523
- Confidence: maximum softmax probability
- Temperature: 0.7324521763, fitted on validation data
- Acceptance rule: confidence >= threshold

## Risk–coverage results

| Metric | Original | Temperature-scaled |
|---|---:|---:|
| AURC | 0.010218 | 0.009124 |

- Difference (scaled − original): -0.001094
- Relative AURC reduction: 10.71%
- Sequence-bootstrap replicates: 2000
- Sequence-bootstrap 95% CI for difference: [-0.002230, -0.000272]

The observed AURC difference is negative, and the reported sequence-bootstrap
confidence interval excludes zero. This supports a lower observed AURC for
temperature-scaled confidence on this CCT test set, subject to the assumptions
of the resampling procedure.

## Confidence verification

- Original confidence recomputation passed: True
- Scaled confidence recomputation passed: True
- Spearman correlation between original and scaled maximum confidence:
  0.996585
- Kendall tau: 0.965524

Temperature scaling preserves each image's predicted class but can change the
ranking of maximum confidence across different images.

## Interpretation and limitations

The results are specific to the frozen CCT test set. The ranking diagnostic's
image-level bootstrap does not account for sequence dependence. Fixed confidence
thresholds can also accept different numbers of samples before and after scaling.
The findings do not establish cross-dataset generalization to WCS or Snapshot
Serengeti.

## Reproducibility and integrity

- Frozen test split modified: No
- Model retrained: No
- Existing frozen results overwritten: No
- Supporting threshold metrics: `selective_prediction_threshold_metrics.csv`
- Supporting curve points: `risk_coverage_curve_points.csv`
- Sequence-bootstrap summary: `sequence_bootstrap_aurc_summary.json`
- Confidence audit: `confidence_recomputation_audit.json`


## 5. Class-wise metrics

The table below is read from the saved per-species metrics file.

|   class_id | species                  |   precision |   recall |   f1_score |   support |
|-----------:|:-------------------------|------------:|---------:|-----------:|----------:|
|          0 | bos taurus               |    0.932584 | 0.965116 |   0.948571 |        86 |
|          1 | canis familiaris         |    0.925234 | 0.916667 |   0.92093  |       108 |
|          2 | canis latrans            |    0.94335  | 0.938725 |   0.941032 |       408 |
|          3 | didelphis virginiana     |    0.948775 | 0.986111 |   0.967083 |       432 |
|          4 | felis catus              |    0.929577 | 0.94964  |   0.939502 |       139 |
|          5 | lynx rufus               |    0.921466 | 0.916667 |   0.91906  |       192 |
|          6 | procyon lotor            |    0.955782 | 0.942953 |   0.949324 |       298 |
|          7 | puma concolor            |    1        | 0.333333 |   0.5      |         3 |
|          8 | sus scrofa               |    0        | 0        |   0        |         1 |
|          9 | taxidea taxus            |    0        | 0        |   0        |         3 |
|         10 | urocyon cinereoargenteus |    0.941176 | 0.8      |   0.864865 |        60 |

## 6. Frozen experiment safeguards

- Freeze status: FROZEN
- Test split: frozen sequence split
- VLM results used: False
- VLM status: blocked_by_free_tier_api_quota
- Freeze policy: no test split regeneration, no test-result modification,
  no test-set tuning, and preservation of reproducibility artifacts.

## 7. Limitations and manuscript checks

1. Results describe the frozen CCT test set; they do not by themselves
   establish cross-dataset generalization.
2. Rare-class metrics must be interpreted in light of very small support.
3. Calibration and selective-prediction claims should be reported with their
   saved bootstrap confidence intervals and exact evaluation protocol.
4. The temporal result recorded in the freeze record requires verification
   against its underlying metrics and predictions before inclusion.
5. The VLM component was blocked by a free-tier API quota; no VLM results
   were used in the frozen experiment.

Report generated: 2026-10-10T17:31:22.502794+00:00


## 8. Temporal aggregation

Saved test-set metrics report:
- Frame-level accuracy: 0.941618
- Majority-vote accuracy: 0.947472
- Confidence-weighted accuracy: 0.947472
- Majority-vote absolute improvement: 0.005854
- Test frames: 1730
- Unique sequences: 1523
- Sequence lengths: {'1': 1330, '2': 179, '3': 14}

Interpretation: these are observed results on the frozen test set. The
temporal comparison is not independent test-set validation. The recorded
method uses majority voting and confidence-weighted voting over frame
predictions; full probability-vector temporal aggregation was not performed.
