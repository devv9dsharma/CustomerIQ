# CustomerIQ

Combine customer segmentation with forward-looking churn analysis.

## Input and provenance

Generate customer acquisition dates and timestamped transactions with a declared observation end. Define churn as no purchase within 60 days after an eligible snapshot.

## Architecture and implementation contract

Build as-of recency/frequency/monetary features, transform skew and fit K-means on training customers. Profile segments in original units and compare cluster stability across seeds. Compare a recency-only churn baseline with logistic regression using behavioral features and frozen segment assignments.

## Evaluation protocol

Use chronological snapshots with a label-maturity gap and report returning versus new-customer performance. Compare PR-AUC and lift at a fixed contact budget. Evaluate segment stability with adjusted Rand index. Describe associations without claiming campaign impact.

## Acceptance scenarios and demonstration

Test boundary timestamps, immature labels, zero purchases and stable inference transforms. Demo a segment profile and an outreach ranking with explicit budget.

## Dependencies and compute

Use Python 3.11 and NumPy, pandas, scikit-learn. Use pytest for verification. Lock compatible versions during implementation. Design the default fixture for a laptop CPU, one worker, at most 2 GB working memory and 1 GB of generated files. These are design budgets. Measure actual usage and disclose deviations. Provide a tiny smoke fixture plus a configurable larger workload.

## Interview focus

How would you measure whether contacting high-risk customers actually reduces churn?
