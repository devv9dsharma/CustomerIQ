# Design decisions

## Model purchase inactivity with a matured label

The synthetic retail scenario has purchases and acquisition dates. A customer is eligible as soon as they are acquired, and churn is operationally defined as no purchase in `(snapshot, snapshot + 60 days]`. Customers can return later. The June scoring snapshot has no mature labels because its observation window ends before July 31.

Point-in-time features include purchases at the snapshot and exclude all later events. The last training outcome matures on January 30, before the March 1 holdout. Standardization, clustering, encoding and classifiers are fitted on training rows and then frozen. Returning customers were eligible at a training snapshot, while new customers entered after the last training snapshot. Reporting these groups separately exposes differences in history length, base rates and ranking quality. A rolling backtest with customer-level resampling could quantify how sensitive these results are to time and repeated customers. [Snapshot logic](customeriq/data.py) · [Boundary tests](tests/test_data.py).

## Fit K-means on recency, frequency and spend

Recency, 90-day order count and 90-day spend summarize activity at different scales. `log1p` compresses long tails while retaining zeros, and standardization makes the units comparable in Euclidean distance. K-means gives a low-cost partition of these three dimensions. To interpret the groups, the dashboard shows medians in original units. Fitting on the final training snapshot gives each eligible customer one row for clustering.

Five seeds with ten restarts each yielded ten pairwise adjusted Rand indices and a mean of 0.99962 on the 2,986 training customers. ARI corrects for chance agreement and is invariant to segment labels. This measures initialization sensitivity on one snapshot. Longitudinal stability would require measuring assignment changes across dates. Alternative segment counts or a Gaussian mixture could be compared on training-period stability, group size and interpretability. [Model code](customeriq/models.py) · [Seed comparisons](docs/evidence/default-manifest.json).

## Judge a contact-constrained model at the actual cutoff

The recency baseline is a one-variable logistic regression trained on the same snapshots as the behavioral model. The behavioral model adds 90-day frequency and spend, tenure, a never-purchased flag and a one-hot encoding of frozen segment membership. An ablation using the behavioral features without segment membership would isolate the segment contribution.

The **recency baseline led at the overall 10% contact budget** with **381 of 383** selected customers observed to churn, compared with **378 of 383** for the behavioral model. Overall average precision was 0.9154 for recency and 0.9199 for the behavioral model. AP summarizes the whole ranking, while lift and precision at budget measure the specific selection.

The top-383 lists overlapped by 224 customers. Each model selected 159 exclusive customers, all returning customers in Segment 4. Recency found 158 churners in its exclusive selections and the behavioral model found 155. In the separately ranked new cohort, the behavioral model found 68 churners at 85 slots, compared with 66 for recency. The June dashboard demonstrates the full behavioral pipeline and shows scores with outcomes pending. [Holdout metrics](docs/evidence/default-manifest.json) · [Cutoff investigation](docs/evidence/cutoff-investigation.json).

## Estimate outreach impact through random assignment

To measure whether contact reduces churn, freeze the eligibility rules, ranking cutoff and contact offer before a test. Randomly assign eligible high-risk customers to outreach or business as usual. Stratify by risk band and account for household-level spillovers if needed. Record assignment, delivery and opt-outs, and analyze the outcome by original assignment even when delivery fails.

Specify the 60-day outcome, minimum detectable effect, sample size and stopping rule in advance. After labels mature, report the intention-to-treat difference in churn rates with a confidence interval. Offer costs and contribution margin can inform a rollout decision. The synthetic holdout evaluates ranking, and the project contains no treatment data.

## Stage outputs and keep the workload local

The workflow stages a complete run before atomically replacing the `current` symlink. A matching run identity requires byte-identical stored outputs. A conflict stops the rebuild and preserves the pointer, and the integration suite exercises that failure path. [Rerun test](tests/test_cli.py).

CSV materialization and repeated snapshots scale with transaction volume and eligible customer-snapshot pairs. K-means restarts multiply clustering work, and the static dashboard grows with the number of selected rows. Larger workloads could use date-partitioned inputs, incremental aggregates, MiniBatchKMeans and a paginated server-side queue while preserving the as-of rules and ranking tie-breaker. [Resource measurements](docs/evidence/resources.json).
