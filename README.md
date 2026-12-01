# CustomerIQ

CustomerIQ groups synthetic retail customers by purchase behavior and ranks them by the risk of making no purchase in the next 60 days. A chronological holdout compares a recency-only baseline with a behavioral logistic model. An offline dashboard shows segment profiles, holdout results, and a June outreach queue constrained to a fixed contact budget. **The recency-only baseline found the most churners at the fixed 10% budget** on the March holdout.

![CustomerIQ dashboard with March holdout results and December segment profiles](docs/dashboard.png)

## Run locally

Use Python 3.11 and Make. The release was verified on macOS 26.4.1 (25E253), arm64, and Python 3.11.15. Run these commands from the repository root. Setup installs the pinned dependencies into `.venv`. The remaining commands run offline on one CPU worker.

```sh
make setup
make test
make smoke
make reproduce
make acceptance
make demo PORT=8765
```

`make smoke` runs the full workflow for 160 customers in `runs/smoke/`. `make reproduce` runs the 5,000-customer default and writes `runs/current/index.html`. `make acceptance` runs the unit and integration tests, rebuilds the default workload twice in separate clean directories, checks byte equality, and independently recalculates the holdout metrics and contact selection from the score files.

Open [the loopback dashboard](http://127.0.0.1:8765/) while `make demo` is running. Stop the server with Ctrl+C. You can also open `runs/current/index.html` directly in a browser. The page and its downloads are local files.

```sh
make reproduce CUSTOMERS=12000 OUTPUT=runs/workload-12000
make reproduce CUSTOMERS=5000 BUDGET=15 SEED=42 OUTPUT=runs/budget-15
```

`BUDGET` is an integer percentage from 1 to 100. Each run writes a complete directory before it updates the `current` symlink. Rebuilding the same identity checks byte equality against the stored artifacts. Use distinct output directories to keep multiple configurations directly accessible.

## Architecture

```mermaid
flowchart LR
    A[Seeded customer and transaction CSVs] --> B[Validate IDs, amounts and UTC timestamps]
    B --> C[Build point-in-time RFM snapshots]
    C --> D[June, September and December training rows]
    D --> E[December RFM: log1p, scale, four K-means segments]
    D --> F[Recency-only logistic regression]
    D --> G[Behavioral logistic regression]
    E --> G
    C --> H[March labeled holdout]
    E --> H
    F --> H
    G --> H
    C --> I[June unlabeled population]
    E --> I
    G --> I
    H --> J[AP, lift, cohort and segment results]
    I --> K[Ranked budget-selected queue]
    J --> L[Offline dashboard and hashed artifacts]
    K --> L
```

All customer and transaction records are generated locally from seeded distributions. Customer IDs are invented, and no external datasets or real customer records are used. The generator draws UTC acquisition times, purchase cadences and spend with variation within each latent group. Customers may never purchase or may permanently exit. Latent group and exit data stay inside the generator. The default produces **5,000 customers and 35,563 transactions**. [Dataset assumptions, schema, time bounds, counts and SHA-256 hashes](docs/evidence/default-dataset.json).

### Time boundaries and leakage controls

```mermaid
flowchart LR
    A["Train snapshots<br/>Jun 1, Sep 1, Dec 1 · 2024"] --> B["Last training label matures<br/>Jan 30 · 2025"]
    B --> C["Temporal holdout<br/>Mar 1 · 2025"]
    C --> D["Holdout label matures<br/>Apr 30 · 2025"]
    D --> E["Score outreach<br/>Jun 1 · 2025"]
    E --> F["Observation ends<br/>Jun 30 · 2025"]
    F -.-> G["Outreach label would mature<br/>Jul 31 · 2025"]
```

- Eligibility starts at acquisition. At snapshot time `t`, recency uses the last purchase at or before `t`. Frequency and spend use `(t − 90 days, t]`. Customers with no past purchase receive tenure plus one day for recency, zero orders and spend, and a separate never-purchased flag.
- Churn means zero purchases in `(t, t + 60 days]`. A label is available only when the entire interval fits inside the declared observation window. The June queue carries scores and features with outcomes pending.
- Four K-means segments are fitted on December RFM, one row per eligible training customer. The fitted log transform, scaler and centers are reused for every assignment. The churn models train on 6,236 rows from three historical snapshots. Returning holdout customers appeared in at least one training snapshot. New holdout customers first became eligible after December.

## Evaluation

The table reports average precision (AP) as the non-interpolated PR-AUC summary. Lift divides precision within the top 10% by cohort churn prevalence. Budgets use a ceiling for each population, and ties use ascending customer ID. Cohort rows apply the same policy independently within each cohort. [Default run manifest with exact metrics and source hashes](docs/evidence/default-manifest.json).

| March 2025 cohort | Churners / eligible | Recency AP | Behavioral AP | Recency lift | Behavioral lift | Churners found, recency / behavioral (budget) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 2,163 / 3,827 | 0.9154 | 0.9199 | 1.7601× | 1.7462× | 381 / 378 (383) |
| Returning | 1,846 / 2,986 | 0.9425 | 0.9429 | 1.6176× | 1.6013× | 299 / 296 (299) |
| New | 317 / 841 | 0.6246 | 0.6583 | 2.0600× | 2.1224× | 66 / 68 (85) |

The behavioral model improved overall AP and found two additional churners among the 85 new-customer slots. The recency baseline found three more churners at the overall budget and three more within the returning cohort. The demo uses behavioral scores to illustrate how the frozen segments and churn model work together.

Across ten pairs of five K-means seeds, mean adjusted Rand index (ARI) was **0.99962** and the minimum was **0.99905**, measured on 2,986 December training customers. On the March holdout, 1,408 of 1,502 customers assigned to Segment 4 churned, compared with 129 of 909 in Segment 1. The relationship describes the synthetic holdout. [Seed pairs and segment denominators](docs/evidence/default-manifest.json).

In one measured 5,000-customer run, the workflow took **1.87 seconds**, reached **189.5 MB** maximum RSS and wrote **2.91 MB** of artifacts. The 12,000-customer run took **1.87 seconds**, reached **212.9 MB** maximum RSS and wrote **6.97 MB**. These are single-run measurements on the tested Mac. Both were within the 2 GB memory and 1 GB artifact budgets. [Resource measurements and commands](docs/evidence/resources.json).

### Limits

The synthetic generator makes purchase cadence and exit behavior persistent, so real-world accuracy remains unknown. The comparison covers one temporal holdout and one seed for the generated population. Small model differences have no uncertainty estimates. ARI measures sensitivity to initial seeds on a fixed snapshot. Stability over time and probability calibration would require separate evaluation. The rankings predict inactivity. Campaign impact requires randomized treatment and control.

## Demo walkthrough

1. In **Holdout evaluation**, compare AP and the number of churners the two models found at the same budget. The new-customer row represents a separate ranking on its own cohort.
2. In **Segment profiles**, compare median recency, 90-day orders and 90-day spend in original units. The last column shows March churn counts and denominators for the frozen segment assignments.
3. In **Outreach queue**, inspect the top **471 of 4,705** eligible customers for June. Filter by segment or page through the selection. All 471 selected customers belong to Segment 4 for this seed and budget. The CSV contains the entire ranking and the `selected` flag.

![June outreach queue showing ranks, scores, segment filter and contact budget](docs/outreach.png)

## Artifacts and portfolio notes

| File in `runs/current/` | Contents |
| --- | --- |
| `customers.csv`, `transactions.csv`, `dataset.json` | Seeded inputs, generator assumptions and provenance |
| `holdout_scores.csv`, `metrics.json` | Point-in-time features, cohort labels, both model scores, outcomes and metric denominators |
| `segment_profiles.csv` | Training profiles in original units and holdout counts |
| `outreach_ranking.csv`, `index.html` | Budget flags, full June ranking and offline dashboard |
| `manifest.json` | Normalized command, configuration, installed versions, source hashes, artifact hashes and observed results |

[Design decisions](DESIGN_DECISIONS.md)

## Licensing

CustomerIQ is a publicly viewable portfolio project with no open-source license grant. The dependencies are installed separately under their own terms. [Third-party license inventory](THIRD_PARTY.md).
