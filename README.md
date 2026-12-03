# GDPR Enforcement Fines Analysis

An academic portfolio project exploring fine amounts in a curated sample of 40 European GDPR and related privacy enforcement records from 2019–2024. The workflow combines exploratory plots, a year-only regression with a chronological holdout, a two-sided Welch test, and exploratory K-means and PCA.

![Recorded fines by year](outputs/02_yearly_totals.png)

## Results

| Measure | Result |
| --- | --- |
| Input and analyzed records | 40 of 40 |
| Recorded years | 2019–2024 |
| Sum and median of amounts recorded as EUR | €3,634,186,000 and €9,000,000 |
| Year-only regression on log10 fine amounts | Slope +0.0450 log10 units per year, full-sample R² 0.0049 |
| Chronological holdout | 34 records through 2023 for training, 6 records in 2024 for testing. Train R² 0.0442, test R² −0.6311 |
| Two-sided Welch test on log10 amounts | 2019–2022 (n=28) vs. 2023–2024 (n=12). t=0.0042, p=0.9967 |
| K-means group sizes | 14, 16, and 10 with the supplied environment and random seed |
| PCA variance explained | 53.51% and 46.49% for the two components |

The fitted slope is positive, but year explains roughly 0.5% of the full-sample log-amount variation. On the six held-out records, the squared error exceeds that of the constant test-mean reference used by R². The Welch test found no statistically significant difference in mean log10 amounts between the two periods. The 95% confidence interval for early minus late is [−0.784, 0.787] log10 units.

K-means uses recorded year and log10 fine amount, standardized with sample standard deviations. The three groups are exploratory. The group with the highest median fine spans 2021–2024, while the group with the latest mean year has the lowest median fine. The two-component PCA plot re-expresses the same two features and retains their full variance.

## Reproduce

Tested with Python 3.13.5. Run from the project directory on macOS or Linux.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analysis.py
```

After installation, the script runs offline and writes to `outputs/`. Use `--output PATH` to write a separate copy and `--data PATH` to use another CSV with the same schema. Compatible inputs need sufficient coverage on both sides of the time splits and distinct observations for clustering. Cluster IDs and PCA axis signs may differ across environments.

- [metrics.json](outputs/metrics.json) contains sample counts, input hash, regression scores, Welch results, and PCA variance ratios.
- [yearly_summary.csv](outputs/yearly_summary.csv), [cluster_summary.csv](outputs/cluster_summary.csv), and [analyzed_records.csv](outputs/analyzed_records.csv) contain aggregate results and row-level cluster assignments and PCA coordinates.
- [outputs/](outputs/) contains eight PNG plots covering the distribution, yearly totals, boxplot, correlations, yearly scatter, fitted regression, clusters, and PCA projection.

## Data provenance and interpretation

[The bundled CSV](data/gdpr_fines_dataset.csv) is the original project attachment. Each row includes a recorded date and year, jurisdiction, regulator, entity, violation summary, fine amount, currency, and source URL. The analysis uses the supplied year and retains rows with an integer year and a finite, positive amount labeled EUR. All 40 rows pass and there are no exact duplicate rows. The pipeline applies no currency conversions, inflation adjustments, or appeal updates.

The sample is curated and its selection procedure is undocumented. Years have unequal counts, some entities recur, and large individual fines can dominate annual totals. Totals describe the recorded sample. The test treats rows as independent and should be read as exploratory given the sampling and repeated entities.

Source checks covered selected cases. For example, the CSV assigns the CNIL TikTok cookie case to January 2023, while the CNIL records its sanction decision on 29 December 2022. The DPC's €345 million TikTok announcement is dated 15 September 2023, while its final decision is dated 1 September 2023. The Spotify row records an EUR amount, while IMY reports SEK 58 million and the CSV supplies no exchange-rate method. The analysis preserves these values to reproduce the supplied dataset. [CNIL](https://www.cnil.fr/sites/cnil/files/atoms/files/lettre_information_cnil_janvier_2023.html) · [Irish DPC](https://www.dataprotection.ie/en/news-media/press-releases/DPC-announces-345-million-euro-fine-of-TikTok) · [Swedish IMY](https://www.imy.se/tillsyner/spotify-ratten-till-tillgang/)

The local package includes the supplied CSV for reproducibility. Its redistribution terms have not been established.
