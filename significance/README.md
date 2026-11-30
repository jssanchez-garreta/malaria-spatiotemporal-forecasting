# Statistical Significance & Bootstrap Inference (`significance/`)

This directory implements panel-appropriate hypothesis testing and uncertainty estimation for comparative model evaluation on the 2021–2024 out-of-sample test partition.

## Scripts
- **`20b-Panel_Statistical_Tests_FDR.py`**: Aggregates annual absolute loss differentials per region ($N = 340$ independent spatial units to account for within-region serial correlation), enforces a uniform sign convention ($\text{DM} < 0 \implies \text{Model A superior}$), and applies Benjamini–Hochberg False Discovery Rate (`BH-FDR`) adjustment across all $\binom{9}{2} = 36$ model pairs.
- **`21-StatisticalSignificance.py`**: Generates full pairwise $9 \times 9$ Wilcoxon signed-rank and Diebold–Mariano matrices.
- **`21c-Regime_Bootstrap_CI.py`**: Computes $95\%$ region-clustered bootstrap confidence intervals ($B = 1{,}000$ resamples of `admin1` units with replacement) for out-of-sample RMSE across Arid/Sahelian, Transitional/Highland, and Tropical/Humid zones.
- **`21d-Full_36_Pairwise_EffectSizes.py`**: Computes region-blocked effect sizes (mean regional loss differential $\bar{d}$ with 95% region-bootstrap CI, median $\bar{d}_r$, and regional win-rate fraction) alongside paired $t$-tests and Wilcoxon signed-rank tests with BH-FDR adjustment across all $36$ model pairs.
- **`21e-Country_Clustered_Sensitivity.py`**: Evaluates country-clustered bootstrap $95\%$ confidence intervals ($B = 2{,}000$) and country-aggregated ($C = 20$) paired Wilcoxon and $t$-tests with BH-FDR adjustment to assess sensitivity to broader geographic and national dependence.
