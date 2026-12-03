# SMOTE or moving the threshold?

A small project I did for the Cambridge summer school. When a dataset is very imbalanced (here, 0.17% fraud), two common fixes are:

- **SMOTE:** create fake minority examples, then train on the balanced data.
- **Threshold moving:** train as usual, then lower the cut-off for calling something "fraud".

I wanted to know which one catches more fraud, and which one still gives believable probabilities.

## Data
Real credit-card transactions from European cardholders (Sept 2013): 284,807 transactions, 492 frauds. It's the same dataset Dal Pozzolo et al. (2015) released, loaded from OpenML (id 1597).

For the first experiments I kept all 492 frauds and 60,000 random normal transactions (fraud rate 0.81%), split 70/30. Later I went back to the full data and changed the fraud rate from 5% down to 0.5%.

## Method
- Model: logistic regression with standard scaling
- SMOTE is only applied to the training data, inside an `imblearn` pipeline, so no fake cases leak into the test set
- Threshold is picked on the training data (best F1), never on the test set
- Also tried the probability correction formula from Dal Pozzolo et al. to repair SMOTE's probabilities

## Results (test set, 148 frauds)

| Method | Recall | Precision | F1 | Brier | Calibration intercept |
|---|---|---|---|---|---|
| Plain model (0.5 cut-off) | 82.4% | 97.6% | 0.894 | 0.0015 | -0.13 |
| SMOTE | 90.5% | 32.0% | 0.473 | 0.0166 | -5.76 |
| Threshold moved (0.14) | 87.8% | 92.2% | 0.900 | 0.0015 | -0.13 |
| SMOTE + correction | 90.5% | 32.0% | 0.473 | 0.0019 | -0.96 |

A calibration intercept of 0 means the probabilities are honest, and negative means the model overstates the risk.

What I found:
1. Both fixes catch more fraud than the default model, but SMOTE pays for it with a lot of false alarms (precision drops to 32%).
2. SMOTE's probabilities are far too high. The average predicted fraud probability was 0.066 while the real rate was 0.008, about 8 times too much.
3. Moving the threshold keeps the probabilities honest because the model itself doesn't change.
4. When I made fraud rarer (5% down to 0.5%), SMOTE's calibration got worse, and the correction formula helped less and less.
5. Plain and threshold-moved models rank cases identically (same AUPRC). A cut-off can't change the order of scores, only where the line is drawn.

## Limits
- Only logistic regression in this notebook
- One dataset
- The rate experiment uses 3 random splits per rate, so the numbers are a bit noisy
- With only 492 frauds, small differences shouldn't be over-read

## Run it
Open `smote_vs_threshold.ipynb` in Google Colab and use Runtime > Run all. It takes about 8 minutes, mostly the data download.

## References
- Dal Pozzolo, A. et al. (2015) on calibrating probabilities after undersampling for unbalanced classification
- Collell, G., Prelec, D. and Patil, K. (2018) on threshold-moving ensembles for imbalanced data
- Esposito, C. et al. (2021) GHOST: adjusting the decision threshold for imbalanced data
- Elor, Y. and Averbuch-Elor, H. (2022) "To SMOTE, or not to SMOTE?"
- van den Goorbergh, R. et al. (2022) on the harm of class imbalance corrections for risk prediction models
