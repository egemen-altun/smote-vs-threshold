# SMOTE or moving the threshold? A short write-up

Egemen Altun, Üsküdar American High School

## Question
When only a tiny share of cases are positive (like fraud), models tend to miss them. Two common fixes are SMOTE, which makes synthetic positive examples before training, and threshold moving, which keeps the model as it is and just lowers the cut-off for saying "positive". I wanted to know two things: which one finds more fraud, and which one still gives probabilities you can believe.

## Data and method
I used the real credit-card dataset from OpenML (284,807 transactions, 492 frauds, 0.17% fraud). Because there are only 492 frauds, I made the fraud rate 5%, 2%, 1% and 0.5% by changing how many normal transactions I kept next to them. Every case is real.

Each time, I split the data 70/30. SMOTE was used inside an `imblearn` pipeline so it only touched the training data. The threshold was chosen on the training data (best F1). I compared four things: the plain model, SMOTE, SMOTE with the probability correction from Dal Pozzolo et al. (2015), and the plain model with a moved threshold. I used logistic regression and XGBoost, 5 random splits for each setting (160 runs).

To check if probabilities are honest I used the calibration intercept. It is 0 for honest probabilities and negative when the model says "fraud" too often.

## What I found
1. **SMOTE gave dishonest probabilities in every setting I tried (average of 5 splits).** With logistic regression the intercept went from -3.06 at 5% fraud to -6.18 at 0.5%. At 0.5%, the average predicted fraud probability was about 0.07 when the real rate was 0.005. With XGBoost it was also bad, between -1.64 and -3.69.
2. **Threshold moving kept the probabilities as they were.** The model doesn't change, so the intercept stayed near 0 for logistic regression (-0.12 to 0.12).
3. **Threshold moving found fraud better, not just differently.** At 0.5% fraud, logistic regression F1 was 0.848 with a moved threshold and 0.335 with SMOTE. For XGBoost it was 0.869 against 0.606. Threshold moving had the higher F1 in all 40 paired runs I compared.
4. **Ranking doesn't change.** Plain and threshold-moved models have exactly the same AUPRC in every run. A cut-off can't reorder scores, so it can only change where the line is drawn.
5. **The correction formula helps, but not always.** It almost fixed logistic regression at 5% and 2%, but got worse as fraud got rarer (-0.89 at 0.5%). With XGBoost it overcorrected (intercept 1.3 to 1.6).

On 6 other small imbalanced datasets SMOTE's intercept was between -1.78 and -6.27, and the plain model stayed close to 0.

## Limits
This is mostly one dataset with PCA features, and the low fraud rates are made on purpose rather than found in the wild. The threshold was tuned on F1 only once per split. The correction formula was designed for undersampling, and SMOTE creates new points, so it may change more than just the class balance. 492 frauds is also not a lot.

## Conclusion
If the goal is to catch rare cases and also report a believable risk, moving the threshold was the better choice here. SMOTE is fine if you only need a ranking, but its probabilities shouldn't be trusted without a fix, and the fix I tried didn't work for every model.

## References
- Collell, G., Prelec, D. and Patil, K.R. (2018) A simple plug-in bagging ensemble based on threshold-moving for classifying binary and multiclass imbalanced data. Neurocomputing, 275, pp. 330-340.
- Dal Pozzolo, A., Caelen, O., Johnson, R.A. and Bontempi, G. (2015) Calibrating probability with undersampling for unbalanced classification. IEEE Symposium Series on Computational Intelligence, pp. 159-166.
- Elor, Y. and Averbuch-Elor, H. (2022) To SMOTE, or not to SMOTE?
- Esposito, C. et al. (2021) GHOST: adjusting the decision threshold to handle imbalanced data in machine learning. Journal of Chemical Information and Modeling.
- van den Goorbergh, R. et al. (2022) The harm of class imbalance corrections for risk prediction models. Journal of the American Medical Informatics Association.
