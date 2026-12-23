# Model card: Retail mortgage PD model (example)

**Purpose.** Estimate 12-month probability of default at origination, for pricing and IFRS 9
stage 1 expected credit loss.

**Method.** Logistic regression on five drivers: unemployment rate, loan-to-value (LTV),
debt-to-income (DTI), borrower income, and days past due.

**Data.** Originations 2019Q1–2024Q4. Trained on 2019Q1–2022Q4, tested out of time on 2023Q1–2024Q4.

**Missing values.** Missing DTI values are imputed with the training-sample median.

**Performance.** Out-of-time AUC of 0.85 on the 2023–2024 holdout. Performance is stable over time
and the population is stable between development and holdout samples.

**Expected behaviour.** PD rises with LTV, DTI and unemployment and falls with income.
