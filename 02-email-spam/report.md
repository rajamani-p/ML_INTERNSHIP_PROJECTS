# Email Spam Detection — Project Report

**Project:** `02-email-spam` (Classification)  
**Dataset:** [UCI Spambase (Dataset 94)](https://archive.ics.uci.edu/dataset/94/spambase) (`data/spambase.data`, `data/spambase.names`, `data/spambase.DOCUMENTATION`)  
**Notebook:** `email_spam_detection.ipynb`  
**Random Seed:** `random_state=42`

---

## 1. Introduction

Automated spam filtering is a core binary classification task that protects email users from unsolicited commercial messages (**spam**) while ensuring legitimate work and personal emails (**non-spam / ham**) reach the inbox safely. In this project, four supervised classifiers—**Gaussian Naive Bayes**, **Logistic Regression**, **Decision Tree Classifier**, and **Random Forest Classifier**—were built and compared using `email_spam_detection.ipynb`. Because flagging a legitimate email as spam (**false positive**) causes real disruption, **Precision** and **false-positive counts** are emphasized alongside Recall, F1-score, and Accuracy.

---

## 2. Problem Statement

Using **57 pre-extracted numeric features** representing word percentages, special character percentages, and capital-letter run lengths, predict the binary target **`is_spam`** (`1 = spam`, `0 = non-spam`). Because all features are already numeric, **no NLP text processing** is required. Key methodological goals are removing exact duplicates before splitting to prevent leakage, scaling features only where needed inside a `Pipeline` fitted on the training set, and evaluating the Precision–Recall trade-off honestly.

---

## 3. Dataset Description

**Original Source:** [UCI Machine Learning Repository — Spambase (Dataset 94)](https://archive.ics.uci.edu/dataset/94/spambase), created in **June–July 1999** by Mark Hopkins, Erik Reeber, George Forman, and Jaap Suermondt at Hewlett-Packard Labs (Palo Alto, CA).

- **Verified Input File:** `data/spambase.data` (`SHA-256: b1ef93de71f97714d3d7d4f58fc9f718da7bbc8ac8a150eff2778616a8097b12`)
- **Raw Shape:** `4,601` rows × `58` columns (`57` feature names parsed from `data/spambase.names` + `is_spam`), with `0` missing values.
- **Feature Types (`55` `float64`, `3` `int64`):**
  - `48` `word_freq_WORD` percentage features (`[0, 100]`)
  - `6` `char_freq_CHAR` percentage features (`;`, `(`, `[`, `!`, `$`, `#` in `[0, 100]`)
  - `3` capital run-length features (`capital_run_length_average`, `capital_run_length_longest`, `capital_run_length_total`)
- **Raw Class Distribution:** Non-Spam (`0`) = `2,788` (`60.60%`), Spam (`1`) = `1,813` (`39.40%`).

---

## 4. Data Preprocessing

1. **Conflicting-Label Check (Before Deduplication):** Grouping the raw data across all 57 feature columns revealed **`3` conflicting-label groups (`6` rows total)** with identical feature values and opposing `0`/`1` labels. In accordance with transparent data handling, these `6` records were **retained** rather than silently deleted or relabeled.
2. **Exact Duplicate Removal (Before Split):** Removed **`391`** exact duplicate rows (`4,601 -> 4,210` rows) before splitting so identical records cannot appear in both training and test sets.
   - **Cleaned Class Distribution (`4,210` rows):** Non-Spam (`0`) = `2,531` (`60.12%`), Spam (`1`) = `1,679` (`39.88%`).
3. **Stratified Train-Test Split:** Split `80:20` (`stratify=y, random_state=42`) into **`3,368` training rows** (`2,025` Non-Spam, `1,343` Spam) and **`842` test rows** (`506` Non-Spam, `336` Spam).
4. **Leak-Free Scaling:** `StandardScaler` was fitted **only on `X_train` inside a `Pipeline`** exclusively for **Logistic Regression**. Tree-based models (`Decision Tree`, `Random Forest`) are invariant to monotonic feature scaling, and `GaussianNB` was run directly on the continuous features as a baseline.

---

## 5. EDA

- **Scale Disparity:** Word and character frequencies range from `0.0` up to `42.81%`, whereas capital run-length features reach much larger magnitudes (`capital_run_length_average` max `1,102.5`, `capital_run_length_longest` max `9,989`, `capital_run_length_total` max `15,841`).
- **Zero-Inflation & Skewness:** Most emails contain only a subset of the 48 tracked words, creating heavy spikes at `0.0` and right-skewed distributions—violating the Gaussian bell-curve assumption of `GaussianNB`.
- **Strongest Class Indicators (Mean Difference, Spam − Non-Spam):**
  - **Higher in Spam:** `word_freq_your` (`+0.926`), `word_freq_you` (`+0.926`), `word_freq_free` (`+0.455`), `char_freq_!` (`+0.403`), `word_freq_our` (`+0.323`), `word_freq_remove` (`+0.271`), `word_freq_business` (`+0.244`), `word_freq_000` (`+0.234`).
  - **Higher in Non-Spam (1999 HP Labs context):** `word_freq_hp` (`-0.924`), `word_freq_george` (`-0.612`), `word_freq_hpl` (`-0.448`), `word_freq_re` (`-0.327`), `word_freq_edu` (`-0.290`), `word_freq_meeting` (`-0.231`), `word_freq_650` (`-0.180`), `word_freq_1999` (`-0.175`).

---

## 6. Data Visualization

### Class Distribution Before and After Duplicate Removal
![Class Distribution Before and After Duplicate Removal](plots/01_class_distribution.png)

### Top Discriminating Word and Character Frequencies
![Top Spam vs Non-Spam Feature Means](plots/02_top_spam_vs_ham_features.png)

### Feature Distributions (Zero-Inflation and Scale Differences)
![Feature Distributions for Word, Character, and Capital Run Length](plots/03_feature_distributions.png)

---

## 7. Model Implementation

Four classifiers were trained on the `3,368` training emails (`random_state=42`):
- **Gaussian Naive Bayes (Baseline):** Assumes each continuous feature follows a normal distribution within each class and treats features as conditionally independent, combining feature likelihoods via Bayes' rule. Simple and fast, but sensitive to zero-inflated, skewed data.
- **Logistic Regression:** Uses a `Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))])` to learn a weighted linear sum of standardized features passed through a sigmoid curve to estimate spam probability.
- **Decision Tree Classifier:** Learns sequential yes/no threshold splits (without scaling) to partition emails into spam and non-spam leaves. Easy to interpret, though a single deep tree can overfit.
- **Random Forest Classifier:** Trains an ensemble of Decision Trees on random subsets of emails and features (without scaling) and aggregates their votes, reducing overfitting compared to a single Decision Tree.

---

## 8. Results and Evaluation

Evaluated on the `842` unseen test emails (`506` Non-Spam, `336` Spam):

| Model | Precision | Recall | F1-score | Accuracy | False Positives (FP) | False Negatives (FN) | TN | TP |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Random Forest** | **0.9367** | 0.9256 | **0.9311** | **0.9454** | **21** | 25 | 485 | 311 |
| **Logistic Regression** | 0.9297 | 0.9048 | 0.9170 | 0.9347 | 23 | 32 | 483 | 304 |
| **Decision Tree** | 0.8817 | 0.8869 | 0.8843 | 0.9074 | 40 | 38 | 466 | 298 |
| **Gaussian Naive Bayes** | 0.7240 | **0.9524** | 0.8226 | 0.8361 | 122 | **16** | 384 | 320 |

### Confusion Matrices Across All Four Models
![Confusion Matrices Across Models](plots/04_confusion_matrices.png)

### Metrics and False Positive Comparison
![Metrics and False Positive Comparison](plots/05_model_comparison.png)

### Top Feature Importances (Random Forest)
The top predictors in Random Forest were `char_freq_!` (`0.1111`), `char_freq_$` (`0.0933`), `word_freq_remove` (`0.0844`), `word_freq_free` (`0.0753`), `capital_run_length_average` (`0.0656`), `capital_run_length_total` (`0.0517`), `capital_run_length_longest` (`0.0517`), and `word_freq_hp` (`0.0464`).

![Top 15 Feature Importances](plots/06_feature_importance.png)

---

## 9. Conclusion

1. **Precision and False Positives First:** Because blocking a legitimate email (False Positive) is the costliest mistake in spam filtering, Precision and FP counts drive model selection rather than Accuracy alone:
   - **Random Forest** led with **`0.9367` Precision** and only **`21` false positives** (out of `506` legitimate test emails).
   - **Logistic Regression** was a close second with **`0.9297` Precision** and **`23` false positives**.
   - **Decision Tree** had **`40` false positives** (`0.8817` Precision).
   - **Gaussian Naive Bayes** suffered **`122` false positives** (`0.7240` Precision), misclassifying nearly a quarter of legitimate test emails as spam because sparse, right-skewed frequencies violate its Gaussian assumption.
2. **Recall and the Precision–Recall Trade-Off:** Although **Gaussian Naive Bayes** achieved the highest **Recall (`0.9524`)** (`16` missed spam emails), catching slightly more spam caused `122` false alarms—an unacceptable trade-off in practice. **Random Forest** delivered the strongest overall balance (`Precision = 0.9367`, `Recall = 0.9256`, `F1-score = 0.9311`, `Accuracy = 0.9454`, `FP = 21`, `FN = 25`), while scaled **Logistic Regression** (`F1-score = 0.9170`, `FP = 23`) offered a simple, competitive linear alternative.
3. **Dataset Origin and Limitations:**
   - **1999 HP Labs Origin:** UCI Spambase (Dataset 94) reflects email collected in June–July 1999 at Hewlett-Packard Labs; institutional non-spam clues (`word_freq_hp`, `word_freq_george`, `word_freq_650`) would not generalize directly to modern inboxes without retraining on current email traffic.
   - **Conflicting-Label Records:** `3` groups (`6` rows total) shared identical 57 feature values with conflicting `0`/`1` labels before duplicate removal and were retained transparently as a minor label-noise limitation.
