# Email Spam Detection (Classification)

This is one of three projects I completed for my machine learning internship at Bleep Education. In this one I used the UCI Spambase dataset to classify emails as spam or not spam, and I compared four classifiers with a special focus on false positives, meaning real emails that get wrongly sent to the spam folder.

## Objective

- Classify an email as spam (`1`) or not spam (`0`).
- Compare Gaussian Naive Bayes, Logistic Regression, Decision Tree and Random Forest.
- Choose the best model by looking at precision and false positives first, and not only at accuracy.

## Problem statement

Using 57 numeric features of each email (word percentages, special character percentages and capital-letter run lengths), predict the target `is_spam`. The features were already extracted by the dataset's creators, so the dataset contains no raw email text and no text processing (NLP) was needed.

Two kinds of mistakes are possible:

- **False positive:** a normal email is marked as spam. This is the costly mistake, because the user may never see an important message.
- **False negative:** a spam email reaches the inbox. This is annoying, but less harmful.

## Dataset

- **Source:** [UCI Spambase (Dataset 94)](https://archive.ics.uci.edu/dataset/94/spambase), created in June–July 1999 at Hewlett-Packard Labs.
- **Files in `data/`:** `spambase.data` (the values, with no header row), `spambase.names` (the column names) and `spambase.DOCUMENTATION` (the dataset description).
- **Raw size:** 4,601 rows and 58 columns (57 features plus `is_spam`), with no missing values. There are 48 word-frequency features, 6 character-frequency features and 3 capital-run-length features.
- **Class balance:** 2,788 non-spam (60.60%) and 1,813 spam (39.40%).
- **Duplicates:** 391 exact duplicates were removed, leaving 4,210 rows (2,531 non-spam and 1,679 spam).
- **Conflicting labels:** 3 groups (6 rows) have identical features but opposite labels. I kept them and mention them as a small label-noise limitation.

## Tools and technologies

Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn and Jupyter Notebook. The package versions are pinned in the `requirements.txt` file in the repository root.

## Workflow

1. Read the 57 feature names from `spambase.names` and added `is_spam` as the target column.
2. Checked the data: shape, data types, missing values, class balance and conflicting labels.
3. Removed the 391 exact duplicates before splitting, so identical emails cannot end up in both the training and test sets.
4. Explored the data: the scale differences between features, the many zero values, and the words and characters with the biggest difference between spam and non-spam.
5. Split the data 80/20 with stratification (`random_state=42`): 3,368 training emails and 842 test emails (506 non-spam, 336 spam).
6. Standardised the features only for Logistic Regression, inside a `Pipeline` fitted on the training data. The tree models do not need scaling.
7. Trained the four models and evaluated them on the test set with accuracy, precision, recall, F1-score and confusion matrices.

## Algorithms implemented

- **Gaussian Naive Bayes:** a simple baseline that assumes each feature follows a normal distribution within each class and that features are independent of each other.
- **Logistic Regression:** a weighted sum of the standardised features, turned into a spam probability. It uses `max_iter=1000`.
- **Decision Tree:** a series of yes/no threshold questions. It is easy to interpret, but a single deep tree can overfit.
- **Random Forest:** many decision trees trained on random parts of the data, with their votes combined.

All other settings are the scikit-learn defaults, and I did not do any hyperparameter tuning.

## Results and evaluation

Measured on the 842 test emails (506 non-spam, 336 spam):

| Model | Precision | Recall | F1-score | Accuracy | False positives | False negatives |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Random Forest** | **0.9367** | 0.9256 | **0.9311** | **0.9454** | **21** | 25 |
| Logistic Regression | 0.9297 | 0.9048 | 0.9170 | 0.9347 | 23 | 32 |
| Decision Tree | 0.8817 | 0.8869 | 0.8843 | 0.9074 | 40 | 38 |
| Gaussian Naive Bayes | 0.7240 | **0.9524** | 0.8226 | 0.8361 | 122 | **16** |

What this means:

- Random Forest gave the best balance: only 21 of the 506 real emails were marked as spam, and 25 of the 336 spam emails were missed.
- Logistic Regression was a close second with 23 false positives and 32 false negatives. For a simple linear model, that is a good result.
- Gaussian Naive Bayes caught the most spam (recall 0.9524, only 16 missed), but it also marked 122 real emails as spam, which is nearly a quarter of them. That is not acceptable for a spam filter. This is probably because the features are full of zeros and are skewed, which does not fit the normal-distribution assumption.
- In the Random Forest, the most important features were `char_freq_!` (0.1111), `char_freq_$` (0.0933), `word_freq_remove` (0.0844), `word_freq_free` (0.0753) and `capital_run_length_average` (0.0656).

Limitations:

- The data is from 1999. Some strong signals, such as `hp`, `george` and `650`, come from where the non-spam emails were collected, so this model would not work on modern email without retraining.
- The models use the default decision rule (`predict`). I did not tune a decision threshold.

## Folder structure

```
02-email-spam/
├── data/
│   ├── spambase.data
│   ├── spambase.names
│   └── spambase.DOCUMENTATION
├── plots/                      (6 figures, 01 to 06)
├── email_spam_detection.ipynb
├── report.md
├── report.pdf
└── README.md
```

## How to run the notebook

1. Install the packages from the repository root: `pip install -r requirements.txt` (Python 3.10 to 3.12).
2. Open a terminal in this folder: `cd 02-email-spam`
3. Start Jupyter: `jupyter notebook email_spam_detection.ipynb`
4. Choose **Kernel → Restart & Run All**.

Run it from inside this folder, because the notebook reads `data/...` and saves figures to `plots/` using relative paths. When the notebook was re-run on another machine, the printed results were identical.

## Key learnings

- Accuracy alone can hide important differences. Gaussian Naive Bayes had the best recall, but its 122 false positives made it the worst choice here.
- For spam filtering, it matters which mistake is worse, and that should decide which metric to look at first.
- Remove duplicates before splitting, and only scale the features that need it (here, Logistic Regression).
- Read the dataset documentation. The column names were in a separate file, and the notes on how the data was collected explain some of the odd top features.

## Conclusion

Random Forest was the best of the four models (precision 0.9367, recall 0.9256, 21 false positives), with Logistic Regression close behind. The results are good for a beginner-level project, but because the dataset dates from 1999, they should not be taken as a guide to filtering today's email. The full details are in `report.md` and `report.pdf`.
