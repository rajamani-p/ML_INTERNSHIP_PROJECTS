# Used Car Price Prediction (Regression)

This is one of three projects I completed for my machine learning internship at Bleep Education. Here I used a CarDekho dataset to predict what a used car sells for in Indian rupees (INR), and I compared three regression models on cars they had not seen before.

## Objective

- Predict the selling price of a used car from its listing details.
- Compare Linear Regression, Decision Tree and Random Forest using MAE, MSE, RMSE and R².
- Keep the workflow clean, so that no information from the test set leaks into training.

## Problem statement

Given details such as a car's age, kilometres driven, brand, engine size, power, fuel type, transmission and number of previous owners, predict its `selling_price`. The target is a number, so this is a regression problem.

## Dataset

- **Source:** [Vehicle Dataset from CarDekho (Kaggle)](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho), file `data/Car details v3.csv`.
- **Raw size:** 8,128 rows and 13 columns. The target is `selling_price`. The features are `name`, `year`, `km_driven`, `fuel`, `seller_type`, `transmission`, `owner`, `mileage`, `engine`, `max_power`, `torque` and `seats`.
- **Problems in the raw data:** 1,202 exact duplicate rows, about 2.7% missing values in `mileage`, `engine`, `seats`, `max_power` and `torque`, numbers stored as text with units (`kmpl`, `CC`, `bhp`), and two clearly unrealistic odometer readings.
- **After cleaning:** 6,924 rows.

## Tools and technologies

Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn and Jupyter Notebook. The package versions are pinned in the `requirements.txt` file in the repository root.

## Workflow

1. Checked the raw data: shape, data types, missing values and duplicates.
2. Removed the 1,202 exact duplicates before splitting, so the same listing cannot appear in both the training and test sets.
3. Removed the two unrealistic odometer values (2,360,457 km and 1,500,000 km). Valid expensive cars (up to ₹1 crore) and the one listing with 1 km were kept.
4. Converted `mileage`, `engine` and `max_power` from text to numbers, treated zero values as missing, and dropped `torque` because its format was inconsistent.
5. Created `brand` (the first word of `name`) and `car_age` (2020 minus `year`, where 2020 is the latest year in the data).
6. Split the data 80/20: 5,539 training rows and 1,385 test rows (`random_state=42`).
7. Filled the remaining gaps with the training-set median and one-hot encoded the categories, all inside a scikit-learn `Pipeline`, so these steps learn from the training data only.
8. The price is strongly right-skewed (skewness 5.5720), so the models were trained on `log1p(price)`. After predicting, I converted the values back to rupees with `expm1` before calculating any metric.
9. Trained the three models, evaluated them on the test set and made the plots.

## Algorithms implemented

- **Linear Regression:** fits a weighted sum of the features. A `StandardScaler` is applied first. It is simple and fast, but it can only capture linear relationships.
- **Decision Tree Regressor:** splits the cars with a series of if/else questions and predicts the average price in each leaf. It can capture non-linear patterns, but a single tree can overfit.
- **Random Forest Regressor:** averages many decision trees that were trained on random parts of the data, which usually overfits less than one tree.

All three use the scikit-learn default settings, apart from `random_state=42` on the two tree models. I did not do any hyperparameter tuning.

## Results and evaluation

Measured on the 1,385 test cars, in rupees:

| Model | MAE (₹) | MSE (₹²) | RMSE (₹) | R² |
| :--- | ---: | ---: | ---: | ---: |
| **Random Forest** | **72,896.98** | **18,019,350,111.55** | **134,236.17** | **0.9432** |
| Decision Tree | 100,954.89 | 42,402,081,760.04 | 205,917.66 | 0.8664 |
| Linear Regression | 97,432.30 | 44,368,246,483.60 | 210,637.71 | 0.8602 |

What this means:

- Random Forest is clearly the best model here. Its predictions were off by about ₹72,897 on average (MAE), and an R² of 0.9432 means it explains most of the variation in the test prices.
- Decision Tree and Linear Regression are close, and the metrics disagree about which is better: Linear Regression has the lower MAE, while Decision Tree has the lower RMSE and the higher R².
- The Random Forest relies mostly on `car_age` (importance 0.5049) and `max_power_num` (0.3127), followed by `engine_num` (0.0668). This shows what the model uses, not what causes prices to change.

Limitations I want to be upfront about:

- **Reproducibility of the tree models:** the numbers above are the ones saved in the notebook. Re-running with the package versions in `requirements.txt` (NumPy 1.26.4) gives the same Linear Regression results, but slightly different Random Forest (R² 0.9424, MAE about ₹73,131) and Decision Tree (R² 0.8425, MAE about ₹102,880) results, and the Decision Tree then falls below Linear Regression. The saved numbers were reproduced exactly with NumPy 2.2.6 (tested with Python 3.10, pandas 2.2.2, scikit-learn 1.7.2 and matplotlib 3.9.4). The reason is that `np.log1p` returns values that differ in the last digit between NumPy 1.26 and 2.x for about a quarter of the training prices (1,426 of 5,539), and tree models react to such tiny differences. Random Forest was the best model in every environment that was tested.
- 440 rows (6.35%) are listings with identical car details but different prices, so similar cars can land in both the training and test sets.
- The 87 CNG/LPG cars in the cleaned data report mileage in `km/kg` instead of `kmpl`. I kept them as plain numbers without converting.
- There are only 56 CNG and 38 LPG cars, so price comparisons for those fuels are not reliable.
- The Random Forest underpredicts some very expensive cars (visible in `plots/04_model_comparison.png`).

## Folder structure

```
01-used-car/
├── data/
│   └── Car details v3.csv
├── plots/                      (6 figures, 01 to 06)
├── used_car_price_prediction.ipynb
├── report.md
├── report.pdf
└── README.md
```

## How to run the notebook

1. Install the packages from the repository root: `pip install -r requirements.txt` (Python 3.10 to 3.12).
2. Open a terminal in this folder: `cd 01-used-car`
3. Start Jupyter: `jupyter notebook used_car_price_prediction.ipynb`
4. Choose **Kernel → Restart & Run All**.

Run it from inside this folder, because the notebook reads `data/...` and saves figures to `plots/` using relative paths.

To reproduce the saved Project 01 numbers exactly, use a fresh environment with NumPy 2.x instead of the pinned NumPy 1.26.4 (this set was tested with Python 3.10 and gives identical Random Forest and Decision Tree results):

```
pip install numpy==2.2.6 pandas==2.2.2 scikit-learn==1.7.2 scipy==1.15.3 matplotlib==3.9.4 seaborn==0.13.2 jupyter==1.0.0 nbconvert==7.17.1 ipykernel==7.3.0
```

## Key learnings

- Fit imputers, scalers and encoders on the training data only. Putting them inside a `Pipeline` makes that automatic.
- When the target is heavily skewed, a log transform helps, but the predictions must be converted back before the metrics are calculated, otherwise the errors are not in rupees.
- Real data is messy: duplicates, impossible values, numbers stored as text and mixed units all needed a decision, and each decision should be explained in the report.
- No single metric tells the whole story. MAE, RMSE and R² ranked Decision Tree and Linear Regression differently.
- Feature importance shows what a model relies on, not what causes the outcome.

## Conclusion

On this dataset, a Random Forest with default settings predicted used car prices best (R² 0.9432, MAE about ₹72,897), ahead of Decision Tree and Linear Regression. The main weaknesses are near-duplicate listings, mixed mileage units and underprediction of very expensive cars. The full details are in `report.md` and `report.pdf`.
