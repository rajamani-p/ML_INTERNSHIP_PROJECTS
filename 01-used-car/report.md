# Used Car Price Prediction — Project Report

**Project:** `01-used-car` (Regression)  
**Dataset:** `data/Car details v3.csv` ([CarDekho Dataset on Kaggle](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho))  
**Notebook:** `used_car_price_prediction.ipynb`  
**Random Seed:** `random_state=42`

---

## 1. Introduction

Estimating the fair resale price of a used vehicle is a practical regression problem in the automotive market. A vehicle's price depends on several attributes including its age, kilometers driven, brand, engine size, maximum power, fuel type, transmission, and ownership history. This report summarizes a complete, beginner-friendly, leak-free machine learning workflow built in `used_car_price_prediction.ipynb` to predict used car selling prices in Indian Rupees (INR).

---

## 2. Problem Statement

Given vehicle specifications and listing attributes from CarDekho, the goal is to **predict the continuous `selling_price` (in INR)** of a pre-owned car using supervised regression models (`Linear Regression`, `Decision Tree Regressor`, and `Random Forest Regressor`), evaluated on an unseen test set using `MAE`, `MSE`, `RMSE`, and `R²`.

---

## 3. Dataset Description

The raw dataset `data/Car details v3.csv` ([Kaggle: Vehicle Dataset from CarDekho](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho)) contains **8,128 rows** and **13 columns**:
- **Target:** `selling_price` (`int64`, in INR)
- **Numeric / Specification Features:** `year` (`int64`), `km_driven` (`int64`), `seats` (`float64`), plus text-formatted specifications `mileage` (`kmpl` / `km/kg`), `engine` (`CC`), `max_power` (`bhp`), and `torque`.
- **Categorical Features:** `name`, `fuel` (`Diesel`, `Petrol`, `CNG`, `LPG`), `seller_type` (`Individual`, `Dealer`, `Trustmark Dealer`), `transmission` (`Manual`, `Automatic`), and `owner` (`First Owner`, `Second Owner`, `Third Owner`, `Fourth & Above Owner`, `Test Drive Car`).

In the raw data, `mileage`, `engine`, and `seats` each had `221` missing values (`2.72%`), `max_power` had `215` missing values (`2.65%`), `torque` had `222` missing values (`2.73%`), and `1,202` exact duplicate rows were present.

---

## 4. Data Preprocessing

All deterministic cleaning was performed before splitting, while statistical imputation, scaling, and encoding were restricted strictly to the training split inside `scikit-learn` `Pipeline` + `ColumnTransformer` objects:

1. **Duplicate Removal (Before Split):** Removed **1,202** exact duplicate rows (`8,128 -> 6,926` rows) to prevent identical listings from appearing in both train and test sets.
2. **Invalid Odometer Removal:** Removed only **2** clearly invalid `km_driven` rows (`2,360,457 km` on a 2007 Hyundai i20 Asta 1.2 and `1,500,000 km` on a 2012 Mahindra XUV500 W6 2WD), leaving **6,924** rows. Valid high-priced luxury cars (up to `₹1,00,00,000`) and the `1 km` listing were retained.
3. **Unit Parsing & Invalid Zeros:** Stripped units (`kmpl`/`km/kg`, `CC`, `bhp`) to parse `mileage_num`, `engine_num`, and `max_power_num`. Treated `mileage == 0.0` (`15` deduplicated rows), `max_power == 0` (`3` deduplicated rows), and the lone `'bhp'` string (`1` row) as `NaN`. Dropped `torque` due to inconsistent formatting.
4. **Mixed Mileage Units (`km/kg` vs. `kmpl`):** CNG and LPG vehicles report fuel efficiency in `km/kg` rather than `kmpl` (`88` records in the raw `8,128`-row dataset; `87` records in the cleaned `6,924`-row dataset). These values were kept as plain numeric figures without converting `km/kg` to `kmpl`, so mileage comparisons across the two units have a known limitation.
5. **Near-Duplicate Listings Check:** On the `6,924` cleaned rows, grouping on all `12` original columns except `selling_price` (`name`, `year`, `km_driven`, `fuel`, `seller_type`, `transmission`, `owner`, `mileage`, `engine`, `max_power`, `torque`, `seats`) identified **`213` groups** of size `> 1` totaling **`440` rows (`6.35%`)**—listings with identical vehicle attributes listed at different selling prices.
6. **Feature Engineering:** Extracted `brand` from the first word of `name` (`32` unique brands) and created `car_age = 2020 - year` using **`2020`** (the latest year in the dataset) as the reference year, then dropped `name` and `year`.
7. **Leak-Free Imputation & Encoding:** After an `80/20` train/test split (`5,539` train, `1,385` test, `random_state=42`), remaining missing values (`mileage_num`: `223`, `engine_num`: `208`, `max_power_num`: `209`, `seats`: `208`) were imputed using the **training-set median** (`SimpleImputer(strategy="median")`), and categorical features were one-hot encoded (`OneHotEncoder(handle_unknown="ignore")`).

---

## 5. EDA

Key findings on the cleaned `6,924`-row dataset:
- **`selling_price`:** Ranges from `₹29,999` to `₹10,000,000`, with a median of `₹400,000` and mean of `₹517,268.45`.
- **Skewness & Log Transform Justification:** Raw `selling_price` has a high positive skewness of **`5.5720`**. Applying `np.log1p(selling_price)` reduces skewness to **`-0.1565`**, making the target distribution nearly symmetric.
- **Top Car Brands:** `Maruti` (`2,165`), `Hyundai` (`1,266`), `Mahindra` (`722`), `Tata` (`647`), `Honda` (`362`), `Ford` (`361`), and `Toyota` (`357`) account for the majority of listings.
- **Fuel Type Counts & Small CNG/LPG Samples:** In the cleaned `6,924`-row dataset, `Diesel` (`3,754` cars, median `₹520,000`) and `Petrol` (`3,076` cars, median `₹310,000`) represent `98.6%` of listings, whereas **`CNG` (`56` cars, median `₹320,000`)** and **`LPG` (`38` cars, median `₹195,500`)** have small sample sizes, so price comparisons involving CNG and LPG cars should be interpreted cautiously.
- **Transmission:** `Automatic` vehicles (`₹850,000` median) sell for more than twice the median of `Manual` vehicles (`₹385,000`).

---

## 6. Data Visualisation

### Raw vs. Log-Transformed Price Distribution
![Raw vs Log-Transformed Selling Price Distribution](plots/01_price_distribution.png)

### Selling Price Across Categories (Fuel, Transmission, Seller Type, Top Brands)
![Categorical Selling Price Analysis](plots/02_categorical_price_analysis.png)

### Numeric Relationships and Correlation Heatmap
![Numeric Feature Relationships and Correlation Matrix](plots/03_numeric_relationships.png)

**Correlation Heatmap Interpretation:** In the correlation matrix above, `selling_price` shows its strongest positive correlation with `max_power_num` (`+0.69`), followed by `engine_num` (`+0.44`), and a moderate negative correlation with `car_age` (`-0.43`) and `km_driven` (`-0.20`). Among the predictor variables, `engine_num` is positively correlated with `max_power_num` (`+0.68`) and `seats` (`+0.66`) and negatively correlated with `mileage_num` (`-0.59`), while `car_age` and `km_driven` are positively correlated (`+0.44`).

### Distributions of Kilometers Driven, Engine Displacement, and Max Power
![Distributions of Kilometers Driven, Engine Displacement, and Max Power](plots/06_numeric_distributions.png)

All three numeric feature distributions in the cleaned dataset are right-skewed: `km_driven` (`n = 6,924`, median `70,000 km`) is concentrated mostly below `150,000 km` with a tail reaching `577,414 km`, while `engine_num` (`n = 6,716`, median `1,248 CC`) clusters around `1,000–1,600 CC` and `2,000–2,500 CC` and `max_power_num` (`n = 6,715`, median `81.83 bhp`) peaks around `60–110 bhp` with fewer high-power cars up to `400 bhp`.

---

## 7. Model Implementation

Three regression models were trained on `np.log1p(y_train)` (`5,539` rows) using `Pipeline` + `ColumnTransformer`. All three models use **`scikit-learn` default hyperparameters**, apart from setting `random_state=42` on Decision Tree and Random Forest; **no hyperparameter tuning** was performed. `StandardScaler` was applied **before Linear Regression only** (tree models do not require feature scaling). Test predictions were converted back to original rupees via `np.expm1(y_pred_log)` before calculating evaluation metrics:

- **Linear Regression:** Learns a weighted linear combination of scaled numeric features and one-hot encoded categories. Simple and fast, but limited to linear relationships in log-price space.
- **Decision Tree Regressor:** Partitions cars using greedy if/else splits (e.g., on age, engine power, and brand) and predicts the average target in each leaf. Captures non-linear patterns, though a single tree can overfit.
- **Random Forest Regressor:** Combines an ensemble of Decision Trees trained on bootstrapped samples and random feature subsets, averaging their predictions and overfitting less than a single tree.

---

## 8. Results and Evaluation

All metrics below were measured on the `1,385` unseen test cars in **original INR scale**:

| Model | MAE (INR) | MSE (INR²) | RMSE (INR) | R² Score |
| :--- | ---: | ---: | ---: | ---: |
| **Random Forest** | **72,896.98** | **18,019,350,111.55** | **134,236.17** | **0.9432** |
| **Decision Tree** | 100,954.89 | 42,402,081,760.04 | 205,917.66 | 0.8664 |
| **Linear Regression** | 97,432.30 | 44,368,246,483.60 | 210,637.71 | 0.8602 |

**Reproducibility note:** The metrics above are the values saved in the notebook from the original run. When the notebook is re-run with the package versions pinned in `requirements.txt` (NumPy 1.26.4, scikit-learn 1.4.2), Linear Regression gives identical results, but Random Forest and Decision Tree differ slightly: Random Forest `R² = 0.9424` (`MAE = ₹73,131.47`) and Decision Tree `R² = 0.8425` (`MAE = ₹102,879.71`), which puts the Decision Tree below Linear Regression. The saved values were reproduced exactly in a test environment with NumPy 2.2.6 (Python 3.10, pandas 2.2.2, scikit-learn 1.7.2, matplotlib 3.9.4). The cause is `np.log1p`: for `1,426` of the `5,539` training prices, NumPy 1.26 and NumPy 2.x return values that differ by one unit in the last digit, and tree models are sensitive to such tiny differences (swapping only that array between the two environments swaps the results). Random Forest was the best model in every environment tested, but the order of Decision Tree and Linear Regression is not stable.

### Model Comparison and Actual vs. Predicted Fit
![Model Comparison and Actual vs Predicted Plot](plots/04_model_comparison.png)

### Top Feature Importances (Random Forest)
The Random Forest feature importance chart highlights **`car_age`** (`0.5049`) and **`max_power_num`** (`0.3127`) as the features the model relies on most, followed by **`engine_num`** (`0.0668`), **`km_driven`** (`0.0294`), and **`mileage_num`** (`0.0226`). These values measure impurity reduction inside the fitted trees—showing which predictors the model uses rather than proving what causes car prices.

![Top 15 Feature Importances](plots/05_feature_importance.png)

---

## 9. Conclusion

1. **Random Forest Regressor** achieved the best overall performance on unseen test cars (**`R² = 0.9432`**, **`RMSE = ₹134,236.17`**, **`MAE = ₹72,896.98`**), clearly outperforming both **Decision Tree Regressor** (`R² = 0.8664`) and **Linear Regression** (`R² = 0.8602`) using default `scikit-learn` hyperparameters (`random_state=42` on the tree models; no tuning), because an ensemble of trees overfits less than a single tree.
2. **Preprocessing and target transformation:** Removing `1,202` exact duplicates and `2` corrupted odometer readings before splitting ensured leak-free evaluation. The log transform was used because the target variable (`selling_price`) is heavily right-skewed (`5.5720` raw vs. `-0.1565` after `log1p`), and predictions were converted back to INR via `np.expm1` before computing metrics.
3. **Key predictors relied on by the model:** Random Forest relies most heavily on `car_age` (`0.5049`), `max_power_num` (`0.3127`), and `engine_num` (`0.0668`), indicating strong predictive reliance rather than causal proof.
4. **Limitations:**
   - **Near-duplicate listings:** Grouping the `6,924` cleaned rows on all `12` original columns except `selling_price` found `213` groups of size `> 1` comprising `440` rows (`6.35%`) that share identical vehicle attributes with different prices and may therefore appear in both training and test sets.
   - **Mixed mileage units:** `87` CNG/LPG records in the cleaned `6,924`-row dataset (`88` in the raw `8,128`-row dataset) use `km/kg` instead of `kmpl` and were kept as plain numbers without unit conversion.
   - **Small CNG and LPG sample sizes:** In the cleaned `6,924`-row dataset, `CNG` (`56` cars) and `LPG` (`38` cars) have far fewer listings than `Diesel` (`3,754`) and `Petrol` (`3,076`), limiting category-level comparisons for those fuels.
   - **High-price underprediction:** Random Forest underpredicts some very expensive cars, as visible in plot 04 (`plots/04_model_comparison.png`).
   - **Reproducibility of the tree-model numbers:** The saved Random Forest and Decision Tree values reproduce exactly with NumPy 2.x but differ slightly with the NumPy 1.26.4 pinned in `requirements.txt` (see the reproducibility note in section 8).
