<div align="center">

# 💉 Insulin Dose Estimation

**A regression model that estimates an insulin bolus from continuous glucose readings, the carbs about to be eaten and the state of the pump, trained on 25 real patients with type 1 diabetes and scored on 5 patients it never saw.**

<img alt="Python" src="https://img.shields.io/badge/Python-3-3776AB?style=for-the-badge&logo=python&logoColor=white"> <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-1.7.2-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white"> <img alt="pandas" src="https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white"> <img alt="XGBoost" src="https://img.shields.io/badge/XGBoost-bonus_model-189AB4?style=for-the-badge"> <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-GUI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white">

<img alt="notebooks 13" src="https://img.shields.io/badge/notebooks-13-blue?style=flat-square"> <img alt="models 7" src="https://img.shields.io/badge/models-7-blue?style=flat-square"> <img alt="patients 25" src="https://img.shields.io/badge/patients-25-blue?style=flat-square"> <img alt="best R2 0.25" src="https://img.shields.io/badge/best_R2-0.25-orange?style=flat-square"> <img alt="test rows 2186" src="https://img.shields.io/badge/test_rows-2186-blue?style=flat-square"> <img alt="colab ready" src="https://img.shields.io/badge/Colab-ready-F9AB00?style=flat-square&logo=googlecolab&logoColor=white"> <img alt="status complete" src="https://img.shields.io/badge/status-complete-brightgreen?style=flat-square">

**Machine Learning course project, 30 marks, team of 7**

</div>

---

## 📋 Table of contents

- [What this project does](#-what-this-project-does)
- [The data](#-the-data)
- [The features](#-the-features)
- [Pipeline from raw files to a saved model](#-pipeline-from-raw-files-to-a-saved-model)
- [Models and results](#-models-and-results)
- [Repository structure](#-repository-structure)
- [How to run](#-how-to-run)
- [Explainability](#-explainability)
- [Limitations and what would improve it](#-limitations-and-what-would-improve-it)
- [Attribution](#-attribution)

---

## 🎯 What this project does

An insulin pump delivers two kinds of insulin. **Basal** is a slow background rate that runs all day. A **bolus** is a single larger dose taken before a meal, or to bring a high glucose reading down. Getting a bolus wrong is the part people feel: too little leaves glucose high for hours, too much sends it low and that can be dangerous.

The bolus is normally worked out by hand from a few numbers: the current glucose, the direction it is moving in, how many carbs are about to be eaten, the time of day, and the personal ratio the patient was given. This project asks a narrower question than "what should the patient take": **given those same numbers, can a regression model reproduce the bolus that was actually recorded?**

The model reads 13 numbers and outputs **one number, an insulin dose in units**. It is a regression problem, not a classification one: the target is continuous and the score is measured in units of insulin, so an RMSE of 4.2 means the model is typically off by a few units.

The target is the `dose` column, which holds the pump's own `TotalBolusInsulinDelivered` for that event. Seven regression models are trained and compared on the same split, and one of them is shipped with a small Streamlit page.

| Question | Answer |
|---|---|
| What is predicted? | the bolus dose, in units of insulin |
| From what? | 13 features built from CGM readings, carbs, the basal rate, the pump mode and the time |
| How much data? | 300,923 cleaned events from 25 patients, 10,518 of them carry a dose |
| How is it tested? | 5 patients held out completely, never seen in training or in the search |
| Which model ships? | Random Forest, the pick of `notebooks/comparison.ipynb` |
| How good is it? | test RMSE 4.212 units, R² 0.245 on those 5 patients |

---

## 📦 The data

**AZT1D: A Real-World Dataset for Type 1 Diabetes.** It is not a simulation and not a cleaned benchmark. It is pump and CGM records from 25 people living with type 1 diabetes, released by the Mayo Clinic Arizona and Arizona State University.

| | |
|---|---|
| Source | Mendeley Data, Version 1, published 27 May 2025 |
| DOI | [10.17632/gk9m674wcx.1](https://data.mendeley.com/datasets/gk9m674wcx/1) |
| Authors | Saman Khamesian, Asiful Arefeen, Bithika M. Thompson, Adela Grando, Hassan Ghasemzadeh |
| Institutions | Mayo Clinic Arizona and Arizona State University |
| License | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0) |
| Subjects | 25 anonymised patients, one CSV each |
| Raw rows | 306,712 events across the 25 files |
| Cleaned rows | 300,923 events |
| Rows with a dose | 10,518, about 3.5% of the table |

The 25 files are kept exactly as published, `data/cgm/Subject 1.csv` to `data/cgm/Subject 25.csv`, unedited and unrenamed, and `data/AZT1D_original_README.txt` is the README that ships inside the archive. Times are local Arizona time.

One row is one **event**, not one five minute slot: a glucose reading, a bolus, a meal, a mode change. That matters at every step after loading, because "the previous row" is only roughly "five minutes ago".

**The split is by patient, not by row.** Twenty patients go into training and five into testing, chosen with seed 42, so no patient appears in both files. A row level split would have been easier and much less honest: the same patient's dosing habits would sit on both sides, and the test score would mean nothing.

| File | Made by | Rows | What it is |
|---|---|---|---|
| `data/cleaned.csv` | `notebooks/cleaning.ipynb` | 300,923 | the 25 files stacked and cleaned, one glucose column |
| `data/train.csv` | `notebooks/features.ipynb` | 8,331 | 20 patients, 13 features plus `dose` |
| `data/test.csv` | `notebooks/features.ipynb` | 2,186 | 5 patients (1, 9, 12, 17, 24), the same columns |

`patient_id` is in both CSVs only so the training rows can be grouped by patient inside the cross validation. It is never a feature.

---

## 🧮 The features

Thirteen columns, built in `notebooks/features.ipynb`. Nine come out of the data more or less directly, four are the pump mode turned into 0/1 flags.

| # | Feature | What it means |
|---|---|---|
| 1 | `glucose` | the glucose reading at the moment of the dose, mg/dL |
| 2 | `glucose_prev` | the reading one row earlier, about 5 minutes before |
| 3 | `glucose_prev_15min` | the reading three rows earlier, about 15 minutes before |
| 4 | `glucose_change` | `glucose` minus `glucose_prev`, so the direction and speed of the trend |
| 5 | `Basal` | the pump's background rate at that time, units per hour, forward filled per patient for up to 24 hours |
| 6 | `basal_known` | 1 when the pump reported a rate for this row, 0 when it did not |
| 7 | `hour` | hour of the day, 0 to 23 |
| 8 | `day_of_week` | 0 for Monday to 6 for Sunday |
| 9 | `CarbSize` | carbs logged with the meal, in grams, 0 when nothing was logged |
| 10 | `DeviceMode_0` | the pump is in its regular mode |
| 11 | `DeviceMode_Unknown` | the mode was not recorded for this row |
| 12 | `DeviceMode_exercise` | the pump is in exercise mode |
| 13 | `DeviceMode_sleep` | the pump is in sleep mode |

Two columns of the raw data are deliberately left out. `FoodDelivered` and `CorrectionDelivered` are other insulin amounts recorded on the same row, and `FoodDelivered` correlates with the target at 0.88. Using either one would be leakage: the model would be reading part of its own answer. `BolusType` is dropped for the same reason, it describes the dose after the fact.

Missing values are not filled with zero, because in this data a blank means something. `DeviceMode` is recorded for only 20 of the 25 patients and only during some periods, so blank becomes its own category. `Basal` is missing on about 36% of the training rows, so it is forward filled inside each patient for up to 24 hours, `basal_known` marks where that worked, and whatever is still blank is filled with the training median **inside** the Pipeline, so nothing from the test patients leaks back.

---

## 🔧 Pipeline from raw files to a saved model

Thirteen notebooks, one per phase and one per model. Each runs top to bottom and ends by writing the file the next one reads.

| Step | Notebook | What happens |
|---|---|---|
| 1 | `load_data.ipynb` | read the 25 subject CSVs and stack them into one table of 306,712 rows, adding `patient_id` from the file name |
| 2 | `cleaning.ipynb` | parse the timestamps and sort per patient, merge the two glucose columns into one, drop exact duplicates and repeated events, merge events that share a timestamp, clear impossible `Basal` values above 25, then check what is still missing and why. 306,712 rows become 300,923 |
| 3 | `eda.ipynb` | look at the dose distribution and its relation to glucose, carbs, patient and hour of day before choosing features |
| 4 | `features.ipynb` | forward fill `Basal`, build the two glucose lags and the change, extract hour and day, one hot encode the pump mode, keep only the rows with a dose, split by patient, write `train.csv` and `test.csv` |
| 5 | `knn.ipynb` | K nearest neighbours |
| 6 | `svr.ipynb` | support vector regression, RBF kernel |
| 7 | `decision_tree.ipynb` | a single regression tree |
| 8 | `linear_regression.ipynb` | ordinary least squares, the baseline |
| 9 | `ridge_lasso.ipynb` | both penalties searched, the better of the two kept |
| 10 | `random_forest.ipynb` | a bagged forest of 200 trees |
| 11 | `xgboost.ipynb` | gradient boosting, the bonus model beyond the required list |
| 12 | `lime_shap.ipynb` | open the shipped model and explain its predictions |
| 13 | `comparison.ipynb` | read every saved model and metrics file, compare them, and ship one |

Every one of the seven model notebooks follows the same four moves, which is what makes the comparison fair:

1. **Preprocessing lives inside a `Pipeline`.** `SimpleImputer(strategy="median")`, then `StandardScaler`, then the regressor. The whole Pipeline is fitted on training rows only, so the imputer median and the scaler statistics never see the test patients.
2. **The search groups by patient.** `GridSearchCV` runs with `GroupKFold(4)` on `patient_id`, scoring `neg_root_mean_squared_error`. Every fold holds whole patients, so a patient is never split between the fitting and the validation part of the same fold.
3. **Evaluation happens once, on the held out patients.** MSE, RMSE, R² and MAE on the 2,186 test rows. Where a model can return a negative number (Linear Regression, Ridge and Lasso, SVR), predictions below zero are clipped to zero first, because a dose cannot be negative.
4. **The fitted Pipeline and a small metrics JSON are saved.** `models/<name>.joblib` and `models/<name>_metrics.json`, so `comparison.ipynb` can compare the models without retraining any of them.

What the cleaning notebook found, since it explains the shape of everything after it:

| Finding | Number | What was done |
|---|---|---|
| Rows read | 306,712 | stacked from 25 files, 25 patients |
| Exact duplicate rows | removed | dropped |
| Repeated events, only `Basal` differing | removed | dropped before merging timestamps |
| Events sharing a timestamp | 371 merged | insulin and carb amounts summed, glucose and mode kept |
| Impossible `Basal` values | 6,142 cleared | set to empty, rows kept because their glucose is still valid |
| Rows left | 300,923 | saved as `data/cleaned.csv` |
| Rows with a dose above 0 | 10,518 | the only rows the models train and score on |
| Dose rows lost to missing previous glucose | 1 | the first rows of each patient, dropped in `features.ipynb` |

---

## 📊 Models and results

Seven models on the same 2,186 test rows from 5 unseen patients. CV RMSE is the grouped cross validation score on the 20 training patients. Test RMSE and MAE are in units of insulin, lower is better. R² is on the test patients, higher is better.

| Model | CV RMSE | Test RMSE | Test MAE | Test R² | Best params |
|---|---|---|---|---|---|
| SVR | 3.168 | **4.198** | **2.120** | **0.2499** | `C=10, epsilon=0.5` |
| **Random Forest** (shipped) | **3.048** | 4.212 | 2.277 | 0.2450 | `max_depth=16, min_samples_leaf=4, max_features=1.0` |
| XGBoost (bonus) | 3.046 | 4.215 | 2.288 | 0.2438 | `max_depth=4, n_estimators=300` |
| Decision Tree | 3.097 | 4.273 | 2.316 | 0.2227 | `max_depth=6, min_samples_leaf=20` |
| KNN | 3.109 | 4.292 | 2.290 | 0.2160 | `n_neighbors=40, weights=distance` |
| Ridge / Lasso | 3.244 | 4.367 | 2.376 | 0.1884 | `alpha=0.1` |
| Linear Regression | 3.258 | 4.383 | 2.391 | 0.1823 | `fit_intercept=True` |

Reading the table honestly:

- **Every nonlinear model beats the straight line, and only by a little.** Linear Regression is the weakest at RMSE 4.383 and the best model is 0.185 units better. The gap between linear and nonlinear is real but small, which says most of the signal in these 13 columns is close to linear and the rest is variation the models cannot reach.
- **The top three are level with each other.** SVR, Random Forest and XGBoost sit inside 0.017 units of RMSE and 0.006 of R². On five test patients a gap that small is not a ranking, it is three models that tie.
- **SVR is the most accurate model on the test patients, and it is not the one shipped.** It has the lowest test RMSE (4.198 against 4.212) and the lowest MAE (2.120 against 2.277). The shipped model is the Random Forest because `comparison.ipynb` picks on more than one number: the forest's grouped CV RMSE is better (3.048 against 3.168), it fits in 51 seconds against 104 for SVR, and it cannot produce a negative dose in the first place. The price of that choice is 0.014 units of RMSE on the test set, which is 0.4% of the 3.92 units the test patients take on average.
- **XGBoost is the cheapest of the three at the top.** It has the lowest CV RMSE of all (3.046) and its test score is level with the forest, at 4.215. It is also the smallest and fastest of the leaders: 493 KB against 20 MB for the forest, and a prediction about seven times faster. If this had to run on a phone, it is the one to take.
- **R² around 0.25 is the number to be honest about.** The best model explains roughly a quarter of the variance in dose. Three quarters of what decides a dose is not in these 13 columns.

The shipped model is saved twice, as `models/best_model.joblib` and `gui/best_model.joblib`, with its scores in `best_model.json` beside each copy, so the page and the comparison notebook cannot disagree about which model is in use.

### How the models were tuned

Each search is small on purpose, because the grid is searched four times over the folds and the training set is 8,331 rows.

| Model | Grid that was searched |
|---|---|
| Linear Regression | `fit_intercept` in True, False |
| Ridge, Lasso | `alpha` in 0.01, 0.1, 1.0, 10.0, searched separately, the better CV score kept |
| KNN | `n_neighbors` in 5, 10, 20, 40, `weights` in uniform, distance |
| Decision Tree | `max_depth` in 4, 6, 8, 12, `min_samples_leaf` in 1, 5, 20 |
| Random Forest | `max_features` in sqrt, 0.5, 1.0, `max_depth` in None, 16, with 200 trees and `min_samples_leaf=4` fixed |
| SVR | `C` in 1, 10, 100, `epsilon` in 0.1, 0.5, RBF kernel, `gamma="scale"` |
| XGBoost | `n_estimators` in 300, 600, `max_depth` in 4, 6, with `learning_rate=0.05` fixed |

Two results from those grids are worth naming. In `ridge_lasso.ipynb` the Lasso won with `alpha=0.1` against the best Ridge at `alpha=10`, which fits the three glucose columns that repeat each other: a small L1 penalty can drop the parts it does not need. In `random_forest.ipynb` the search preferred `max_features=1.0`, meaning every split sees all 13 features and the trees differ only in the rows they draw. On this table the features are not redundant enough for a random subset to pay off.

---

## 🗂 Repository structure

```text
Insulin-Dosage-Estimation/
├── README.md                     this file
├── data/
│   ├── cgm/
│   │   ├── Subject 1.csv         the 25 files exactly as published
│   │   ├── ...
│   │   └── Subject 25.csv
│   ├── manuscript/
│   │   └── AZT1D_manuscript.pdf  the paper that describes the dataset
│   ├── AZT1D_original_README.txt
│   ├── DATA-README.md            source, license and column notes
│   ├── cleaned.csv               300,923 rows, made by cleaning.ipynb
│   ├── train.csv                 8,331 rows, made by features.ipynb
│   └── test.csv                  2,186 rows, made by features.ipynb
├── notebooks/
│   ├── load_data.ipynb
│   ├── cleaning.ipynb
│   ├── eda.ipynb
│   ├── features.ipynb
│   ├── knn.ipynb
│   ├── svr.ipynb
│   ├── decision_tree.ipynb
│   ├── linear_regression.ipynb
│   ├── ridge_lasso.ipynb
│   ├── random_forest.ipynb
│   ├── xgboost.ipynb
│   ├── lime_shap.ipynb
│   └── comparison.ipynb
├── models/
│   ├── best_model.joblib         the shipped Pipeline, gitignored
│   ├── best_model.json
│   ├── random_forest_metrics.json
│   └── ... one joblib and one metrics json per model
├── gui/
│   ├── app.py                    the Streamlit page
│   ├── requirements.txt
│   └── best_model.joblib         a copy, so the page works on its own
├── docs/
│   ├── report.pdf                the written report
│   └── screenshots/              the figures used in it
└── src/
    └── helper code shared by the notebooks
```

The same list, with what each part is for:

| Path | What it is |
|---|---|
| `data/cgm/` | the 25 subject CSVs, unmodified, plus the README that ships with them |
| `data/DATA-README.md` | where the data came from, the license, the columns, and what the notebooks build from it |
| `data/cleaned.csv` | every event, cleaned, with one `glucose` column |
| `data/train.csv`, `data/test.csv` | the two model ready tables, split by patient |
| `notebooks/` | one notebook per phase and per model, in the order they are run |
| `models/` | the saved Pipelines and the metrics each notebook wrote |
| `gui/app.py` | a small page that takes the 13 inputs and shows the estimate |
| `docs/` | the report and the screenshots that go with it |
| `src/` | helper code, so a cell does not have to repeat it |

Model binaries are gitignored on purpose, and the forest alone is about 20 MB. A fresh clone has no `.joblib` files, so run the model notebooks before opening the page or the comparison notebook. `comparison.ipynb` and `lime_shap.ipynb` also write `reports/model_comparison.csv` and the figures under `reports/figures/` the first time they run.

---

## 🚀 How to run

**The notebooks, on Google Colab.** Open the notebook from `notebooks/` in Colab and run all cells. Nothing has to be uploaded first: `load_data.ipynb` and `cleaning.ipynb` read the 25 CSVs from the repository's raw GitHub links, and every notebook after them uses `data/` when it exists and falls back to the same links on Colab. Run them in order, because each one writes the file the next one reads.

**The page, locally.** From the repository root:

```bash
pip install -r gui/requirements.txt
streamlit run gui/app.py
```

The page opens on the shipped model and lets you switch to any other Pipeline saved in `models/`, showing that model's stored RMSE and R² beside the choice. It takes the current glucose, the readings 5 and 15 minutes ago, the carbs for the meal, whether the pump reported a basal rate and what that rate was, the hour, the day and the pump mode, then prints the estimated dose in units and the values that went into it. `gui/requirements.txt` pins `scikit-learn==1.7.2`, because a Pipeline pickled by one version may not load under another.

**The whole thing from nothing.** `load_data`, `cleaning`, `eda`, `features`, then the seven model notebooks in any order, then `comparison`, and `lime_shap` last if you want the explanations. `lime_shap.ipynb` is the only notebook that needs two extra packages, `pip install lime shap`.

| Notebook | What it writes |
|---|---|
| `load_data`, `cleaning`, `eda`, `features` | `data/cleaned.csv`, `data/train.csv`, `data/test.csv` |
| `knn` | `models/knn.joblib` and its metrics json, search fitted in about 5 seconds |
| `decision_tree` | the same, about 2 seconds |
| `linear_regression` | the same, under a second |
| `ridge_lasso` | the same, about a second |
| `xgboost` | the same, about 9 seconds |
| `random_forest` | the same, about 51 seconds |
| `svr` | the same, about 104 seconds |
| `comparison` | `models/best_model.joblib`, `gui/best_model.joblib`, `reports/model_comparison.csv`, nothing is retrained |
| `lime_shap` | `reports/shap_top_features.json` and four figures |

---

## 🔍 Explainability

A metric says how wrong the model is on average. It does not say why one row got the dose it got. `lime_shap.ipynb` asks that question two ways, both on the shipped Random Forest.

**SHAP** spreads a prediction among the features so that the parts add up to the prediction, in units of insulin. Averaged over 400 test rows, `CarbSize` comes first by a wide margin (mean absolute SHAP 2.08 units), then `Basal` (0.69), `basal_known` (0.23) and `hour` (0.17). The three glucose columns come after those. So the model's answer is mostly "how many carbs" plus "how much background insulin this patient runs on", and the glucose reading only adjusts it.

**LIME** fits a small simple model around a single prediction and reads its weights, so it answers the same question for one row at a time. On a large dose the model got partly right (actual 25.0 units, predicted 12.1), `CarbSize` above 18 pushes the prediction up by 6.2 units and `Basal` above 1.02 by another 2.1, and the prediction still lands 12.9 units short. That is the pattern the metrics show: the model reaches the ordinary doses and misses the very large ones.

The pump mode flags carry almost no weight, for two different reasons worth stating. `DeviceMode_exercise` is 0.4% of the training rows, so there is nothing to learn from it. `DeviceMode_Unknown` is 90.5% of the rows, so it is almost always on and explains almost nothing.

The uncomfortable finding is the one worth keeping for the discussion: the model leans on carbs and on the basal rate, and it uses the glucose trend far less than a clinician would. A model that reaches R² 0.25 by predicting the ordinary meal bolus well is not a model of how an insulin decision is actually made.

---

## ⚠️ Limitations and what would improve it

| Limitation | Why it matters | What would improve it |
|---|---|---|
| Best R² is 0.245 | the features explain about a quarter of the variance in dose, so three quarters is missing | patient level history: time since the last dose, insulin still active, the patient's own carb ratio and correction factor |
| Only 5 test patients | one patient with unusual dosing moves the score more than any modelling choice | repeat the split over several folds of patients and report the spread, not one number |
| About 60% of dose rows have no carbs logged | those rows are probably correction doses, and the model cannot tell them from meals | a flag for correction doses, and the glucose trend over a longer window |
| `Basal` is missing on about 36% of rows | median imputation flattens exactly the patients who log least | treat the pump rate as its own time series and interpolate it properly |
| One pump ecosystem, one clinic, Arizona time | the dosing habits in the data belong to 25 people and one device | external validation on another cohort before claiming anything general |
| Predictions are unconstrained | the forest cannot go below zero, but nothing stops it estimating a dose for a glucose of 40 | a floor and a clinically informed cap on the output |
| Mean dose varies from 0.8 to 9.9 units per patient | patient identity is not a feature, so the model predicts the population average | a per patient offset fitted from that patient's history, or a mixed effects model |
| The test patients are harder than the training ones | their mean dose is 3.92 units against 2.87 in training, and 5.1% of their rows are above 15 units against 3.2% | report the gap instead of hiding it, and weight the large doses in the loss |

**This is a course project, not a medical tool.** Nothing here should be used to decide a real dose. The page says so on its own screen, and it says it for a reason: the model was trained on 20 people and tested on 5, and it explains a quarter of what it is trying to predict.

---

## 📚 Attribution

The dataset is **AZT1D: A Real-World Dataset for Type 1 Diabetes**, released under the [Creative Commons Attribution 4.0 International license](https://creativecommons.org/licenses/by/4.0). It is redistributed here unmodified, with the license and the original README kept in `data/`, and `data/DATA-README.md` records what was changed and what was left out. Changes made here: the 25 CSVs were stacked, cleaned and split by patient, and the published `Visual Statistics` folder of generated charts was left out because it holds no additional data.

If you use this data in a report or a paper, cite the dataset:

> Khamesian, S., Arefeen, A., Thompson, B. M., Grando, A., and Ghasemzadeh, H. (2025).
> AZT1D: A Real-World Dataset for Type 1 Diabetes. Mendeley Data, Version 1.
> https://doi.org/10.17632/gk9m674wcx.1

The paper describing the dataset is in `data/manuscript/AZT1D_manuscript.pdf`.

The code in `notebooks/`, `gui/` and `src/` was written for the Machine Learning course project, by a team of seven.
