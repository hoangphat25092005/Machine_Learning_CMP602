# Predicting Forest Cover Type from Cartographic Variables

Seven-class classification of forest cover type on the UCI Covertype dataset (CMP6202 Artificial Intelligence and Machine Learning Project).

## Contents

- `ML_Project2_v2_hyperparameter_search.ipynb`: data loading, exploratory analysis, pre-processing, hyper-parameter search, feature engineering and evaluation.

## Dataset

[Covertype, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/31/covertype) (CC BY 4.0). It has 581,012 rows, 54 features and the target `Cover_Type` (1 to 7). The file is not stored in this repository because of its size.

The notebook expects a CSV named `covtype.csv` with a header row (the 54 feature columns followed by `Cover_Type`).

## How to run

The notebook is written for Google Colab.

1. Upload `covtype.csv` to the top level of your Google Drive (`MyDrive/covtype.csv`).
2. Open the notebook in Colab and select a GPU runtime. The base-feature XGBoost search uses `device='cuda'`.
3. Run the cells in order and allow Colab to mount your Drive.

Outside Colab, remove the `drive.mount` lines, change `DATA_PATH`, and install:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn xgboost lightgbm jupyter
```

A full run takes over an hour, mostly in the AdaBoost and feature-engineering searches.

## Method

1. Stratified 80/20 train-test split (seed 42).
2. Outlier removal on the training set with a 3 x IQR rule.
3. Oversampling of the minority classes with SMOTENC.
4. Standard scaling of the continuous features.
5. Hyper-parameter search by macro-F1 on a validation split that is not oversampled.
6. Feature engineering: distance to hydrology, hillshade mean and standard deviation, and elevation-to-roadways ratio.

## Results

Test-set scores from the saved run, using the `SMOTE_Medium (cap=30k, 3x)` setting:

| Model | Features | Accuracy | Macro-F1 |
|---|---|---|---|
| AdaBoost | Base | 0.9731 | 0.9540 |
| XGBoost | Engineered | 0.9707 | 0.9503 |
| LightGBM | Engineered | 0.9674 | 0.9490 |
| XGBoost | Base | 0.9698 | 0.9484 |
| LightGBM | Base | 0.9635 | 0.9439 |
| Random Forest | Base | 0.9603 | 0.9306 |
| AdaBoost | Engineered | 0.9252 | 0.9220 |
| Decision Tree | Base | 0.9363 | 0.9042 |
| Softmax Regression | Base | 0.7134 | 0.5759 |

To try another resampling level, change `CHOSEN_SMOTE` (none, light, medium or heavy).

## Known issue

The final leaderboard cell raises a `KeyError` because it sorts by a column name that does not exist. Replace `'F1-Score (Macro)'` with `'Test Macro F1-Score'`.
