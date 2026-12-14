# RetailML — Daily Sales Forecasting Report

## 1. Objective

Develop and evaluate machine learning models to forecast daily retail revenue using historical transaction data.

## 2. Dataset

- Source: UCI Online Retail II
- Original positive merchandise transactions: 1,037,466
- Daily observations: 739
- Forecasting observations after lag engineering: 711
- Training observations: 568
- Testing observations: 143
- Training period: 2009-12-29 to 2011-07-19
- Testing period: 2011-07-20 to 2011-12-09

No-transaction days were retained with zero revenue.

## 3. Feature Engineering

Features used:

- Calendar: day of week, day of month, month, weekend indicator.
- Lag features: 1, 7, 14 and 28 days.
- Rolling averages: 7 and 28 days, calculated using previous observations only.

Same-day quantity, invoice and customer counts were excluded to prevent information leakage.

## 4. Validation Strategy

Chronological 80/20 split.

Evaluation uses rolling one-day-ahead predictions. Actual revenue from earlier test days is available when forecasting subsequent test days.

This is not a fixed multi-day forecast made entirely at the beginning of the test period.

## 5. Model Comparison

### Baselines

               model        MAE       RMSE  WAPE_percent
Seasonal_Naive_Lag_7 12589.9615 20910.2481       34.4299
         Naive_Lag_1 21981.8593 28978.7249       60.1140

### Machine Learning Models

   model        MAE       RMSE  WAPE_percent
 XGBoost 10790.7432 18606.8315       29.5096
LightGBM 10915.1221 17831.1828       29.8497

## 6. Key Findings

- Best WAPE model: XGBoost.
- Best WAPE: 29.51%.
- Seasonal naive baseline WAPE: 34.43%.
- Both machine learning models improved upon the seasonal naive baseline.
- XGBoost achieved lower MAE and WAPE.
- LightGBM achieved lower RMSE.
- Both models showed an overall tendency to underpredict revenue.
- Large revenue spikes were difficult to predict.

## 7. Feature Importance

### XGBoost

Weekend indicator was the most important feature, followed by the seven-day rolling average and weekday.

### LightGBM

Historical lag and rolling features had substantial split importance.

Importance measures differ between the two algorithms and should not be compared directly.

## 8. Weekday Analysis

   model   weekday  observations      MAE  WAPE_percent
 XGBOOST    Friday            21 12436.79         27.25
 XGBOOST    Monday            20 12102.52         27.15
 XGBOOST  Saturday            20  1153.51           NaN
 XGBOOST    Sunday            20 10331.40         46.49
 XGBOOST  Thursday            21 14374.86         27.14
 XGBOOST   Tuesday            20 16459.39         37.12
 XGBOOST Wednesday            21  8528.34         19.14
LIGHTGBM    Friday            21 11718.41         25.68
LIGHTGBM    Monday            20 13086.64         29.36
LIGHTGBM  Saturday            20  1648.81           NaN
LIGHTGBM    Sunday            20 10044.76         45.20
LIGHTGBM  Thursday            21 16496.41         31.14
LIGHTGBM   Tuesday            20 15589.04         35.15
LIGHTGBM Wednesday            21  7665.05         17.21

Saturday WAPE is undefined because the test-period actual revenue total for Saturday is zero.

## 9. Limitations

1. Only approximately two years of historical data are available.
2. Only one chronological train/test split was evaluated.
3. Annual seasonality cannot be established reliably from two annual cycles.
4. Exceptional revenue spikes were underpredicted.
5. This evaluation represents rolling one-day-ahead forecasting, not long-horizon forecasting.
6. Historical performance does not guarantee future performance.

## 10. Conclusion

XGBoost is selected as the primary forecasting candidate based on MAE and WAPE, while LightGBM is retained for comparison.

Both outperform the seasonal naive benchmark on the selected test period.

Further evaluation across multiple rolling time windows and additional historical data would be required before considering operational deployment.
