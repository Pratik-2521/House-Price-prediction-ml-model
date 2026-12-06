# House Price Prediction Using Machine Learning

## Project Overview

This project focuses on predicting residential property prices using machine learning algorithms based on property characteristics such as construction quality, living area, location, basement area, garage capacity, property age and available facilities.

The project implements an end-to-end machine learning workflow, including data cleaning, exploratory data analysis, feature engineering, model development, cross-validation, hyperparameter tuning and prediction on new property data.

XGBoost Regressor was selected as the final model based on its superior cross-validation performance and lower Mean Absolute Error.

## Project Objectives

- Identify major factors associated with residential property prices.
- Perform data cleaning and exploratory data analysis.
- Develop and compare multiple regression models.
- Analyze overfitting and underfitting.
- Improve model performance using hyperparameter tuning.
- Predict prices for completely new property records.
- Save and reuse the trained machine learning model.

## Dataset Information

| Parameter | Details |
|---|---|
| Dataset Source | Provided Project Dataset |
| Dataset File | data(1).csv |
| Total Records | 1,460 |
| Original Columns | 81 |
| Numerical Features (Including Target) | 38 |
| Categorical Features | 43 |
| Target Variable | SalePrice |
| Target Currency | USD |
| Problem Type | Regression |
| Engineered Features | 4 |
| Final Input Features | 83 |
| Training Dataset | 1,168 Records |
| Testing Dataset | 292 Records |

## Technologies and Libraries

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Joblib
- Git and GitHub

## Project Workflow

1. Data Understanding
2. Data Quality Assessment
3. Data Cleaning
4. Exploratory Data Analysis
5. Outlier Analysis
6. Target Variable Transformation
7. Feature Engineering
8. Train-Test Split
9. Data Preprocessing
10. Model Development
11. Model Evaluation
12. Overfitting and Underfitting Analysis
13. Cross-Validation
14. Hyperparameter Tuning
15. Final Model Selection
16. Prediction on New Data
17. Model Saving and Verification

## Exploratory Data Analysis

The following features demonstrated strong relationships with house prices:

| Feature | Correlation with SalePrice |
|---|---:|
| OverallQual | 0.7910 |
| TotalSF | 0.7823 |
| GrLivArea | 0.7086 |
| GarageCars | 0.6404 |
| TotalBath | 0.6317 |
| HouseAge | -0.5234 |
| RemodAge | -0.5091 |

### Key Insights

- Construction quality is strongly associated with house prices.
- Larger properties generally have higher selling prices.
- Garage capacity and bathroom availability are positively associated with property prices.
- Older properties generally have lower selling prices.
- A total of 61 price outliers were identified and retained.
- Logarithmic transformation reduced target skewness from 1.8829 to 0.1213.

## Feature Engineering

Four new features were created:

| Feature | Description |
|---|---|
| TotalSF | Combined basement, first-floor and second-floor area |
| HouseAge | Difference between selling year and construction year |
| RemodAge | Difference between selling year and remodeling year |
| TotalBath | Combined full and weighted half bathrooms |

## Data Preprocessing

- Missing Value Imputation
- One-Hot Encoding
- Standard Scaling
- ColumnTransformer
- Scikit-learn Pipeline
- Logarithmic Target Transformation
- TransformedTargetRegressor
- 80:20 Train-Test Split

Statistical preprocessing was fitted on training data and within cross-validation folds to prevent data leakage.

## Machine Learning Models

Six regression algorithms were implemented:

1. Linear Regression
2. Ridge Regression
3. Lasso Regression
4. Decision Tree Regressor
5. Random Forest Regressor
6. XGBoost Regressor

## Initial Model Performance

| Model | MAE ($) | RMSE ($) | R² Score |
|---|---:|---:|---:|
| Linear Regression | 15,300.62 | 23,199.00 | 0.9298 |
| Ridge Regression | 15,743.46 | 23,827.66 | 0.9260 |
| Lasso Regression | 16,335.00 | 25,042.25 | 0.9182 |
| Decision Tree | 26,550.65 | 49,262.41 | 0.6836 |
| Random Forest | 17,209.44 | 30,081.05 | 0.8820 |
| XGBoost | 16,278.48 | 28,160.36 | 0.8966 |

## Five-Fold Cross-Validation

| Model | Mean R² | Mean RMSE ($) |
|---|---:|---:|
| XGBoost | 0.8736 | 27,177.48 |
| Random Forest | 0.8456 | 30,106.32 |
| Decision Tree | 0.6999 | 42,056.53 |
| Ridge Regression | 0.5662 | 44,512.92 |
| Lasso Regression | 0.5269 | 44,599.90 |
| Linear Regression | -0.0621 | 62,388.04 |

Although Linear Regression achieved the highest initial test R², it demonstrated significant instability during cross-validation due to an extreme property observation.

XGBoost demonstrated the strongest cross-validation performance.

## Hyperparameter Tuning

GridSearchCV and RandomizedSearchCV were used to optimize four machine learning models.

| Model | Tuning Method | Before Tuning CV RMSE ($) | After Tuning CV RMSE ($) |
|---|---|---:|---:|
| Ridge | GridSearchCV | 44,512.92 | 41,535.18 |
| Lasso | GridSearchCV | 44,599.90 | 44,599.90 |
| Random Forest | RandomizedSearchCV | 30,106.32 | 29,400.69 |
| XGBoost | RandomizedSearchCV | 27,177.48 | 25,636.07 |

## Final Model – XGBoost Regressor

### Best Hyperparameters

| Parameter | Value |
|---|---:|
| n_estimators | 500 |
| max_depth | 3 |
| learning_rate | 0.1 |
| subsample | 0.8 |
| colsample_bytree | 0.5 |
| reg_alpha | 0.1 |
| reg_lambda | 10 |
| random_state | 42 |

### Final Model Performance

| Evaluation Metric | Result |
|---|---:|
| Test R² Score | 0.9062 |
| Mean Absolute Error | $14,943.10 |
| Root Mean Squared Error | $26,828.66 |
| Cross-Validation RMSE | $25,636.07 |
| Cross-Validation RMSE Improvement | 5.67% |

The final model explains approximately 90.62% of the variation in house prices within the testing dataset.

### Why XGBoost?

- Lowest cross-validation RMSE.
- Lowest test Mean Absolute Error.
- Relatively stable cross-validation performance.
- Ability to capture nonlinear relationships.
- Regularization capabilities.
- Improved performance after hyperparameter tuning.

## Prediction on New Property Data

Three completely new synthetic property records were manually created to demonstrate the model's prediction capabilities.

| Feature | Budget House | Standard House | Premium House |
|---|---:|---:|---:|
| Overall Quality | 5 | 7 | 9 |
| Living Area (sq. ft.) | 1,000 | 1,800 | 3,000 |
| Total Area (sq. ft.) | 1,600 | 2,800 | 4,500 |
| Garage Capacity | 1 | 2 | 3 |
| House Age | 30 | 10 | 2 |
| TotalBath | 1.0 | 3.5 | 4.5 |
| Predicted Price | $103,774.77 | $216,610.56 | $545,370.69 |

### Prediction Insights

- The standard house received a predicted price approximately 109% higher than the budget house.
- The premium house received a predicted price approximately 152% higher than the standard house.
- The premium house received a predicted price approximately 426% higher than the budget house.

These predictions demonstrate model functionality on new synthetic inputs. Actual selling prices are unavailable for these properties.

## Model Saving and Reusability

The final trained model was saved using Joblib.

- Model File: `house_price_model.pkl`
- Feature File: `feature_names.pkl`

The saved model was successfully reloaded and verified.

| Verification | Result |
|---|---:|
| Original Model Prediction | $241,371.66 |
| Loaded Model Prediction | $241,371.66 |
| Predictions Match | True |


## Business Applications

- Residential Property Valuation
- Real Estate Analytics
- Property Price Estimation
- Real Estate Decision Support
- Preliminary Loan Property Valuation
- Property Market Analysis

## Limitations

- The model is based on historical property data.
- Current economic and market conditions are not explicitly included.
- Synthetic predictions cannot be compared with actual selling prices.
- The testing dataset was used for multiple model comparisons.
- Independent external validation is pending.

## Future Enhancements

- Develop an interactive Streamlit application.
- Implement SHAP for model explainability.
- Integrate feature engineering into the preprocessing pipeline.
- Validate the model using independent real-world data.
- Develop a REST API using Flask or FastAPI.
- Deploy the model on a cloud platform.
- Implement prediction intervals and performance monitoring.

## Conclusion

This project successfully implemented an end-to-end machine learning solution for residential property price prediction.

Six regression models were developed and evaluated, and four models underwent hyperparameter tuning. XGBoost was selected as the final model, achieving a test R² score of 0.9062 and a cross-validation RMSE of $25,636.07.

The trained model successfully generated predictions for new synthetic property records and was saved and reloaded with consistent prediction results.

The project demonstrates practical skills in data analytics, machine learning, statistical analysis, feature engineering, model optimization and predictive modeling.
---

If you find this project useful, consider giving the repository a star.
