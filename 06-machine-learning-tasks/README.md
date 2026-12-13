# 06 - Machine Learning Tasks

Machine learning practice tasks and class assignments in Python with
scikit-learn: classification (KNN, Naive Bayes, SVM, Logistic Regression,
Decision Trees, ensemble models), regression (Linear, Polynomial, SGD),
cross-validation and hyperparameter tuning. Each task is a separate,
self-contained script.

## Files

| File | What it does |
| --- | --- |
| `phones_brand_knn.py` | Predicts a phone's brand from RAM, storage, battery and price with KNN (scaling + ordinal-encoded target + stratified split). |
| `knn_demo_dataset.py` | Generic KNN classifier for any CSV: asks for the target column, one-hot encodes text features, fills missing values, scales, and predicts a new sample. |
| `play_tennis_categorical_naive_bayes.py` | Play Tennis prediction with OrdinalEncoder + CategoricalNB; saves/loads the model and encoder with joblib. |
| `student_performance_gaussian_naive_bayes.py` | Student performance class prediction with GaussianNB and user-entered sample values. |
| `iris_knn_vs_gaussian_naive_bayes.py` | Trains KNN and GaussianNB on Iris, compares accuracy, and draws a bar graph. |
| `student_performance_svm.py` | Student result prediction with an SVC pipeline (ColumnTransformer: scaling + one-hot encoding). |
| `linear_regression_marks.py` | Simple Linear Regression on a small marks dataset; prints slope (m) and intercept (c) and predicts marks. |
| `polynomial_regression_house_price.py` | House price prediction with PolynomialFeatures (degree 2) + Linear Regression; reports MSE and R2. |
| `heart_disease_logistic_regression.py` | Heart disease prediction with Logistic Regression (median imputer + scaler pipeline). |
| `decision_tree_entropy_will_purchase.py` | Entropy decision tree on the will-purchase data; prints text rules and plots the tree. |
| `decision_tree_entropy_play_tennis.py` | Entropy decision tree on Play Tennis with per-column LabelEncoders; predicts two weather samples and plots the tree. |
| `ensemble_models_heart_disease.py` | Compares Decision Tree, Random Forest, Bagging, AdaBoost and Stacking on the heart dataset (target column `output`/`target` auto-detected). |
| `ensemble_models_play_tennis.py` | The same five ensemble models on the Play Tennis dataset, plus three new weather predictions. |
| `iris_kfold_cross_validation.py` | 5-fold cross-validation of KNN on Iris: accuracy of each fold, average accuracy, and why k-fold is useful. |
| `spam_keyword_detector.py` | Rule-based spam detection: flags a message containing spam keywords. |
| `iris_knn_classifier.py` | Basic KNN pipeline on Iris; predicts the species of a new flower. |
| `phones_price_knn.py` | Predicts phone price with KNeighborsRegressor (price is continuous, so regression - not classification). |
| `gaussian_naive_bayes_basic.py` | GaussianNB on a tiny hand-made dataset (feature1, feature2, label). |
| `svm_gridsearch_iris.py` | Tunes SVC hyperparameters (C, kernel) with GridSearchCV on Iris; prints best parameters and train/test accuracy. |
| `sgd_regressor_cars.py` | Car selling-price prediction with SGDRegressor and ordinal encoding of brand/fuel/owner. |

## Datasets

The original CSV files were not included with the code, so the CSVs in
this folder are **small sample datasets** created with exactly the
columns each script needs, so every script runs as-is. Replace them with
the real datasets (keeping the same column names) to use your own data.

| Dataset | Used by | Columns |
| --- | --- | --- |
| `PhonesData.csv` | `phones_brand_knn.py` | brand, ram, storage, battery, price, salesCategory |
| `demo_dataset.csv` | `knn_demo_dataset.py` | StudyHours, Attendance, Marks, Outcome |
| `play_tennis.csv` | `play_tennis_categorical_naive_bayes.py` | Outlook, Temperature, Humidity, Wind, Play_Tennis (classic 14-row dataset) |
| `student_performance_nb.csv` | `student_performance_gaussian_naive_bayes.py` | Student, StudyHours, Attendance, AssignmentMarks, PreviousExamMarks, Performance |
| `student_performance_svm.csv` | `student_performance_svm.py` | StudyHours, Attendance, Department, Result |
| `house_price_dataset.csv` | `polynomial_regression_house_price.py` | area_sqft, bedrooms, bathroom, floors, age_years, parking_spaces, location_score, price_pkr |
| `heart.csv` | `heart_disease_logistic_regression.py`, `ensemble_models_heart_disease.py` | age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal, output |
| `willPurchaseDataset.csv` | `decision_tree_entropy_will_purchase.py` | Age, Salary, Buy |
| `play_tennis_data.csv` | `decision_tree_entropy_play_tennis.py`, `ensemble_models_play_tennis.py` | Outlook, Temp, Humidity, Wind, PlayTennis (classic 14-row dataset) |
| `Phones.csv` | `phones_price_knn.py` | RAM, Storage, Camera, Battery, Price |
| `cars.csv` | `sgd_regressor_cars.py` | brand, km_driven, fuel, owner, selling_price |

The Iris scripts use scikit-learn's built-in Iris dataset, so they need
no CSV. Running `play_tennis_categorical_naive_bayes.py` also creates
`play_tennis_model.pkl` and `play_tennis_encoder.pkl` (the saved model
and encoder) in this folder.

## How to run

Install the required libraries:

```bash
pip install pandas numpy scikit-learn matplotlib joblib
```

Then run any script, for example:

```bash
python phones_brand_knn.py
python iris_kfold_cross_validation.py
python ensemble_models_heart_disease.py
```

Scripts load their dataset from the same folder as the script, so they
can be run from any working directory. Scripts that ask for input use a
built-in sample value if you just press Enter.
