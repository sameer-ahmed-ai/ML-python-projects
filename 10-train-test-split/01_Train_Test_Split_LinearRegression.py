from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import pandas as pd

# Survey of 20 past students: hours studied per day vs exam marks
data = pd.DataFrame({
    'hours': [1, 1.5, 2, 2, 2.5, 3, 3.5, 4, 4.5, 5,
              5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9, 9.5, 10],
    'marks': [35, 38, 42, 45, 40, 50, 48, 55, 58, 56,
              65, 66, 70, 68, 75, 78, 80, 85, 83, 92]
})

X = data[['hours']]   # feature (input)
y = data['marks']     # target (what we want to predict)

# 80% for learning, 20% hidden for testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=22)

print("Students used for training:", len(X_train))
print("Students hidden for testing:", len(X_test))

# Train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict marks of the hidden students
y_predicted = model.predict(X_test)

# Compare actual vs predicted
result = pd.DataFrame({
    'Hours': X_test['hours'].values,
    'Actual Marks': y_test.values,
    'Predicted Marks': y_predicted.round(1)
})
print(result)

# How good is the model?
print("Average error (marks):", round(mean_absolute_error(y_test, y_predicted), 2))
print("R2 score:", round(r2_score(y_test, y_predicted), 2))

# What did the model learn?
print("Each extra study hour adds about", round(model.coef_[0], 1), "marks")

# Predict for a new student
new_student = pd.DataFrame({'hours': [6.8]})
print("A student studying 6.8 hours will score about",
      round(model.predict(new_student)[0], 1))
