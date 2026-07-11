import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

print("==========================Employee Salary Predictor ==========================")
df = pd.read_csv("../data/employees.csv")

first_five_rows = df.head(5)

X = df[["Experience", "Age"]]
y = df["Salary"]


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()

training = model.fit(X_train, y_train)

prediction = model.predict(X_test)


mae = mean_absolute_error(y_test, prediction)
print()
print("Model Evaluation")
print(f"Mean Absolute Error: {mae:.2f}")
print("\n----------------------------------------------------\n")

print("New Employee \n")
new_employee = pd.DataFrame(
    {
        "Experience": [12],
        "Age": [38]
    }
)

print(f"Experience : {new_employee['Experience'][0]} Years")
print(f"Age : {new_employee['Age'][0]} Years")
new_prediction = model.predict(new_employee)
print("\n")
print(f"Predicted Salary : {new_prediction[0]:.2f} LPA")
