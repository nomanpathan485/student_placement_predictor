import pandas as pd

df = pd.read_csv("students.csv")
# print(df.head(5))
# print(df.info())
# print(df.isnull().sum()) 
df.drop_duplicates()

import matplotlib.pyplot as plt

plt.hist(df["study_hours"])
plt.title("study_hours distrinution")
plt.xlabel("Hours")
plt.ylabel("Students")
# plt.show()

placement_count = df["placement_status"].value_counts()
placement_count.plot(kind="bar")
plt.title("Placement Status")
# plt.show()

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

X = df[[
    "study_hours",
    "attendance",
    "sleep_hours",
    "previous_score",
    "exam_score"
]]

y = df["placement_status"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LogisticRegression()
model.fit(X_train,y_train)

prediction = model.predict(X_test)
print(prediction[:10])

from sklearn.metrics import accuracy_score

accuracy= accuracy_score(y_test, prediction)
print("Accuracy:",accuracy)
print("Model trained sucessfully")

