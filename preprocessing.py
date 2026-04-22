import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

def load_data():

    data = pd.read_csv("Churn_Modelling.csv")

    data = data.drop(["RowNumber","CustomerId","Surname"], axis=1)

    le_geo = LabelEncoder()
    le_gender = LabelEncoder()

    data["Geography"] = le_geo.fit_transform(data["Geography"])
    data["Gender"] = le_gender.fit_transform(data["Gender"])

    X = data.drop("Exited", axis=1)
    y = data["Exited"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    return X_train, X_test, y_train, y_test, X.columns