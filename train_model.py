import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    root_mean_squared_error
)





data=pd.read_csv("data/house_prices.csv")

data.rename(
    columns={
        'Price (in rupees)':'price'
    },
    inplace=True
)

data.drop(
    columns=[
        'Title',
        'Description',
        'Society',
        'Index',
        'Status'
    ],
    errors='ignore',
    inplace=True
)

data.dropna(axis=1, how='all', inplace=True)
data.dropna(subset=['price'],inplace=True)




def convert_amount(x):

    if pd.isna(x):
        return np.nan

    x = str(x).strip()

    try:

        if 'Cr' in x:
            return float(x.replace('Cr', '')) * 100

        elif 'Lac' in x:
            return float(x.replace('Lac', ''))

        return np.nan

    except:
        return np.nan


data['Amount(in rupees)'] = (
    data['Amount(in rupees)']
    .apply(convert_amount)
)

# =====================================================
# CONVERT TEXT NUMERIC COLUMNS
# =====================================================

for col in data.select_dtypes(include='object').columns:

    temp = data[col].astype(str).str.extract(
        r'(\d+\.?\d*)'
    )[0]

    converted = pd.to_numeric(
        temp,
        errors='coerce'
    )

    if converted.notna().mean() > 0.80:
        data[col] = converted

# =====================================================
# FEATURES & TARGET
# =====================================================

X = data.drop('price', axis=1)
y = data['price']

# =====================================================
# COLUMN TYPES
# =====================================================

num_cols = X.select_dtypes(
    include=['int64', 'float64']
).columns

cat_cols = X.select_dtypes(
    include='object'
).columns

# =====================================================
# PREPROCESSOR
# =====================================================

numeric_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median'))
])

categorical_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer([
    ('num', numeric_transformer, num_cols),
    ('cat', categorical_transformer, cat_cols)
])

# =====================================================
# FINAL PIPELINE
# =====================================================

model = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression())
])

# =====================================================
# TRAIN TEST SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# =====================================================
# TRAIN MODEL
# =====================================================

model.fit(X_train, y_train)

# =====================================================
# PREDICTIONS
# =====================================================

y_pred = model.predict(X_test)

# =====================================================
# EVALUATION
# =====================================================

print("=" * 50)

print("Train R² :", model.score(X_train, y_train))
print("Test R²  :", model.score(X_test, y_test))

print(
    "MAE      :",
    mean_absolute_error(y_test, y_pred)
)

print(
    "RMSE     :",
    root_mean_squared_error(y_test, y_pred)
)

print("=" * 50)

# =====================================================
# CROSS VALIDATION
# =====================================================

scores = cross_val_score(
    model,
    X,
    y,
    cv=5,
    scoring='r2'
)

print("CV Scores :", scores)
print("Mean CV R²:", scores.mean())




joblib.dump(
    model,
    "models/house_price_model.pkl"
)

print("Model Saved Successfully")


