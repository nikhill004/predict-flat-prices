import pandas as pd # type: ignore
import numpy as np # pyright: ignore[reportMissingImports]
from sklearn.model_selection import StratifiedShuffleSplit # type: ignore
from sklearn.pipeline import Pipeline # type: ignore
from sklearn.compose import ColumnTransformer # type: ignore
from sklearn.impute import SimpleImputer # pyright: ignore[reportMissingModuleSource]
from sklearn.preprocessing import StandardScaler, OneHotEncoder # type: ignore
# from sklearn.preprocessing import OrdinalEncoder  # Uncomment if you prefer ordinal
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score

# 1. Load the data
housing = pd.read_csv("housing.csv")

# 2. Create a stratified test set based on income category
housing["income_cat"] = pd.cut(
    housing["median_income"],
    bins=[0., 1.5, 3.0, 4.5, 6., np.inf],
    labels=[1, 2, 3, 4, 5]
)

split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
for train_index, test_index in split.split(housing, housing["income_cat"]):
    strat_train_set = housing.loc[train_index].drop("income_cat", axis=1)   # we will work on training data
    strat_test_set = housing.loc[test_index].drop("income_cat", axis=1)     # set aside the test data

# Work on a copy of training data
housing = strat_train_set.copy()

# 3. Separate predictors and labels
housing_labels = housing["median_house_value"].copy()
housing = housing.drop("median_house_value", axis=1)

# 4. List the numerical and categorical columns
num_attribs = housing.drop("ocean_proximity", axis=1).columns.tolist()
cat_attribs = ["ocean_proximity"]

# 5. Lets make the Pipelines

# Numerical pipeline
num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

# Categorical pipeline
cat_pipeline = Pipeline([
    # ("ordinal", OrdinalEncoder())  # Use this if you prefer ordinal encoding
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

# Full pipeline
full_pipeline = ColumnTransformer([
    ("num", num_pipeline, num_attribs),
    ("cat", cat_pipeline, cat_attribs),
])

# 6. Transform the data
housing_prepared = full_pipeline.fit_transform(housing)

# housing_prepared is now a NumPy array ready for training
print(housing_prepared.shape)

# 7. Train the model 

# Linear Regression
lin_reg=LinearRegression()
lin_reg.fit(housing_prepared, housing_labels)
lin_preds=lin_reg.predict(housing_prepared)
lin_rmse=root_mean_squared_error(housing_labels, lin_preds)
print(f"the root mean squared error for linear regression is {lin_rmse}")

# Decission Tree Model
dec_reg=DecisionTreeRegressor()
dec_reg.fit(housing_prepared, housing_labels)
dec_preds=dec_reg.predict(housing_prepared)
# dec_rmse=root_mean_squared_error(housing_labels, dec_preds)
dec_rmses=-cross_val_score(dec_reg, housing_prepared, housing_labels, scoring="neg_root_mean_squared_error",cv=10)

# print(f"the root mean squared error for Decission Tree regressor is {dec_rmses}")


# Random forest model
ran_reg=RandomForestRegressor()
ran_reg.fit(housing_prepared, housing_labels)
ran_preds=ran_reg.predict(housing_prepared)
ran_rmse=root_mean_squared_error(housing_labels, ran_preds)
print(f"the root mean squared error for Random forest Regressor is {ran_rmse}")
