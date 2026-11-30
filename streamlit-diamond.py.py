
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import pickle

from scipy.stats import randint

from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    AdaBoostRegressor,
)

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score



# STREAMLIT CONFIGURATION

st.set_page_config(
    page_title="Diamond Price Prediction",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("💎 Diamond Price Prediction")


# LOAD DATASET

@st.cache_data
def load_data():
    data = pd.read_csv(r"D:\tops\python env\ML\data\diamonds.csv")
    data = data.drop(columns=["Unnamed: 0"], errors="ignore")
    return data


df = load_data()

num_col = ["carat", "depth", "table", "x", "y", "z"]
cat_col = ["cut", "color", "clarity"]

num_col_eda = num_col + ["price"]
cat_col_eda = cat_col



# SHOW DATASET

if st.sidebar.checkbox("Show Dataset"):
    st.subheader("Dataset")
    st.dataframe(df.head())


# EDA

if st.sidebar.checkbox("EDA"):

    s1 = st.sidebar.selectbox(
        "Select EDA Type",
        ["Univariate", "Bivariate", "Multivariate"]
    )

    col1, col2 = st.columns(2)

    if s1 == "Univariate":

        col_name = st.sidebar.selectbox("Select Column", df.columns)

        if col_name in num_col_eda:

            chart1 = px.histogram(df, x=col_name)
            col1.plotly_chart(chart1, use_container_width=True)

            chart2 = px.box(df, y=col_name)
            col2.plotly_chart(chart2, use_container_width=True)

        else:

            df_cat = df.groupby(col_name).size().reset_index(name="count")

            chart1 = px.bar(df_cat, x=col_name, y="count")
            col1.plotly_chart(chart1, use_container_width=True)

            chart2 = px.pie(df_cat, names=col_name, values="count")
            col2.plotly_chart(chart2, use_container_width=True)

    elif s1 == "Bivariate":

        col_name = st.sidebar.selectbox(
            "Select Column",
            df.columns.drop("price")
        )

        if col_name in num_col:

            chart1 = px.scatter(df, x=col_name, y="price")
            col1.plotly_chart(chart1, use_container_width=True)

            grouped = (
                df.groupby(col_name)["price"]
                .mean()
                .reset_index()
                .sort_values(col_name)
            )

            chart2 = px.line(grouped, x=col_name, y="price")
            col2.plotly_chart(chart2, use_container_width=True)

        else:

            grouped = df.groupby(col_name)["price"].mean().reset_index()

            chart = px.bar(grouped, x=col_name, y="price")
            st.plotly_chart(chart, use_container_width=True)

    elif s1 == "Multivariate":

        chart = px.scatter_matrix(
            df,
            dimensions=["carat", "depth", "table", "price"],
            color="cut"
        )

        st.plotly_chart(chart, use_container_width=True)



# TRAIN TEST SPLIT

X = df.drop(columns="price")
y = df["price"]

test_size = st.sidebar.slider(
    "Select Test Size",
    0.10,
    0.90,
    0.20,
    0.05
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=test_size,
    random_state=42
)


if st.sidebar.checkbox("Check Shape"):

    st.write("X Train:", X_train.shape)
    st.write("X Test:", X_test.shape)
    st.write("Y Train:", y_train.shape)
    st.write("Y Test:", y_test.shape)



# PREPROCESSING PIPELINE

encoder_categories = [
    ["Fair", "Good", "Very Good", "Premium", "Ideal"],
    ["J", "I", "H", "G", "F", "E", "D"],
    ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]
]


def create_preprocessor():

    numeric_transformer = StandardScaler()

    categorical_transformer = OrdinalEncoder(
        categories=encoder_categories,
        handle_unknown="use_encoded_value",
        unknown_value=-1
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_col),
            ("cat", categorical_transformer, cat_col)
        ]
    )

    return preprocessor


def create_pipeline(model):

    pipe = Pipeline(
        steps=[
            ("preprocessor", create_preprocessor()),
            ("model", model)
        ]
    )

    return pipe



# MODEL SELECTION

model_dict = {

    "Linear Regression": LinearRegression(),

    "Ridge": Ridge(),

    "Lasso": Lasso(),

    "Decision Tree Regressor": DecisionTreeRegressor(
        random_state=42
    ),

    "Random Forest Regressor": RandomForestRegressor(
        random_state=42
    ),

    "Gradient Boosting Regressor": GradientBoostingRegressor(
        random_state=42
    ),

    "Ada Boost Regressor": AdaBoostRegressor(
        random_state=42
    ),

    "SVR": SVR(),

    "KNeighbors Regressor": KNeighborsRegressor()
}


model_name = st.sidebar.selectbox(
    "Select Model",
    list(model_dict.keys())
)


# NORMAL MODEL TRAINING

if st.sidebar.button("Train Selected Model"):

    selected_model = create_pipeline(model_dict[model_name])

    with st.spinner("Training Selected Model..."):

        selected_model.fit(X_train, y_train)

        y_pred = selected_model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    metrics_df = pd.DataFrame({
        "Metric": ["RMSE", "MAE", "MSE", "R2 Score"],
        "Value": [rmse, mae, mse, r2]
    })

    st.subheader("Selected Model Performance")

    st.dataframe(metrics_df)

    st.write(
        "Training Score:",
        selected_model.score(X_train, y_train)
    )

    st.write(
        "Testing Score:",
        selected_model.score(X_test, y_test)
    )



# GRID SEARCH CV + RANDOM SEARCH CV

st.divider()


@st.cache_resource(show_spinner=False)
def run_model_search(X_train, y_train):

    rf_pipeline = create_pipeline(
        RandomForestRegressor(random_state=42)
    )

    # GRID SEARCH

    param_grid = {

        "model__n_estimators": [100, 200, 300],

        "model__max_depth": [None, 10, 20, 30],

        "model__min_samples_split": [2, 5, 10]
    }

    grid_search = GridSearchCV(
        estimator=rf_pipeline,
        param_grid=param_grid,
        cv=3,
        n_jobs=-1,
        scoring="neg_mean_squared_error"
    )

    grid_search.fit(X_train, y_train)

    # RANDOMIZED SEARCH

    param_distributions = {

        "model__n_estimators": randint(50, 400),

        "model__max_depth": randint(5, 50),

        "model__min_samples_split": randint(2, 15),

        "model__min_samples_leaf": randint(1, 10)
    }

    random_search = RandomizedSearchCV(
        estimator=rf_pipeline,
        param_distributions=param_distributions,
        n_iter=20,
        cv=3,
        random_state=42,
        n_jobs=-1,
        scoring="neg_mean_squared_error"
    )

    random_search.fit(X_train, y_train)

    return grid_search, random_search


if st.button("Run GridSearchCV & RandomizedSearchCV"):

    with st.spinner(
        "Running GridSearchCV and RandomizedSearchCV... Please Wait"
    ):

        grid_search, random_search = run_model_search(
            X_train,
            y_train
        )

        # BEST MODELS

        best_rf_grid = grid_search.best_estimator_
        best_rf_random = random_search.best_estimator_

        # BEST PARAMETERS

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("GridSearchCV Best Parameters")
            st.json(grid_search.best_params_)

        with col2:
            st.subheader("RandomizedSearchCV Best Parameters")
            st.json(random_search.best_params_)

        # PREDICTIONS

        pred_grid = best_rf_grid.predict(X_test)
        pred_random = best_rf_random.predict(X_test)

        # MODEL COMPARISON

        results = pd.DataFrame({

            "Model": [
                "GridSearchCV",
                "RandomizedSearchCV"
            ],

            "RMSE": [
                np.sqrt(mean_squared_error(y_test, pred_grid)),
                np.sqrt(mean_squared_error(y_test, pred_random))
            ],

            "MAE": [
                mean_absolute_error(y_test, pred_grid),
                mean_absolute_error(y_test, pred_random)
            ],

            "MSE": [
                mean_squared_error(y_test, pred_grid),
                mean_squared_error(y_test, pred_random)
            ],

            "R2 Score": [
                r2_score(y_test, pred_grid),
                r2_score(y_test, pred_random)
            ]
        })

        st.subheader("GridSearchCV vs RandomizedSearchCV")

        st.dataframe(results, use_container_width=True)

        # BEST MODEL SELECTION

        best_index = results["RMSE"].idxmin()

        if best_index == 0:

            best_model = best_rf_grid
            best_model_name = "GridSearchCV"

        else:

            best_model = best_rf_random
            best_model_name = "RandomizedSearchCV"

        st.success(
            f"Best Model Selected: {best_model_name}"
        )

        # BEST MODEL PERFORMANCE

        st.subheader("Best Model Details")

        st.write("Best Model:", best_model_name)

        st.write("Best RMSE:", results.loc[best_index, "RMSE"])

        st.write("Best R2 Score:", results.loc[best_index, "R2 Score"])

        
        # SAVE COMPLETE MODEL

        model_data = {

            "Model": best_model,

            "Model_Name": best_model_name,

            "Features": num_col + cat_col,

            "Target": "price",

            "Best_Parameters": (
                grid_search.best_params_
                if best_model_name == "GridSearchCV"
                else random_search.best_params_
            )
        }

        model_bytes = pickle.dumps(model_data)

        st.download_button(

            label="Download Best Diamond Model",

            data=model_bytes,

            file_name="best_diamond_model.pkl",

            mime="application/octet-stream"
        )

        st.success("Complete Model Ready for Download!")
