"""
California Housing, End to End with Scikit-Learn

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - load_housing
from pathlib import Path
import tarfile
import tempfile
import urllib.request
import pandas as pd


def load_housing():
    url = "https://github.com/ageron/data/raw/main/housing.tgz"
    tarball_path = Path(tempfile.gettempdir()) / "housing.tgz"

    if not tarball_path.is_file():
        urllib.request.urlretrieve(url, tarball_path)

    with tarfile.open(tarball_path, "r:gz") as housing_tarball:
        with housing_tarball.extractfile("housing/housing.csv") as csv_file:
            return pd.read_csv(csv_file)

# Step 2 - income_categories
import numpy as np
import pandas as pd


def income_categories(df):
    return pd.cut(
        df["median_income"],
        bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf],
        labels=[1, 2, 3, 4, 5],
    ).astype(int)

# Step 3 - stratified_split
from sklearn.model_selection import train_test_split
def stratified_split(df, test_size=0.2, random_state=42):
    # TODO: train_test_split stratified on income_categories(df); return (train_set, test_set).
    train_set, test_set = train_test_split(df,test_size=test_size,random_state=random_state,stratify = income_categories(df),)
    return train_set, test_set
    pass

# Step 4 - explore_correlations
def explore_correlations(df):
    return (
        df.corr(numeric_only=True)["median_house_value"]
        .drop("median_house_value")
        .sort_values(ascending=False)
    )

# Step 5 - add_ratio_features
def add_ratio_features(df):
    df_copy = df.copy()
    df_copy["rooms_per_house"] = df_copy["total_rooms"] / df_copy["households"]
    df_copy["bedrooms_ratio"] = df_copy["total_bedrooms"] / df_copy["total_rooms"]
    df_copy["people_per_house"] = df_copy["population"] / df_copy["households"]
    return df_copy

# Step 6 - split_features_labels
def split_features_labels(df):
    X = df.drop("median_house_value", axis=1)
    y = df["median_house_value"].copy()
    return X, y

# Step 7 - ClusterSimilarity
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import rbf_kernel


class ClusterSimilarity(BaseEstimator, TransformerMixin):
    def __init__(self, n_clusters=10, gamma=1.0, random_state=None):
        self.n_clusters = n_clusters
        self.gamma = gamma
        self.random_state = random_state

    def fit(self, X, y=None, sample_weight=None):
        self.kmeans_ = KMeans(
            self.n_clusters, n_init=10, random_state=self.random_state
        )
        self.kmeans_.fit(X, sample_weight=sample_weight)
        return self

    def transform(self, X):
        return rbf_kernel(X, self.kmeans_.cluster_centers_, gamma=self.gamma)

    def get_feature_names_out(self, names=None):
        return [f"Cluster {i} similarity" for i in range(self.n_clusters)]

# Step 8 - numeric_pipeline
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def numeric_pipeline():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
    )

# Step 9 - categorical_pipeline
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


def categorical_pipeline():
    return make_pipeline(
        SimpleImputer(missing_values=None, strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore"),
    )

# Step 10 - build_preprocessing
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


def build_preprocessing(n_clusters=10, gamma=1.0, random_state=42):
    log_pipeline = make_pipeline(
        SimpleImputer(strategy="median"),
        FunctionTransformer(np.log, feature_names_out="one-to-one"),
        StandardScaler(),
    )

    cluster_simil = ClusterSimilarity(
        n_clusters=n_clusters, gamma=gamma, random_state=random_state
    )

    return ColumnTransformer(
        [
            (
                "log",
                log_pipeline,
                [
                    "total_bedrooms",
                    "total_rooms",
                    "population",
                    "households",
                    "median_income",
                ],
            ),
            ("geo", cluster_simil, ["latitude", "longitude"]),
            ("cat", categorical_pipeline(), ["ocean_proximity"]),
        ],
        remainder=numeric_pipeline(),
    )

# Step 11 - rmse
from sklearn.metrics import root_mean_squared_error
def rmse(y_true, y_pred):
    return float(root_mean_squared_error(y_true,y_pred))

# Step 12 - dummy_baseline_rmse (not yet solved)
# TODO: implement

# Step 13 - cross_val_rmse (not yet solved)
# TODO: implement

# Step 14 - linear_model (not yet solved)
# TODO: implement

# Step 15 - forest_model (not yet solved)
# TODO: implement

# Step 16 - random_search (not yet solved)
# TODO: implement

# Step 17 - test_rmse (not yet solved)
# TODO: implement

# Step 18 - bootstrap_rmse_ci (not yet solved)
# TODO: implement

# Step 19 - feature_importances (not yet solved)
# TODO: implement

# Step 20 - worst_errors (not yet solved)
# TODO: implement

# Step 21 - save_and_reload (not yet solved)
# TODO: implement

# Step 22 - predict_new (not yet solved)
# TODO: implement

