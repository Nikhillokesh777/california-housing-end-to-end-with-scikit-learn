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

# Step 7 - ClusterSimilarity (not yet solved)
# TODO: implement

# Step 8 - numeric_pipeline (not yet solved)
# TODO: implement

# Step 9 - categorical_pipeline (not yet solved)
# TODO: implement

# Step 10 - build_preprocessing (not yet solved)
# TODO: implement

# Step 11 - rmse (not yet solved)
# TODO: implement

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

