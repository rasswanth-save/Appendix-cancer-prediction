~~Project Overview

This project focuses on the prediction of appendix cancer using clinical and demographic features through a Random Forest classifier.
The goal is to assist clinicians and researchers in identifying potential appendix cancer cases based on structured patient data.

The workflow includes data preprocessing, feature scaling, handling class imbalance with SMOTE, and training a Random Forest model, 
which achieved an accuracy of 91% on the validation dataset.

~~Dataset

# Install dependencies as needed:
# pip install kagglehub[pandas-datasets]
import kagglehub
from kagglehub import KaggleDatasetAdapter

# Set the path to the file you'd like to load
file_path = ""

# Load the latest version
df = kagglehub.load_dataset(
  KaggleDatasetAdapter.PANDAS,
  "ankushpanday1/appendix-cancer-prediction-dataset",
  file_path,
  # Provide any additional arguments like 
  # sql_query or pandas_kwargs. See the 
  # documenation for more information:
  # https://github.com/Kaggle/kagglehub/blob/main/README.md#kaggledatasetadapterpandas
)

print("First 5 records:", df.head())

