FROM jupyter/scipy-notebook

# Installing dependencies
RUN pip install xgboost
RUN pip install imbalanced-learn

# Copying the data
COPY Mix_BreastCancer.csv ./Mix_BreastCancer.csv

# Copying the helper functions script
COPY myFunctions.py ./myFunctions.py

# Copying the main training script which load the dataset
# followed by training and evaluation of the MLP model
COPY train.py ./train.py

# Running the main training script
RUN python3 train.py
