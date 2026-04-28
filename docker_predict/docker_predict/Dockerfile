FROM jupyter/scipy-notebook

# Installing dependencies
RUN pip install onnxruntime

# Copying the data
COPY prediction_data.csv ./prediction_data.csv

# copying the trained model onnx file
COPY MLP_model3.onnx ./MLP_model3.onnx

# copying the main python script for prediction
COPY predict.py ./predict.py

# Running the main prediction script
RUN python3 predict.py