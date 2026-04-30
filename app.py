import gradio as gr
import pandas as pd
import pickle
import numpy as np

# Load the saved model pipeline
with open("insurance_rf_pipeline.pkl", "rb") as f:
    model = pickle.load(f)

def predict_insurance(age, sex, bmi, children, smoker, region):
    # Construct DataFrame with exact column names from insurance.csv
    input_df = pd.DataFrame([[age, sex, bmi, children, smoker, region]], 
                            columns=['age', 'sex', 'bmi', 'children', 'smoker', 'region'])
    
    prediction = model.predict(input_df)[0]
    return f"Estimated Insurance Charges: ${prediction:,.2f}"

#  Web Interface with Gradio 
inputs = [
    gr.Slider(18, 100, step=1, label="Age"),
    gr.Radio(["male", "female"], label="Sex"),
    gr.Number(label="BMI (e.g. 25.5)", value=25.0),
    gr.Slider(0, 10, step=1, label="Number of Children"),
    gr.Radio(["yes", "no"], label="Smoker"),
    gr.Dropdown(["southwest", "southeast", "northwest", "northeast"], label="Region")
]

app = gr.Interface(
    fn=predict_insurance,
    inputs=inputs,
    outputs=gr.Text(label="Prediction Result"),
    title="Kishor Coder: Medical Insurance Predictor",
    description="An intelligent system to estimate medical insurance costs based on individual health and demographic factors."
)

if __name__ == "__main__":
    
    app.launch(share = True)