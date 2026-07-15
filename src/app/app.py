from fastapi import FastAPI
from pydantic import BaseModel, Field
import gradio as gr
import os
import sys

# Ensure we can import from src/serving when running "uvicorn src.app.app:app"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from serving.inference import predict  # our single source of truth for inference

app = FastAPI()


@app.get("/")
def root():
    return {"status": "ok"}


# Request schema (same fields you collect in the UI)
class CustomerData(BaseModel):
    CreditScore: int
    Geography: str
    Gender: str
    Age: int
    Tenure: int
    Balance: float
    NumOfProducts: int
    HasCrCard: int
    IsActiveMember: int
    EstimatedSalary: float
    Card_Type: str = Field(default="DIAMOND", alias="Card Type")
    Point_Earned: int = Field(alias="Point Earned")

    def to_payload(self) -> dict:
        data = self.model_dump()
        data["Card Type"] = data.pop("Card_Type")
        data["Point Earned"] = data.pop("Point_Earned")
        return data


@app.post("/predict")
def api_predict(data: CustomerData):
    try:
        out = predict(data.to_payload())
        return {"prediction": out}
    except Exception as e:
        return {"error": str(e)}


# --- Gradio UI wraps the same predict() ---
def gradio_interface(
    CreditScore,
    Geography,
    Gender,
    Age,
    Tenure,
    Balance,
    NumOfProducts,
    HasCrCard,
    IsActiveMember,
    EstimatedSalary,
    Card_Type,
    Point_Earned,
):
    payload = {
        "CreditScore": int(CreditScore),
        "Geography": Geography,
        "Gender": Gender,
        "Age": int(Age),
        "Tenure": int(Tenure),
        "Balance": float(Balance),
        "NumOfProducts": int(NumOfProducts),
        "HasCrCard": int(HasCrCard),
        "IsActiveMember": int(IsActiveMember),
        "EstimatedSalary": float(EstimatedSalary),
        "Card Type": Card_Type,
        "Point Earned": int(Point_Earned),
    }
    out = predict(payload)
    return str(out)


demo = gr.Interface(
    fn=gradio_interface,
    inputs=[
        gr.Number(label="Credit Score", value=619),
        gr.Dropdown(["France", "Germany", "Spain"], label="Geography", value="France"),
        gr.Dropdown(["Female", "Male"], label="Gender", value="Female"),
        gr.Number(label="Age", value=42),
        gr.Number(label="Tenure", value=2),
        gr.Number(label="Balance", value=0.0),
        gr.Number(label="Number of Products", value=1),
        gr.Dropdown([0, 1], label="Has Credit Card", value=1),
        gr.Dropdown([0, 1], label="Is Active Member", value=1),
        gr.Number(label="Estimated Salary", value=101348.88),
        gr.Dropdown(["DIAMOND", "GOLD", "PLATINUM", "SILVER"], label="Card Type", value="DIAMOND"),
        gr.Number(label="Point Earned", value=464),
    ],
    outputs="text",
    title="Bank Churn Predictor",
    description="Fill in the customer details to get an exit prediction.",
)

app = gr.mount_gradio_app(app, demo, path="/ui")
