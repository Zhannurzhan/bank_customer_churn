import os
import sys

from fastapi import FastAPI
from pydantic import BaseModel, Field

GRADIO_IMPORT_ERROR = None
try:
    import gradio as gr
except Exception as exc:
    gr = None
    GRADIO_IMPORT_ERROR = str(exc)


# Ensure imports work when running "uvicorn src.app.app:app".
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from serving.inference import predict


app = FastAPI(title="Bank Churn Prediction API")


@app.get("/")
def root():
    return {"status": "ok", "ui": "/ui" if gr is not None else None}


@app.get("/ui-status")
def ui_status():
    return {
        "enabled": gr is not None,
        "path": "/ui" if gr is not None else None,
        "error": GRADIO_IMPORT_ERROR,
    }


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
    Complain: int = 0
    Satisfaction_Score: int = Field(default=3, alias="Satisfaction Score")
    Card_Type: str = Field(default="DIAMOND", alias="Card Type")
    Point_Earned: int = Field(alias="Point Earned")

    def to_model_dict(self) -> dict:
        data = self.model_dump()
        data["Satisfaction Score"] = data.pop("Satisfaction_Score")
        data["Card Type"] = data.pop("Card_Type")
        data["Point Earned"] = data.pop("Point_Earned")
        return data


@app.post("/predict")
def api_predict(data: CustomerData):
    try:
        return {"prediction": predict(data.to_model_dict())}
    except Exception as exc:
        return {"error": str(exc)}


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
    Complain,
    Satisfaction_Score,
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
        "Complain": int(Complain),
        "Satisfaction Score": int(Satisfaction_Score),
        "Card Type": Card_Type,
        "Point Earned": int(Point_Earned),
    }
    return str(predict(payload))


if gr is not None:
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
            gr.Dropdown([0, 1], label="Complain", value=1),
            gr.Slider(1, 5, step=1, label="Satisfaction Score", value=2),
            gr.Dropdown(["DIAMOND", "GOLD", "PLATINUM", "SILVER"], label="Card Type", value="DIAMOND"),
            gr.Number(label="Point Earned", value=464),
        ],
        outputs=gr.Textbox(label="Prediction"),
        title="Bank Churn Predictor",
        description="Fill in the customer details to get an exit prediction.",
    )

    app = gr.mount_gradio_app(app, demo, path="/ui")
