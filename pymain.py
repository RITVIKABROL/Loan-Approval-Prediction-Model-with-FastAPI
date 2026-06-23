# import fastapi
# import uvicorn
# from fastapi import FastAPI
# from fastapi.responses import HTMLResponse
# from pydantic import BaseModel
# import pandas as pd
# import joblib

# app = FastAPI()

# scaler = joblib.load("scaler.pkl")
# model = joblib.load("loan_model.pkl")

# class LoanInput(BaseModel):
#     Gender: int
#     Married: int
#     Dependents: int
#     Education: int
#     Self_Employed: int
#     ApplicantIncome: float
#     CoapplicantIncome: float
#     LoanAmount: float
#     Loan_Amount_Term: float
#     Credit_History: float
#     Property_Area: int

# @app.get("/", response_class=HTMLResponse)
# def home():
#     return (HTMLResponse("<h1>Welcome to the Loan Prediction API</h1><p>Use the /predict endpoint to get loan status predictions.</p>"))

# @app.post("/predict")
# def predict(data: LoanInput):

#     df = pd.DataFrame([data.dict()])

#     df_scaled = scaler.transform(df)

#     prediction = model.predict(df_scaled)

#     return {
#         "Loan_Status": prediction[0]
#     }

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import pandas as pd
import joblib
import traceback

app = FastAPI(title="Loan Prediction API")

# Load model and scaler
try:
    scaler = joblib.load("scaler.pkl")
    model = joblib.load("loan_model.pkl")
    print("Model and scaler loaded successfully.")
except Exception as e:
    print(f"Error loading model files: {e}")
    raise


class LoanInput(BaseModel):
    Gender: int
    Married: int
    Dependents: int
    Education: int
    Self_Employed: int
    ApplicantIncome: float
    CoapplicantIncome: float
    LoanAmount: float
    Loan_Amount_Term: float
    Credit_History: float
    Property_Area: int


@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <h1>Welcome to the Loan Prediction API</h1>
    <p>Use the <strong>/predict</strong> endpoint to get loan status predictions.</p>
    """


@app.post("/predict")
def predict(data: LoanInput):
    try:
        # Convert request body to DataFrame
        try:
            df = pd.DataFrame([data.model_dump()])  # Pydantic v2
        except AttributeError:
            df = pd.DataFrame([data.dict()])  # Pydantic v1

        print("Received Data:")
        print(df)

        # Scale features
        df_scaled = scaler.transform(df)

        # Predict
        prediction = model.predict(df_scaled)

        return {
            "Loan_Status": str(prediction[0])
        }

    except Exception as e:
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )