import warnings
warnings.filterwarnings("ignore")

import os
from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from src.model_inference import ModelInference


app = FastAPI(title="Stock LSTM Predictor")

# UI setup
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "ui", "templates"))
app.mount(
    "/static",
    StaticFiles(directory=os.path.join(BASE_DIR, "ui", "static")),
    name="static"
)

# Load model once (production best practice)
inference_engine = ModelInference(config_path="config/config.yaml")


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {"request": request, "prediction": None}
    )


@app.post("/predict", response_class=HTMLResponse)
async def predict(request: Request, prices: str = Form(...)):
    try:
        price_list = [float(p.strip()) for p in prices.split(",") if p.strip()]
        prediction = inference_engine.predict(price_list)

        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "prediction": round(prediction, 2)
            }
        )

    except Exception as e:
        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "prediction": f"Error: {str(e)}"
            }
        )
