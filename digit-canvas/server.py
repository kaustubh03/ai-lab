from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import torch
import torch.nn as nn
from PIL import Image
import base64
import io
import numpy as np

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST"],
    allow_headers=["Content-Type"]
)


# ------- model architecture --------#
def build_model():
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(784,128),
        nn.ReLU(),
        nn.Linear(128,64),
        nn.ReLU(),
        nn.Linear(64,10),
    )

model = None
device = "mps" if torch.backends.mps.is_available() else "cpu"


@app.on_event("startup")        

async def load_model():
    global model
    model = build_model()
    model.load_state_dict(torch.load("mnist_model.pth", map_location=device))
    model.to(device)
    model.eval()
    print(f"model loaded on {device}")

   

class PredictRequest(BaseModel):
    image: str  # base64 encoded image


@app.post("/predict")
async def predict(req: PredictRequest):

    image_data = req.image.split(",")[1]
    image_bytes = base64.b64decode(image_data)

    image = Image.open(io.BytesIO(image_bytes)).convert("L")

    # Crop to the drawn digit's bounding box and re-center, matching MNIST layout
    arr = np.array(image)
    rows = np.any(arr > 30, axis=1)
    cols = np.any(arr > 30, axis=0)
    if rows.any() and cols.any():
        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]
        image = image.crop((cmin, rmin, cmax + 1, rmax + 1))
        w, h = image.size
        pad = max(w, h) // 5
        side = max(w, h) + 2 * pad
        centered = Image.new("L", (side, side), 0)
        centered.paste(image, ((side - w) // 2, (side - h) // 2))
        image = centered

    image = image.resize((28, 28), Image.LANCZOS)

    arr = np.array(image).astype(np.float32) / 255.0

    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(tensor) # (1, 10) raw logits for 10 classes
        prediction = torch.softmax(output, dim=1)[0] # (10,) probabilities for each class
        digit = prediction.argmax().item()  # predicted digit
        confidence = prediction[digit].item()  # confidence score for the predicted digit

        return {"digit": digit, "confidence": confidence, "scores": prediction.tolist()}