from fastapi import FastAPI, status, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import torch
from torchvision.models import vit_b_16
import json
import time
from contextlib import asynccontextmanager
try:
    from helpers.image import preprocess_image
except ImportError:
    from api.helpers.image import preprocess_image
from PIL import Image

MODEL_PATH = "./nutrify_v1.2.pth"
LABELS = []
model_loading_time = 0
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_default_device(device)
torch.set_float32_matmul_precision('high')


@asynccontextmanager
async def lifespan(app: FastAPI):
    global MODEL_PATH, LABELS, model_loading_time
    model_loading_start_time = time.time()
    
    with open("classesArr.json", "r") as f:
        LABELS = json.load(f)
    
    app.state.model = vit_b_16()
    app.state.model.heads = torch.nn.Sequential(
        torch.nn.Linear(
            in_features=768,
            out_features=len(LABELS)
        )
    )
    
    state_dict = torch.load(MODEL_PATH, map_location=device)
    app.state.model.load_state_dict(state_dict)
    app.state.model.to(device)
    app.state.model.eval()
    
    # Use torch.compile with a Windows-compatible backend
    # Note: inductor backend requires Triton which doesn't support Windows
    try:
        app.state.model = torch.compile(app.state.model, backend="aot_eager")
        print(f"Model compiled successfully with aot_eager backend on {device}")
    except Exception as e:
        print(f"Failed to compile model: {e}")
        print("Continuing without compilation...")
    
    model_loading_time = time.time() - model_loading_start_time
    yield
    del app.state.model

app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/model", status_code=status.HTTP_200_OK)
def model_info():
    return f"Model loaded in {model_loading_time} s"

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    start_time = time.time()
    image = Image.open(file.file).convert("RGB")
    input_data = preprocess_image(image)

    with torch.inference_mode():
        results = app.state.model(input_data.to(device))

    probabilities = torch.softmax(results, dim=1)
    predicted_class_idx = torch.argmax(probabilities, dim=1).item()
    confidence_score = probabilities[0][predicted_class_idx].item()

    inference_time = time.time() - start_time
    
    print(LABELS[predicted_class_idx])

    return {
        "class": LABELS[predicted_class_idx],
        "class_index": predicted_class_idx,
        "confidence": f"{confidence_score * 100:.2f}%",
        "inference_time (s)": f"{inference_time:.4f}"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)