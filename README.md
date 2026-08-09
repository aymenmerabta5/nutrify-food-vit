# Nutrify — Food-101 ViT Classifier + FastAPI + Next.js

End-to-end food recognition system: fine-tuned **Vision Transformer (ViT-B/16)** on **Food-101** (101 classes) with a production **FastAPI** inference service and **Next.js** upload UI.

Extracted from `D:\MyWork\AI\Nutrify` — original notebook `working_lab/ModelBuilding.ipynb` converted to maintainable Python modules.

## Architecture

- **Model**: `vit_b_16` (ImageNet pretrained) — backbone frozen, new `heads.Linear(768→101)`, trained 10 epochs (`Adam lr=1e-3`, `CrossEntropyLoss`, `batch=64`, `torch.compile` + `TF32`, `cudnn.benchmark`).
- **Dataset**: `torchvision.datasets.Food101` (75k train / 25k test) via `ViT_B_16_Weights.DEFAULT.transforms()`.
- **API**: `api/main.py` — FastAPI with `lifespan` loader, `torch.inference_mode`, `softmax` confidence, `CORS`, `torch.compile(backend="aot_eager")` fallback. Endpoint `POST /predict`.
- **Web**: `client/` — Next.js 15 + Tailwind, drag-and-drop upload (`UploadFile.tsx`), live prediction display.

## Repo structure

```
src/
  dataset.py   # Food101 + DataLoader
  model.py     # build_model / load_trained_model
  train.py     # full training loop (argparse)
  predict.py   # single-image inference
  evaluate.py  # test accuracy
api/
  main.py
  helpers/image.py
  classesArr.json  # 101 labels
client/        # Next.js app
notebooks/     # original ModelBuilding.ipynb (reference)
```

## Quickstart

### 1. Train
```bash
pip install -r requirements.txt
python src/train.py --epochs 10 --batch-size 64 --data-root food_101
# saves nutrify_v1.2.pth (328 MB — see Weights note)
```

### 2. Run API
```bash
# place weights at api/nutrify_v1.2.pth or set MODEL_PATH
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
curl -X POST http://localhost:8000/predict -F file=@pizza.jpg
# → {"class":"pizza","confidence":"94.23%","inference_time (s)":"0.0123"}
```

### 3. Run Web
```bash
cd client && pnpm install && pnpm dev  # http://localhost:3000
# set NEXT_PUBLIC_API_URL if API not on localhost:8000
```

## Weights

`nutrify_v1.2.pth` (328 MB) exceeds GitHub's 100 MB limit. **Not committed**. Download via Hugging Face (recommended) or Git LFS:

- HF Hub: `https://huggingface.co/<you>/nutrify-vit-b16-food101` (upload with `huggingface_hub`)
- Or: `git lfs track "*.pth"` then `git add api/nutrify_v1.2.pth`

Once downloaded, place at `api/nutrify_v1.2.pth`.

## Performance

Training on single CUDA GPU (example: 10 epochs, Food-101):
- Expect ~85-90% top-1 on Food-101 test with frozen backbone + tuned head (ViT-B/16 baseline). Log `train_loss/acc` and `test_loss/acc` per epoch via `tqdm`.

## Original work

- Notebook: `notebooks/ModelBuilding.ipynb` (14 cells) — converted to `src/train.py` etc. for reproducibility.
- No tutorial copy — custom preprocessing `helpers/image.py` (256→224 center crop, ImageNet norm).

## License

MIT — see LICENSE.
