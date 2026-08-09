#!/bin/bash
# Download weights from HF Hub (update URL after upload)
# huggingface-cli download <you>/nutrify-vit-b16-food101 --local-dir api

echo "Place nutrify_v1.2.pth at api/nutrify_v1.2.pth"
# Example:
# wget https://huggingface.co/<you>/nutrify-vit-b16-food101/resolve/main/nutrify_v1.2.pth -O api/nutrify_v1.2.pth
