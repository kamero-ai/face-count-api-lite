"""
Face Count API Lite - OpenCV DNN-based face detection service.

Lightweight version optimized for serverless/functions deployment.
Uses OpenCV's DNN face detector (ResNet-10 SSD) - fast and low memory.
"""

import logging
import os
import urllib.request
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# Constants
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp", "image/jpg"}
CONFIDENCE_THRESHOLD = 0.3

# Model paths
MODEL_DIR = Path(__file__).parent / "models"
PROTOTXT_PATH = MODEL_DIR / "deploy.prototxt"
CAFFEMODEL_PATH = MODEL_DIR / "res10_300x300_ssd_iter_140000.caffemodel"

# Model URLs (OpenCV's pre-trained face detector)
PROTOTXT_URL = "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"
CAFFEMODEL_URL = "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"

# Global face detector
face_net = None


def download_models():
    """Download model files if not present."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    
    if not PROTOTXT_PATH.exists():
        logger.info("Downloading prototxt...")
        urllib.request.urlretrieve(PROTOTXT_URL, PROTOTXT_PATH)
        
    if not CAFFEMODEL_PATH.exists():
        logger.info("Downloading caffemodel (~10MB)...")
        urllib.request.urlretrieve(CAFFEMODEL_URL, CAFFEMODEL_PATH)


def load_model():
    """Load the face detection model."""
    global face_net
    download_models()
    face_net = cv2.dnn.readNetFromCaffe(str(PROTOTXT_PATH), str(CAFFEMODEL_PATH))
    logger.info("Face detection model loaded")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model at startup."""
    logger.info("Loading OpenCV DNN face detector...")
    start = datetime.now()
    load_model()
    logger.info(f"Model loaded in {(datetime.now() - start).total_seconds():.2f}s")
    yield
    logger.info("Shutting down")


app = FastAPI(
    title="Face Count API Lite",
    description="Lightweight face counting API using OpenCV DNN",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def count_faces(image_bytes: bytes, confidence: float = CONFIDENCE_THRESHOLD) -> int:
    """
    Count faces in image using OpenCV DNN.
    
    Args:
        image_bytes: Raw image data
        confidence: Minimum confidence threshold (0-1)
    
    Returns:
        Number of faces detected
    """
    # Decode image
    nparr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if image is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Could not decode image"
        )
    
    h, w = image.shape[:2]
    
    # Create blob and run inference
    blob = cv2.dnn.blobFromImage(
        cv2.resize(image, (300, 300)),
        1.0,
        (300, 300),
        (104.0, 177.0, 123.0)
    )
    
    face_net.setInput(blob)
    detections = face_net.forward()
    
    # Count faces above threshold
    face_count = 0
    for i in range(detections.shape[2]):
        if detections[0, 0, i, 2] > confidence:
            face_count += 1
    
    return face_count


@app.get("/health")
async def health() -> dict[str, Any]:
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model": "opencv-dnn-resnet10-ssd",
        "model_loaded": face_net is not None,
        "timestamp": datetime.now().isoformat(),
    }


@app.post("/count-faces")
async def count_faces_endpoint(file: UploadFile = File(...)) -> dict[str, int]:
    """
    Count faces in uploaded image.
    
    Returns: {"face_count": N}
    """
    logger.info(f"Processing: {file.filename}, type: {file.content_type}")
    
    # Validate content type
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid file type: {file.content_type}. Allowed: JPEG, PNG, WebP"
        )
    
    # Read and validate size
    content = await file.read()
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File too large. Max: {MAX_FILE_SIZE // (1024*1024)}MB"
        )
    
    if len(content) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Empty file"
        )
    
    # Count faces
    start = datetime.now()
    face_count = count_faces(content)
    elapsed = (datetime.now() - start).total_seconds()
    
    logger.info(f"Detected {face_count} faces in {elapsed:.3f}s")
    
    return {"face_count": face_count}


# DO Functions handler
def main(event, context):
    """DigitalOcean Functions entry point."""
    import base64
    import json
    
    # Ensure model is loaded
    if face_net is None:
        load_model()
    
    # Handle health check
    path = event.get("http", {}).get("path", "/")
    if path == "/health" or event.get("health"):
        return {
            "statusCode": 200,
            "body": json.dumps({
                "status": "healthy",
                "model": "opencv-dnn-resnet10-ssd"
            })
        }
    
    # Get image from request
    body = event.get("body", "")
    is_base64 = event.get("isBase64Encoded", False)
    
    if not body:
        return {
            "statusCode": 400,
            "body": json.dumps({"error": "No image provided"})
        }
    
    try:
        # Decode base64 if needed
        if is_base64:
            image_bytes = base64.b64decode(body)
        else:
            image_bytes = body.encode() if isinstance(body, str) else body
        
        face_count = count_faces(image_bytes)
        
        return {
            "statusCode": 200,
            "body": json.dumps({"face_count": face_count})
        }
    except Exception as e:
        logger.error(f"Error: {e}")
        return {
            "statusCode": 500,
            "body": json.dumps({"error": str(e)})
        }
