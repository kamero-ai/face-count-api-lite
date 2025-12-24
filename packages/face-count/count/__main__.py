"""
DigitalOcean Functions handler for face counting.
"""

import base64
import json
import logging
import os
import urllib.request
from pathlib import Path

import cv2
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Model config
MODEL_DIR = Path("/tmp/models")
PROTOTXT_PATH = MODEL_DIR / "deploy.prototxt"
CAFFEMODEL_PATH = MODEL_DIR / "res10_300x300_ssd_iter_140000.caffemodel"
PROTOTXT_URL = "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"
CAFFEMODEL_URL = "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"

CONFIDENCE_THRESHOLD = 0.5
face_net = None


def download_models():
    """Download models to /tmp (persists across warm invocations)."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    
    if not PROTOTXT_PATH.exists():
        logger.info("Downloading prototxt...")
        urllib.request.urlretrieve(PROTOTXT_URL, PROTOTXT_PATH)
        
    if not CAFFEMODEL_PATH.exists():
        logger.info("Downloading caffemodel...")
        urllib.request.urlretrieve(CAFFEMODEL_URL, CAFFEMODEL_PATH)


def load_model():
    """Load face detection model."""
    global face_net
    if face_net is None:
        download_models()
        face_net = cv2.dnn.readNetFromCaffe(str(PROTOTXT_PATH), str(CAFFEMODEL_PATH))
        logger.info("Model loaded")
    return face_net


def count_faces(image_bytes: bytes, confidence: float = CONFIDENCE_THRESHOLD) -> int:
    """Count faces in image."""
    net = load_model()
    
    nparr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if image is None:
        raise ValueError("Could not decode image")
    
    blob = cv2.dnn.blobFromImage(
        cv2.resize(image, (300, 300)),
        1.0,
        (300, 300),
        (104.0, 177.0, 123.0)
    )
    
    net.setInput(blob)
    detections = net.forward()
    
    count = sum(1 for i in range(detections.shape[2]) 
                if detections[0, 0, i, 2] > confidence)
    
    return count


def main(event, context):
    """DO Functions entry point."""
    
    # Health check
    http_info = event.get("http", {})
    method = http_info.get("method", "GET")
    path = http_info.get("path", "/")
    
    if path == "/health" or method == "GET":
        load_model()  # Ensure model loads
        return {
            "statusCode": 200,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps({
                "status": "healthy",
                "model": "opencv-dnn-resnet10-ssd"
            })
        }
    
    # Handle POST with image
    body = event.get("body", "")
    is_base64 = event.get("isBase64Encoded", False)
    
    if not body:
        return {
            "statusCode": 400,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps({"error": "No image provided. Send base64 image in body."})
        }
    
    try:
        if is_base64:
            image_bytes = base64.b64decode(body)
        elif isinstance(body, str):
            # Try to decode as base64
            try:
                image_bytes = base64.b64decode(body)
            except:
                image_bytes = body.encode()
        else:
            image_bytes = body
        
        face_count = count_faces(image_bytes)
        
        return {
            "statusCode": 200,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps({"face_count": face_count})
        }
        
    except ValueError as e:
        return {
            "statusCode": 400,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps({"error": str(e)})
        }
    except Exception as e:
        logger.error(f"Error: {e}")
        return {
            "statusCode": 500,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps({"error": "Internal error processing image"})
        }
