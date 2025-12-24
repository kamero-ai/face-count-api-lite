# Face Count API Lite

Lightweight face counting API using OpenCV DNN (ResNet-10 SSD). Optimized for serverless deployment.

## Comparison with MTCNN version

| Feature | MTCNN (face-count-api) | OpenCV DNN (this) |
|---------|------------------------|-------------------|
| Speed | ~4 seconds | ~0.3-0.5 seconds |
| Memory | ~1GB+ | ~200MB |
| Accuracy | Higher (better for small faces) | Good (frontal faces) |
| Cold start | ~10 seconds | ~2 seconds |
| DO Functions | ❌ Too heavy | ✅ Works |

## Deployment Options

### Option 1: DO App Platform (Container)

```bash
# Build and test locally
docker build -t face-count-lite .
docker run -p 8000:8000 face-count-lite

# Test
curl http://localhost:8000/health
curl -X POST http://localhost:8000/count-faces -F "file=@image.jpg"
```

Deploy via GitHub connection to App Platform.

### Option 2: DO Functions (Serverless)

```bash
# Install doctl functions plugin
doctl serverless install

# Connect to namespace
doctl serverless connect

# Deploy
doctl serverless deploy .

# Get function URL
doctl serverless functions get face-count/count --url
```

**Test DO Function:**
```bash
# Health check
curl "https://faas-blr1-xxx.doserverless.co/api/v1/web/fn-xxx/face-count/count"

# Count faces (base64 image)
base64 -i image.jpg | curl -X POST \
  "https://faas-blr1-xxx.doserverless.co/api/v1/web/fn-xxx/face-count/count" \
  -H "Content-Type: text/plain" \
  -d @-
```

## API

### POST /count-faces (App Platform)
```bash
curl -X POST http://your-app/count-faces -F "file=@image.jpg"
# Response: {"face_count": 3}
```

### POST /face-count/count (DO Functions)
```bash
# Send base64 encoded image
cat image.jpg | base64 | curl -X POST \
  "https://your-function-url/face-count/count" \
  -H "Content-Type: text/plain" \
  -d @-
# Response: {"face_count": 3}
```

### GET /health
```bash
curl http://your-app/health
# Response: {"status": "healthy", "model": "opencv-dnn-resnet10-ssd"}
```

## Local Development

```bash
# Create venv
python -m venv venv
source venv/bin/activate

# Install deps
pip install -r requirements.txt

# Run
uvicorn app.main:app --reload

# Test
curl -X POST http://localhost:8000/count-faces -F "file=@test.jpg"
```

## Performance

- Cold start: ~2 seconds (model download + load)
- Warm request: ~0.3-0.5 seconds per image
- Memory: ~150-200MB
- Throughput: ~2-3 requests/second (single instance)

## Model

Uses OpenCV's pre-trained face detector:
- Architecture: ResNet-10 SSD
- Input: 300x300 RGB
- Model size: ~10MB
- Confidence threshold: 0.5 (configurable)
