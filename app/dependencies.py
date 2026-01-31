from app.services.resources.inference import FaceAnalysis

# Load model ONCE (very important for performance)
face_model = FaceAnalysis()
