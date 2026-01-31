import numpy as np
from app.services.resources.inference import FaceAnalysis
from numpy.linalg import norm
from fastapi import UploadFile
from PIL import Image
import io

def image_to_embedding(image_path: str, model: FaceAnalysis) -> np.ndarray:
    """
    Takes an image path and returns a 512-d face embedding.
    Raises ValueError if no face is found.
    """
    embedding = model.process_image(image_path)
    if embedding is None:
        raise ValueError("No face detected in image")
    return embedding

async def get_face_encoding_from_upload(file: UploadFile, model: FaceAnalysis):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents))
    
    try:
        return image_to_embedding(image, model)

    except ValueError:
        return None

def compare_faces(
    emb1: str,
    emb2: str,
    threshold: float = 0.95
):
    """
    Compares two images and returns:
    - similarity score (cosine similarity)
    - True/False if same person
    """
    # Cosine similarity
    similarity = float(np.dot(emb1, emb2) / (norm(emb1) * norm(emb2)))

    is_same = similarity >= threshold

    return similarity, is_same


if __name__ == "__main__":
    # Initialize model for testing
    face_model = FaceAnalysis()
    
    img1 = "abdullah.jpg"
    img2 = "ahmed.png"

    try:
        em1 = image_to_embedding(img1, face_model)
        em2 = image_to_embedding(img2, face_model)
        print("Embedding 1 shape:", em1.shape)
        print(compare_faces(em1, em2))
    except Exception as e:
        print(f"Error: {e}")