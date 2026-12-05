import os
import uuid
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModel
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct

def embed_and_upsert(batch_size=16):
    # 1. Connect to Qdrant
    client = QdrantClient(url="http://localhost:6333")
    collection_name = "vidseek_frames"

    # 2. Load SigLIP Model
    model_id = "google/siglip-base-patch16-224"
    print(f"Downloading and loading {model_id}...")
    
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id)
    model.eval()

    frames_dir = "frames"
    points = []

    # Gather all jpg files
    filenames = [f for f in os.listdir(frames_dir) if f.endswith(".jpg")]
    if not filenames:
        print("\nNo frames found in the 'frames' directory.")
        return

    print(f"Vectorizing {len(filenames)} frames in batches of {batch_size}...")
    
    # 3. Process images in batches
    for i in range(0, len(filenames), batch_size):
        batch_filenames = filenames[i:i + batch_size]
        images = []
        filepaths = []
        
        for filename in batch_filenames:
            filepath = os.path.join(frames_dir, filename)
            filepaths.append(filepath)
            images.append(Image.open(filepath).convert("RGB"))
        
        # Pass the entire batch strictly through SigLIP's vision tower
        with torch.no_grad():
            inputs = processor(images=images, return_tensors="pt")
            
            # Call ONLY the vision model, bypassing the text requirements
            outputs = model.vision_model(**inputs)
            
            # Extract the raw mathematical tensors for the batch
            image_features = outputs.pooler_output
            
            # Normalize the vectors (required for cosine similarity)
            image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
            vectors = image_features.tolist()
        
        # 4. Format for Qdrant
        for j, vector in enumerate(vectors):
            point_id = str(uuid.uuid4())
            filename = batch_filenames[j]
            filepath = filepaths[j]
            
            points.append(
                PointStruct(
                    id=point_id,
                    vector=vector,
                    payload={
                        "video_id": "test_video",
                        "scene_id": filename,
                        "image_path": filepath
                    }
                )
            )
            print(f"Successfully vectorized {filename}")

    # 5. Send to Database
    if points:
        client.upsert(collection_name=collection_name, points=points)
        print(f"\nSuccess! Upserted {len(points)} vectors to Qdrant.")

if __name__ == "__main__":
    embed_and_upsert()