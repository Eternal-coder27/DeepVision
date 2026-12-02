import os
import uuid
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModel
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct

def embed_and_upsert():
    # 1. Connect to Qdrant
    client = QdrantClient(url="http://localhost:6333")
    collection_name = "vidseek_frames"

    # 2. Load SigLIP Model
    # Using the standard base model for fast local processing
    model_id = "google/siglip-base-patch16-224"
    print(f"Downloading and loading {model_id} (this may take a minute the first time)...")
    
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id)
    model.eval() # Set to evaluation mode

    frames_dir = "frames"
    points = []

    print("Vectorizing frames...")
    # 3. Loop through saved images
    for filename in os.listdir(frames_dir):
        if filename.endswith(".jpg"):
            filepath = os.path.join(frames_dir, filename)
            image = Image.open(filepath).convert("RGB")
            
            # Pass image through SigLIP
           # Pass image through SigLIP
           # Pass image strictly through SigLIP's vision tower
            with torch.no_grad():
                inputs = processor(images=image, return_tensors="pt")
                
                # Call ONLY the vision model, bypassing the text requirements
                outputs = model.vision_model(**inputs)
                
                # Extract the raw mathematical tensor
                image_features = outputs.pooler_output
                
                # Normalize the vector (required for cosine similarity)
                image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
                vector = image_features[0].tolist()
            
            # 4. Format for Qdrant
            point_id = str(uuid.uuid4())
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
    else:
        print("\nNo frames found in the 'frames' directory.")

if __name__ == "__main__":
    embed_and_upsert()