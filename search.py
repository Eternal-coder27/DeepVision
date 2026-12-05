import re
import torch
from transformers import AutoTokenizer, AutoModel
from qdrant_client import QdrantClient

def search_video(query_text, score_threshold=0.06):
    # 1. Connect to Qdrant
    client = QdrantClient(url="http://localhost:6333")
    collection_name = "vidseek_frames"

    # 2. Load SigLIP Text Model
    model_id = "google/siglip-base-patch16-224"
    print(f"Loading SigLIP text model for query: '{query_text}'...")
    
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id)
    model.eval()

    # 3. Vectorize the text query
    print("Converting text to vector...")
    with torch.no_grad():
        inputs = tokenizer(query_text, padding="max_length", truncation=True, return_tensors="pt")
        outputs = model.text_model(**inputs)
        text_features = outputs.pooler_output
        
        text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)
        query_vector = text_features[0].tolist()

    # 4. Search Qdrant (Retrieve a larger pool for diversity grouping)
    print("Searching database for Top 20 candidates...")
    search_response = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        limit=20 
    )

    if not search_response.points:
        print("No frames exist in the database.")
        return

    # 5. NEW: Early Candidate Rejection
    best_score = search_response.points[0].score
    if best_score < score_threshold:
        print(f"No match found. (Highest confidence {best_score:.4f} is below the {score_threshold} threshold).")
        return

    # 6. NEW: Temporal Diversity Grouping
    selected_candidates = []
    
    for hit in search_response.points:
        score = hit.score
        image_path = hit.payload.get("image_path")
        scene_filename = hit.payload.get("scene_id")
        
        # Extract the scene integer (e.g., "scene_001.jpg" -> 1)
        match = re.search(r'scene_(\d+)', scene_filename)
        if not match:
            continue
        scene_num = int(match.group(1))

        # Check if this scene is too close to an already selected candidate (+/- 1 scene)
        is_too_close = False
        for selected in selected_candidates:
            if abs(scene_num - selected["scene_num"]) <= 1:
                is_too_close = True
                break
        
        # If it represents a distinct moment, add it to our final list
        if not is_too_close:
            selected_candidates.append({
                "score": score,
                "image_path": image_path,
                "scene_num": scene_num
            })
        
        # Stop once we have our Top 2 distinct moments to send to Qwen
        if len(selected_candidates) == 2:
            break

    # 7. Display Results
    print("\n--- Top Distinct Matches ---")
    for i, candidate in enumerate(selected_candidates):
        print(f"Match #{i+1}: {candidate['image_path']} (Confidence Score: {candidate['score']:.4f})")

if __name__ == "__main__":
    # You can test the rejection feature by typing something completely irrelevant like "spaceship"
    test_query = "A person with white shirt in front of the camera" 
    search_video(test_query)