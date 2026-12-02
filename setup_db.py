from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

def setup_qdrant():
    # Connect to the local Qdrant instance running in Docker
    client = QdrantClient(url="http://localhost:6333")
    
    collection_name = "vidseek_frames"
    
    # Check if collection already exists
    if client.collection_exists(collection_name=collection_name):
        print(f"Collection '{collection_name}' already exists.")
        return

    # Create the collection
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=768, distance=Distance.COSINE),
    )
    print(f"Success! Collection '{collection_name}' created.")

if __name__ == "__main__":
    setup_qdrant()