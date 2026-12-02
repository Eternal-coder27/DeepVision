import os
import shutil
from fastapi import FastAPI, File, UploadFile

app = FastAPI(title="DeepVision")

UPLOAD_DIR = "uploads"
FRAMES_DIR = "frames"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(FRAMES_DIR, exist_ok=True)

@app.post("/upload")
async def upload_video(file: UploadFile = File(...)):
    # Save the uploaded file locally
    file_location = os.path.join(UPLOAD_DIR, file.filename)
    
    with open(file_location, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    return {
        "status": "success", 
        "message": f"Saved {file.filename}",
        "file_path": file_location
    }