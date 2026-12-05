import os
import cv2
from scenedetect import SceneManager, open_video, ContentDetector

def process_video(video_path, frames_dir, max_scene_seconds=4.0):
    print(f"Detecting scenes in {video_path}...")
    
    # 1. Detect natural camera cuts with downscaling for speed
    video = open_video(video_path)
    scene_manager = SceneManager()
    
    # Enforce aggressive downscaling (factor of 4) for the detection math.
    # This speeds up processing exponentially while keeping cut accuracy intact.
    scene_manager.downscale = 4
    scene_manager.add_detector(ContentDetector())
    
    scene_manager.detect_scenes(video)
    scene_list = scene_manager.get_scene_list()
    
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # If no natural cuts are found, treat the whole video as one scene
    if not scene_list:
        scene_list = [(0, total_frames)]
    else:
        # Convert FrameTimecode objects to raw frame numbers
        scene_list = [(s.get_frames(), e.get_frames()) for s, e in scene_list]
        
    # 2. Apply the 4-second maximum length constraint
    max_frames = int(max_scene_seconds * fps)
    constrained_scenes = []
    
    for start, end in scene_list:
        duration = end - start
        if duration > max_frames:
            # Split long scenes into sub-scenes
            current = start
            while current < end:
                next_cut = min(current + max_frames, end)
                constrained_scenes.append((current, next_cut))
                current = next_cut
        else:
            constrained_scenes.append((start, end))
            
    # 3. Extract the middle frame for each constrained scene
    print(f"Extraction starting: {len(constrained_scenes)} constrained scenes found.")
    extracted_data = []
    
    for i, (start, end) in enumerate(constrained_scenes):
        mid_frame = start + ((end - start) // 2)
        
        cap.set(cv2.CAP_PROP_POS_FRAMES, mid_frame)
        ret, frame = cap.read()
        
        if ret:
            frame_filename = f"scene_{i:03d}.jpg"
            frame_path = os.path.join(frames_dir, frame_filename)
            # This extracts at full resolution because we're using cv2 directly from the original video!
            cv2.imwrite(frame_path, frame)
            
            # Record the start and end in seconds for the database
            extracted_data.append({
                "scene_id": i,
                "start_sec": start / fps,
                "end_sec": end / fps,
                "image_path": frame_path
            })
            
    cap.release()
    print("Extraction complete!")
    return extracted_data

# Quick local test block
if __name__ == "__main__":
    # Replace with the exact name of the file in your uploads folder
    test_video = "uploads/10 sec.mp4" 
    frames_directory = "frames"
    
    if os.path.exists(test_video):
        results = process_video(test_video, frames_directory)
        if not results:
            print("Video processed, but no scenes were extracted.")
        else:
            for res in results:
                print(f"Saved {res['image_path']} covering {res['start_sec']:.1f}s to {res['end_sec']:.1f}s")
    else:
        print(f"Error: Could not find {test_video}. Check the file name and path.")