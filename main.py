import os
import tempfile
import httpx
import numpy as np
import cv2
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from ultralytics import YOLO
import supervision as sv

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = YOLO("yolov8n.pt")
tracker = sv.ByteTrack()

TARGET_POINTS = np.array([[0, 0], [40, 0], [40, 20], [0, 20]], dtype=np.float32)

class VideoRequest(BaseModel):
    url: str
    source_points: list[list[float]] 

class ViewTransformer:
    def __init__(self, source: np.ndarray, target: np.ndarray):
        self.m = cv2.getPerspectiveTransform(source, target)

    def transform(self, points: np.ndarray) -> np.ndarray:
        if len(points) == 0:
            return points
        reshaped_points = points.reshape(-1, 1, 2).astype(np.float32)
        transformed_points = cv2.perspectiveTransform(reshaped_points, self.m)
        return transformed_points.reshape(-1, 2)

async def download_video(url: str, dest_path: str):
    async with httpx.AsyncClient(timeout=120.0) as client:
        response = await client.get(url)
        if response.status_code != 200:
            raise HTTPException(status_code=400, detail="Fallo en la descarga del video")
        with open(dest_path, "wb") as f:
            f.write(response.content)

@app.post("/analyze")
async def analyze_video(request: VideoRequest, background_tasks: BackgroundTasks):
    source_pts = np.array(request.source_points, dtype=np.float32)
    if source_pts.shape != (4, 2):
        raise HTTPException(status_code=400, detail="Matriz inválida. Se requieren 4 puntos (x, y)")

    view_transformer = ViewTransformer(source_pts, TARGET_POINTS)
    
    fd, temp_path = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)

    await download_video(request.url, temp_path)

    results = []
    try:
        frame_generator = sv.get_video_frames_generator(temp_path)
        
        for frame_idx, frame in enumerate(frame_generator):
            result = model(frame)[0]
            detections = sv.Detections.from_ultralytics(result)
            
            # Filtrar solo clase 0 (Personas)
            detections = detections[detections.class_id == 0]
            detections = tracker.update_with_detections(detections)
            
            if len(detections) > 0:
                points = detections.get_anchors_coordinates(anchor=sv.Position.BOTTOM_CENTER)
                coords_2d = view_transformer.transform(points)
                
                frame_data = {
                    "frame": frame_idx,
                    "players": []
                }
                
                for i in range(len(detections)):
                    tracker_id = int(detections.tracker_id[i]) if detections.tracker_id[i] is not None else -1
                    x, y = coords_2d[i].tolist()
                    
                    frame_data["players"].append({
                        "id": tracker_id,
                        "x": round(x, 2),
                        "y": round(y, 2)
                    })
                    
                results.append(frame_data)
    finally:
        background_tasks.add_task(os.remove, temp_path)

    return {"status": "completed", "data": results}