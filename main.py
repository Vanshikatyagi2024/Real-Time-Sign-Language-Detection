
"""
Real-Time Sign Language Understanding System
FastAPI Backend with WebSocket support for real-time gesture recognition
"""

import asyncio
import base64
import json
import logging
import os
from io import BytesIO
from typing import Dict, List, Optional

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from src.gesture_recognition_simple import GestureRecognizer
from src.text_to_speech import TextToSpeechService
from src.websocket_manager import WebSocketManager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Sign Language Understanding System",
    description="Real-time sign language gesture recognition with TTS",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# Initialize services
gesture_recognizer = GestureRecognizer()
tts_service = TextToSpeechService()
websocket_manager = WebSocketManager()

@app.on_event("startup")
async def startup_event():
    """Initialize services on startup"""
    logger.info("Starting Sign Language Understanding System...")
    try:
        await gesture_recognizer.initialize()
        logger.info("Gesture recognizer initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize gesture recognizer: {e}")

@app.get("/", response_class=HTMLResponse)
async def read_index():
    """Serve the main web interface"""
    try:
        with open("templates/index.html", "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Frontend not found")

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "service": "sign-language-api"}

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time gesture recognition"""
    await websocket_manager.connect(websocket)
    client_id = id(websocket)
    logger.info(f"Client {client_id} connected")
    
    try:
        while True:
            # Receive frame data from client
            data = await websocket.receive_text()
            message = json.loads(data)
            
            if message["type"] == "frame":
                # Process the video frame
                frame_data = message["data"]
                
                # Decode base64 image
                try:
                    # Remove data URL prefix if present
                    if "," in frame_data:
                        frame_data = frame_data.split(",")[1]
                    
                    # Decode base64 to image
                    image_bytes = base64.b64decode(frame_data)
                    image = Image.open(BytesIO(image_bytes))
                    frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
                    
                    # Recognize gesture
                    result = await gesture_recognizer.recognize_gesture(frame)
                    
                    # Send result back to client
                    response = {
                        "type": "recognition_result",
                        "gesture": result["gesture"],
                        "confidence": result["confidence"],
                        "landmarks": result.get("landmarks", []),
                        "timestamp": result["timestamp"]
                    }
                    
                    await websocket_manager.send_personal_message(
                        json.dumps(response), websocket
                    )
                    
                except Exception as e:
                    logger.error(f"Error processing frame: {e}")
                    error_response = {
                        "type": "error",
                        "message": f"Failed to process frame: {str(e)}"
                    }
                    await websocket_manager.send_personal_message(
                        json.dumps(error_response), websocket
                    )
            
            elif message["type"] == "tts_request":
                # Handle text-to-speech request
                text = message.get("text", "")
                if text:
                    try:
                        audio_path = await tts_service.text_to_speech(text)
                        response = {
                            "type": "tts_result",
                            "audio_url": f"/static/audio/{os.path.basename(audio_path)}"
                        }
                        await websocket_manager.send_personal_message(
                            json.dumps(response), websocket
                        )
                    except Exception as e:
                        logger.error(f"TTS error: {e}")
                        error_response = {
                            "type": "error",
                            "message": f"TTS failed: {str(e)}"
                        }
                        await websocket_manager.send_personal_message(
                            json.dumps(error_response), websocket
                        )
    
    except WebSocketDisconnect:
        websocket_manager.disconnect(websocket)
        logger.info(f"Client {client_id} disconnected")
    except Exception as e:
        logger.error(f"WebSocket error for client {client_id}: {e}")
        websocket_manager.disconnect(websocket)

@app.post("/api/recognize")
async def recognize_gesture_api(request: dict):
    """REST API endpoint for gesture recognition"""
    try:
        frame_data = request.get("frame")
        if not frame_data:
            raise HTTPException(status_code=400, detail="No frame data provided")
        
        # Decode base64 image
        if "," in frame_data:
            frame_data = frame_data.split(",")[1]
        
        image_bytes = base64.b64decode(frame_data)
        image = Image.open(BytesIO(image_bytes))
        frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        # Recognize gesture
        result = await gesture_recognizer.recognize_gesture(frame)
        
        return JSONResponse(content=result)
    
    except Exception as e:
        logger.error(f"API recognition error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/tts")
async def text_to_speech_api(request: dict):
    """REST API endpoint for text-to-speech"""
    try:
        text = request.get("text")
        if not text:
            raise HTTPException(status_code=400, detail="No text provided")
        
        audio_path = await tts_service.text_to_speech(text)
        
        return JSONResponse(content={
            "audio_url": f"/static/audio/{os.path.basename(audio_path)}"
        })
    
    except Exception as e:
        logger.error(f"TTS API error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/gestures")
async def get_supported_gestures():
    """Get list of supported gestures"""
    return JSONResponse(content={
        "gestures": gesture_recognizer.get_supported_gestures()
    })

if __name__ == "__main__":
    # Create necessary directories
    os.makedirs("static/audio", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )