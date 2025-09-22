"""
WebSocket Manager
Handles WebSocket connections and real-time communication
"""

import json
import logging
from typing import List

from fastapi import WebSocket

logger = logging.getLogger(__name__)

class WebSocketManager:
    """Manages WebSocket connections for real-time communication"""
    
    def __init__(self):
        self.active_connections: List[WebSocket] = []
    
    async def connect(self, websocket: WebSocket):
        """Accept a new WebSocket connection"""
        await websocket.accept()
        self.active_connections.append(websocket)
        logger.info(f"New WebSocket connection. Total connections: {len(self.active_connections)}")
    
    def disconnect(self, websocket: WebSocket):
        """Remove a WebSocket connection"""
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
            logger.info(f"WebSocket disconnected. Total connections: {len(self.active_connections)}")
    
    async def send_personal_message(self, message: str, websocket: WebSocket):
        """Send a message to a specific WebSocket connection"""
        try:
            await websocket.send_text(message)
        except Exception as e:
            logger.error(f"Error sending message to WebSocket: {e}")
            self.disconnect(websocket)
    
    async def broadcast(self, message: str):
        """Broadcast a message to all connected WebSocket clients"""
        disconnected_connections = []
        
        for connection in self.active_connections:
            try:
                await connection.send_text(message)
            except Exception as e:
                logger.error(f"Error broadcasting to WebSocket: {e}")
                disconnected_connections.append(connection)
        
        # Remove disconnected connections
        for connection in disconnected_connections:
            self.disconnect(connection)
    
    async def send_recognition_update(self, gesture: str, confidence: float, landmarks: list):
        """Send gesture recognition update to all clients"""
        message = {
            "type": "recognition_update",
            "data": {
                "gesture": gesture,
                "confidence": confidence,
                "landmarks": landmarks,
                "timestamp": self._get_timestamp()
            }
        }
        
        await self.broadcast(json.dumps(message))
    
    async def send_error_message(self, error: str, websocket: WebSocket = None):
        """Send error message to client(s)"""
        message = {
            "type": "error",
            "data": {
                "message": error,
                "timestamp": self._get_timestamp()
            }
        }
        
        if websocket:
            await self.send_personal_message(json.dumps(message), websocket)
        else:
            await self.broadcast(json.dumps(message))
    
    async def send_system_message(self, message: str):
        """Send system message to all clients"""
        system_message = {
            "type": "system",
            "data": {
                "message": message,
                "timestamp": self._get_timestamp()
            }
        }
        
        await self.broadcast(json.dumps(system_message))
    
    def _get_timestamp(self) -> float:
        """Get current timestamp"""
        import time
        return time.time()
    
    def get_connection_count(self) -> int:
        """Get number of active connections"""
        return len(self.active_connections)
    
    async def ping_all_connections(self):
        """Send ping to all connections to check if they're alive"""
        ping_message = {
            "type": "ping",
            "data": {
                "timestamp": self._get_timestamp()
            }
        }
        
        await self.broadcast(json.dumps(ping_message))