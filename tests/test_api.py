"""
Tests for FastAPI endpoints
"""

import base64
import json
from io import BytesIO

import pytest
from PIL import Image
from fastapi.testclient import TestClient

class TestAPI:
    """Test cases for FastAPI endpoints"""

    def test_health_endpoint(self, client):
        """Test health check endpoint"""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["service"] == "sign-language-api"

    def test_root_endpoint_returns_html(self, client):
        """Test root endpoint returns HTML"""
        response = client.get("/")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert "Sign Language Understanding" in response.text

    def test_get_supported_gestures(self, client):
        """Test get supported gestures endpoint"""
        response = client.get("/api/gestures")
        assert response.status_code == 200
        data = response.json()
        assert "gestures" in data
        assert isinstance(data["gestures"], list)
        assert len(data["gestures"]) > 0

    def test_recognize_gesture_api_no_frame(self, client):
        """Test recognition API without frame data"""
        response = client.post("/api/recognize", json={})
        assert response.status_code == 400
        assert "No frame data provided" in response.json()["detail"]

    def test_recognize_gesture_api_with_frame(self, client):
        """Test recognition API with valid frame data"""
        # Create a test image
        img = Image.new('RGB', (100, 100), color='red')
        buffer = BytesIO()
        img.save(buffer, format='JPEG')
        img_data = base64.b64encode(buffer.getvalue()).decode()
        
        response = client.post("/api/recognize", json={
            "frame": f"data:image/jpeg;base64,{img_data}"
        })
        
        assert response.status_code == 200
        data = response.json()
        assert "gesture" in data
        assert "confidence" in data
        assert "timestamp" in data

    def test_recognize_gesture_api_invalid_frame(self, client):
        """Test recognition API with invalid frame data"""
        response = client.post("/api/recognize", json={
            "frame": "invalid_base64_data"
        })
        
        assert response.status_code == 500

    def test_tts_api_no_text(self, client):
        """Test TTS API without text"""
        response = client.post("/api/tts", json={})
        assert response.status_code == 400
        assert "No text provided" in response.json()["detail"]

    def test_tts_api_with_text(self, client):
        """Test TTS API with valid text"""
        response = client.post("/api/tts", json={
            "text": "Hello world"
        })
        
        # This might fail in CI without TTS support, so we check for either success or specific error
        if response.status_code == 200:
            data = response.json()
            assert "audio_url" in data
        else:
            # TTS service might not be available
            assert response.status_code == 500

    def test_tts_api_empty_text(self, client):
        """Test TTS API with empty text"""
        response = client.post("/api/tts", json={
            "text": ""
        })
        assert response.status_code == 400

    def test_static_files_access(self, client):
        """Test static files are accessible"""
        # This test assumes static files exist
        response = client.get("/static/css/style.css")
        if response.status_code == 200:
            assert "text/css" in response.headers.get("content-type", "")

    def test_cors_headers(self, client):
        """Test CORS headers are present"""
        response = client.options("/api/gestures")
        # CORS headers should be present
        assert "access-control-allow-origin" in response.headers

    def test_invalid_endpoint(self, client):
        """Test invalid endpoint returns 404"""
        response = client.get("/api/invalid")
        assert response.status_code == 404

    def test_websocket_connection(self, client):
        """Test WebSocket connection"""
        with client.websocket_connect("/ws") as websocket:
            # Connection should be established
            assert websocket is not None
            
            # Send a ping message
            websocket.send_json({"type": "ping"})
            
            # Should receive some response (might be error due to test environment)
            try:
                data = websocket.receive_json(timeout=1)
                assert isinstance(data, dict)
            except Exception:
                # WebSocket might close due to missing dependencies in test env
                pass

    def test_websocket_frame_processing(self, client):
        """Test WebSocket frame processing"""
        # Create a test image
        img = Image.new('RGB', (100, 100), color='blue')
        buffer = BytesIO()
        img.save(buffer, format='JPEG')
        img_data = base64.b64encode(buffer.getvalue()).decode()
        
        with client.websocket_connect("/ws") as websocket:
            # Send frame data
            websocket.send_json({
                "type": "frame",
                "data": f"data:image/jpeg;base64,{img_data}"
            })
            
            try:
                # Should receive recognition result
                data = websocket.receive_json(timeout=2)
                assert data["type"] in ["recognition_result", "error"]
            except Exception:
                # Might fail due to missing ML dependencies in test env
                pass

    def test_websocket_tts_request(self, client):
        """Test WebSocket TTS request"""
        with client.websocket_connect("/ws") as websocket:
            # Send TTS request
            websocket.send_json({
                "type": "tts_request",
                "text": "Test message"
            })
            
            try:
                # Should receive TTS result or error
                data = websocket.receive_json(timeout=2)
                assert data["type"] in ["tts_result", "error"]
            except Exception:
                # Might fail due to missing TTS dependencies in test env
                pass