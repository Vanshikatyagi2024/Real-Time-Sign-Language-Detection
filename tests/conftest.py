"""
Pytest configuration and fixtures for Sign Language Understanding System tests
"""

import asyncio
import os
import sys
from typing import Generator

import pytest
import numpy as np
from fastapi.testclient import TestClient

# Add src directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from main import app
from src.gesture_recognition import GestureRecognizer
from src.text_to_speech import TextToSpeechService
from src.websocket_manager import WebSocketManager

@pytest.fixture
def client() -> Generator[TestClient, None, None]:
    """Create a test client for the FastAPI app"""
    with TestClient(app) as test_client:
        yield test_client

@pytest.fixture
async def gesture_recognizer() -> GestureRecognizer:
    """Create a gesture recognizer instance for testing"""
    recognizer = GestureRecognizer()
    await recognizer.initialize()
    return recognizer

@pytest.fixture
def tts_service() -> TextToSpeechService:
    """Create a TTS service instance for testing"""
    return TextToSpeechService(use_offline=True)

@pytest.fixture
def websocket_manager() -> WebSocketManager:
    """Create a WebSocket manager instance for testing"""
    return WebSocketManager()

@pytest.fixture
def sample_frame() -> np.ndarray:
    """Create a sample video frame for testing"""
    return np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

@pytest.fixture
def mock_hand_landmarks():
    """Create mock hand landmarks for testing"""
    landmarks = []
    for i in range(21):  # 21 hand landmarks
        landmarks.append({
            "x": np.random.random(),
            "y": np.random.random(),
            "z": np.random.random()
        })
    return landmarks

@pytest.fixture(scope="session")
def event_loop():
    """Create an instance of the default event loop for the test session."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()

@pytest.fixture
def temp_audio_dir(tmp_path):
    """Create temporary directory for audio files"""
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    return str(audio_dir)

@pytest.fixture
def mock_gesture_data():
    """Create mock gesture data for testing"""
    return {
        "gesture": "Hello",
        "confidence": 0.95,
        "landmarks": [],
        "timestamp": 1234567890.0
    }