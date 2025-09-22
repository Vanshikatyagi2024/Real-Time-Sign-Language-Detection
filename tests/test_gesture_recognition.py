"""
Tests for gesture recognition module
"""

import numpy as np
import pytest

from src.gesture_recognition import GestureRecognizer

class TestGestureRecognizer:
    """Test cases for GestureRecognizer class"""

    @pytest.mark.asyncio
    async def test_initialization(self):
        """Test gesture recognizer initialization"""
        recognizer = GestureRecognizer()
        await recognizer.initialize()
        
        assert recognizer.model is not None
        assert recognizer.gesture_classes is not None
        assert len(recognizer.gesture_classes) > 0

    @pytest.mark.asyncio
    async def test_recognize_gesture_with_valid_frame(self, gesture_recognizer, sample_frame):
        """Test gesture recognition with valid frame"""
        result = await gesture_recognizer.recognize_gesture(sample_frame)
        
        assert "gesture" in result
        assert "confidence" in result
        assert "landmarks" in result
        assert "timestamp" in result
        assert isinstance(result["confidence"], float)
        assert 0 <= result["confidence"] <= 1

    @pytest.mark.asyncio
    async def test_recognize_gesture_with_invalid_frame(self, gesture_recognizer):
        """Test gesture recognition with invalid frame"""
        invalid_frame = np.zeros((10, 10, 3), dtype=np.uint8)
        result = await gesture_recognizer.recognize_gesture(invalid_frame)
        
        assert "gesture" in result
        assert "confidence" in result

    def test_get_supported_gestures(self, gesture_recognizer):
        """Test getting supported gestures"""
        gestures = gesture_recognizer.get_supported_gestures()
        
        assert isinstance(gestures, list)
        assert len(gestures) > 0
        assert "Hello" in gestures
        assert "Thank You" in gestures

    def test_extract_features_empty_results(self, gesture_recognizer, sample_frame):
        """Test feature extraction with empty MediaPipe results"""
        features = gesture_recognizer._extract_features(None, None, sample_frame.shape)
        
        assert isinstance(features, np.ndarray)
        assert features.shape == (63,)  # 21 landmarks * 3 coordinates
        assert np.allclose(features, 0)  # Should be all zeros

    def test_predict_gesture_with_features(self, gesture_recognizer):
        """Test gesture prediction with sample features"""
        features = np.random.random(63)
        gesture, confidence = gesture_recognizer._predict_gesture(features)
        
        assert isinstance(gesture, str)
        assert isinstance(confidence, float)
        assert 0 <= confidence <= 1

    def test_generate_gesture_features(self, gesture_recognizer):
        """Test synthetic gesture feature generation"""
        features = gesture_recognizer._generate_gesture_features("Hello")
        
        assert isinstance(features, np.ndarray)
        assert features.shape == (63,)
        assert np.all(features >= 0)
        assert np.all(features <= 1)

    def test_draw_landmarks(self, gesture_recognizer, sample_frame, mock_hand_landmarks):
        """Test landmark drawing functionality"""
        landmarks = [{"type": "hand", "points": mock_hand_landmarks}]
        annotated_frame = gesture_recognizer.draw_landmarks(sample_frame, landmarks)
        
        assert isinstance(annotated_frame, np.ndarray)
        assert annotated_frame.shape == sample_frame.shape

    @pytest.mark.asyncio
    async def test_model_training_data_generation(self, gesture_recognizer):
        """Test training data generation"""
        X, y = gesture_recognizer._generate_training_data()
        
        assert isinstance(X, np.ndarray)
        assert isinstance(y, np.ndarray)
        assert X.shape[0] == y.shape[0]
        assert X.shape[1] == 63  # Feature size
        
        # Check that all gesture classes are represented
        unique_gestures = set(y)
        expected_gestures = set(gesture_recognizer.gesture_classes)
        assert unique_gestures == expected_gestures

    def test_landmarks_dict_conversion(self, gesture_recognizer, mock_hand_landmarks):
        """Test conversion of landmarks to dictionary format"""
        # Create mock MediaPipe results
        class MockHandLandmarks:
            def __init__(self, landmarks):
                self.landmark = landmarks
        
        class MockHandResults:
            def __init__(self, landmarks):
                self.multi_hand_landmarks = [MockHandLandmarks(landmarks)] if landmarks else None
        
        class MockPoseResults:
            def __init__(self):
                self.pose_landmarks = None
        
        # Create mock landmarks with x, y, z attributes
        class MockLandmark:
            def __init__(self, x, y, z):
                self.x = x
                self.y = y
                self.z = z
        
        mock_landmarks = [MockLandmark(p["x"], p["y"], p["z"]) for p in mock_hand_landmarks]
        hand_results = MockHandResults(mock_landmarks)
        pose_results = MockPoseResults()
        
        landmarks_dict = gesture_recognizer._get_landmarks_dict(hand_results, pose_results)
        
        assert isinstance(landmarks_dict, list)
        if landmarks_dict:
            assert landmarks_dict[0]["type"] == "hand"
            assert "points" in landmarks_dict[0]
            assert len(landmarks_dict[0]["points"]) == len(mock_hand_landmarks)