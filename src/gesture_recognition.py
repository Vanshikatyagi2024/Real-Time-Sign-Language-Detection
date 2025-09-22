"""
Gesture Recognition Module
Uses MediaPipe for hand detection and TensorFlow for gesture classification
"""

import asyncio
import logging
import os
import pickle
import time
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

logger = logging.getLogger(__name__)

class GestureRecognizer:
    """Real-time gesture recognition using MediaPipe and ML model"""
    
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.mp_pose = mp.solutions.pose
        self.mp_draw = mp.solutions.drawing_utils
        
        # Initialize MediaPipe
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        
        # Gesture recognition model
        self.model = None
        self.model_path = "models/gesture_model.pkl"
        self.label_encoder_path = "models/label_encoder.pkl"
        
        # Gesture classes - Common ASL signs
        self.gesture_classes = [
            "Hello", "Thank You", "Please", "Sorry", "Help",
            "Yes", "No", "Good", "Bad", "More",
            "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
            "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T",
            "U", "V", "W", "X", "Y", "Z", "None"
        ]
        
        # Feature extraction parameters
        self.sequence_length = 10
        self.gesture_sequence = []
        self.last_prediction = None
        self.prediction_confidence = 0.0
    
    async def initialize(self):
        """Initialize the gesture recognition model"""
        try:
            await self._load_or_create_model()
            logger.info("Gesture recognizer initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize gesture recognizer: {e}")
            raise
    
    async def _load_or_create_model(self):
        """Load existing model or create a new one"""
        if os.path.exists(self.model_path) and os.path.exists(self.label_encoder_path):
            # Load existing model
            with open(self.model_path, 'rb') as f:
                self.model = pickle.load(f)
            
            with open(self.label_encoder_path, 'rb') as f:
                self.label_encoder = pickle.load(f)
            
            logger.info("Loaded existing gesture recognition model")
        else:
            # Create and train a new model
            await self._create_and_train_model()
    
    async def _create_and_train_model(self):
        """Create and train a new gesture recognition model"""
        logger.info("Creating new gesture recognition model...")
        
        # Generate synthetic training data
        X, y = self._generate_training_data()
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train Random Forest model
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
        
        self.model.fit(X_train, y_train)
        
        # Evaluate model
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        logger.info(f"Model accuracy: {accuracy:.2f}")
        
        # Create label encoder
        from sklearn.preprocessing import LabelEncoder
        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(self.gesture_classes)
        
        # Save model
        os.makedirs("models", exist_ok=True)
        with open(self.model_path, 'wb') as f:
            pickle.dump(self.model, f)
        
        with open(self.label_encoder_path, 'wb') as f:
            pickle.dump(self.label_encoder, f)
        
        logger.info("Model trained and saved successfully")
    
    def _generate_training_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """Generate synthetic training data for gesture recognition"""
        logger.info("Generating synthetic training data...")
        
        # Number of samples per gesture
        samples_per_gesture = 100
        feature_size = 63  # 21 hand landmarks * 3 coordinates
        
        X = []
        y = []
        
        for gesture_idx, gesture in enumerate(self.gesture_classes):
            for _ in range(samples_per_gesture):
                # Generate synthetic hand landmarks
                if gesture == "None":
                    # No hand detected - all zeros
                    features = np.zeros(feature_size)
                else:
                    # Generate random hand landmarks with some structure
                    features = self._generate_gesture_features(gesture)
                
                X.append(features)
                y.append(gesture)
        
        X = np.array(X)
        y = np.array(y)
        
        logger.info(f"Generated {len(X)} training samples for {len(self.gesture_classes)} gestures")
        return X, y
    
    def _generate_gesture_features(self, gesture: str) -> np.ndarray:
        """Generate synthetic features for a specific gesture"""
        # This is a simplified approach - in reality, you'd collect real gesture data
        features = np.random.normal(0.5, 0.2, 63)  # 21 landmarks * 3 coordinates
        
        # Add some gesture-specific patterns
        if gesture == "Hello":
            # Wave motion - higher y-coordinates for fingertips
            features[1::3] += 0.2  # y-coordinates
        elif gesture == "Yes":
            # Thumbs up - thumb tip higher
            features[1] += 0.3  # thumb tip y
        elif gesture == "No":
            # Index finger extended
            features[8*3:9*3] += 0.2  # index finger tip
        
        # Normalize to [0, 1]
        features = np.clip(features, 0, 1)
        return features
    
    async def recognize_gesture(self, frame: np.ndarray) -> Dict:
        """Recognize gesture from video frame"""
        try:
            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process frame with MediaPipe
            hand_results = self.hands.process(rgb_frame)
            pose_results = self.pose.process(rgb_frame)
            
            # Extract features
            features = self._extract_features(hand_results, pose_results, frame.shape)
            
            # Predict gesture
            gesture, confidence = self._predict_gesture(features)
            
            # Get landmarks for visualization
            landmarks = self._get_landmarks_dict(hand_results, pose_results)
            
            return {
                "gesture": gesture,
                "confidence": float(confidence),
                "landmarks": landmarks,
                "timestamp": time.time(),
                "frame_shape": frame.shape[:2]
            }
        
        except Exception as e:
            logger.error(f"Error in gesture recognition: {e}")
            return {
                "gesture": "Error",
                "confidence": 0.0,
                "landmarks": [],
                "timestamp": time.time(),
                "error": str(e)
            }
    
    def _extract_features(self, hand_results, pose_results, frame_shape) -> np.ndarray:
        """Extract features from MediaPipe results"""
        features = np.zeros(63)  # 21 hand landmarks * 3 coordinates
        
        if hand_results.multi_hand_landmarks:
            # Use the first detected hand
            hand_landmarks = hand_results.multi_hand_landmarks[0]
            
            for i, landmark in enumerate(hand_landmarks.landmark):
                if i < 21:  # Only use first 21 landmarks
                    features[i*3] = landmark.x
                    features[i*3 + 1] = landmark.y
                    features[i*3 + 2] = landmark.z
        
        return features
    
    def _predict_gesture(self, features: np.ndarray) -> Tuple[str, float]:
        """Predict gesture from features"""
        if self.model is None:
            return "Model Not Loaded", 0.0
        
        try:
            # Reshape features for prediction
            features_reshaped = features.reshape(1, -1)
            
            # Get prediction probabilities
            probabilities = self.model.predict_proba(features_reshaped)[0]
            
            # Get the best prediction
            max_prob_idx = np.argmax(probabilities)
            max_probability = probabilities[max_prob_idx]
            
            # Get gesture name
            gesture = self.model.classes_[max_prob_idx]
            
            # Apply confidence threshold
            if max_probability < 0.6:
                gesture = "Unknown"
                max_probability = 0.0
            
            return gesture, max_probability
        
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            return "Prediction Error", 0.0
    
    def _get_landmarks_dict(self, hand_results, pose_results) -> List[Dict]:
        """Convert MediaPipe landmarks to dictionary format"""
        landmarks = []
        
        # Hand landmarks
        if hand_results.multi_hand_landmarks:
            for hand_landmarks in hand_results.multi_hand_landmarks:
                hand_points = []
                for landmark in hand_landmarks.landmark:
                    hand_points.append({
                        "x": landmark.x,
                        "y": landmark.y,
                        "z": landmark.z
                    })
                landmarks.append({
                    "type": "hand",
                    "points": hand_points
                })
        
        # Pose landmarks (optional)
        if pose_results.pose_landmarks:
            pose_points = []
            for landmark in pose_results.pose_landmarks.landmark:
                pose_points.append({
                    "x": landmark.x,
                    "y": landmark.y,
                    "z": landmark.z
                })
            landmarks.append({
                "type": "pose",
                "points": pose_points
            })
        
        return landmarks
    
    def get_supported_gestures(self) -> List[str]:
        """Get list of supported gestures"""
        return self.gesture_classes.copy()
    
    def draw_landmarks(self, frame: np.ndarray, landmarks: List[Dict]) -> np.ndarray:
        """Draw landmarks on frame for visualization"""
        annotated_frame = frame.copy()
        
        for landmark_group in landmarks:
            if landmark_group["type"] == "hand":
                # Draw hand landmarks
                points = landmark_group["points"]
                h, w = frame.shape[:2]
                
                # Draw connections between landmarks
                connections = [
                    # Thumb
                    (0, 1), (1, 2), (2, 3), (3, 4),
                    # Index finger
                    (0, 5), (5, 6), (6, 7), (7, 8),
                    # Middle finger
                    (0, 9), (9, 10), (10, 11), (11, 12),
                    # Ring finger
                    (0, 13), (13, 14), (14, 15), (15, 16),
                    # Pinky
                    (0, 17), (17, 18), (18, 19), (19, 20)
                ]
                
                # Draw points
                for point in points:
                    x = int(point["x"] * w)
                    y = int(point["y"] * h)
                    cv2.circle(annotated_frame, (x, y), 5, (0, 255, 0), -1)
                
                # Draw connections
                for connection in connections:
                    if connection[0] < len(points) and connection[1] < len(points):
                        start_point = points[connection[0]]
                        end_point = points[connection[1]]
                        
                        start_x = int(start_point["x"] * w)
                        start_y = int(start_point["y"] * h)
                        end_x = int(end_point["x"] * w)
                        end_y = int(end_point["y"] * h)
                        
                        cv2.line(annotated_frame, (start_x, start_y), (end_x, end_y), (255, 0, 0), 2)
        
        return annotated_frame