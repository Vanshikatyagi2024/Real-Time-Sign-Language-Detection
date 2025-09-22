"""
Text-to-Speech Service
Supports both offline (pyttsx3) and online (gTTS) TTS engines
"""

import asyncio
import logging
import os
import uuid
from typing import Optional

import pyttsx3
from gtts import gTTS

logger = logging.getLogger(__name__)

class TextToSpeechService:
    """Text-to-speech service with multiple engine support"""
    
    def __init__(self, use_offline: bool = True):
        self.use_offline = use_offline
        self.audio_dir = "static/audio"
        self.offline_engine = None
        
        # Create audio directory if it doesn't exist
        os.makedirs(self.audio_dir, exist_ok=True)
        
        if use_offline:
            self._initialize_offline_engine()
    
    def _initialize_offline_engine(self):
        """Initialize offline TTS engine (pyttsx3)"""
        try:
            self.offline_engine = pyttsx3.init()
            
            # Configure voice settings
            voices = self.offline_engine.getProperty('voices')
            if voices:
                # Try to use a female voice if available
                for voice in voices:
                    if 'female' in voice.name.lower() or 'zira' in voice.name.lower():
                        self.offline_engine.setProperty('voice', voice.id)
                        break
            
            # Set speech rate and volume
            self.offline_engine.setProperty('rate', 150)  # Words per minute
            self.offline_engine.setProperty('volume', 0.9)  # Volume level (0.0 to 1.0)
            
            logger.info("Offline TTS engine initialized successfully")
        
        except Exception as e:
            logger.error(f"Failed to initialize offline TTS engine: {e}")
            self.offline_engine = None
    
    async def text_to_speech(self, text: str, language: str = "en") -> str:
        """
        Convert text to speech and return audio file path
        
        Args:
            text: Text to convert to speech
            language: Language code (default: "en")
        
        Returns:
            Path to generated audio file
        """
        if not text.strip():
            raise ValueError("Text cannot be empty")
        
        # Generate unique filename
        audio_filename = f"tts_{uuid.uuid4().hex}.mp3"
        audio_path = os.path.join(self.audio_dir, audio_filename)
        
        try:
            if self.use_offline and self.offline_engine:
                # Use offline TTS (pyttsx3)
                audio_path = await self._generate_offline_speech(text, audio_path)
            else:
                # Use online TTS (gTTS)
                audio_path = await self._generate_online_speech(text, audio_path, language)
            
            logger.info(f"Generated TTS audio: {audio_path}")
            return audio_path
        
        except Exception as e:
            logger.error(f"TTS generation failed: {e}")
            raise
    
    async def _generate_offline_speech(self, text: str, output_path: str) -> str:
        """Generate speech using offline TTS engine"""
        try:
            # Change file extension to .wav for pyttsx3
            wav_path = output_path.replace('.mp3', '.wav')
            
            # Run TTS in executor to avoid blocking
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                None, 
                self._save_offline_speech, 
                text, 
                wav_path
            )
            
            return wav_path
        
        except Exception as e:
            logger.error(f"Offline TTS error: {e}")
            raise
    
    def _save_offline_speech(self, text: str, output_path: str):
        """Save speech using pyttsx3 (blocking operation)"""
        try:
            self.offline_engine.save_to_file(text, output_path)
            self.offline_engine.runAndWait()
        except Exception as e:
            logger.error(f"pyttsx3 save error: {e}")
            raise
    
    async def _generate_online_speech(self, text: str, output_path: str, language: str) -> str:
        """Generate speech using online TTS (gTTS)"""
        try:
            # Run gTTS in executor to avoid blocking
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                None,
                self._save_online_speech,
                text,
                output_path,
                language
            )
            
            return output_path
        
        except Exception as e:
            logger.error(f"Online TTS error: {e}")
            raise
    
    def _save_online_speech(self, text: str, output_path: str, language: str):
        """Save speech using gTTS (blocking operation)"""
        try:
            tts = gTTS(text=text, lang=language, slow=False)
            tts.save(output_path)
        except Exception as e:
            logger.error(f"gTTS save error: {e}")
            raise
    
    async def get_available_voices(self) -> list:
        """Get list of available voices"""
        voices = []
        
        if self.offline_engine:
            try:
                engine_voices = self.offline_engine.getProperty('voices')
                for voice in engine_voices:
                    voices.append({
                        "id": voice.id,
                        "name": voice.name,
                        "language": getattr(voice, 'languages', ['en']),
                        "gender": "female" if 'female' in voice.name.lower() else "male",
                        "engine": "offline"
                    })
            except Exception as e:
                logger.error(f"Error getting offline voices: {e}")
        
        # Add online TTS languages
        online_languages = [
            {"code": "en", "name": "English", "engine": "online"},
            {"code": "es", "name": "Spanish", "engine": "online"},
            {"code": "fr", "name": "French", "engine": "online"},
            {"code": "de", "name": "German", "engine": "online"},
            {"code": "it", "name": "Italian", "engine": "online"},
            {"code": "pt", "name": "Portuguese", "engine": "online"},
            {"code": "ru", "name": "Russian", "engine": "online"},
            {"code": "ja", "name": "Japanese", "engine": "online"},
            {"code": "ko", "name": "Korean", "engine": "online"},
            {"code": "zh", "name": "Chinese", "engine": "online"}
        ]
        
        voices.extend(online_languages)
        return voices
    
    async def clean_old_audio_files(self, max_age_hours: int = 24):
        """Clean up old audio files"""
        try:
            import time
            current_time = time.time()
            
            for filename in os.listdir(self.audio_dir):
                if filename.startswith("tts_"):
                    file_path = os.path.join(self.audio_dir, filename)
                    file_age = current_time - os.path.getctime(file_path)
                    
                    # Delete files older than max_age_hours
                    if file_age > (max_age_hours * 3600):
                        os.remove(file_path)
                        logger.info(f"Cleaned old audio file: {filename}")
        
        except Exception as e:
            logger.error(f"Error cleaning audio files: {e}")
    
    def set_voice_properties(self, rate: int = 150, volume: float = 0.9):
        """Set voice properties for offline TTS"""
        if self.offline_engine:
            try:
                self.offline_engine.setProperty('rate', rate)
                self.offline_engine.setProperty('volume', volume)
                logger.info(f"Voice properties updated: rate={rate}, volume={volume}")
            except Exception as e:
                logger.error(f"Error setting voice properties: {e}")
    
    async def test_tts(self) -> bool:
        """Test TTS functionality"""
        try:
            test_text = "Hello, this is a test of the text to speech system."
            audio_path = await self.text_to_speech(test_text)
            
            # Check if file was created
            if os.path.exists(audio_path):
                logger.info("TTS test successful")
                return True
            else:
                logger.error("TTS test failed - audio file not created")
                return False
        
        except Exception as e:
            logger.error(f"TTS test error: {e}")
            return False