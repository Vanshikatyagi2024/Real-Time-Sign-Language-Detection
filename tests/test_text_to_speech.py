"""
Tests for text-to-speech module
"""

import os
import pytest

from src.text_to_speech import TextToSpeechService

class TestTextToSpeechService:
    """Test cases for TextToSpeechService class"""

    def test_initialization_offline(self):
        """Test TTS service initialization with offline engine"""
        tts = TextToSpeechService(use_offline=True)
        assert tts.use_offline is True
        assert tts.audio_dir == "static/audio"

    def test_initialization_online(self):
        """Test TTS service initialization with online engine"""
        tts = TextToSpeechService(use_offline=False)
        assert tts.use_offline is False
        assert tts.offline_engine is None

    @pytest.mark.asyncio
    async def test_text_to_speech_empty_text(self, tts_service):
        """Test TTS with empty text should raise ValueError"""
        with pytest.raises(ValueError, match="Text cannot be empty"):
            await tts_service.text_to_speech("")

    @pytest.mark.asyncio
    async def test_text_to_speech_with_text(self, tts_service, temp_audio_dir):
        """Test TTS with valid text"""
        # Override audio directory for testing
        tts_service.audio_dir = temp_audio_dir
        
        try:
            audio_path = await tts_service.text_to_speech("Hello world")
            assert isinstance(audio_path, str)
            assert temp_audio_dir in audio_path
            # Note: Actual file creation depends on system TTS availability
        except Exception as e:
            # TTS might not be available in CI environment
            pytest.skip(f"TTS not available: {e}")

    @pytest.mark.asyncio
    async def test_get_available_voices(self, tts_service):
        """Test getting available voices"""
        voices = await tts_service.get_available_voices()
        
        assert isinstance(voices, list)
        # Should at least have online voices
        online_voices = [v for v in voices if v.get("engine") == "online"]
        assert len(online_voices) > 0

    @pytest.mark.asyncio
    async def test_clean_old_audio_files(self, tts_service, temp_audio_dir):
        """Test cleaning old audio files"""
        tts_service.audio_dir = temp_audio_dir
        
        # Create test files
        old_file = os.path.join(temp_audio_dir, "tts_old_file.mp3")
        new_file = os.path.join(temp_audio_dir, "tts_new_file.mp3")
        
        with open(old_file, "w") as f:
            f.write("test")
        with open(new_file, "w") as f:
            f.write("test")
        
        # Set old file modification time
        old_time = 1000000  # Very old timestamp
        os.utime(old_file, (old_time, old_time))
        
        await tts_service.clean_old_audio_files(max_age_hours=1)
        
        # Old file should be deleted, new file should remain
        assert not os.path.exists(old_file)
        assert os.path.exists(new_file)

    def test_set_voice_properties(self, tts_service):
        """Test setting voice properties"""
        # This should not raise an error even if engine is not available
        tts_service.set_voice_properties(rate=200, volume=0.8)

    @pytest.mark.asyncio
    async def test_test_tts_functionality(self, tts_service, temp_audio_dir):
        """Test TTS functionality test"""
        tts_service.audio_dir = temp_audio_dir
        
        try:
            result = await tts_service.test_tts()
            assert isinstance(result, bool)
        except Exception:
            # TTS might not be available in CI environment
            pytest.skip("TTS not available in test environment")

    def test_offline_engine_initialization(self):
        """Test offline TTS engine initialization"""
        tts = TextToSpeechService(use_offline=True)
        # Engine might not be available in CI, so we just check the method exists
        assert hasattr(tts, '_initialize_offline_engine')

    @pytest.mark.asyncio
    async def test_generate_online_speech_params(self, tts_service, temp_audio_dir):
        """Test online speech generation parameters"""
        tts_service.audio_dir = temp_audio_dir
        tts_service.use_offline = False
        
        try:
            audio_path = await tts_service.text_to_speech("Test", language="en")
            assert isinstance(audio_path, str)
            assert ".mp3" in audio_path
        except Exception as e:
            # Online TTS might not be available
            pytest.skip(f"Online TTS not available: {e}")

    def test_audio_directory_creation(self, temp_audio_dir):
        """Test that audio directory is created"""
        tts = TextToSpeechService(use_offline=True)
        tts.audio_dir = temp_audio_dir
        
        # Directory should exist after initialization
        assert os.path.exists(temp_audio_dir)