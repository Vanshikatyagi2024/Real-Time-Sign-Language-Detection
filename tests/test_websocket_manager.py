"""
Tests for WebSocket manager module
"""

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.websocket_manager import WebSocketManager

class TestWebSocketManager:
    """Test cases for WebSocketManager class"""

    def test_initialization(self):
        """Test WebSocket manager initialization"""
        manager = WebSocketManager()
        assert manager.active_connections == []

    @pytest.mark.asyncio
    async def test_connect_websocket(self, websocket_manager):
        """Test WebSocket connection"""
        mock_websocket = AsyncMock()
        
        await websocket_manager.connect(mock_websocket)
        
        assert mock_websocket in websocket_manager.active_connections
        mock_websocket.accept.assert_called_once()

    def test_disconnect_websocket(self, websocket_manager):
        """Test WebSocket disconnection"""
        mock_websocket = MagicMock()
        websocket_manager.active_connections.append(mock_websocket)
        
        websocket_manager.disconnect(mock_websocket)
        
        assert mock_websocket not in websocket_manager.active_connections

    def test_disconnect_non_existent_websocket(self, websocket_manager):
        """Test disconnecting a WebSocket that's not in the list"""
        mock_websocket = MagicMock()
        
        # Should not raise an error
        websocket_manager.disconnect(mock_websocket)
        
        assert len(websocket_manager.active_connections) == 0

    @pytest.mark.asyncio
    async def test_send_personal_message_success(self, websocket_manager):
        """Test sending personal message successfully"""
        mock_websocket = AsyncMock()
        websocket_manager.active_connections.append(mock_websocket)
        
        await websocket_manager.send_personal_message("test message", mock_websocket)
        
        mock_websocket.send_text.assert_called_once_with("test message")

    @pytest.mark.asyncio
    async def test_send_personal_message_failure(self, websocket_manager):
        """Test sending personal message with connection error"""
        mock_websocket = AsyncMock()
        mock_websocket.send_text.side_effect = Exception("Connection error")
        websocket_manager.active_connections.append(mock_websocket)
        
        await websocket_manager.send_personal_message("test message", mock_websocket)
        
        # WebSocket should be disconnected after error
        assert mock_websocket not in websocket_manager.active_connections

    @pytest.mark.asyncio
    async def test_broadcast_to_multiple_connections(self, websocket_manager):
        """Test broadcasting to multiple connections"""
        mock_ws1 = AsyncMock()
        mock_ws2 = AsyncMock()
        websocket_manager.active_connections.extend([mock_ws1, mock_ws2])
        
        await websocket_manager.broadcast("broadcast message")
        
        mock_ws1.send_text.assert_called_once_with("broadcast message")
        mock_ws2.send_text.assert_called_once_with("broadcast message")

    @pytest.mark.asyncio
    async def test_broadcast_with_failed_connection(self, websocket_manager):
        """Test broadcasting with one failed connection"""
        mock_ws1 = AsyncMock()
        mock_ws2 = AsyncMock()
        mock_ws2.send_text.side_effect = Exception("Connection error")
        
        websocket_manager.active_connections.extend([mock_ws1, mock_ws2])
        
        await websocket_manager.broadcast("broadcast message")
        
        # First connection should still receive message
        mock_ws1.send_text.assert_called_once_with("broadcast message")
        # Failed connection should be removed
        assert mock_ws2 not in websocket_manager.active_connections
        assert mock_ws1 in websocket_manager.active_connections

    @pytest.mark.asyncio
    async def test_send_recognition_update(self, websocket_manager):
        """Test sending recognition update"""
        mock_websocket = AsyncMock()
        websocket_manager.active_connections.append(mock_websocket)
        
        await websocket_manager.send_recognition_update("Hello", 0.95, [])
        
        # Verify the message was sent
        mock_websocket.send_text.assert_called_once()
        sent_message = mock_websocket.send_text.call_args[0][0]
        parsed_message = json.loads(sent_message)
        
        assert parsed_message["type"] == "recognition_update"
        assert parsed_message["data"]["gesture"] == "Hello"
        assert parsed_message["data"]["confidence"] == 0.95

    @pytest.mark.asyncio
    async def test_send_error_message_personal(self, websocket_manager):
        """Test sending error message to specific WebSocket"""
        mock_websocket = AsyncMock()
        
        await websocket_manager.send_error_message("Test error", mock_websocket)
        
        mock_websocket.send_text.assert_called_once()
        sent_message = mock_websocket.send_text.call_args[0][0]
        parsed_message = json.loads(sent_message)
        
        assert parsed_message["type"] == "error"
        assert parsed_message["data"]["message"] == "Test error"

    @pytest.mark.asyncio
    async def test_send_error_message_broadcast(self, websocket_manager):
        """Test broadcasting error message"""
        mock_websocket = AsyncMock()
        websocket_manager.active_connections.append(mock_websocket)
        
        await websocket_manager.send_error_message("Broadcast error")
        
        mock_websocket.send_text.assert_called_once()
        sent_message = mock_websocket.send_text.call_args[0][0]
        parsed_message = json.loads(sent_message)
        
        assert parsed_message["type"] == "error"
        assert parsed_message["data"]["message"] == "Broadcast error"

    @pytest.mark.asyncio
    async def test_send_system_message(self, websocket_manager):
        """Test sending system message"""
        mock_websocket = AsyncMock()
        websocket_manager.active_connections.append(mock_websocket)
        
        await websocket_manager.send_system_message("System message")
        
        mock_websocket.send_text.assert_called_once()
        sent_message = mock_websocket.send_text.call_args[0][0]
        parsed_message = json.loads(sent_message)
        
        assert parsed_message["type"] == "system"
        assert parsed_message["data"]["message"] == "System message"

    def test_get_connection_count(self, websocket_manager):
        """Test getting connection count"""
        assert websocket_manager.get_connection_count() == 0
        
        mock_ws1 = MagicMock()
        mock_ws2 = MagicMock()
        websocket_manager.active_connections.extend([mock_ws1, mock_ws2])
        
        assert websocket_manager.get_connection_count() == 2

    @pytest.mark.asyncio
    async def test_ping_all_connections(self, websocket_manager):
        """Test pinging all connections"""
        mock_websocket = AsyncMock()
        websocket_manager.active_connections.append(mock_websocket)
        
        await websocket_manager.ping_all_connections()
        
        mock_websocket.send_text.assert_called_once()
        sent_message = mock_websocket.send_text.call_args[0][0]
        parsed_message = json.loads(sent_message)
        
        assert parsed_message["type"] == "ping"
        assert "timestamp" in parsed_message["data"]

    def test_get_timestamp(self, websocket_manager):
        """Test timestamp generation"""
        timestamp = websocket_manager._get_timestamp()
        
        assert isinstance(timestamp, float)
        assert timestamp > 0