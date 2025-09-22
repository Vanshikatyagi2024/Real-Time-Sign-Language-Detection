/**
 * Main JavaScript for Sign Language Understanding System
 * Handles WebSocket communication, video streaming, and UI interactions
 */

class SignLanguageApp {
    constructor() {
        this.websocket = null;
        this.videoElement = null;
        this.overlayCanvas = null;
        this.overlayContext = null;
        this.stream = null;
        this.isRecognizing = false;
        this.recognitionHistory = [];
        this.settings = {
            sensitivity: 0.6,
            autoSpeak: false,
            showLandmarks: true
        };
        
        this.init();
    }

    init() {
        this.initializeElements();
        this.setupEventListeners();
        this.loadSettings();
        this.connectWebSocket();
        this.loadSupportedGestures();
    }

    initializeElements() {
        // Video elements
        this.videoElement = document.getElementById('videoElement');
        this.overlayCanvas = document.getElementById('overlayCanvas');
        this.overlayContext = this.overlayCanvas.getContext('2d');

        // UI elements
        this.statusIndicator = document.getElementById('statusIndicator');
        this.statusText = document.getElementById('statusText');
        this.currentGestureElement = document.getElementById('currentGesture');
        this.confidenceScoreElement = document.getElementById('confidenceScore');
        this.confidenceBarElement = document.getElementById('confidenceBar');
        this.recognizedTextElement = document.getElementById('recognizedText');
        this.gestureHistoryElement = document.getElementById('gestureHistory');
        this.supportedGesturesElement = document.getElementById('supportedGestures');

        // Buttons
        this.startBtn = document.getElementById('startBtn');
        this.stopBtn = document.getElementById('stopBtn');
        this.captureBtn = document.getElementById('captureBtn');
        this.speakBtn = document.getElementById('speakBtn');
        this.clearBtn = document.getElementById('clearBtn');
        this.clearHistoryBtn = document.getElementById('clearHistoryBtn');
        this.settingsBtn = document.getElementById('settingsBtn');
        this.closeSettingsBtn = document.getElementById('closeSettingsBtn');
        this.saveSettingsBtn = document.getElementById('saveSettingsBtn');

        // Settings elements
        this.settingsModal = document.getElementById('settingsModal');
        this.sensitivitySlider = document.getElementById('sensitivitySlider');
        this.autoSpeakCheckbox = document.getElementById('autoSpeakCheckbox');
        this.showLandmarksCheckbox = document.getElementById('showLandmarksCheckbox');
        this.loadingOverlay = document.getElementById('loadingOverlay');
    }

    setupEventListeners() {
        // Camera controls
        this.startBtn.addEventListener('click', () => this.startCamera());
        this.stopBtn.addEventListener('click', () => this.stopCamera());
        this.captureBtn.addEventListener('click', () => this.captureFrame());

        // Text controls
        this.speakBtn.addEventListener('click', () => this.speakText());
        this.clearBtn.addEventListener('click', () => this.clearText());
        this.clearHistoryBtn.addEventListener('click', () => this.clearHistory());

        // Settings
        this.settingsBtn.addEventListener('click', () => this.openSettings());
        this.closeSettingsBtn.addEventListener('click', () => this.closeSettings());
        this.saveSettingsBtn.addEventListener('click', () => this.saveSettings());

        // Keyboard shortcuts
        document.addEventListener('keydown', (e) => this.handleKeyboard(e));

        // Video element events
        this.videoElement.addEventListener('loadedmetadata', () => {
            this.updateCanvasSize();
        });

        // Window resize
        window.addEventListener('resize', () => this.updateCanvasSize());
    }

    async connectWebSocket() {
        try {
            const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
            const wsUrl = `${protocol}//${window.location.host}/ws`;
            
            this.websocket = new WebSocket(wsUrl);

            this.websocket.onopen = () => {
                console.log('WebSocket connected');
                this.updateConnectionStatus('connected', 'Connected to server');
            };

            this.websocket.onmessage = (event) => {
                try {
                    const data = JSON.parse(event.data);
                    this.handleWebSocketMessage(data);
                } catch (error) {
                    console.error('Error parsing WebSocket message:', error);
                }
            };

            this.websocket.onclose = () => {
                console.log('WebSocket disconnected');
                this.updateConnectionStatus('disconnected', 'Disconnected from server');
                // Attempt to reconnect after 3 seconds
                setTimeout(() => this.connectWebSocket(), 3000);
            };

            this.websocket.onerror = (error) => {
                console.error('WebSocket error:', error);
                this.updateConnectionStatus('error', 'Connection error');
            };

        } catch (error) {
            console.error('Failed to connect WebSocket:', error);
            this.updateConnectionStatus('error', 'Failed to connect');
        }
    }

    handleWebSocketMessage(data) {
        switch (data.type) {
            case 'recognition_result':
                this.updateRecognitionResult(data);
                break;
            case 'tts_result':
                this.playAudio(data.audio_url);
                break;
            case 'error':
                this.showError(data.message);
                break;
            case 'ping':
                // Respond to ping
                this.websocket.send(JSON.stringify({ type: 'pong' }));
                break;
            default:
                console.log('Unknown message type:', data.type);
        }
    }

    updateConnectionStatus(status, message) {
        this.statusText.textContent = message;
        
        // Reset classes
        this.statusIndicator.className = 'w-3 h-3 rounded-full';
        
        switch (status) {
            case 'connected':
                this.statusIndicator.classList.add('bg-green-500');
                break;
            case 'disconnected':
                this.statusIndicator.classList.add('bg-red-500');
                break;
            case 'error':
                this.statusIndicator.classList.add('bg-yellow-500');
                break;
            default:
                this.statusIndicator.classList.add('bg-gray-500');
        }
    }

    async startCamera() {
        try {
            this.showLoading(true);
            
            this.stream = await navigator.mediaDevices.getUserMedia({
                video: {
                    width: { ideal: 640 },
                    height: { ideal: 480 },
                    facingMode: 'user'
                },
                audio: false
            });

            this.videoElement.srcObject = this.stream;
            
            // Wait for video to be ready
            await new Promise((resolve) => {
                this.videoElement.onloadedmetadata = resolve;
            });

            this.updateCanvasSize();
            this.startBtn.classList.add('hidden');
            this.stopBtn.classList.remove('hidden');
            this.captureBtn.classList.remove('hidden');

            // Start recognition
            this.isRecognizing = true;
            this.startRecognitionLoop();

            this.showLoading(false);
            console.log('Camera started successfully');

        } catch (error) {
            this.showLoading(false);
            this.showError(`Failed to access camera: ${error.message}`);
            console.error('Camera error:', error);
        }
    }

    stopCamera() {
        if (this.stream) {
            this.stream.getTracks().forEach(track => track.stop());
            this.stream = null;
        }

        this.videoElement.srcObject = null;
        this.isRecognizing = false;
        
        // Clear overlay
        this.overlayContext.clearRect(0, 0, this.overlayCanvas.width, this.overlayCanvas.height);

        this.startBtn.classList.remove('hidden');
        this.stopBtn.classList.add('hidden');
        this.captureBtn.classList.add('hidden');

        console.log('Camera stopped');
    }

    updateCanvasSize() {
        if (this.videoElement.videoWidth && this.videoElement.videoHeight) {
            const rect = this.videoElement.getBoundingClientRect();
            this.overlayCanvas.width = rect.width;
            this.overlayCanvas.height = rect.height;
        }
    }

    async startRecognitionLoop() {
        const recognizeFrame = async () => {
            if (!this.isRecognizing || !this.websocket || this.websocket.readyState !== WebSocket.OPEN) {
                return;
            }

            try {
                const frameData = this.captureVideoFrame();
                if (frameData) {
                    this.websocket.send(JSON.stringify({
                        type: 'frame',
                        data: frameData
                    }));
                }
            } catch (error) {
                console.error('Recognition error:', error);
            }

            // Continue recognition loop
            setTimeout(recognizeFrame, 200); // 5 FPS
        };

        recognizeFrame();
    }

    captureVideoFrame() {
        if (!this.videoElement.videoWidth || !this.videoElement.videoHeight) {
            return null;
        }

        // Create a temporary canvas to capture the frame
        const canvas = document.createElement('canvas');
        const context = canvas.getContext('2d');
        
        canvas.width = this.videoElement.videoWidth;
        canvas.height = this.videoElement.videoHeight;
        
        // Flip the video horizontally to match the display
        context.scale(-1, 1);
        context.drawImage(this.videoElement, -canvas.width, 0, canvas.width, canvas.height);
        
        return canvas.toDataURL('image/jpeg', 0.8);
    }

    captureFrame() {
        const frameData = this.captureVideoFrame();
        if (frameData && this.websocket && this.websocket.readyState === WebSocket.OPEN) {
            this.websocket.send(JSON.stringify({
                type: 'frame',
                data: frameData
            }));
        }
    }

    updateRecognitionResult(data) {
        const { gesture, confidence, landmarks } = data;

        // Update UI elements
        this.currentGestureElement.textContent = gesture;
        this.confidenceScoreElement.textContent = `${Math.round(confidence * 100)}%`;
        this.confidenceBarElement.style.width = `${confidence * 100}%`;

        // Add visual feedback
        this.currentGestureElement.classList.add('gesture-recognized');
        setTimeout(() => {
            this.currentGestureElement.classList.remove('gesture-recognized');
        }, 500);

        // Update recognized text if confidence is high enough
        if (confidence >= this.settings.sensitivity && gesture !== 'None' && gesture !== 'Unknown') {
            this.addToRecognizedText(gesture);
            this.addToHistory(gesture, confidence);

            // Auto-speak if enabled
            if (this.settings.autoSpeak) {
                this.speakText(gesture);
            }
        }

        // Draw landmarks if enabled
        if (this.settings.showLandmarks && landmarks && landmarks.length > 0) {
            this.drawLandmarks(landmarks);
        } else {
            this.overlayContext.clearRect(0, 0, this.overlayCanvas.width, this.overlayCanvas.height);
        }
    }

    addToRecognizedText(gesture) {
        const currentText = this.recognizedTextElement.value;
        const newText = currentText ? `${currentText} ${gesture}` : gesture;
        this.recognizedTextElement.value = newText;
    }

    addToHistory(gesture, confidence) {
        const timestamp = new Date().toLocaleTimeString();
        const historyItem = { gesture, confidence, timestamp };
        
        this.recognitionHistory.unshift(historyItem);
        
        // Keep only last 20 items
        if (this.recognitionHistory.length > 20) {
            this.recognitionHistory = this.recognitionHistory.slice(0, 20);
        }

        this.updateHistoryDisplay();
    }

    updateHistoryDisplay() {
        this.gestureHistoryElement.innerHTML = '';
        
        this.recognitionHistory.forEach(item => {
            const historyDiv = document.createElement('div');
            historyDiv.className = 'history-item';
            historyDiv.innerHTML = `
                <div>
                    <span class="font-medium">${item.gesture}</span>
                    <span class="text-sm text-gray-600 ml-2">${Math.round(item.confidence * 100)}%</span>
                </div>
                <span class="history-timestamp">${item.timestamp}</span>
            `;
            this.gestureHistoryElement.appendChild(historyDiv);
        });
    }

    drawLandmarks(landmarks) {
        this.overlayContext.clearRect(0, 0, this.overlayCanvas.width, this.overlayCanvas.height);
        
        landmarks.forEach(landmarkGroup => {
            if (landmarkGroup.type === 'hand') {
                this.drawHandLandmarks(landmarkGroup.points);
            }
        });
    }

    drawHandLandmarks(points) {
        const canvas = this.overlayCanvas;
        const ctx = this.overlayContext;
        
        // Draw landmarks
        points.forEach(point => {
            const x = point.x * canvas.width;
            const y = point.y * canvas.height;
            
            ctx.beginPath();
            ctx.arc(x, y, 3, 0, 2 * Math.PI);
            ctx.fillStyle = '#10B981';
            ctx.fill();
        });

        // Draw connections
        const connections = [
            [0, 1], [1, 2], [2, 3], [3, 4], // Thumb
            [0, 5], [5, 6], [6, 7], [7, 8], // Index
            [0, 9], [9, 10], [10, 11], [11, 12], // Middle
            [0, 13], [13, 14], [14, 15], [15, 16], // Ring
            [0, 17], [17, 18], [18, 19], [19, 20] // Pinky
        ];

        ctx.strokeStyle = '#3B82F6';
        ctx.lineWidth = 2;

        connections.forEach(([start, end]) => {
            if (start < points.length && end < points.length) {
                const startPoint = points[start];
                const endPoint = points[end];
                
                const startX = startPoint.x * canvas.width;
                const startY = startPoint.y * canvas.height;
                const endX = endPoint.x * canvas.width;
                const endY = endPoint.y * canvas.height;

                ctx.beginPath();
                ctx.moveTo(startX, startY);
                ctx.lineTo(endX, endY);
                ctx.stroke();
            }
        });
    }

    async speakText(text = null) {
        const textToSpeak = text || this.recognizedTextElement.value;
        
        if (!textToSpeak.trim()) {
            this.showError('No text to speak');
            return;
        }

        try {
            this.speakBtn.classList.add('btn-loading');
            
            if (this.websocket && this.websocket.readyState === WebSocket.OPEN) {
                this.websocket.send(JSON.stringify({
                    type: 'tts_request',
                    text: textToSpeak
                }));
            } else {
                // Fallback to REST API
                const response = await fetch('/api/tts', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ text: textToSpeak })
                });

                const data = await response.json();
                this.playAudio(data.audio_url);
            }
        } catch (error) {
            this.showError(`TTS error: ${error.message}`);
        } finally {
            this.speakBtn.classList.remove('btn-loading');
        }
    }

    playAudio(audioUrl) {
        const audio = new Audio(audioUrl);
        audio.play().catch(error => {
            console.error('Audio playback error:', error);
            this.showError('Failed to play audio');
        });
    }

    clearText() {
        this.recognizedTextElement.value = '';
    }

    clearHistory() {
        this.recognitionHistory = [];
        this.updateHistoryDisplay();
    }

    async loadSupportedGestures() {
        try {
            const response = await fetch('/api/gestures');
            const data = await response.json();
            
            this.supportedGesturesElement.innerHTML = '';
            data.gestures.forEach(gesture => {
                if (gesture !== 'None') {
                    const badge = document.createElement('span');
                    badge.className = 'gesture-badge';
                    badge.textContent = gesture;
                    this.supportedGesturesElement.appendChild(badge);
                }
            });
        } catch (error) {
            console.error('Failed to load supported gestures:', error);
        }
    }

    openSettings() {
        this.settingsModal.classList.remove('hidden');
        this.settingsModal.classList.add('modal-enter');
    }

    closeSettings() {
        this.settingsModal.classList.add('modal-exit');
        setTimeout(() => {
            this.settingsModal.classList.add('hidden');
            this.settingsModal.classList.remove('modal-enter', 'modal-exit');
        }, 300);
    }

    saveSettings() {
        this.settings.sensitivity = parseFloat(this.sensitivitySlider.value);
        this.settings.autoSpeak = this.autoSpeakCheckbox.checked;
        this.settings.showLandmarks = this.showLandmarksCheckbox.checked;

        localStorage.setItem('signLanguageSettings', JSON.stringify(this.settings));
        this.closeSettings();
    }

    loadSettings() {
        const savedSettings = localStorage.getItem('signLanguageSettings');
        if (savedSettings) {
            this.settings = { ...this.settings, ...JSON.parse(savedSettings) };
        }

        // Update UI elements
        this.sensitivitySlider.value = this.settings.sensitivity;
        this.autoSpeakCheckbox.checked = this.settings.autoSpeak;
        this.showLandmarksCheckbox.checked = this.settings.showLandmarks;
    }

    handleKeyboard(event) {
        // Space - Start/Stop camera
        if (event.code === 'Space' && !event.target.matches('input, textarea')) {
            event.preventDefault();
            if (this.isRecognizing) {
                this.stopCamera();
            } else {
                this.startCamera();
            }
        }
        
        // Enter - Speak text
        if (event.code === 'Enter' && event.ctrlKey) {
            event.preventDefault();
            this.speakText();
        }
        
        // Escape - Close modals
        if (event.code === 'Escape') {
            if (!this.settingsModal.classList.contains('hidden')) {
                this.closeSettings();
            }
        }
    }

    showError(message) {
        console.error('Error:', message);
        // You could implement a toast notification system here
        alert(`Error: ${message}`);
    }

    showLoading(show) {
        if (show) {
            this.loadingOverlay.classList.remove('hidden');
        } else {
            this.loadingOverlay.classList.add('hidden');
        }
    }
}

// Initialize the application when DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    new SignLanguageApp();
});

// Handle page visibility changes
document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
        // Page is hidden, you might want to pause recognition
        console.log('Page hidden');
    } else {
        // Page is visible again
        console.log('Page visible');
    }
});