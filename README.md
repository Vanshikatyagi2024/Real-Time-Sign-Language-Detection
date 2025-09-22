# Real-Time Sign Language Understanding System

A comprehensive Python-based web application that recognizes sign language gestures in real-time from webcam input and translates them into text and speech, helping deaf and hearing-impaired individuals communicate.

## 🌟 Features

- **Real-time Gesture Recognition**: Uses MediaPipe and TensorFlow for accurate hand gesture detection
- **Text-to-Speech**: Converts recognized text to speech using pyttsx3 or Google TTS
- **WebSocket Communication**: Real-time bidirectional communication between frontend and backend
- **Modern Web Interface**: Responsive design with Tailwind CSS
- **Multiple Gesture Support**: Recognizes A-Z letters and common phrases
- **Confidence Scoring**: Visual feedback on recognition accuracy
- **History Tracking**: Maintains session history of recognized gestures
- **Customizable Settings**: Adjustable sensitivity and auto-speak options

## 🏗️ Architecture

```
📁 Project Structure
├── main.py                 # FastAPI application entry point
├── src/
│   ├── gesture_recognition.py    # ML gesture recognition module
│   ├── text_to_speech.py        # TTS service module
│   └── websocket_manager.py     # WebSocket connection manager
├── templates/
│   └── index.html               # Main web interface
├── static/
│   ├── css/style.css           # Custom styles
│   ├── js/main.js              # Frontend JavaScript
│   └── audio/                  # Generated audio files
├── tests/                      # Test suite
├── models/                     # ML model storage
└── requirements.txt           # Python dependencies
```

## 🛠️ Tech Stack

### Backend
- **FastAPI**: Modern web framework for building APIs
- **OpenCV**: Computer vision library for image processing
- **MediaPipe**: Hand and pose detection framework
- **TensorFlow**: Machine learning framework for gesture classification
- **pyttsx3/gTTS**: Text-to-speech engines
- **WebSockets**: Real-time communication

### Frontend
- **HTML5**: Modern web standards
- **Tailwind CSS**: Utility-first CSS framework
- **JavaScript ES6+**: Modern JavaScript features
- **WebRTC**: Real-time camera access

### Testing
- **pytest**: Testing framework
- **pytest-asyncio**: Async testing support

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- Webcam access
- Modern web browser

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd PYTHON SIGN LANG
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**
   ```bash
   python main.py
   ```

4. **Open your browser**
   Navigate to `http://localhost:8000`

## 💻 Usage

### Starting the Application

1. **Launch the server**: Run `python main.py`
2. **Open the web interface**: Go to `http://localhost:8000`
3. **Enable camera**: Click "Start Camera" button
4. **Begin recognition**: Position your hand in front of the camera
5. **View results**: Recognized gestures appear in real-time

### Web Interface Features

#### Camera Controls
- **Start Camera**: Begin video capture and gesture recognition
- **Stop Camera**: End video session
- **Capture Frame**: Manually capture and analyze a single frame

#### Recognition Display
- **Current Gesture**: Shows the currently detected gesture
- **Confidence Score**: Visual indicator of recognition accuracy
- **Recognized Text**: Accumulates detected gestures into text
- **Gesture History**: Shows recent recognition history

#### Settings
- **Recognition Sensitivity**: Adjust confidence threshold
- **Auto-speak**: Automatically convert recognized text to speech
- **Show Landmarks**: Display hand landmarks on video feed

### Supported Gestures

The system recognizes:
- **Letters**: A-Z (American Sign Language alphabet)
- **Common Words**: Hello, Thank You, Please, Sorry, Help, Yes, No, Good, Bad, More

## 🔧 API Reference

### REST Endpoints

#### Health Check
```http
GET /health
```
Returns server health status.

#### Get Supported Gestures
```http
GET /api/gestures
```
Returns list of supported gestures.

#### Recognize Gesture
```http
POST /api/recognize
Content-Type: application/json

{
  "frame": "data:image/jpeg;base64,..."
}
```
Analyzes a single frame and returns gesture recognition result.

#### Text-to-Speech
```http
POST /api/tts
Content-Type: application/json

{
  "text": "Hello world"
}
```
Converts text to speech and returns audio file URL.

### WebSocket API

Connect to `/ws` for real-time communication.

#### Message Types

**Frame Processing**
```json
{
  "type": "frame",
  "data": "data:image/jpeg;base64,..."
}
```

**TTS Request**
```json
{
  "type": "tts_request",
  "text": "Text to convert to speech"
}
```

**Recognition Result**
```json
{
  "type": "recognition_result",
  "gesture": "Hello",
  "confidence": 0.95,
  "landmarks": [...],
  "timestamp": 1234567890.0
}
```

## 🧪 Testing

Run the test suite:

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src

# Run specific test category
pytest -m unit
pytest -m integration
```

### Test Categories

- **Unit Tests**: Test individual components
- **Integration Tests**: Test component interactions
- **API Tests**: Test REST endpoints
- **WebSocket Tests**: Test real-time communication

## 🔧 Configuration

### Environment Variables

```bash
# Server configuration
HOST=0.0.0.0
PORT=8000
DEBUG=True

# TTS configuration
TTS_ENGINE=offline  # or 'online'
TTS_RATE=150
TTS_VOLUME=0.9

# ML model configuration
MODEL_PATH=models/gesture_model.pkl
CONFIDENCE_THRESHOLD=0.6
```

### Model Training

The system includes a basic gesture recognition model. To train with custom data:

1. Prepare gesture datasets
2. Update `gesture_recognition.py`
3. Run training: `python -c "from src.gesture_recognition import GestureRecognizer; import asyncio; asyncio.run(GestureRecognizer()._create_and_train_model())"`

## 🚀 Deployment

### Local Development
```bash
python main.py
```

### Production Deployment

#### Using Docker
```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

#### Using Cloud Platforms
- **Heroku**: Deploy using `Procfile`
- **Railway**: Connect GitHub repository
- **Render**: Deploy web service
- **Google Cloud**: Use Cloud Run

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Make changes and add tests
4. Run tests: `pytest`
5. Commit changes: `git commit -am 'Add feature'`
6. Push to branch: `git push origin feature-name`
7. Submit pull request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🆘 Troubleshooting

### Common Issues

**Camera not working**
- Check browser permissions
- Ensure no other applications are using the camera
- Try different browsers

**Poor gesture recognition**
- Ensure good lighting
- Position hand clearly in frame
- Adjust recognition sensitivity in settings

**TTS not working**
- Check system TTS installation
- Try switching between offline/online TTS modes
- Verify audio output is working

**WebSocket connection issues**
- Check firewall settings
- Verify server is running
- Try refreshing the page

### Performance Tips

- Use good lighting for better recognition
- Keep hand movements clear and deliberate
- Adjust sensitivity based on your environment
- Close other applications using camera/microphone

## 📞 Support

For issues and questions:
- Create an issue on GitHub
- Check existing documentation
- Review troubleshooting guide

## 🔮 Future Enhancements

- [ ] Support for sentence-level recognition
- [ ] Multiple language support
- [ ] Mobile app development
- [ ] Advanced ML models (CNN, RNN)
- [ ] Real-time collaboration features
- [ ] Voice-to-sign translation
- [ ] Gesture recording and playback
- [ ] User account management
- [ ] Custom gesture training

---

Built with ❤️ for accessible communication