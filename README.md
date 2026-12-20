# VisionMate

**An inclusive AI-powered assistive system for visually and speech-impaired people, designed for the streets of South Asia.**

VisionMate is a low-cost wearable (glasses, cap and shoe) that combines real-time object detection, sign-language-to-speech, hazard sensing and a GPS emergency alert. Built at RUET.

| Glasses | Cap | Shoe |
|---|---|---|
| ![glasses](docs/images/glasses.jpg) | ![cap](docs/images/cap.jpg) | ![shoe](docs/images/shoe.jpg) |

## Features
- **Object detection with voice** - YOLOv8n via webcam; speaks the object, direction and distance level (for example "chair on your left, close"). Screen and voice use the same stabilised state.
- **Sign language to speech** - MediaPipe landmarks + LSTM recognise a small set of signed words and speak them.
- **GPS emergency alert** - one button press sends a Telegram message with a map link (a preset location is used if GPS has no fix).
- **Automatic light** - an LDR switches an LED on in the dark (with hysteresis to avoid flicker).
- **Hazard sensing** - ultrasonic (front and ground) and water sensors with a buzzer, independent of the camera.
- **Remote monitoring** - ESP32-CAM firmware creates its own Wi-Fi network and streams video.

## Repository structure
```
object_detection/   visionmate_obstacle_v4.py
sign_language/src/  collect_data.py, train.py, main.py
firmware/           visionmate_sensor_board/  esp32cam_AP_mode_code/
docs/               project report (PDF), poster (PDF), photos
```

## Quick start (Windows)
```
pip install -r requirements.txt
python object_detection/visionmate_obstacle_v4.py
```
Keys: `q` quit, `m` mute. Settings (camera index, confidence, model size) are at the top of the file.

**Sign language:** `cd sign_language/src`, run `python collect_data.py` (record your signs), `python train.py`, then `python main.py`.

**Firmware:** open each sketch in Arduino IDE (ESP32 board package). Libraries: TinyGPSPlus, UniversalTelegramBot, ArduinoJson. Put your own Wi-Fi name/password, Telegram bot token and chat ID in the placeholders. **Never commit real secrets.**

## Hardware
ESP32 dev board, ESP32-CAM (AI-Thinker), NEO-6M GPS, 2x HC-SR04, rain/water sensor, LDR, active buzzer, LEDs, push buttons, resistors, power bank, USB webcam, laptop. Full list and circuits are in the report.

## Status and limitations
- Distance is an approximate level from bounding-box size, not metres.
- The detector uses the 80 COCO classes (no rickshaw, drain, door or stairs).
- The sign vocabulary is small and trained on one signer.
- GPS needs open sky; indoors the preset location is sent.
- The tested ESP32-CAM did not detect its camera sensor, so a USB webcam is used for AI detection.
- The ultrasonic/water hazard firmware is not included in this repository yet.

## Credits
Ultralytics YOLOv8, MediaPipe, TensorFlow/Keras, OpenCV, Arduino ESP32, Telegram Bot API. An AI assistant (Claude by Anthropic) helped with debugging and drafting code and documentation; the hardware was built and tested by the author.

**Author:** Mayukh Pramanik (Roll 2304038), RUET. 
License: MIT.
