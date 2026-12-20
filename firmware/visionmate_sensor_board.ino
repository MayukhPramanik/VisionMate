/*
  VisionMate Lite - Sensor Board Firmware
  Board: Plain ESP32 Dev Board (NOT the camera board - this is the separate sensor board)

  Features:
    1. GPS tracking (NEO-6M) - continuously reads location
    2. Emergency button - when pressed, sends a Telegram message with a Google
       Maps link to your current location
    3. Light sensor (LDR) + LED - automatically turns on an LED when it's dark

  WIRING (matches what we planned):
    GPS   TX  -> ESP32 GPIO 16
    GPS   RX  -> ESP32 GPIO 17
    GPS   VCC -> ESP32 3V3
    GPS   GND -> ESP32 GND

    Button    -> ESP32 GPIO 4 (with 10k pull-up resistor to 3V3)
    Button other leg -> GND

    LDR       -> ESP32 GPIO 34 (voltage divider with 10k resistor to GND)
    LED (through 220-330 ohm resistor) -> ESP32 GPIO 5
    LED other leg -> GND

  LIBRARIES NEEDED (install via Arduino IDE: Tools -> Manage Libraries):
    - TinyGPSPlus (by Mikal Hart)          -> for reading GPS data
    - UniversalTelegramBot (by Brian Lough) -> for sending Telegram messages
    - ArduinoJson (by Benoit Blanchon)      -> required by UniversalTelegramBot
*/

#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <TinyGPSPlus.h>
#include <UniversalTelegramBot.h>

// ----------------------------
// >>> EDIT THESE WITH YOUR OWN DETAILS <<<
// ----------------------------
const char* WIFI_SSID = "YOUR_WIFI_NAME";
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";

const char* BOT_TOKEN = "YOUR_TELEGRAM_BOT_TOKEN";
const char* CHAT_ID = "YOUR_TELEGRAM_CHAT_ID";

// ----------------------------
// Pin configuration
// ----------------------------
const int GPS_RX_PIN = 16;   // ESP32 pin that receives from GPS TX
const int GPS_TX_PIN = 17;   // ESP32 pin that sends to GPS RX
const int BUTTON_PIN = 4;
const int LDR_PIN = 34;
const int LED_PIN = 5;

// ----------------------------
// Tuning values
// ----------------------------
const int DARK_THRESHOLD = 1300;        // LDR reading below this = turn LED ON
const int BRIGHT_THRESHOLD = 1700;      // LDR reading above this = turn LED OFF
                                          // (the GAP between these two numbers stops the LED
                                          // from flickering rapidly when the reading hovers
                                          // right around one single threshold value)
const unsigned long BUTTON_DEBOUNCE_MS = 300;   // ignore repeated presses within this window
const unsigned long GPS_READ_TIMEOUT_MS = 2000; // how long to wait for GPS data each loop

// ----------------------------
// Objects
// ----------------------------
HardwareSerial gpsSerial(2);  // Use ESP32's UART2 for GPS
TinyGPSPlus gps;

WiFiClientSecure secured_client;
UniversalTelegramBot bot(BOT_TOKEN, secured_client);

bool ledIsOn = false;
unsigned long lastButtonPress = 0;

void connectToWiFi() {
  Serial.print("Connecting to WiFi");
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.println();
  Serial.print("Connected! IP address: ");
  Serial.println(WiFi.localIP());
}

void sendEmergencyAlert() {
  String message;

  if (gps.location.isValid()) {
    double lat = gps.location.lat();
    double lng = gps.location.lng();
    String mapsLink = "https://maps.google.com/?q=" + String(lat, 6) + "," + String(lng, 6);
    message = "EMERGENCY ALERT from VisionMate Lite!\n\nUser needs help.\nLocation: " + mapsLink;
  } else {
    // Fallback location (University of Rajshahi area) - used when GPS hasn't
    // gotten a live satellite fix yet (common indoors). Update this link
    // if the demo location changes.
    const String FALLBACK_MAPS_LINK = "https://www.google.com/maps/search/?api=1&query=University+of+Rajshahi,+Rajshahi,+Bangladesh";
    message = "EMERGENCY ALERT from VisionMate Lite!\n\n"
               "User needs help.\n"
               "Map: " + FALLBACK_MAPS_LINK + "\n\n"
               "Please respond immediately and check on the user as soon as possible.";
  }

  Serial.println("Sending Telegram alert...");
  bool sent = bot.sendMessage(CHAT_ID, message, "");
  if (sent) {
    Serial.println("Alert sent successfully.");
  } else {
    Serial.println("Failed to send alert - check WiFi/internet connection.");
  }
}

void setup() {
  Serial.begin(115200);

  pinMode(BUTTON_PIN, INPUT_PULLUP);  // internal pull-up as backup, even though we wired an external one
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);

  gpsSerial.begin(9600, SERIAL_8N1, GPS_RX_PIN, GPS_TX_PIN);

  connectToWiFi();
  secured_client.setInsecure();  // skip certificate validation - simpler for a student project,
                                   // fine for this use case (not handling sensitive banking data etc.)

  Serial.println("Sensor board ready. Waiting for GPS fix, watching button and light sensor...");
}

void loop() {
  // ---- 1. Continuously feed GPS data to the parser ----
  unsigned long gpsReadStart = millis();
  while (gpsSerial.available() && (millis() - gpsReadStart < GPS_READ_TIMEOUT_MS)) {
    gps.encode(gpsSerial.read());
  }

  // ---- 2. Check the light sensor and control the LED ----
  int lightLevel = analogRead(LDR_PIN);

  if (lightLevel < DARK_THRESHOLD && !ledIsOn) {
    digitalWrite(LED_PIN, HIGH);
    ledIsOn = true;
    Serial.println("It's dark - LED turned ON");
  } else if (lightLevel > BRIGHT_THRESHOLD && ledIsOn) {
    digitalWrite(LED_PIN, LOW);
    ledIsOn = false;
    Serial.println("It's bright - LED turned OFF");
  }
  // Note: if the reading is BETWEEN the two thresholds, we deliberately do
  // nothing - the LED just stays in whatever state it was already in. This
  // "dead zone" between 1300-1700 is what prevents the flickering.

  // ---- 3. Check the emergency button ----
  bool buttonPressed = (digitalRead(BUTTON_PIN) == LOW);
  unsigned long now = millis();

  if (buttonPressed && (now - lastButtonPress > BUTTON_DEBOUNCE_MS)) {
    lastButtonPress = now;
    Serial.println("Button pressed! Triggering emergency alert...");
    sendEmergencyAlert();
  }

  // ---- 4. Occasional status print for debugging ----
  static unsigned long lastStatusPrint = 0;
  if (now - lastStatusPrint > 5000) {  // every 5 seconds
    lastStatusPrint = now;
    Serial.print("Light level: ");
    Serial.print(lightLevel);
    Serial.print(" | GPS fix: ");
    Serial.print(gps.location.isValid() ? "YES" : "NO (waiting...)");
    if (gps.location.isValid()) {
      Serial.print(" | Lat: ");
      Serial.print(gps.location.lat(), 6);
      Serial.print(" Lng: ");
      Serial.print(gps.location.lng(), 6);
    }
    Serial.println();
  }

  delay(50);  // small delay to keep the loop from running too hot
}
