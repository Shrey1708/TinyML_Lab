#include <Arduino.h>
#include <string.h>
#include <TensorFlowLite_ESP32.h>

#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model_data.h"

// ---- Tunable parameters (Part D) ----
constexpr int LED_PIN = 2;                  // On-board LED on GPIO2
constexpr float THRESHOLD = 0.80f;          // Tune to 0.70f and 0.90f for experiments
constexpr unsigned long COOLDOWN_MS = 1500; // Minimum time between LED triggers (ms)

// ---- Serial packet framing (matches laptop_kws.py) ----
constexpr uint8_t SYNC_BYTES[4] = {0xAA, 0x55, 'K', 'W'};
constexpr unsigned long FRAME_TIMEOUT_MS = 1000;

// ---- TFLite Micro tensor arena ----
constexpr int kTensorArenaSize = 64 * 1024;
alignas(16) uint8_t tensor_arena[kTensorArenaSize];

namespace {
tflite::ErrorReporter* error_reporter = nullptr;
const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

bool led_on = false;
bool has_triggered = false;
unsigned long last_trigger_ms = 0;
uint8_t sync_pos = 0;
}  // namespace

static bool readPayload(int8_t* dst, int len) {
  int received = 0;
  unsigned long start_ms = millis();
  while (received < len) {
    if (Serial.available() > 0) {
      uint8_t byte_val = static_cast<uint8_t>(Serial.read());
      dst[received++] = static_cast<int8_t>(byte_val);
      start_ms = millis();
    } else if (millis() - start_ms >= FRAME_TIMEOUT_MS) {
      return false;
    } else {
      yield();
    }
  }
  return true;
}

void setup() {
  Serial.begin(115200);
  delay(200);

  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);

  static tflite::MicroErrorReporter micro_error_reporter;
  error_reporter = &micro_error_reporter;

  model = tflite::GetModel(model_tflite);
#ifdef TFLITE_SCHEMA_VERSION
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.print("ERR schema_mismatch=");
    Serial.println(model->version());
    while (true) {
      delay(1000);
    }
  }
#endif

  // Register only the 5 operators used by the KWS CNN model
  static tflite::MicroMutableOpResolver<5> resolver;
  resolver.AddConv2D();
  resolver.AddMaxPool2D();
  resolver.AddReshape();
  resolver.AddFullyConnected();
  resolver.AddSoftmax();

  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensor_arena, kTensorArenaSize, error_reporter);
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("ERR AllocateTensors failed");
    while (true) {
      delay(1000);
    }
  }

  input = interpreter->input(0);
  output = interpreter->output(0);

  if (input->bytes != kFeatureBytes || input->type != kTfLiteInt8 ||
      output->type != kTfLiteInt8) {
    Serial.println("ERR unexpected tensor shape or dtype");
    while (true) {
      delay(1000);
    }
  }

  Serial.print("READY arena_used=");
  Serial.println(interpreter->arena_used_bytes());
}

void loop() {
  while (Serial.available() > 0) {
    uint8_t b = static_cast<uint8_t>(Serial.read());
    if (b == SYNC_BYTES[sync_pos]) {
      sync_pos++;
      if (sync_pos < sizeof(SYNC_BYTES)) {
        continue;
      }
      sync_pos = 0;

      if (!readPayload(input->data.int8, kFeatureBytes)) {
        Serial.println("ERR frame_timeout");
        continue;
      }

      if (interpreter->Invoke() != kTfLiteOk) {
        Serial.println("ERR invoke_failed");
        continue;
      }

      int best_idx = 0;
      float best_score = -1.0f;
      for (int i = 0; i < kNumLabels; i++) {
        float score = (output->data.int8[i] - kOutputZeroPoint) * kOutputScale;
        if (score > best_score) {
          best_score = score;
          best_idx = i;
        }
      }

      const char* label = kLabels[best_idx];
      const char* note = "";
      bool is_on = (strcmp(label, "on") == 0);
      bool is_off = (strcmp(label, "off") == 0);

      if (is_on || is_off) {
        if (best_score >= THRESHOLD) {
          unsigned long now = millis();
          if (!has_triggered || (now - last_trigger_ms >= COOLDOWN_MS)) {
            led_on = is_on;
            digitalWrite(LED_PIN, led_on ? HIGH : LOW);
            has_triggered = true;
            last_trigger_ms = now;
            note = "[triggered]";
          } else {
            note = "[cooldown]";
          }
        } else {
          note = "[below_thresh]";
        }
      }

      Serial.print(label);
      Serial.print(" ");
      Serial.print(best_score, 2);
      Serial.print(" LED=");
      Serial.print(led_on ? "ON" : "OFF");
      if (note[0] != '\0') {
        Serial.print(" ");
        Serial.print(note);
      }
      Serial.println();
    } else {
      sync_pos = (b == SYNC_BYTES[0]) ? 1 : 0;
    }
  }
  delay(2);
}
