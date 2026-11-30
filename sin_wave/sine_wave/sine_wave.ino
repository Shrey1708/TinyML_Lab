// TinyML Hello World on ESP32: sine wave model from Colab
// Put model_data.h (renamed from model_data_float.h or model_data_int8.h)
// in the same folder as this .ino file.

#include <TensorFlowLite_ESP32.h>
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "model_data.h"


// 0 = you copied model_data_float.h
// 1 = you copied model_data_int8.h
#define USE_INT8 0

namespace {
const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

constexpr int kArenaSize = 4 * 1024;      // working memory for the model
alignas(16) uint8_t tensor_arena[kArenaSize];

float x = 0.0f;

// LED that shows the model output (GPIO 2 = blue onboard LED on most ESP32 boards)
constexpr int kLedPin = 2;
}

void setup() {
  Serial.begin(115200);
  pinMode(kLedPin, OUTPUT);
  delay(500);

  model = tflite::GetModel(model_tflite);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("Model schema version mismatch");
    while (true) delay(1000);
  }

  // Only the ops this model uses (Dense + ReLU become FULLY_CONNECTED)
  static tflite::MicroMutableOpResolver<3> resolver;
  resolver.AddFullyConnected();
  resolver.AddQuantize();
  resolver.AddDequantize();

  // This library version needs an error reporter (prints errors to Serial)
  static tflite::MicroErrorReporter micro_error_reporter;
  tflite::ErrorReporter* error_reporter = &micro_error_reporter;

  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensor_arena, kArenaSize,
      error_reporter, nullptr, nullptr);
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("AllocateTensors failed: make kArenaSize bigger");
    while (true) delay(1000);
  }

  input = interpreter->input(0);
  output = interpreter->output(0);
  Serial.println("Model ready");
}

void loop() {
#if USE_INT8
  // float -> int8: q = round(x / scale) + zero_point
  int q = (int)roundf(x / kInputScale) + kInputZeroPoint;
  if (q < -128) q = -128;
  if (q > 127) q = 127;
  input->data.int8[0] = (int8_t)q;
#else
  input->data.f[0] = x;
#endif

  if (interpreter->Invoke() != kTfLiteOk) {
    Serial.println("Invoke failed");
    return;
  }

#if USE_INT8
  // int8 -> float: y = (q - zero_point) * scale
  float y = (output->data.int8[0] - kOutputZeroPoint) * kOutputScale;
#else
  float y = output->data.f[0];
#endif

  // Standalone show: LED brightness follows the model (-1..1 -> 0..255)
  int brightness = (int)((y + 1.0f) * 127.5f);
  if (brightness < 0) brightness = 0;
  if (brightness > 255) brightness = 255;
  analogWrite(kLedPin, brightness);

  // With laptop: open Tools > Serial Plotter to see both curves
  Serial.printf("model:%.3f,real:%.3f\n", y, sinf(x));

  x += 0.05f;
  if (x > 2.0f * PI) x = 0.0f;
  delay(20);
}
