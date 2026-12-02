#ifndef THERMAL_FRAME_H
#define THERMAL_FRAME_H

#include <stddef.h>
#include <stdint.h>

#define THERMAL_WIDTH 32
#define THERMAL_HEIGHT 24
#define THERMAL_PIXELS (THERMAL_WIDTH * THERMAL_HEIGHT)
#define THERMAL_JSON_CAPACITY 8192

typedef struct {
    // Signed sensor words: object temperature * 50, chip temperature * 100.
    uint16_t pixels[THERMAL_PIXELS];
    uint16_t sensor_temperature;
    uint32_t sequence;
    int64_t timestamp_us;
} thermal_frame_t;

// No floating point: also handles negative values between -1 and 0 correctly.
// Returns response length, or 0 on invalid arguments / insufficient capacity.
size_t thermal_frame_json(const thermal_frame_t *frame, int64_t now_us,
                          char *json, size_t capacity);
// Firmware before 1.18.0 does not correct defective pixels internally.
void thermal_frame_correct_pixels(thermal_frame_t *frame, const uint16_t *indices, size_t count);
#endif
