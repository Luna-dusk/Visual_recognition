#include "thermal_frame.h"

#include <inttypes.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>

static bool append(char *json, size_t capacity, size_t *used, const char *format, ...)
{
    if (*used >= capacity) return false;
    va_list args;
    va_start(args, format);
    int n = vsnprintf(json + *used, capacity - *used, format, args);
    va_end(args);
    if (n < 0 || (size_t)n >= capacity - *used) return false;
    *used += (size_t)n;
    return true;
}

static int32_t signed_word(uint16_t value)
{
    return value < 0x8000 ? (int32_t)value : (int32_t)value - 65536;
}

static bool temperature(char *json, size_t capacity, size_t *used, int32_t centicelsius)
{
    const char *sign = centicelsius < 0 ? "-" : "";
    int32_t magnitude = centicelsius < 0 ? -centicelsius : centicelsius;
    return append(json, capacity, used, "%s%" PRId32 ".%02" PRId32,
                  sign, magnitude / 100, magnitude % 100);
}

size_t thermal_frame_json(const thermal_frame_t *frame, int64_t now_us,
                          char *json, size_t capacity)
{
    if (!frame || !json || !capacity) return 0;
    size_t used = 0;
    int64_t age = now_us > frame->timestamp_us ? (now_us - frame->timestamp_us) / 1000 : 0;
    if (!append(json, capacity, &used,
                "{\"width\":%d,\"height\":%d,\"sequence\":%" PRIu32 ",\"age_ms\":%" PRId64 ",\"sensor_temperature\":",
                THERMAL_WIDTH, THERMAL_HEIGHT, frame->sequence, age) ||
        !temperature(json, capacity, &used, signed_word(frame->sensor_temperature)) ||
        !append(json, capacity, &used, ",\"temperatures\":[")) return 0;
    for (size_t i = 0; i < THERMAL_PIXELS; ++i) {
        if (i && !append(json, capacity, &used, ",")) return 0;
        if (!temperature(json, capacity, &used, signed_word(frame->pixels[i]) * 2)) return 0;
    }
    if (!append(json, capacity, &used, "]}")) return 0;
    return used;
}

static bool defective(size_t index, const uint16_t *indices, size_t count)
{
    for (size_t i = 0; i < count; ++i) if (indices[i] == index) return true;
    return false;
}

void thermal_frame_correct_pixels(thermal_frame_t *frame, const uint16_t *indices, size_t count)
{
    if (!frame || !indices || count > 4) return;
    for (size_t i = 0; i < count; ++i) {
        size_t pixel = indices[i];
        if (pixel >= THERMAL_PIXELS) continue;
        size_t x = pixel % THERMAL_WIDTH, y = pixel / THERMAL_WIDTH;
        int32_t sum = 0;
        unsigned int neighbors = 0;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                int nx = (int)x + dx, ny = (int)y + dy;
                if ((!dx && !dy) || nx < 0 || nx >= THERMAL_WIDTH || ny < 0 || ny >= THERMAL_HEIGHT) continue;
                size_t n = (size_t)ny * THERMAL_WIDTH + nx;
                if (defective(n, indices, count)) continue;
                sum += signed_word(frame->pixels[n]);
                ++neighbors;
            }
        }
        if (neighbors) frame->pixels[pixel] = (uint16_t)(sum / (int32_t)neighbors);
    }
}
