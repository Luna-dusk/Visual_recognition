#include "thermal_capture.h"
#include "thermal_config.h"
#include "MLX90642.h"

#include <stdbool.h>
#include "esp_timer.h"

// Datasheet Rev003, table 24: bit 9 marks temperature RAM being overwritten.
// BUSY (bit 0) also covers calculation; at 16 Hz it is high almost all the time
// and does NOT mean the previous complete temperature frame is unreadable.
#define FRAME_UPDATE_MASK 0x0200

int thermal_capture_next(thermal_frame_t *frame, thermal_capture_timing_t *timing)
{
    if (!frame || !timing) return -MLX90642_INVAL_VAL_ERR;
    *timing = (thermal_capture_timing_t){0};
    const int64_t start = esp_timer_get_time();
    int64_t last_not_ready = 0;
    bool saw_not_ready = false;
    for (;;) {
        const int64_t poll_start = esp_timer_get_time();
        if (poll_start - start >= (int64_t)THERMAL_READY_TIMEOUT_MS * 1000) {
            return -MLX90642_TIMEOUT_ERR;
        }
        uint16_t flags;
        int rc = MLX90642_I2CRead(THERMAL_I2C_ADDRESS, MLX90642_FLAGS_ADDRESS, 1, &flags);
        if (rc < 0) return rc;
        if (!(flags & MLX90642_FLAGS_READY_MASK)) {
            last_not_ready = poll_start;
            saw_not_ready = true;
        } else if (!(flags & FRAME_UPDATE_MASK)) {
            const int64_t read_start = esp_timer_get_time();
            if (!saw_not_ready || read_start - last_not_ready > (int64_t)THERMAL_READY_EDGE_MS * 1000) {
                // A latched READY cannot tell us the frame's age. Clear it and
                // wait for a fresh edge, including the initial Init frame.
                uint16_t ignored;
                rc = MLX90642_I2CRead(THERMAL_I2C_ADDRESS, MLX90642_TO_DATA_ADDRESS, 1, &ignored);
                if (rc < 0) return rc;
                ++timing->dropped_frames;
                saw_not_ready = false;
            } else {
                // The first pixel clears READY. New READY / FRAME_UPDATE at
                // the end means RAM changed during the read: discard it.
                rc = MLX90642_GetImage(THERMAL_I2C_ADDRESS, frame->pixels);
                if (rc < 0) return rc;
                rc = MLX90642_I2CRead(THERMAL_I2C_ADDRESS, MLX90642_TA_DATA_ADDRESS, 1,
                                     &frame->sensor_temperature);
                if (rc < 0) return rc;
                const int64_t data_end = esp_timer_get_time();
                rc = MLX90642_I2CRead(THERMAL_I2C_ADDRESS, MLX90642_FLAGS_ADDRESS, 1, &flags);
                if (rc < 0) return rc;
                const int64_t end = esp_timer_get_time();
                if (!(flags & (MLX90642_FLAGS_READY_MASK | FRAME_UPDATE_MASK)) &&
                    end - read_start <= (int64_t)THERMAL_READ_BUDGET_MS * 1000 &&
                    end - start < (int64_t)THERMAL_READY_TIMEOUT_MS * 1000) {
                    frame->timestamp_us = data_end;
                    timing->wait_us = (uint32_t)(read_start - start);
                    timing->read_us = (uint32_t)(end - read_start);
                    return 0;
                }
                ++timing->dropped_frames;
                saw_not_ready = false;
            }
        }
        MLX90642_Wait_ms(THERMAL_READY_POLL_MS);
    }
}
