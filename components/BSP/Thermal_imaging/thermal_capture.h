#ifndef THERMAL_CAPTURE_H
#define THERMAL_CAPTURE_H

#include "thermal_frame.h"

typedef struct {
    uint32_t wait_us;
    uint32_t read_us;
    uint32_t dropped_frames;
} thermal_capture_timing_t;

// Continuous temperature mode: wait for a fresh READY edge and validate the
// read window. Never reset the sensor between frames. Publish only on 0.
int thermal_capture_next(thermal_frame_t *frame, thermal_capture_timing_t *timing);

#endif
