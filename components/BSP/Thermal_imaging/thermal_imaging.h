#ifndef THERMAL_IMAGING_H
#define THERMAL_IMAGING_H

#include "esp_err.h"
#include "esp_http_server.h"

#ifdef __cplusplus
extern "C" {
#endif

// Starts a background MLX90642 acquisition task; absent hardware is retried.
// Call once after RGB initialization so its SCCB bus has already been assigned.
esp_err_t thermal_imaging_start(void);

// Adds /thermal/status and /thermal/frame to the existing page server.
// Safe even when thermal startup fails: endpoints then report unavailable.
esp_err_t thermal_imaging_register_handlers(httpd_handle_t server);

#ifdef __cplusplus
}
#endif
#endif
