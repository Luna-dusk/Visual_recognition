#ifndef THERMAL_CONFIG_H
#define THERMAL_CONFIG_H

// Free pins in this project's GOOUUU mapping. LED uses GPIO1.
// Use a separate bus from the OV2640 SCCB bus. See README.md before wiring.
#define THERMAL_PIN_SDA 2
#define THERMAL_PIN_SCL 14
#define THERMAL_I2C_ADDRESS 0x66
#define THERMAL_I2C_HZ 400000
#define THERMAL_I2C_TIMEOUT_MS 200
#define THERMAL_REFRESH_RATE MLX90642_REF_RATE_16HZ
#define THERMAL_REFRESH_HZ 16
#define THERMAL_READY_POLL_MS 2
#define THERMAL_READY_TIMEOUT_MS 300
// Require a fresh READY edge, then reject an unusually delayed read.
#define THERMAL_READY_EDGE_MS 6
#define THERMAL_READ_BUDGET_MS 45
#define THERMAL_RETRY_MS 3000
#define THERMAL_STALE_MS 3000

#endif
