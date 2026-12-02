#ifndef RADAR_UART_DIAGNOSTICS_H
#define RADAR_UART_DIAGNOSTICS_H

#include "esp_err.h"

/* Default disabled. When enabled, routes only UART2 RX to GPIO21; no radar TX. */
esp_err_t radar_uart_diagnostics_start(void);

#endif
