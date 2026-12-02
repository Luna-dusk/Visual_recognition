#ifndef RADAR_TCP_BRIDGE_H
#define RADAR_TCP_BRIDGE_H
#include <stddef.h>
#include <stdint.h>
#include "esp_err.h"

/* Start after Wi-Fi has an IP. The UART producer never waits on a socket. */
esp_err_t radar_tcp_bridge_start(void);
void radar_tcp_bridge_offer(const uint8_t *packet, size_t length);
#endif
