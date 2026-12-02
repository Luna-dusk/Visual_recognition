#include "radar_uart_diagnostics.h"
#include "sdkconfig.h"

#if CONFIG_RADAR_UART_DIAGNOSTICS

#include <inttypes.h>
#include <stdbool.h>
#include <stdlib.h>

#include "camera_pins.h"
#include "thermal_config.h"
#include "LED.h"
#include "driver/uart.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "radar_stream.h"
#include "radar_tcp_bridge.h"

#define RADAR_RX_GPIO 21
#define RADAR_UART UART_NUM_2
static const char *TAG = "radar_diag";
static QueueHandle_t uart_events;
static radar_stream_t stream;
static bool running;

static void forward_packet(const uint8_t *packet, size_t length, void *context)
{
    (void)context;
    radar_tcp_bridge_offer(packet, length);
}

static bool pin_available(void)
{
    const int reserved[] = {
        LED_GPIO_PIN, THERMAL_PIN_SDA, THERMAL_PIN_SCL,
        RGB_CAM_PIN_PWDN, RGB_CAM_PIN_RESET, RGB_CAM_PIN_XCLK,
        RGB_CAM_PIN_SIOD, RGB_CAM_PIN_SIOC, RGB_CAM_PIN_VSYNC,
        RGB_CAM_PIN_HREF, RGB_CAM_PIN_PCLK, RGB_CAM_PIN_D0,
        RGB_CAM_PIN_D1, RGB_CAM_PIN_D2, RGB_CAM_PIN_D3,
        RGB_CAM_PIN_D4, RGB_CAM_PIN_D5, RGB_CAM_PIN_D6, RGB_CAM_PIN_D7
    };
    for (size_t i = 0; i < sizeof(reserved) / sizeof(reserved[0]); ++i)
        if (reserved[i] == RADAR_RX_GPIO) return false;
    return true;
}

static void receive_task(void *unused)
{
    (void)unused;
    uint8_t chunk[1024];
    uint64_t overruns = 0, uart_errors = 0, previous_frames = 0;
    int64_t last_byte = 0, last_frame = 0, last_report = esp_timer_get_time();
    for (;;) {
        uart_event_t event;
        if (xQueueReceive(uart_events, &event, pdMS_TO_TICKS(20)) == pdTRUE) {
            if (event.type == UART_FIFO_OVF || event.type == UART_BUFFER_FULL) {
                ++overruns;
                uart_flush_input(RADAR_UART);
                xQueueReset(uart_events);
                radar_stream_discard_partial(&stream);
            } else if (event.type == UART_FRAME_ERR || event.type == UART_PARITY_ERR || event.type == UART_BREAK) {
                ++uart_errors;
            }
        }
        int count;
        while ((count = uart_read_bytes(RADAR_UART, chunk, sizeof(chunk), 0)) > 0) {
            int64_t now = esp_timer_get_time();
            if (last_byte && now - last_byte > 500000) radar_stream_discard_partial(&stream);
            radar_stream_feed(&stream, chunk, (size_t)count);
            last_byte = now;
        }
        int64_t now = esp_timer_get_time();
        if (last_byte && now - last_byte > 500000) radar_stream_discard_partial(&stream);
        if (stream.stats.frames != previous_frames) {
            previous_frames = stream.stats.frames;
            last_frame = now;
        }
        if (now - last_report >= 1000000) {
            radar_stream_stats_t *s = &stream.stats;
            ESP_LOGI(TAG, "RX=21 bytes=%" PRIu64 " frames=%" PRIu64 " points=%" PRIu64
                     " range_frames=%" PRIu64 " bins=%" PRIu64 " gaps=%" PRIu64
                     " duplicate=%" PRIu64 " backward=%" PRIu64 " invalid=%" PRIu64
                     " truncated=%" PRIu64 " overruns=%" PRIu64 " uart_errors=%" PRIu64
                     " age_ms=%" PRIi64,
                     s->bytes_received, s->frames, s->points, s->range_frames,
                     s->last_range_bins, s->frame_gaps, s->duplicate_frames,
                     s->backward_frames, s->invalid_packets, s->truncated_packets,
                     overruns, uart_errors, last_frame ? (now - last_frame) / 1000 : (int64_t)-1);
            last_report = now;
        }
    }
}

esp_err_t radar_uart_diagnostics_start(void)
{
    if (running) return ESP_OK;
    if (!pin_available()) return ESP_ERR_INVALID_ARG;
    uint8_t *buffer = heap_caps_malloc(RADAR_PACKET_CAPACITY, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!buffer) return ESP_ERR_NO_MEM;
    radar_stream_init(&stream, buffer);
    radar_stream_set_callback(&stream, forward_packet, NULL);
    uart_config_t config = {
        .baud_rate = 921600, .data_bits = UART_DATA_8_BITS,
        .parity = UART_PARITY_DISABLE, .stop_bits = UART_STOP_BITS_1,
        .flow_ctrl = UART_HW_FLOWCTRL_DISABLE, .source_clk = UART_SCLK_DEFAULT
    };
    esp_err_t err = uart_param_config(RADAR_UART, &config);
    if (err != ESP_OK) goto free_buffer;
    // UART_PIN_NO_CHANGE does not assign any TX/RTS/CTS GPIO; this module never transmits.
    err = uart_set_pin(RADAR_UART, UART_PIN_NO_CHANGE, RADAR_RX_GPIO,
                       UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE);
    if (err != ESP_OK) goto free_buffer;
    err = uart_driver_install(RADAR_UART, 16384, 0, 20, &uart_events, 0);
    if (err != ESP_OK) goto free_buffer;
    if (xTaskCreatePinnedToCore(receive_task, "radar_rx_diag", 4096, NULL, 12, NULL, 1) != pdPASS) {
        uart_driver_delete(RADAR_UART);
        err = ESP_ERR_NO_MEM;
        goto free_buffer;
    }
    running = true;
    ESP_LOGI(TAG, "UART2 RX-only enabled: GPIO21, 921600 8N1; radar configuration remains on PC USB");
    return ESP_OK;

free_buffer:
    free(buffer);
    return err;
}

#else

esp_err_t radar_uart_diagnostics_start(void)
{
    return ESP_OK;
}

#endif
