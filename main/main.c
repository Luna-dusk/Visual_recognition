#include "wifi.h"
#include "rgb_camera.h"
#include "thermal_imaging.h"
#include "radar_uart_diagnostics.h"
#include "radar_tcp_bridge.h"
#include "esp_log.h"

static const char *TAG = "main";

void app_main(void)
{
    esp_err_t radar_err = radar_uart_diagnostics_start();
    if (radar_err != ESP_OK) {
        ESP_LOGW(TAG, "Radar RX diagnostics unavailable: %s", esp_err_to_name(radar_err));
    }
    ESP_ERROR_CHECK(esp_create_wifi_task());
    ESP_LOGI(TAG, "Waiting for Wi-Fi to obtain an IP address...");
    EventBits_t bits = xEventGroupWaitBits(wifi_get_event_group(),
                                         WIFI_CONNECTED_BIT | WIFI_FAIL_BIT,
                                         pdFALSE, pdFALSE, portMAX_DELAY);
    if (!(bits & WIFI_CONNECTED_BIT)) {
        ESP_LOGE(TAG, "Wi-Fi connection failed; check the 2.4 GHz hotspot and restart");
        return;
    }

    esp_err_t bridge_err = radar_tcp_bridge_start();
    if (bridge_err != ESP_OK) ESP_LOGW(TAG, "Radar TCP unavailable: %s", esp_err_to_name(bridge_err));
    esp_err_t err = rgb_camera_start();
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "Camera preview startup failed: %s (0x%x)",
                 esp_err_to_name(err), (unsigned int)err);
    }
    if (err == ESP_OK) {
        err = thermal_imaging_start();
        if (err != ESP_OK) ESP_LOGW(TAG, "Thermal startup failed: %s", esp_err_to_name(err));
    }
    // app_main may return. Wi-Fi and HTTP server tasks keep running.
}
