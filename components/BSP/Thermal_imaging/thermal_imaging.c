#include "thermal_imaging.h"
#include "thermal_config.h"
#include "thermal_frame.h"
#include "thermal_capture.h"
#include "mlx90642_port.h"
#include "MLX90642.h"

#include <inttypes.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include "esp_log.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"

static const char *TAG = "Thermal_imaging";
static SemaphoreHandle_t s_lock;
static TaskHandle_t s_task;
static thermal_frame_t s_latest;
static thermal_frame_t s_incoming; // Acquisition task only.
static thermal_frame_t s_http_frame; // Existing web server task only.
static char s_json[THERMAL_JSON_CAPACITY];
static uint16_t s_defective_pixels[4];
static size_t s_defective_count;
static struct {
    bool ready;
    uint32_t frames;
    uint32_t errors;
    unsigned int fps_x10;
    uint32_t wait_us;
    uint32_t read_us;
    uint32_t cycle_us;
    uint32_t dropped_frames;
    unsigned int refresh_hz;
    uint16_t app_config;
    int mlx_error;
    esp_err_t i2c_error;
    uint8_t firmware[3];
} s_stats;

static void unavailable(int code, esp_err_t i2c_error)
{
    xSemaphoreTake(s_lock, portMAX_DELAY);
    bool changed = s_stats.ready || s_stats.mlx_error != code || s_stats.i2c_error != i2c_error;
    s_stats.ready = false;
    s_stats.fps_x10 = 0;
    s_stats.mlx_error = code;
    s_stats.i2c_error = i2c_error;
    if (i2c_error != ESP_ERR_NOT_FOUND) ++s_stats.errors;
    xSemaphoreGive(s_lock);
    if (!changed) return;
    if (i2c_error == ESP_ERR_NOT_FOUND) {
        ESP_LOGI(TAG, "MLX90642 not connected; RGB remains available. Checking again every %d ms",
                 THERMAL_RETRY_MS);
        return;
    }
    ESP_LOGW(TAG, "MLX90642 unavailable: library=%d, I2C=%s; check 3.3V, SDA GPIO%d / SCL GPIO%d, pull-ups. Retry in %d ms",
             code, esp_err_to_name(i2c_error), THERMAL_PIN_SDA, THERMAL_PIN_SCL, THERMAL_RETRY_MS);
}

static int sensor_setup(uint8_t firmware[3], uint16_t settings[3])
{
    int rc = MLX90642_WakeUp(THERMAL_I2C_ADDRESS);
    if (rc < 0) return rc;
    MLX90642_Wait_ms(600);
    // Read firmware explicitly: upstream GetFWver uses its buffer even on I2C failure.
    uint16_t fw[2];
    rc = MLX90642_I2CRead(THERMAL_I2C_ADDRESS, MLX90642_FW_VER_ADDRESS1, 2, fw);
    if (rc < 0) return rc;
    firmware[0] = fw[0] >> 8;
    firmware[1] = fw[1] & 0xff;
    firmware[2] = fw[1] >> 8;
    if (firmware[0] == 0 || fw[0] == 0xffff || fw[1] == 0xffff ||
        (firmware[0] == 1 && (firmware[1] < 16 || (firmware[1] == 16 && firmware[2] < 5)))) {
        ESP_LOGE(TAG, "Sensor configuration requires firmware >= 1.16.5; got %u.%u.%u",
                 firmware[0], firmware[1], firmware[2]);
        return -MLX90642_INVAL_VAL_ERR;
    }
    s_defective_count = 0;
    if (firmware[0] == 1 && firmware[1] < 18) {
        uint16_t defects[4];
        rc = MLX90642_I2CRead(THERMAL_I2C_ADDRESS, 0xF078, 4, defects);
        if (rc < 0) return rc;
        for (size_t i = 0; i < 4 && defects[i] != 0xffff; ++i) {
            uint16_t index = defects[i] & 0x7fff;
            if (index >= THERMAL_PIXELS) return -MLX90642_INVAL_VAL_ERR;
            s_defective_pixels[s_defective_count++] = index;
        }
    }
    // Continuous mode overlaps analog conversion with temperature calculation.
    // Re-triggering each frame in step mode serializes those ~62.5 + 64 ms stages.
    // Only write EEPROM when a setting actually differs, including after a retry.
    rc = MLX90642_GetMeasMode(THERMAL_I2C_ADDRESS);
    if (rc < 0) return rc;
    if (rc != MLX90642_CONT_MEAS_MODE) {
        rc = MLX90642_SetMeasMode(THERMAL_I2C_ADDRESS, MLX90642_CONT_MEAS_MODE);
        if (rc < 0) return rc;
    }
    rc = MLX90642_GetOutputFormat(THERMAL_I2C_ADDRESS);
    if (rc < 0) return rc;
    if (rc != MLX90642_TEMPERATURE_OUTPUT) {
        rc = MLX90642_SetOutputFormat(THERMAL_I2C_ADDRESS, MLX90642_TEMPERATURE_OUTPUT);
        if (rc < 0) return rc;
    }
    rc = MLX90642_GetRefreshRate(THERMAL_I2C_ADDRESS);
    if (rc < 0) return rc;
    if (rc != THERMAL_REFRESH_RATE) {
        rc = MLX90642_SetRefreshRate(THERMAL_I2C_ADDRESS, THERMAL_REFRESH_RATE);
        if (rc < 0) return rc;
    }
    // Read actual EEPROM values together: refresh, emissivity, application.
    // Do not report the requested refresh rate as if it were a readback.
    rc = MLX90642_I2CRead(THERMAL_I2C_ADDRESS, MLX90642_REFRESH_RATE_ADDRESS, 3, settings);
    if (rc < 0) return rc;
    if ((settings[0] & MLX90642_REFRESH_RATE_MASK) != THERMAL_REFRESH_RATE ||
        (settings[2] & (MLX90642_MEAS_MODE_MASK | MLX90642_OUTPUT_FORMAT_MASK)) != 0) {
        ESP_LOGE(TAG, "Configuration readback mismatch: refresh=0x%04x application=0x%04x",
                 (unsigned int)settings[0], (unsigned int)settings[2]);
        return -MLX90642_INVAL_VAL_ERR;
    }
    // One initial sync only. The capture loop discards this possibly old frame
    // and synchronizes to a fresh READY edge without restarting measurements.
    return MLX90642_Init(THERMAL_I2C_ADDRESS);
}

static void acquisition_task(void *arg)
{
    (void)arg;
    for (;;) {
        esp_err_t err = mlx90642_port_start();
        uint8_t firmware[3] = {0};
        uint16_t settings[3] = {0};
        int rc = err == ESP_OK ? sensor_setup(firmware, settings) : -MLX90642_NACK_ERR;
        xSemaphoreTake(s_lock, portMAX_DELAY);
        memcpy(s_stats.firmware, firmware, sizeof(firmware));
        s_stats.refresh_hz = rc == 0 ? 1U << ((settings[0] & MLX90642_REFRESH_RATE_MASK) - 1) : 0;
        s_stats.app_config = settings[2];
        xSemaphoreGive(s_lock);
        if (rc < 0) {
            unavailable(rc, err == ESP_OK ? mlx90642_port_last_error() : err);
            mlx90642_port_stop();
            vTaskDelay(pdMS_TO_TICKS(THERMAL_RETRY_MS));
            continue;
        }
        ESP_LOGI(TAG, "MLX90642BCB initialized: firmware %u.%u.%u, 32x24, %dHz continuous measurement, I2C %dHz, SDA=%d SCL=%d",
                 firmware[0], firmware[1], firmware[2], THERMAL_REFRESH_HZ,
                 THERMAL_I2C_HZ, THERMAL_PIN_SDA, THERMAL_PIN_SCL);
        int64_t window_start = esp_timer_get_time();
        unsigned int window_frames = 0;
        for (;;) {
            const int64_t cycle_start = esp_timer_get_time();
            thermal_capture_timing_t timing;
            rc = thermal_capture_next(&s_incoming, &timing);
            xSemaphoreTake(s_lock, portMAX_DELAY);
            s_stats.dropped_frames += timing.dropped_frames;
            xSemaphoreGive(s_lock);
            if (rc < 0) break;
            thermal_frame_correct_pixels(&s_incoming, s_defective_pixels, s_defective_count);
            int64_t now = esp_timer_get_time();
            ++window_frames;
            xSemaphoreTake(s_lock, portMAX_DELAY);
            s_incoming.sequence = ++s_stats.frames;
            s_latest = s_incoming;
            s_stats.ready = true;
            s_stats.mlx_error = 0;
            s_stats.i2c_error = ESP_OK;
            s_stats.wait_us = timing.wait_us;
            s_stats.read_us = timing.read_us;
            s_stats.cycle_us = (uint32_t)(now - cycle_start);
            if (now - window_start >= 2000000) {
                s_stats.fps_x10 = (unsigned int)((uint64_t)window_frames * 10000000 / (now - window_start));
                window_start = now;
                window_frames = 0;
            }
            xSemaphoreGive(s_lock);
            // Vendor waits also yield; keep a yield between completed frames.
            vTaskDelay(1);
        }
        unavailable(rc, mlx90642_port_last_error());
        mlx90642_port_stop();
        vTaskDelay(pdMS_TO_TICKS(THERMAL_RETRY_MS));
    }
}

static esp_err_t frame_unavailable(httpd_req_t *req, const char *message)
{
    char json[256];
    int len = snprintf(json, sizeof(json), "{\"ready\":false,\"message\":\"%s\"}", message);
    if (len < 0 || (size_t)len >= sizeof(json)) return httpd_resp_send_500(req);
    httpd_resp_set_status(req, "503 Service Unavailable");
    return httpd_resp_send(req, json, len);
}

static esp_err_t frame_handler(httpd_req_t *req)
{
    httpd_resp_set_type(req, "application/json");
    httpd_resp_set_hdr(req, "Cache-Control", "no-store");
    if (!s_lock) return frame_unavailable(req, "热成像采集任务未启动");
    xSemaphoreTake(s_lock, portMAX_DELAY);
    bool ready = s_stats.ready;
    s_http_frame = s_latest;
    xSemaphoreGive(s_lock);
    int64_t now = esp_timer_get_time();
    if (!ready || now - s_http_frame.timestamp_us > (int64_t)THERMAL_STALE_MS * 1000) {
        return frame_unavailable(req, "热成像暂无数据；未连接传感器时可切回 RGB，设备会自动重试");
    }
    size_t len = thermal_frame_json(&s_http_frame, now, s_json, sizeof(s_json));
    if (!len) return httpd_resp_send_500(req);
    // Snapshot and unlock before formatting / sending; network never holds the sensor lock.
    return httpd_resp_send(req, s_json, len);
}

static esp_err_t status_handler(httpd_req_t *req)
{
    bool ready = false;
    uint32_t frames = 0, errors = 0;
    int mlx_error = 0, i2c_error = 0;
    unsigned int fps_x10 = 0;
    uint32_t wait_us = 0, read_us = 0, cycle_us = 0;
    uint32_t dropped_frames = 0;
    unsigned int refresh_hz = 0, app_config = 0;
    uint8_t fw[3] = {0};
    int64_t age = -1;
    if (s_lock) {
        xSemaphoreTake(s_lock, portMAX_DELAY);
        ready = s_stats.ready;
        frames = s_stats.frames;
        errors = s_stats.errors;
        mlx_error = s_stats.mlx_error;
        i2c_error = s_stats.i2c_error;
        fps_x10 = s_stats.fps_x10;
        wait_us = s_stats.wait_us;
        read_us = s_stats.read_us;
        cycle_us = s_stats.cycle_us;
        dropped_frames = s_stats.dropped_frames;
        refresh_hz = s_stats.refresh_hz;
        app_config = s_stats.app_config;
        memcpy(fw, s_stats.firmware, sizeof(fw));
        if (frames) age = (esp_timer_get_time() - s_latest.timestamp_us) / 1000;
        xSemaphoreGive(s_lock);
    }
    ready = ready && age >= 0 && age <= THERMAL_STALE_MS;
    wifi_ap_record_t ap;
    int rssi = esp_wifi_sta_get_ap_info(&ap) == ESP_OK ? ap.rssi : -127;
    char message[256];
    if (ready) {
        snprintf(message, sizeof(message), "热成像已就绪");
    } else if (i2c_error == ESP_ERR_NOT_FOUND) {
        snprintf(message, sizeof(message), "MLX90642 未连接，RGB 可正常使用；设备会自动检测传感器");
    } else if (mlx_error == -MLX90642_INVAL_VAL_ERR && i2c_error == ESP_OK) {
        snprintf(message, sizeof(message), "传感器配置未通过：请查看串口的固件版本和参数错误");
    } else {
        snprintf(message, sizeof(message), "MLX90642 未就绪：检查 3.3V、SDA GPIO%d、SCL GPIO%d，设备会自动重试",
                 THERMAL_PIN_SDA, THERMAL_PIN_SCL);
    }
    char json[768];
    int len = snprintf(json, sizeof(json),
                       "{\"sensor\":\"MLX90642BCB\",\"width\":32,\"height\":24,\"ready\":%s,"
                       "\"frames\":%" PRIu32 ",\"errors\":%" PRIu32 ",\"fps\":%u.%u,\"last_frame_age_ms\":%" PRId64 ","
                       "\"mode\":\"%s\",\"refresh_hz\":%u,\"app_config\":%u,\"i2c_hz\":%d,"
                       "\"dropped_frames\":%" PRIu32 ",\"wait_ms\":%" PRIu32 ",\"read_ms\":%" PRIu32 ",\"cycle_ms\":%" PRIu32 ","
                       "\"mlx_error\":%d,\"i2c_error\":%d,\"firmware\":\"%u.%u.%u\",\"rssi\":%d,"
                       "\"message\":\"%s\"}",
                       ready ? "true" : "false", frames, errors, ready ? fps_x10 / 10 : 0,
                       ready ? fps_x10 % 10 : 0, age, refresh_hz ? "continuous" : "unknown",
                       refresh_hz, app_config, THERMAL_I2C_HZ, dropped_frames,
                       wait_us / 1000, read_us / 1000, cycle_us / 1000,
                       mlx_error, i2c_error, fw[0], fw[1], fw[2], rssi,
                       message);
    if (len < 0 || (size_t)len >= sizeof(json)) return httpd_resp_send_500(req);
    httpd_resp_set_type(req, "application/json");
    httpd_resp_set_hdr(req, "Cache-Control", "no-store");
    return httpd_resp_send(req, json, len);
}

esp_err_t thermal_imaging_start(void)
{
    if (s_task) return ESP_ERR_INVALID_STATE;
    if (!s_lock) s_lock = xSemaphoreCreateMutex();
    if (!s_lock) return ESP_ERR_NO_MEM;
    if (xTaskCreate(acquisition_task, "thermal_acquire", 4096, NULL, 3, &s_task) != pdPASS) {
        // Keep the mutex for handlers already registered on the running page server.
        s_task = NULL;
        return ESP_ERR_NO_MEM;
    }
    return ESP_OK;
}

esp_err_t thermal_imaging_register_handlers(httpd_handle_t server)
{
    const httpd_uri_t routes[] = {
        {.uri = "/thermal/status", .method = HTTP_GET, .handler = status_handler},
        {.uri = "/thermal/frame", .method = HTTP_GET, .handler = frame_handler},
    };
    for (size_t i = 0; i < sizeof(routes) / sizeof(routes[0]); ++i) {
        esp_err_t err = httpd_register_uri_handler(server, &routes[i]);
        if (err != ESP_OK) return err;
    }
    return ESP_OK;
}
