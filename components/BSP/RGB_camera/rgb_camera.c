#include "rgb_camera.h"
#include "camera_pins.h"
#include "thermal_imaging.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include "esp_heap_caps.h"
#include "esp_wifi.h"
#include "lwip/sockets.h"
#include "lwip/tcp.h"
#include "driver/gpio.h"
#include "esp_camera.h"
#include "esp_http_server.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_psram.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"

#define STREAM_BOUNDARY "ov2640frame"
static const char *TAG = "RGB_camera";
static const char STREAM_TYPE[] = "multipart/x-mixed-replace;boundary=" STREAM_BOUNDARY;
static const char BOUNDARY[] = "\r\n--" STREAM_BOUNDARY "\r\n";
static httpd_handle_t s_web_server;
static httpd_handle_t s_stream_server;
static SemaphoreHandle_t s_frame_lock;
static bool s_psram;
static unsigned int s_width;
static unsigned int s_height;
static bool s_clear_mode;
static uint8_t *s_tx_buffer;
static size_t s_tx_capacity;
// Only the stream server task uses the transmit buffer.
static portMUX_TYPE s_stats_lock = portMUX_INITIALIZER_UNLOCKED;
typedef struct {
    bool active;
    uint32_t frames;
    uint32_t errors;
    unsigned int fps_x10;
    unsigned int frame_bytes;
    unsigned int send_ms;
    unsigned int send_kbps;
    unsigned int capture_age_ms;
    int64_t last_frame_us;
} stream_stats_t;
static stream_stats_t s_stats;

extern const unsigned char camera_web_start[] asm("_binary_camera_web_html_start");
extern const unsigned char camera_web_end[] asm("_binary_camera_web_html_end");

static esp_err_t validate_pins(void)
{
    const int pins[] = {
        RGB_CAM_PIN_XCLK, RGB_CAM_PIN_SIOD, RGB_CAM_PIN_SIOC,
        RGB_CAM_PIN_D0, RGB_CAM_PIN_D1, RGB_CAM_PIN_D2, RGB_CAM_PIN_D3,
        RGB_CAM_PIN_D4, RGB_CAM_PIN_D5, RGB_CAM_PIN_D6, RGB_CAM_PIN_D7,
        RGB_CAM_PIN_VSYNC, RGB_CAM_PIN_HREF, RGB_CAM_PIN_PCLK,
        RGB_CAM_PIN_PWDN, RGB_CAM_PIN_RESET,
    };
    const size_t required = 14;
    const size_t count = sizeof(pins) / sizeof(pins[0]);
    for (size_t i = 0; i < count; ++i) {
        if (i >= required && pins[i] == -1) {
            continue;
        }
        if (!GPIO_IS_VALID_GPIO(pins[i]) ||
            ((i < 3 || i >= required) && !GPIO_IS_VALID_OUTPUT_GPIO(pins[i]))) {
            ESP_LOGE(TAG, "Invalid camera GPIO %d; check camera_pins.h", pins[i]);
            return ESP_ERR_INVALID_ARG;
        }
        for (size_t j = 0; j < i; ++j) {
            if (pins[i] == pins[j]) {
                ESP_LOGE(TAG, "Duplicate camera GPIO %d", pins[i]);
                return ESP_ERR_INVALID_ARG;
            }
        }
    }
    return ESP_OK;
}

static esp_err_t init_camera(void)
{
    esp_err_t err = validate_pins();
    if (err != ESP_OK) {
        return err;
    }
    s_psram = esp_psram_is_initialized();
    camera_config_t config = {
        .pin_pwdn = RGB_CAM_PIN_PWDN,
        .pin_reset = RGB_CAM_PIN_RESET,
        .pin_xclk = RGB_CAM_PIN_XCLK,
        .pin_sccb_sda = RGB_CAM_PIN_SIOD,
        .pin_sccb_scl = RGB_CAM_PIN_SIOC,
        .pin_d0 = RGB_CAM_PIN_D0, .pin_d1 = RGB_CAM_PIN_D1,
        .pin_d2 = RGB_CAM_PIN_D2, .pin_d3 = RGB_CAM_PIN_D3,
        .pin_d4 = RGB_CAM_PIN_D4, .pin_d5 = RGB_CAM_PIN_D5,
        .pin_d6 = RGB_CAM_PIN_D6, .pin_d7 = RGB_CAM_PIN_D7,
        .pin_vsync = RGB_CAM_PIN_VSYNC,
        .pin_href = RGB_CAM_PIN_HREF,
        .pin_pclk = RGB_CAM_PIN_PCLK,
        .xclk_freq_hz = RGB_CAM_XCLK_HZ,
        .ledc_timer = LEDC_TIMER_0,
        .ledc_channel = LEDC_CHANNEL_0,
        .pixel_format = PIXFORMAT_JPEG,
        .frame_size = s_psram ? FRAMESIZE_VGA : FRAMESIZE_QVGA,
        .jpeg_quality = RGB_CAM_JPEG_QUALITY,
        .jpeg_buffer_size = s_psram ? RGB_CAM_JPEG_BUFFER_SIZE : RGB_CAM_DRAM_BUFFER_SIZE,
        .fb_count = s_psram ? 2 : 1,
        .fb_location = s_psram ? CAMERA_FB_IN_PSRAM : CAMERA_FB_IN_DRAM,
        .grab_mode = s_psram ? CAMERA_GRAB_LATEST : CAMERA_GRAB_WHEN_EMPTY,
    };
    ESP_LOGI(TAG, "Initializing OV2640: XCLK=%d, SCCB=%d/%d, PSRAM=%s",
             RGB_CAM_PIN_XCLK, RGB_CAM_PIN_SIOD, RGB_CAM_PIN_SIOC,
             s_psram ? "enabled" : "unavailable");
    err = esp_camera_init(&config);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "Camera init failed: %s (0x%x). Check pin map and camera cable.",
                 esp_err_to_name(err), (unsigned int)err);
        return err;
    }
    sensor_t *sensor = esp_camera_sensor_get();
    if (!sensor || sensor->id.PID != OV2640_PID) {
        ESP_LOGE(TAG, "Expected OV2640; detected sensor PID=0x%x",
                 sensor ? (unsigned int)sensor->id.PID : 0);
        esp_camera_deinit();
        return ESP_ERR_NOT_SUPPORTED;
    }
    if (sensor->set_framesize(sensor, FRAMESIZE_QVGA) != 0 ||
        sensor->set_hmirror(sensor, RGB_CAM_HMIRROR) != 0 ||
        sensor->set_vflip(sensor, RGB_CAM_VFLIP) != 0) {
        esp_camera_deinit();
        return ESP_FAIL;
    }
    // Discard frames queued while the sensor was switching from VGA to QVGA.
    for (int i = 0; i < 2; ++i) {
        camera_fb_t *old = esp_camera_fb_get();
        if (old) esp_camera_fb_return(old);
    }
    // Validate the first actual frame before advertising a working preview.
    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) {
        ESP_LOGE(TAG, "First frame capture failed; check DVP GPIOs and camera cable");
        esp_camera_deinit();
        return ESP_FAIL;
    }
    bool valid = fb->format == PIXFORMAT_JPEG && fb->len > 0;
    s_width = (unsigned int)fb->width;
    s_height = (unsigned int)fb->height;
    esp_camera_fb_return(fb);
    if (!valid) {
        esp_camera_deinit();
        return ESP_FAIL;
    }
    ESP_LOGI(TAG, "OV2640 ready: %ux%u JPEG, %u frame buffer(s)",
             s_width, s_height, (unsigned int)config.fb_count);
    return ESP_OK;
}

static esp_err_t index_handler(httpd_req_t *req)
{
    httpd_resp_set_type(req, "text/html; charset=utf-8");
    httpd_resp_set_hdr(req, "Cache-Control", "no-store");
    // EMBED_TXTFILES adds a final NUL byte, which is not part of the response.
    return httpd_resp_send(req, (const char *)camera_web_start,
                          camera_web_end - camera_web_start - 1);
}

static esp_err_t status_handler(httpd_req_t *req)
{
    stream_stats_t stats;
    unsigned int width, height;
    bool clear;
    portENTER_CRITICAL(&s_stats_lock);
    stats = s_stats;
    width = s_width;
    height = s_height;
    clear = s_clear_mode;
    portEXIT_CRITICAL(&s_stats_lock);
    wifi_ap_record_t ap;
    int rssi = esp_wifi_sta_get_ap_info(&ap) == ESP_OK ? ap.rssi : -127;
    int64_t age_ms = stats.last_frame_us ? (esp_timer_get_time() - stats.last_frame_us) / 1000 : -1;
    char json[512];
    int len = snprintf(json, sizeof(json),
        "{\"width\":%u,\"height\":%u,\"max_fps\":%d,\"psram\":%s,"
        "\"mode\":\"%s\",\"quality\":%d,\"active\":%s,\"frames\":%lu,"
        "\"fps\":%.1f,\"frame_bytes\":%u,\"send_ms\":%u,\"capture_age_ms\":%u,"
        "\"send_kbps\":%u,\"tcp_send_buffer\":%d,\"internal_free\":%u,"
        "\"last_frame_age_ms\":%lld,\"errors\":%lu,\"rssi\":%d}",
        width, height, RGB_CAM_MAX_FPS, s_psram ? "true" : "false",
        clear ? "clear" : "fast", clear ? RGB_CAM_CLEAR_QUALITY : RGB_CAM_JPEG_QUALITY,
        stats.active ? "true" : "false", (unsigned long)stats.frames,
        stats.fps_x10 / 10.0, stats.frame_bytes, stats.send_ms, stats.capture_age_ms,
        stats.send_kbps, CONFIG_LWIP_TCP_SND_BUF_DEFAULT,
        (unsigned int)heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT),
        (long long)age_ms, (unsigned long)stats.errors, rssi);
    if (len < 0 || len >= (int)sizeof(json)) return httpd_resp_send_500(req);
    httpd_resp_set_type(req, "application/json");
    httpd_resp_set_hdr(req, "Cache-Control", "no-store");
    return httpd_resp_send(req, json, len);
}

static esp_err_t mode_handler(httpd_req_t *req)
{
    char query[48], mode[12];
    if (httpd_req_get_url_query_str(req, query, sizeof(query)) != ESP_OK ||
        httpd_query_key_value(query, "mode", mode, sizeof(mode)) != ESP_OK ||
        (strcmp(mode, "fast") != 0 && strcmp(mode, "clear") != 0)) {
        return httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "mode must be fast or clear");
    }
    bool clear = strcmp(mode, "clear") == 0;
    if (clear && !s_psram) {
        return httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "VGA requires PSRAM");
    }
    if (xSemaphoreTake(s_frame_lock, pdMS_TO_TICKS(2000)) != pdTRUE) {
        httpd_resp_set_status(req, "503 Service Unavailable");
        return httpd_resp_send(req, "Camera busy", HTTPD_RESP_USE_STRLEN);
    }
    sensor_t *sensor = esp_camera_sensor_get();
    bool previous = s_clear_mode;
    int rc = sensor->set_framesize(sensor, clear ? FRAMESIZE_VGA : FRAMESIZE_QVGA);
    if (rc == 0) rc = sensor->set_quality(sensor, clear ? RGB_CAM_CLEAR_QUALITY : RGB_CAM_JPEG_QUALITY);
    if (rc != 0) {
        // Restore both settings if either SCCB operation failed.
        sensor->set_framesize(sensor, previous ? FRAMESIZE_VGA : FRAMESIZE_QVGA);
        sensor->set_quality(sensor, previous ? RGB_CAM_CLEAR_QUALITY : RGB_CAM_JPEG_QUALITY);
    }
    // No consumer holds a driver buffer during sensor reconfiguration.
    // Discard the queued frame and a transition frame before resuming.
    for (int i = 0; i < 2; ++i) {
        camera_fb_t *fb = esp_camera_fb_get();
        if (fb) esp_camera_fb_return(fb);
    }
    if (rc == 0) {
        portENTER_CRITICAL(&s_stats_lock);
        s_clear_mode = clear;
        s_width = clear ? 640 : 320;
        s_height = clear ? 480 : 240;
        portEXIT_CRITICAL(&s_stats_lock);
        ESP_LOGI(TAG, "Preview mode: %s (%ux%u)", clear ? "clear" : "fast", s_width, s_height);
    }
    xSemaphoreGive(s_frame_lock);
    return rc == 0 ? status_handler(req) : httpd_resp_send_500(req);
}

// Copy before network I/O: a slow client must not hold the driver's buffers.
static esp_err_t copy_frame(uint8_t *dst, size_t capacity, size_t *len, unsigned int *age_ms)
{
    if (xSemaphoreTake(s_frame_lock, pdMS_TO_TICKS(2000)) != pdTRUE) return ESP_ERR_TIMEOUT;
    camera_fb_t *fb = esp_camera_fb_get();
    esp_err_t err = ESP_FAIL;
    if (fb) {
        if (fb->format == PIXFORMAT_JPEG && fb->len > 0 && fb->len <= capacity) {
            int64_t stamp = (int64_t)fb->timestamp.tv_sec * 1000000 + fb->timestamp.tv_usec;
            int64_t age = esp_timer_get_time() - stamp;
            *age_ms = age > 0 ? (unsigned int)(age / 1000) : 0;
            *len = fb->len;
            memcpy(dst, fb->buf, fb->len);
            err = ESP_OK;
        } else {
            ESP_LOGW(TAG, "Invalid/oversized JPEG: %u bytes (capacity %u)",
                     (unsigned int)fb->len, (unsigned int)capacity);
        }
        esp_camera_fb_return(fb);
    }
    xSemaphoreGive(s_frame_lock);
    return err;
}

static esp_err_t capture_handler(httpd_req_t *req)
{
    uint8_t *snapshot = heap_caps_malloc(s_tx_capacity, MALLOC_CAP_8BIT |
                                        (s_psram ? MALLOC_CAP_SPIRAM : MALLOC_CAP_INTERNAL));
    if (!snapshot) return httpd_resp_send_500(req);
    size_t len = 0;
    unsigned int age_ms = 0;
    esp_err_t err = copy_frame(snapshot, s_tx_capacity, &len, &age_ms);
    if (err == ESP_OK) {
        httpd_resp_set_type(req, "image/jpeg");
        httpd_resp_set_hdr(req, "Cache-Control", "no-store");
        httpd_resp_set_hdr(req, "Content-Disposition", "attachment; filename=ov2640.jpg");
        err = httpd_resp_send(req, (const char *)snapshot, len);
    } else {
        err = httpd_resp_send_500(req);
    }
    free(snapshot);
    return err;
}

// The socket timeout measures a blocked write, not the total frame duration.
// A large JPEG must finish even when it takes several partial writes.
static int stream_send(httpd_handle_t hd, int fd, const char *buf, size_t len, int flags)
{
    (void)hd;
    int sent;
    do {
        sent = send(fd, buf, len, flags);
    } while (sent < 0 && errno == EINTR);
    if (sent > 0) return sent;
    // httpd_send_all() cannot make progress on zero; never return zero to it.
    if (sent == 0) return HTTPD_SOCK_ERR_FAIL;
    return errno == EAGAIN || errno == EWOULDBLOCK ? HTTPD_SOCK_ERR_TIMEOUT : HTTPD_SOCK_ERR_FAIL;
}

static esp_err_t stream_handler(httpd_req_t *req)
{
    int fd = httpd_req_to_sockfd(req);
    int nodelay = 1;
    if (setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay)) != 0) {
        ESP_LOGW(TAG, "Cannot enable TCP_NODELAY");
    }
    esp_err_t err = httpd_sess_set_send_override(req->handle, fd, stream_send);
    if (err != ESP_OK) return err;
    err = httpd_resp_set_type(req, STREAM_TYPE);
    if (err != ESP_OK) return err;
    httpd_resp_set_hdr(req, "Cache-Control", "no-store");
    portENTER_CRITICAL(&s_stats_lock);
    s_stats.active = true;
    s_stats.fps_x10 = 0;
    s_stats.send_kbps = 0;
    portEXIT_CRITICAL(&s_stats_lock);
    ESP_LOGI(TAG, "MJPEG viewer connected: TCP send buffer=%d bytes", CONFIG_LWIP_TCP_SND_BUF_DEFAULT);
    int64_t window_start = esp_timer_get_time();
    unsigned int window_frames = 0;
    uint64_t window_bytes = 0;
    while (true) {
        int64_t frame_start = esp_timer_get_time();
        size_t frame_len = 0;
        unsigned int age_ms = 0;
        uint8_t *jpeg = s_tx_buffer + RGB_CAM_STREAM_HEADER_RESERVE;
        err = copy_frame(jpeg, s_tx_capacity, &frame_len, &age_ms);
        if (err != ESP_OK) {
            ESP_LOGW(TAG, "Frame capture failed (%s)", esp_err_to_name(err));
            break;
        }
        // Reserve headroom so headers can be prepended without copying JPEG again.
        // One HTTP chunk replaces three chunks, reducing small socket writes.
        char header[RGB_CAM_STREAM_HEADER_RESERVE];
        int len = snprintf(header, sizeof(header),
                           "%sContent-Type: image/jpeg\r\nContent-Length: %zu\r\n\r\n",
                           BOUNDARY, frame_len);
        if (len < 0 || len >= (int)sizeof(header)) { err = ESP_FAIL; break; }
        uint8_t *part = jpeg - len;
        memcpy(part, header, len);
        int64_t send_start = esp_timer_get_time();
        err = httpd_resp_send_chunk(req, (const char *)part, (size_t)len + frame_len);
        int64_t now = esp_timer_get_time();
        unsigned int send_ms = (unsigned int)((now - send_start) / 1000);
        if (err != ESP_OK) {
            ESP_LOGW(TAG, "Stream send failed after %u ms, JPEG=%u bytes; closing broken stream",
                     send_ms, (unsigned int)frame_len);
            break;
        }
        ++window_frames;
        window_bytes += frame_len;
        portENTER_CRITICAL(&s_stats_lock);
        ++s_stats.frames;
        s_stats.frame_bytes = (unsigned int)frame_len;
        s_stats.send_ms = send_ms;
        s_stats.capture_age_ms = age_ms;
        s_stats.last_frame_us = now;
        if (now - window_start >= 2000000) {
            s_stats.fps_x10 = (unsigned int)((uint64_t)window_frames * 10000000 / (now - window_start));
            s_stats.send_kbps = (unsigned int)(window_bytes * 8000 / (now - window_start));
        }
        unsigned int fps_x10 = s_stats.fps_x10;
        unsigned int send_kbps = s_stats.send_kbps;
        portEXIT_CRITICAL(&s_stats_lock);
        if (now - window_start >= 2000000) {
            ESP_LOGI(TAG, "Stream: %u.%u FPS, JPEG=%u bytes, send=%u ms, capture_age=%u ms, kbps=%u, internal_free=%u",
                     fps_x10 / 10, fps_x10 % 10, (unsigned int)frame_len, send_ms, age_ms, send_kbps,
                     (unsigned int)heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
            window_start = now;
            window_frames = 0;
            window_bytes = 0;
        }
        int64_t remaining_us = 1000000 / RGB_CAM_MAX_FPS - (now - frame_start);
        TickType_t delay = remaining_us > 0 ? pdMS_TO_TICKS((uint32_t)(remaining_us / 1000)) : 0;
        vTaskDelay(delay > 0 ? delay : 1);
    }
    portENTER_CRITICAL(&s_stats_lock);
    s_stats.active = false;
    s_stats.fps_x10 = 0;
    ++s_stats.errors;
    portEXIT_CRITICAL(&s_stats_lock);
    ESP_LOGI(TAG, "MJPEG viewer disconnected (%s)", esp_err_to_name(err));
    return err;
}

static esp_err_t start_servers(void)
{
    httpd_config_t config = HTTPD_DEFAULT_CONFIG();
    config.server_port = RGB_CAM_WEB_PORT;
    config.stack_size = 6144;
    config.max_open_sockets = 4;
    config.lru_purge_enable = true;
    config.send_wait_timeout = 2;
    config.recv_wait_timeout = 2;
    esp_err_t err = httpd_start(&s_web_server, &config);
    if (err != ESP_OK) {
        return err;
    }
    const httpd_uri_t routes[] = {
        {.uri = "/", .method = HTTP_GET, .handler = index_handler},
        {.uri = "/capture", .method = HTTP_GET, .handler = capture_handler},
        {.uri = "/status", .method = HTTP_GET, .handler = status_handler},
        {.uri = "/mode", .method = HTTP_POST, .handler = mode_handler},
    };
    for (size_t i = 0; i < sizeof(routes) / sizeof(routes[0]); ++i) {
        err = httpd_register_uri_handler(s_web_server, &routes[i]);
        if (err != ESP_OK) {
            return err;
        }
    }
    err = thermal_imaging_register_handlers(s_web_server);
    if (err != ESP_OK) return err;
    // A long-running stream must not occupy the task serving the page/snapshot.
    config.server_port = RGB_CAM_STREAM_PORT;
    config.ctrl_port += 1;
    config.max_open_sockets = 2;
    config.send_wait_timeout = RGB_CAM_SEND_WAIT_SECONDS;
    err = httpd_start(&s_stream_server, &config);
    if (err != ESP_OK) {
        return err;
    }
    const httpd_uri_t stream = {.uri = "/stream", .method = HTTP_GET, .handler = stream_handler};
    return httpd_register_uri_handler(s_stream_server, &stream);
}

esp_err_t rgb_camera_start(void)
{
    if (s_web_server || s_stream_server) {
        return ESP_ERR_INVALID_STATE;
    }
    esp_err_t err = init_camera();
    if (err != ESP_OK) return err;
    s_tx_capacity = s_psram ? RGB_CAM_JPEG_BUFFER_SIZE : RGB_CAM_DRAM_BUFFER_SIZE;
    s_tx_buffer = heap_caps_malloc(s_tx_capacity + RGB_CAM_STREAM_HEADER_RESERVE, MALLOC_CAP_8BIT |
                                   (s_psram ? MALLOC_CAP_SPIRAM : MALLOC_CAP_INTERNAL));
    if (!s_tx_buffer) {
        esp_camera_deinit();
        return ESP_ERR_NO_MEM;
    }
    s_frame_lock = xSemaphoreCreateMutex();
    if (!s_frame_lock) {
        free(s_tx_buffer);
        s_tx_buffer = NULL;
        esp_camera_deinit();
        return ESP_ERR_NO_MEM;
    }
    err = start_servers();
    if (err != ESP_OK) {
        if (s_stream_server) {
            httpd_stop(s_stream_server);
            s_stream_server = NULL;
        }
        if (s_web_server) {
            httpd_stop(s_web_server);
            s_web_server = NULL;
        }
        vSemaphoreDelete(s_frame_lock);
        s_frame_lock = NULL;
        free(s_tx_buffer);
        s_tx_buffer = NULL;
        esp_camera_deinit();
        return err;
    }
    esp_netif_t *sta = esp_netif_get_handle_from_ifkey("WIFI_STA_DEF");
    esp_netif_ip_info_t ip;
    if (sta && esp_netif_get_ip_info(sta, &ip) == ESP_OK) {
        ESP_LOGI(TAG, "Preview page: http://" IPSTR ":%d/", IP2STR(&ip.ip), RGB_CAM_WEB_PORT);
        ESP_LOGI(TAG, "MJPEG stream: http://" IPSTR ":%d/stream", IP2STR(&ip.ip), RGB_CAM_STREAM_PORT);
    }
    return ESP_OK;
}
