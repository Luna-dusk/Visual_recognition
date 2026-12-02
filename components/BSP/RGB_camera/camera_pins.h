#ifndef RGB_CAMERA_PINS_H
#define RGB_CAMERA_PINS_H

/* Default: common ESP32-S3-CAM N16R8 / GOOUUU wiring.
 * Source: espressif/esp32-camera v2.1.8,
 * examples/camera_example/main/camera_pinout.h, BOARD_ESP32S3_GOOUUU.
 * The seller's exact schematic has not been verified. Check these GPIOs
 * against your board if the camera is not detected; OV2640 alone is not a pinout.
 * D0..D7 correspond to OV2640 Y2..Y9, NOT to connector pad numbers.
 */
#define RGB_CAM_PIN_PWDN   (-1)
#define RGB_CAM_PIN_RESET  (-1)
#define RGB_CAM_PIN_XCLK   15
#define RGB_CAM_PIN_SIOD   4
#define RGB_CAM_PIN_SIOC   5
#define RGB_CAM_PIN_D0     11
#define RGB_CAM_PIN_D1     9
#define RGB_CAM_PIN_D2     8
#define RGB_CAM_PIN_D3     10
#define RGB_CAM_PIN_D4     12
#define RGB_CAM_PIN_D5     18
#define RGB_CAM_PIN_D6     17
#define RGB_CAM_PIN_D7     16
#define RGB_CAM_PIN_VSYNC  6
#define RGB_CAM_PIN_HREF   7
#define RGB_CAM_PIN_PCLK   13

/* Allocate for VGA, then start in QVGA for low-latency viewing.
 * The web page can switch to VGA when PSRAM is available. */
#define RGB_CAM_XCLK_HZ          20000000
#define RGB_CAM_JPEG_QUALITY     18  /* QVGA; 0..63, smaller means better quality. */
#define RGB_CAM_CLEAR_QUALITY    16  /* VGA uses more network bandwidth. */
#define RGB_CAM_MAX_FPS          30
#define RGB_CAM_STREAM_HEADER_RESERVE 160 /* Multipart headers before JPEG payload. */
#define RGB_CAM_JPEG_BUFFER_SIZE (192 * 1024)
#define RGB_CAM_DRAM_BUFFER_SIZE (32 * 1024)
#define RGB_CAM_SEND_WAIT_SECONDS 5 /* Allow partial progress; timeout a blocked write. */
#define RGB_CAM_HMIRROR          0
#define RGB_CAM_VFLIP            0
#define RGB_CAM_WEB_PORT         80
#define RGB_CAM_STREAM_PORT      81

#endif
