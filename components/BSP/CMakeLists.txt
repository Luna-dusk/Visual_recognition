set(src_dirs
                "WIFI"
                "LED_Driver"
                "RGB_camera"
                "Radar_diagnostics"
                "Thermal_imaging"
                "Thermal_imaging/mlx90642")

set(include_dirs
                "WIFI"
                "LED_Driver"
                "RGB_camera"
                "Radar_diagnostics"
                "Thermal_imaging"
                "Thermal_imaging/mlx90642")

set(requires
                driver
                freertos
                esp_wifi
                esp_event
                log
                nvs_flash
                esp_netif
                esp_http_server
                lwip
                esp_psram
                esp_timer
                esp32-camera
                log)

# 配网页 portal.html 内嵌进固件（wifi_provision.c 引用 _binary_portal_html_*）
idf_component_register(SRC_DIRS ${src_dirs} INCLUDE_DIRS ${include_dirs} REQUIRES ${requires}
                       EMBED_TXTFILES "RGB_camera/camera_web.html"
                                      "WIFI/portal.html")
component_compile_options(-ffast-math -O3 -Wno-error=format -Wno-format)
