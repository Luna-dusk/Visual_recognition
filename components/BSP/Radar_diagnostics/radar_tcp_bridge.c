#include "radar_tcp_bridge.h"
#include "sdkconfig.h"
#if CONFIG_RADAR_TCP_BRIDGE
#include <errno.h>
#include <stdbool.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "lwip/sockets.h"
#include "radar_stream.h"

#define SLOT_COUNT 3
typedef struct {
    uint8_t *data;
    size_t length;
    unsigned generation;
    int64_t received_us;
} packet_slot_t;
static packet_slot_t slots[SLOT_COUNT];
static QueueHandle_t available, pending;
static atomic_uint active_generation, offered, dropped;
static const char *TAG = "radar_tcp";

void radar_tcp_bridge_offer(const uint8_t *packet, size_t length)
{
    unsigned generation = atomic_load(&active_generation);
    if (!generation) return;
    atomic_fetch_add(&offered, 1);
    unsigned index;
    if (length > RADAR_PACKET_CAPACITY || xQueueReceive(available, &index, 0) != pdTRUE) {
        atomic_fetch_add(&dropped, 1);
        return;
    }
    packet_slot_t *slot = &slots[index];
    memcpy(slot->data, packet, length);
    slot->length = length;
    slot->generation = generation;
    slot->received_us = esp_timer_get_time();
    /* Only the producer removes free slots, so the matching queue has room. */
    if (xQueueSend(pending, &index, 0) != pdTRUE) {
        atomic_fetch_add(&dropped, 1);
        xQueueSend(available, &index, 0);
    }
}

static bool send_packet(int fd, const packet_slot_t *slot)
{
    size_t offset = 0;
    int64_t deadline = esp_timer_get_time() + 500000;
    while (offset < slot->length && esp_timer_get_time() < deadline) {
        fd_set writable;
        FD_ZERO(&writable);
        FD_SET(fd, &writable);
        struct timeval timeout = {.tv_sec = 0, .tv_usec = 50000};
        int ready = select(fd + 1, NULL, &writable, NULL, &timeout);
        if (ready < 0) return false;
        if (!ready) continue;
        int count = send(fd, slot->data + offset, slot->length - offset, MSG_DONTWAIT);
        if (count < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) continue;
        if (count <= 0) return false;
        offset += count;
    }
    return offset == slot->length;
}

static void bridge_task(void *unused)
{
    (void)unused;
    unsigned generation = 0, sent = 0;
    int64_t last_report = esp_timer_get_time();
    for (;;) {
        int server = socket(AF_INET, SOCK_STREAM, IPPROTO_IP);
        struct sockaddr_in address = {.sin_family = AF_INET,
            .sin_port = htons(CONFIG_RADAR_TCP_PORT), .sin_addr.s_addr = htonl(INADDR_ANY)};
        int reuse = 1;
        if (server >= 0) setsockopt(server, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
        if (server < 0 || bind(server, (struct sockaddr *)&address, sizeof(address)) || listen(server, 1)) {
            ESP_LOGW(TAG, "TCP listener unavailable, retrying");
            if (server >= 0) close(server);
            vTaskDelay(pdMS_TO_TICKS(2000));
            continue;
        }
        ESP_LOGI(TAG, "Ready on TCP %d, raw SDK packets; CLI stays on radar USB", CONFIG_RADAR_TCP_PORT);
        for (;;) {
            int client = accept(server, NULL, NULL);
            if (client < 0) break;
            /* A new stream never receives queued packets from an older connection. */
            if (++generation == 0) ++generation;
            atomic_store(&active_generation, generation);
            ESP_LOGI(TAG, "PC connected, session=%u", generation);
            for (;;) {
                uint8_t unexpected;
                int received = recv(client, &unexpected, 1, MSG_DONTWAIT);
                if (received >= 0 || (errno != EAGAIN && errno != EWOULDBLOCK)) break;
                unsigned index;
                if (xQueueReceive(pending, &index, pdMS_TO_TICKS(50)) == pdTRUE) {
                    packet_slot_t *slot = &slots[index];
                    bool ok = true;
                    if (slot->generation != generation || esp_timer_get_time() - slot->received_us > 1000000) {
                        atomic_fetch_add(&dropped, 1);
                    } else {
                        ok = send_packet(client, slot);
                        if (ok) ++sent;
                    }
                    xQueueSend(available, &index, 0);
                    if (!ok) break;
                }
                if (esp_timer_get_time() - last_report > 1000000) {
                    ESP_LOGI(TAG, "offered=%u sent=%u dropped=%u queued=%u", atomic_load(&offered),
                             sent, atomic_load(&dropped), (unsigned)uxQueueMessagesWaiting(pending));
                    last_report = esp_timer_get_time();
                }
            }
            atomic_store(&active_generation, 0);
            shutdown(client, SHUT_RDWR);
            close(client);
            ESP_LOGI(TAG, "PC disconnected; partial transmission requires a new TCP stream");
        }
        close(server);
    }
}

esp_err_t radar_tcp_bridge_start(void)
{
    if (available) return ESP_OK;
    available = xQueueCreate(SLOT_COUNT, sizeof(unsigned));
    pending = xQueueCreate(SLOT_COUNT, sizeof(unsigned));
    if (!available || !pending) goto failed;
    for (unsigned i = 0; i < SLOT_COUNT; ++i) {
        slots[i].data = heap_caps_malloc(RADAR_PACKET_CAPACITY, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
        if (!slots[i].data) goto failed;
        xQueueSend(available, &i, 0);
    }
    if (xTaskCreate(bridge_task, "radar_tcp", 4096, NULL, 4, NULL) != pdPASS) goto failed;
    return ESP_OK;
failed:
    for (unsigned i = 0; i < SLOT_COUNT; ++i) { free(slots[i].data); slots[i].data = NULL; }
    if (available) vQueueDelete(available);
    if (pending) vQueueDelete(pending);
    available = pending = NULL;
    return ESP_ERR_NO_MEM;
}
#else
esp_err_t radar_tcp_bridge_start(void) { return ESP_OK; }
void radar_tcp_bridge_offer(const uint8_t *packet, size_t length) { (void)packet; (void)length; }
#endif
