#ifndef RADAR_STREAM_H
#define RADAR_STREAM_H

#include <stddef.h>
#include <stdint.h>

#define RADAR_PACKET_CAPACITY 131072
typedef void (*radar_packet_callback_t)(const uint8_t *packet, size_t size, void *context);

typedef struct {
    uint64_t bytes_received, frames, invalid_packets, discarded_bytes;
    uint64_t frame_gaps, duplicate_frames, backward_frames;
    uint64_t point_frames, points, range_frames, truncated_packets;
    uint64_t last_range_bins;
} radar_stream_stats_t;

typedef struct {
    uint8_t *buffer;
    size_t used;
    uint32_t last_frames[4];
    uint8_t seen_subframes;
    radar_stream_stats_t stats;
    radar_packet_callback_t on_packet;
    void *packet_context;
} radar_stream_t;

/* Caller supplies RADAR_PACKET_CAPACITY bytes; no allocations or SDK dependencies. */
void radar_stream_init(radar_stream_t *stream, uint8_t *buffer);
void radar_stream_feed(radar_stream_t *stream, const uint8_t *data, size_t length);
void radar_stream_discard_partial(radar_stream_t *stream);
/* Packet is validated, and is only valid during the nonblocking callback. */
void radar_stream_set_callback(radar_stream_t *stream, radar_packet_callback_t callback, void *context);

#endif
