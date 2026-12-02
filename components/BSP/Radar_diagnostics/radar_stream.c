#include "radar_stream.h"

#include <stdbool.h>
#include <string.h>

static const uint8_t magic[8] = {2, 1, 4, 3, 6, 5, 8, 7};

static uint32_t le32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static bool validate_tlvs(const uint8_t *p, size_t size, uint32_t objects,
                          uint32_t count, uint32_t *points, uint32_t *bins)
{
    size_t offset = 40;
    bool seen_points = false, seen_range = false;
    *points = *bins = 0;
    for (uint32_t i = 0; i < count; ++i) {
        if (size - offset < 8) return false;
        uint32_t kind = le32(p + offset), length = le32(p + offset + 4);
        offset += 8;
        if (length > size - offset) return false;
        if (kind == 1) {
            if (seen_points || (uint64_t)objects * 16 != length) return false;
            seen_points = true;
            for (size_t j = 0; j < length; j += 4) {
                uint32_t bits = le32(p + offset + j);
                // Explicit IEEE-754 exponent check also works under BSP's -ffast-math.
                if ((bits & 0x7f800000U) == 0x7f800000U) return false;
            }
            *points = objects;
        } else if (kind == 2) {
            if (seen_range || !length || length % 2) return false;
            seen_range = true;
            *bins = length / 2;
        }
        offset += length;
    }
    return (!objects || seen_points) && size - offset <= 31;
}

void radar_stream_init(radar_stream_t *s, uint8_t *buffer)
{
    memset(s, 0, sizeof(*s));
    s->buffer = buffer;
}

void radar_stream_discard_partial(radar_stream_t *s)
{
    if (s->used) {
        ++s->stats.truncated_packets;
        s->stats.discarded_bytes += s->used;
        s->used = 0;
    }
}

void radar_stream_set_callback(radar_stream_t *s, radar_packet_callback_t callback, void *context)
{
    s->on_packet = callback;
    s->packet_context = context;
}

static void drain(radar_stream_t *s)
{
    size_t pos = 0;
    while (s->used - pos >= sizeof(magic)) {
        size_t start = pos;
        while (s->used - start >= sizeof(magic) &&
               memcmp(s->buffer + start, magic, sizeof(magic))) ++start;
        s->stats.discarded_bytes += start - pos;
        pos = start;
        if (s->used - pos < 40) break;
        const uint8_t *p = s->buffer + pos;
        uint32_t size = le32(p + 12), platform = le32(p + 16);
        uint32_t frame = le32(p + 20), objects = le32(p + 28);
        uint32_t count = le32(p + 32), subframe = le32(p + 36);
        if (size < 40 || size > RADAR_PACKET_CAPACITY ||
            (platform & 0xffff) != 0x1843 || count > 32 || subframe > 3) {
            ++s->stats.invalid_packets;
            ++s->stats.discarded_bytes;
            ++pos;
            continue;
        }
        if (s->used - pos < size) break;
        uint32_t points, bins;
        if (!validate_tlvs(p, size, objects, count, &points, &bins)) {
            ++s->stats.invalid_packets;
            ++s->stats.discarded_bytes;
            ++pos;
            continue;
        }
        if (s->seen_subframes & (1U << subframe)) {
            uint32_t delta = frame - s->last_frames[subframe];
            if (delta == 0) ++s->stats.duplicate_frames;
            else if (delta < 0x80000000U) s->stats.frame_gaps += delta - 1;
            else ++s->stats.backward_frames;
        }
        s->last_frames[subframe] = frame;
        s->seen_subframes |= 1U << subframe;
        ++s->stats.frames;
        s->stats.points += points;
        s->stats.point_frames += points > 0;
        s->stats.range_frames += bins > 0;
        if (bins) s->stats.last_range_bins = bins;
        if (s->on_packet) s->on_packet(p, size, s->packet_context);
        pos += size;
    }
    if (pos) {
        s->used -= pos;
        memmove(s->buffer, s->buffer + pos, s->used);
    }
}

void radar_stream_feed(radar_stream_t *s, const uint8_t *data, size_t length)
{
    s->stats.bytes_received += length;
    while (length) {
        size_t available = RADAR_PACKET_CAPACITY - s->used;
        if (!available) { /* Defensive fallback: a full valid packet is drained immediately. */
            radar_stream_discard_partial(s);
            available = RADAR_PACKET_CAPACITY;
        }
        size_t take = length < available ? length : available;
        memcpy(s->buffer + s->used, data, take);
        s->used += take;
        data += take;
        length -= take;
        drain(s);
    }
}
