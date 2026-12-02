package com.yunbo.rescue;

/** A socket connection is not evidence of fresh sensor data. Uses monotonic time. */
public final class EvidenceClock {
    public static final long MAX_AGE_MS = 5000;
    private long receivedAt = -1;
    private long sourceAge;
    public void accept(long now, long age) {
        if (age < 0) throw new IllegalArgumentException("Negative data age");
        receivedAt = now;
        sourceAge = age;
    }
    public long age(long now) {
        if (receivedAt < 0) return Long.MAX_VALUE;
        long elapsed = Math.max(0, now - receivedAt);
        return sourceAge > Long.MAX_VALUE - elapsed ? Long.MAX_VALUE : sourceAge + elapsed;
    }
    public boolean fresh(long now) { return age(now) <= MAX_AGE_MS; }
    public void clear() { receivedAt = -1; sourceAge = 0; }
}
