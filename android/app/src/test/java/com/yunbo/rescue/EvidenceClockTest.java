package com.yunbo.rescue;

import org.junit.Test;
import static org.junit.Assert.*;

public class EvidenceClockTest {
    @Test public void cachedPublicationAgeIsNotResetByReceipt() {
        EvidenceClock clock = new EvidenceClock();
        clock.accept(10000, 4900);
        assertTrue(clock.fresh(10050));
        assertFalse(clock.fresh(10101));
    }
    @Test public void clearedDataNeverBecomesCurrent() {
        EvidenceClock clock = new EvidenceClock();
        assertFalse(clock.fresh(0));
        clock.accept(100, 0); clock.clear();
        assertFalse(clock.fresh(100));
    }
    @Test public void overflowCannotTurnOldEvidenceFresh() {
        EvidenceClock clock = new EvidenceClock();
        clock.accept(0, Long.MAX_VALUE - 2);
        assertEquals(Long.MAX_VALUE, clock.age(10));
        assertFalse(clock.fresh(10));
    }
    @Test(expected=IllegalArgumentException.class) public void negativeAgeRejected() {
        new EvidenceClock().accept(100, -1);
    }
}
