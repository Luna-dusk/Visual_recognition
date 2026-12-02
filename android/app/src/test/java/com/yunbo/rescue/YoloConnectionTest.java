package com.yunbo.rescue;

import org.junit.Test;
import static org.junit.Assert.*;

public class YoloConnectionTest {
    @Test public void rootAddressBuildsExistingWorkbenchEndpoints() throws Exception {
        assertEquals("http://10.0.2.2:8765", YoloConnection.baseUrl(" http://10.0.2.2:8765/ "));
        assertEquals("https://vision.example.org", YoloConnection.baseUrl("https://vision.example.org"));
    }
    @Test public void rejectsAddressesThatWouldChangeCommandDestination() {
        String[] invalid = {"ws://10.0.2.2:8765", "http://10.0.2.2:8765/actions/status",
            "http://10.0.2.2:8765?path=/other", "http://user:password@host:8765",
            "http://host:0", "http://host:70000", "http://host/#fragment"};
        for (String value : invalid) {
            try { YoloConnection.baseUrl(value); fail("Accepted " + value); }
            catch (Exception expected) { /* A base address cannot silently append commands to another path. */ }
        }
    }
}
