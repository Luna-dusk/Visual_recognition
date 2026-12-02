package com.yunbo.rescue;

import android.os.SystemClock;
import org.json.JSONObject;
import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.URI;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/** The existing PC workbench owns inference; the phone only controls and reads it. */
public final class YoloConnection implements AutoCloseable {
    public interface Listener { void result(JSONObject data); void error(String detail); }
    private final ExecutorService executor = Executors.newSingleThreadExecutor();
    private final Listener listener;
    private volatile boolean closed;
    private volatile HttpURLConnection active;
    public YoloConnection(Listener listener) { this.listener = listener; }
    public static String baseUrl(String value) throws Exception {
        URI uri = HelmetConnection.validate(value, false);
        if (uri.getRawQuery() != null || (uri.getPath() != null && !uri.getPath().isEmpty() && !uri.getPath().equals("/")))
            throw new Exception("填写 YOLO 服务根地址，例如 http://电脑IP:8765");
        return uri.toString().replaceAll("/+$", "");
    }
    public void start(String address, boolean enabled) {
        executor.execute(() -> {
            try {
                String base = baseUrl(address);
                if (!enabled) { request(base + "/actions/stop", "POST"); return; }
                boolean started = false;
                while (!closed) {
                    try {
                        if (!started) { request(base + "/actions/start", "POST"); started = true; }
                        long before = SystemClock.elapsedRealtime();
                        JSONObject data = request(base + "/actions/status", "GET");
                        data.put("transport_ms", SystemClock.elapsedRealtime() - before);
                        if (!closed) listener.result(data);
                    } catch (Exception e) {
                        if (!closed) listener.error(e.getMessage() == null ? "YOLO 服务连接中断" : e.getMessage());
                    }
                    try { Thread.sleep(700); } catch (InterruptedException e) { return; }
                }
            } catch (Exception e) { if (!closed) listener.error(e.getMessage()); }
        });
    }
    private JSONObject request(String url, String method) throws Exception {
        HttpURLConnection c = (HttpURLConnection) new URL(url).openConnection();
        active = c;
        try {
            c.setConnectTimeout(4000); c.setReadTimeout(6000); c.setUseCaches(false);
            c.setInstanceFollowRedirects(false); c.setRequestMethod(method);
            if (method.equals("POST")) { c.setDoOutput(true); c.setFixedLengthStreamingMode(0); c.getOutputStream().close(); }
            int code = c.getResponseCode();
            InputStream body = code == 200 ? c.getInputStream() : c.getErrorStream();
            if (body == null) throw new Exception("YOLO 服务 HTTP " + code);
            ByteArrayOutputStream bytes = new ByteArrayOutputStream();
            try (InputStream in = body) {
                byte[] chunk = new byte[4096]; int n;
                while ((n = in.read(chunk)) >= 0) {
                    if (bytes.size() + n > 262144) throw new Exception("YOLO 返回数据过大");
                    bytes.write(chunk, 0, n);
                }
            }
            JSONObject data = new JSONObject(bytes.toString(StandardCharsets.UTF_8.name()));
            if (code != 200) throw new Exception(data.optString("message", "YOLO 服务 HTTP " + code));
            return data;
        } finally { c.disconnect(); if (active == c) active = null; }
    }
    @Override public void close() {
        closed = true; executor.shutdownNow();
        HttpURLConnection c = active; if (c != null) c.disconnect();
        // No global stop on backgrounding: another viewer may still use this PC worker.
    }
}
