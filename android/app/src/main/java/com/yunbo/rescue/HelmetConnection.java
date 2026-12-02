package com.yunbo.rescue;

import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import org.json.JSONObject;
import java.io.*;
import java.net.*;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.SecureRandom;
import java.util.Base64;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import javax.net.ssl.SSLSocket;
import javax.net.ssl.SSLSocketFactory;

/** Receive-only RFC 6455 text client + HTTP image feeds; bounded input, TLS host verification. */
public final class HelmetConnection implements AutoCloseable {
    public interface Listener {
        void connection(boolean connected, String detail);
        void packet(JSONObject packet);
        void thermalError(String detail);
        void image(Bitmap frame);
        void rgbError(String detail);
    }
    private final Listener listener;
    private final ExecutorService pool = Executors.newFixedThreadPool(3);
    private final Set<HttpURLConnection> http = ConcurrentHashMap.newKeySet();
    private volatile boolean stopped;
    private volatile Socket socket;
    private final SecureRandom random = new SecureRandom();
    public HelmetConnection(Listener listener) { this.listener = listener; }
    public static URI validate(String text, boolean websocket) throws Exception {
        URI u = new URI(text.trim());
        String scheme = u.getScheme();
        boolean valid = websocket ? "ws".equals(scheme) || "wss".equals(scheme)
                                  : "http".equals(scheme) || "https".equals(scheme);
        if (!valid || u.getHost() == null || u.getUserInfo() != null || u.getFragment() != null
            || u.getPort() > 65535 || u.getPort() == 0) throw new Exception("请输入完整的 " + (websocket ? "ws:// 或 wss://" : "http:// 或 https://") + " 地址");
        return u;
    }
    public void start(String ws, String rgb, String thermal) {
        if (!ws.trim().isEmpty()) pool.execute(() -> radarLoop(ws));
        else listener.connection(false, "未配置雷达地址");
        if (!rgb.trim().isEmpty()) pool.execute(() -> rgbLoop(rgb));
        if (!thermal.trim().isEmpty()) pool.execute(() -> thermalLoop(thermal));
    }
    private void radarLoop(String url) {
        while (!stopped) {
            listener.connection(false, "正在连接雷达…");
            try {
                URI uri = validate(url, true);
                boolean tls = uri.getScheme().equals("wss");
                int port = uri.getPort() < 0 ? (tls ? 443 : 80) : uri.getPort();
                Socket raw = new Socket(); socket = raw;
                raw.connect(new InetSocketAddress(uri.getHost(), port), 5000);
                raw.setSoTimeout(20000);
                if (tls) {
                    SSLSocket ssl = (SSLSocket)((SSLSocketFactory)SSLSocketFactory.getDefault())
                        .createSocket(raw, uri.getHost(), port, true);
                    var parameters = ssl.getSSLParameters();
                    parameters.setEndpointIdentificationAlgorithm("HTTPS");
                    ssl.setSSLParameters(parameters); socket = ssl; ssl.startHandshake();
                }
                if (stopped) break;
                InputStream in = new BufferedInputStream(socket.getInputStream());
                OutputStream out = socket.getOutputStream();
                byte[] nonce = new byte[16]; random.nextBytes(nonce);
                String key = Base64.getEncoder().encodeToString(nonce);
                String host = uri.getHost().contains(":") ? "["+uri.getHost()+"]" : uri.getHost();
                String path = uri.getRawPath(); if (path == null || path.isEmpty()) path = "/";
                if (uri.getRawQuery() != null) path += "?"+uri.getRawQuery();
                String request = "GET "+path+" HTTP/1.1\r\nHost: "+host+":"+port
                    +"\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: "+key+"\r\n\r\n";
                out.write(request.getBytes(StandardCharsets.US_ASCII)); out.flush();
                String header = readHeader(in);
                String accept = Base64.getEncoder().encodeToString(MessageDigest.getInstance("SHA-1")
                    .digest((key+"258EAFA5-E914-47DA-95CA-C5AB0DC85B11").getBytes(StandardCharsets.US_ASCII)));
                boolean accepted = false, upgraded = false;
                for (String line : header.split("\r\n")) {
                    int colon = line.indexOf(':'); if (colon < 0) continue;
                    String name = line.substring(0,colon).trim(), value = line.substring(colon+1).trim();
                    if (name.equalsIgnoreCase("Sec-WebSocket-Accept")) accepted = value.equals(accept);
                    if (name.equalsIgnoreCase("Upgrade")) upgraded = value.equalsIgnoreCase("websocket");
                }
                if (!header.startsWith("HTTP/1.1 101 ") || !accepted || !upgraded)
                    throw new IOException("WebSocket 握手失败");
                listener.connection(true, "雷达已连接 · 等待有效数据");
                readFrames(in, out);
                if (!stopped) listener.connection(false, "雷达连接已关闭 · 5 秒后重试");
            } catch (Exception e) {
                String detail = e instanceof ConnectException ? "电脑端雷达服务未启动或端口不可达"
                    : e instanceof SocketTimeoutException ? "雷达通信超时，请检查服务与网络"
                    : e instanceof UnknownHostException ? "雷达地址无法解析，请检查主机地址"
                    : "WebSocket 握手失败".equals(e.getMessage()) ? "雷达握手失败，请检查端口和 /ws 路径"
                    : "雷达连接已中断";
                if (!stopped) listener.connection(false, detail + " · 5 秒后重试");
            } finally {
                try { if (socket != null) socket.close(); } catch (IOException ignored) { }
            }
            sleep(5000);
        }
    }
    private String readHeader(InputStream in) throws IOException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        int match = 0;
        while (bytes.size() < 8192) {
            int b = read(in); bytes.write(b);
            match = b == "\r\n\r\n".charAt(match) ? match+1 : (b == '\r' ? 1 : 0);
            if (match == 4) return bytes.toString("US-ASCII");
        }
        throw new IOException("Header too large");
    }
    private void readFrames(InputStream in, OutputStream out) throws Exception {
        ByteArrayOutputStream message = new ByteArrayOutputStream();
        boolean fragmented = false;
        while (!stopped) {
            int first = read(in), second = read(in), op = first & 15;
            boolean fin = (first & 128) != 0;
            if ((first & 112) != 0 || (second & 128) != 0) throw new IOException("Invalid server frame");
            long length = second & 127;
            if (length == 126) length = (read(in)<<8)|read(in);
            else if (length == 127) {
                length = 0;
                for (int i=0;i<8;i++) {
                    int b = read(in);
                    if (i < 5 && b != 0) throw new IOException("Frame too large");
                    length = (length<<8)|b;
                }
            }
            if (length > 262144 || (op >= 8 && (!fin || length > 125))) throw new IOException("Frame limit");
            byte[] payload = new byte[(int)length]; readFully(in, payload);
            if (op == 8) { sendControl(out, 8, payload); return; }
            if (op == 9) { sendControl(out, 10, payload); continue; }
            if (op == 10) continue;
            if (op == 1 && !fragmented) { message.reset(); fragmented = !fin; }
            else if (op != 0 || !fragmented) throw new IOException("Expected text message");
            if (message.size()+payload.length > 262144) throw new IOException("Message too large");
            message.write(payload);
            if (fin) {
                fragmented = false;
                try { listener.packet(new JSONObject(message.toString("UTF-8"))); }
                catch (org.json.JSONException ignored) { /* Malformed messages never refresh evidence. */ }
                message.reset();
            }
        }
    }
    private void sendControl(OutputStream out, int op, byte[] data) throws IOException {
        byte[] mask = new byte[4]; random.nextBytes(mask);
        out.write(128|op); out.write(128|data.length); out.write(mask);
        for (int i=0;i<data.length;i++) out.write((data[i]^mask[i%4])&255);
        out.flush();
    }
    private static int read(InputStream in) throws IOException { int b=in.read(); if(b<0) throw new EOFException(); return b; }
    private static void readFully(InputStream in, byte[] b) throws IOException {
        for (int pos=0;pos<b.length;) { int n=in.read(b,pos,b.length-pos); if(n<0)throw new EOFException(); pos+=n; }
    }
    private HttpURLConnection open(String url) throws Exception {
        validate(url, false);
        HttpURLConnection c = (HttpURLConnection)new URL(url).openConnection();
        c.setConnectTimeout(5000); c.setReadTimeout(8000); c.setUseCaches(false);
        // Prevent an HTTP redirect from silently changing the configured sensor source.
        c.setInstanceFollowRedirects(false); http.add(c);
        return c;
    }
    private void thermalLoop(String url) {
        while (!stopped) {
            HttpURLConnection c = null;
            try {
                c = open(url);
                if (c.getResponseCode()!=200) throw new IOException();
                try (InputStream in=c.getInputStream()) {
                    ByteArrayOutputStream bytes=new ByteArrayOutputStream(); byte[] b=new byte[4096]; int n;
                    while((n=in.read(b))!=-1) { if(bytes.size()+n>65536)throw new IOException(); bytes.write(b,0,n); }
                    JSONObject packet=new JSONObject(bytes.toString("UTF-8")); packet.put("kind","thermal");
                    listener.packet(packet);
                }
            } catch(Exception e) { if(!stopped)listener.thermalError("热阵列读取失败 · 请检查地址与数据格式"); }
            finally { if(c!=null) { http.remove(c); c.disconnect(); } }
            sleep(500);
        }
    }
    private void rgbLoop(String url) {
        while (!stopped) {
            HttpURLConnection c = null;
            try {
                c = open(url);
                if(c.getResponseCode()!=200)throw new IOException();
                String type=c.getContentType();
                boolean multipart=type!=null && type.toLowerCase(java.util.Locale.ROOT).contains("multipart");
                try(InputStream in=new BufferedInputStream(c.getInputStream())) {
                    ByteArrayOutputStream jpeg=new ByteArrayOutputStream();
                    int previous=0, b; boolean started=false; long last=0;
                    while(!stopped && (b=in.read())!=-1) {
                        if(!started && previous==255 && b==216) { started=true; jpeg.reset(); jpeg.write(255); }
                        if(started) {
                            jpeg.write(b);
                            if(jpeg.size()>2_000_000)throw new IOException("JPEG limit");
                            if(previous==255 && b==217) {
                                long now=android.os.SystemClock.elapsedRealtime();
                                if(now-last>=100) { decode(jpeg.toByteArray()); last=now; }
                                started=false;
                                if(!multipart)break;
                            }
                        }
                        previous=b;
                    }
                }
            } catch(Exception e) { if(!stopped)listener.rgbError("RGB 画面断开 · 正在重试"); }
            finally { if(c!=null) { http.remove(c); c.disconnect(); } }
            sleep(1000);
        }
    }
    private void decode(byte[] bytes) {
        BitmapFactory.Options options=new BitmapFactory.Options(); options.inJustDecodeBounds=true;
        BitmapFactory.decodeByteArray(bytes,0,bytes.length,options);
        if(options.outWidth<=0 || options.outHeight<=0 || options.outWidth>16384 || options.outHeight>16384)return;
        options.inSampleSize=1;
        while(Math.max(options.outWidth,options.outHeight)/options.inSampleSize>1280)options.inSampleSize*=2;
        options.inJustDecodeBounds=false;
        Bitmap b=BitmapFactory.decodeByteArray(bytes,0,bytes.length,options);
        if(b!=null && !stopped)listener.image(b);
    }
    private void sleep(long ms) { try { Thread.sleep(ms); } catch(InterruptedException e) { Thread.currentThread().interrupt(); } }
    @Override public void close() {
        stopped=true; pool.shutdownNow();
        try { if(socket!=null)socket.close(); } catch(IOException ignored) { }
        for(HttpURLConnection c:http)c.disconnect(); http.clear();
    }
}
