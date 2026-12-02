package com.yunbo.rescue;

import android.content.Context;
import org.json.JSONArray;
import org.json.JSONObject;
import java.nio.charset.StandardCharsets;
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.Locale;

/** Small private event journal. Acknowledgment here never resets the computer's alarm. */
public final class EventStore {
    private final Context context;
    private final JSONArray events = new JSONArray();
    public EventStore(Context context) {
        this.context = context;
        try {
            byte[] bytes;
            try (var in = context.openFileInput("events.json")) {
                java.io.ByteArrayOutputStream buffer=new java.io.ByteArrayOutputStream();
                byte[] part=new byte[4096]; int n;
                while((n=in.read(part))!=-1) { if(buffer.size()+n>1_000_000)throw new java.io.IOException(); buffer.write(part,0,n); }
                bytes=buffer.toByteArray();
            }
            JSONArray old = new JSONArray(new String(bytes, StandardCharsets.UTF_8));
            for (int i = Math.max(0, old.length()-300); i < old.length(); i++) events.put(old.getJSONObject(i));
        } catch (Exception ignored) { /* No journal on a first launch. */ }
    }
    public void add(String title, String source, boolean alert) {
        try {
            JSONObject item = new JSONObject();
            item.put("time", new SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.CHINA).format(new Date()));
            item.put("title", title); item.put("source", source); item.put("alert", alert);
            events.put(item);
            while (events.length() > 300) events.remove(0);
            try (var out = context.openFileOutput("events.json", Context.MODE_PRIVATE)) {
                out.write(events.toString().getBytes(StandardCharsets.UTF_8));
            }
        } catch (Exception ignored) { }
    }
    public JSONArray all() { return events; }
    public String export() { return events.toString(); }
}
