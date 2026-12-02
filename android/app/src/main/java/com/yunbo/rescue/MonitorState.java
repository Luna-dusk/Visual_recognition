package com.yunbo.rescue;

import android.os.SystemClock;
import org.json.JSONArray;
import org.json.JSONObject;
import java.util.Arrays;
import java.util.HashSet;
import java.util.Set;

/** All mutations occur on the activity's main thread. No automatic fusion of unrelated frames. */
public final class MonitorState {
    public static final Set<String> STATUSES = new HashSet<>(Arrays.asList(
        "ACTIVE_PERSON", "SITTING_PERSON", "NORMAL_PERSON", "STATIC_PERSON", "NO_PERSON",
        "FALL_SUSPECT", "FALL_PERSON", "DANGER_PERSON"));
    public boolean demo = true, testSource, connected, paused, alarm, acknowledged, alarmTest;
    public String connection = "演示数据 · 未连接设备", status = "", mode = "motion";
    public String posture = "", action = "", presence = "", fusionDetail = "";
    public String thermalError = "未配置热成像地址", rgbError = "未配置 RGB 地址";
    public double confidence = Double.NaN;
    public float[] temperatures;
    public final EvidenceClock radarClock = new EvidenceClock(), thermalClock = new EvidenceClock();
    public final EvidenceClock visionClock = new EvidenceClock(), fusionClock = new EvidenceClock();
    public long rgbAt = -1;

    public void clearCurrent() {
        status = ""; posture = ""; action = ""; presence = ""; fusionDetail = "";
        confidence = Double.NaN; paused = false; temperatures = null; rgbAt = -1;
        radarClock.clear(); thermalClock.clear(); visionClock.clear(); fusionClock.clear();
    }
    public static String label(String s) {
        switch (s) {
            case "ACTIVE_PERSON": return "活动人员";
            case "SITTING_PERSON": return "坐姿线索";
            case "NORMAL_PERSON": return "静止候选";
            case "STATIC_PERSON": return "静止生命线索";
            case "NO_PERSON": return "未检出呼吸线索";
            case "FALL_SUSPECT": return "跌倒确认中";
            case "FALL_PERSON": return "确认跌倒";
            case "DANGER_PERSON": return "危险状态";
            default: return "等待有效数据";
        }
    }
    public String apply(JSONObject o, long now) throws Exception {
        String kind = o.optString("kind", "radar");
        if (kind.equals("mode_change")) {
            String next = o.getString("mode");
            if (!next.equals("motion") && !next.equals("breathing")) throw new Exception("未知雷达模式");
            mode = next; status = ""; confidence = Double.NaN; radarClock.clear();
            return "雷达已切换至" + (mode.equals("motion") ? "运动模式" : "呼吸模式");
        }
        if (kind.equals("alarm_reset")) {
            alarm = false; acknowledged = false; alarmTest = false; status = ""; paused = false; radarClock.clear();
            return "电脑端已解除告警，等待新数据";
        }
        if (kind.equals("thermal")) { applyThermal(o, now); return null; }
        long age = age(o);
        if (kind.equals("vision")) {
            String p = o.optString("posture", "");
            String a = o.optString("action", "");
            if (p.length() > 40 || a.length() > 40) throw new Exception("视觉标签过长");
            posture = p; action = a; visionClock.accept(now, age); testSource |= o.optBoolean("is_demo");
            return null;
        }
        if (kind.equals("fusion")) {
            String p = o.getString("presence");
            if (!Arrays.asList("detected", "suspected", "not_found", "unknown").contains(p))
                throw new Exception("未知融合状态");
            String detail = o.optString("detail", "网关融合输出，需现场核验");
            if (detail.length() > 160) throw new Exception("融合说明过长");
            presence = p; fusionDetail = detail; fusionClock.accept(now, age);
            testSource |= o.optBoolean("is_demo");
            return null;
        }
        if (!kind.equals("radar")) return null;
        String next = o.getString("status"), nextMode = o.optString("mode", mode);
        if (!STATUSES.contains(next)) throw new Exception("未知雷达状态");
        if (!nextMode.equals("motion") && !nextMode.equals("breathing")) throw new Exception("未知雷达模式");
        double c = !o.has("confidence") || o.isNull("confidence") ? Double.NaN : o.getDouble("confidence");
        if (!Double.isNaN(c) && (!Double.isFinite(c) || c < 0 || c > 1)) throw new Exception("置信度无效");
        boolean changed = !next.equals(status);
        mode = nextMode; status = next; confidence = c; paused = o.optBoolean("paused", false);
        radarClock.accept(now, age); testSource |= o.optBoolean("is_demo");
        if ((next.equals("FALL_PERSON") || next.equals("DANGER_PERSON")) && radarClock.fresh(now)) {
            if (!alarm) { acknowledged = false; alarmTest = testSource; }
            alarm = true;
        }
        return changed && radarClock.fresh(now) ? label(next) : null;
    }
    private static long age(JSONObject o) throws Exception {
        double value = o.optDouble("data_age_ms", o.optDouble("age_ms", 0));
        if (!Double.isFinite(value) || value < 0 || value > 86_400_000) throw new Exception("数据时效无效");
        return (long) value;
    }
    public void applyThermal(JSONObject o, long now) throws Exception {
        if (o.getInt("width") != 32 || o.getInt("height") != 24) throw new Exception("热阵列必须为 32×24");
        JSONArray values = o.getJSONArray("temperatures");
        if (values.length() != 768) throw new Exception("温度矩阵必须包含 768 点");
        float[] next = new float[768];
        for (int i = 0; i < next.length; i++) {
            double v = values.getDouble(i);
            if (!Double.isFinite(v) || v < -40 || v > 300) throw new Exception("温度矩阵含无效值");
            next[i] = (float)v;
        }
        long sourceAge = age(o);
        temperatures = next; thermalClock.accept(now, sourceAge); thermalError = "";
        testSource |= o.optBoolean("is_demo");
    }
    public void makeDemo() {
        clearCurrent(); demo = true; testSource = false; connected = false;
        alarm = false; acknowledged = false;
        connection = "演示数据 · 未连接设备";
        long now = SystemClock.elapsedRealtime();
        status = "ACTIVE_PERSON"; mode = "motion"; confidence = .87;
        radarClock.accept(now, 0); visionClock.accept(now, 0);
        posture = "站立"; action = "等待连续动作模型";
        temperatures = new float[768];
        for (int y = 0; y < 24; y++) for (int x = 0; x < 32; x++) {
            double head = Math.exp(-((x-18)*(x-18)/8.0+(y-7)*(y-7)/7.0));
            double body = Math.exp(-((x-18)*(x-18)/17.0+(y-15)*(y-15)/27.0));
            temperatures[y*32+x] = (float)(21.2 + 13.1*Math.max(head, body) + .5*Math.sin(x*.7+y*.5));
        }
        thermalClock.accept(now, 0); thermalError = "";
        rgbError = "演示不含真实相机画面";
    }
}
