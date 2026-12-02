package com.yunbo.rescue;

import org.json.JSONArray;
import org.json.JSONObject;
import java.util.LinkedHashSet;

/** Decode the PC /actions/status contract without inventing fusion or fall alarms. */
public final class YoloResult {
    public String state = "idle", detail = "等待启动", posture = "等待姿态结果", action = "等待连续画面";
    public int people;
    public double fps, processingMs;
    public long sourceAge;
    public boolean valid, test;
    public static YoloResult parse(JSONObject o) throws Exception {
        YoloResult r = new YoloResult();
        r.state = o.getString("state"); r.test = o.optBoolean("is_demo");
        switch (r.state) {
            case "idle": r.detail = "YOLO 已暂停"; return r;
            case "loading": r.detail = "正在加载电脑端模型"; return r;
            case "error": r.detail = "识别服务异常，请在电脑端检查"; return r;
            case "running": break;
            default: throw new Exception("未知 YOLO 状态");
        }
        if (o.optBoolean("stale") || o.isNull("prediction") || !o.has("prediction")) {
            r.detail = "结果已过期，等待新画面"; return r;
        }
        double age = o.getDouble("frame_age_ms"), transfer = o.optDouble("transport_ms", 0);
        r.fps = o.getDouble("receive_fps");
        if (!Double.isFinite(age) || age < 0 || !Double.isFinite(transfer) || transfer < 0
                || !Double.isFinite(r.fps) || r.fps < 0 || r.fps > 1000)
            throw new Exception("YOLO 数据时效或帧率无效");
        r.sourceAge = (long) Math.ceil(age + transfer);
        if (r.sourceAge > 1500) { r.detail = "画面已过期，等待新数据"; return r; }
        JSONObject p = o.getJSONObject("prediction");
        if (!"prediction".equals(p.getString("type"))) throw new Exception("无效 YOLO 结果");
        r.people = p.getInt("detected_people");
        if (r.people < 0 || r.people > 100) throw new Exception("YOLO 人数无效");
        r.processingMs = p.optDouble("processing_ms", 0);
        if (!Double.isFinite(r.processingMs) || r.processingMs < 0) throw new Exception("YOLO 耗时无效");
        JSONArray detections = p.optJSONArray("static_detections");
        LinkedHashSet<String> labels = new LinkedHashSet<>();
        if (detections != null) for (int i = 0; i < Math.min(100, detections.length()); i++) {
            JSONObject item = detections.optJSONObject(i);
            if (item != null) { String label = label(item.optString("label")); if (!label.isEmpty()) labels.add(label); }
        }
        r.posture = labels.isEmpty() ? "未检出有效姿态" : String.join(" · ", labels);
        JSONObject scene = p.optJSONObject("scene_action");
        String action = scene == null ? "" : label(scene.optString("label"));
        r.action = action.isEmpty() ? "暂不确定 · 等待连续画面" : action;
        r.detail = "电脑端 YOLO 推理中"; r.valid = true;
        return r;
    }
    public static String label(String value) {
        switch (value) {
            case "standing": return "站立"; case "walking": return "走路";
            case "running": return "跑步"; case "fall_event": return "摔倒过程";
            case "prone": return "趴卧"; case "squatting": return "蹲下";
            case "curled_up": return "蜷缩"; case "sitting": return "坐姿";
            case "lying": return "躺卧"; case "bending": return "弯腰";
            case "stretching": return "伸展"; case "jumping": return "跳跃";
            case "sitting_down": return "坐下过程"; case "standing_up": return "起身过程";
            case "background": return "背景"; case "lying_other": return "其他卧姿";
            default: return "";
        }
    }
}
