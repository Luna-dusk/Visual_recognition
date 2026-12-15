# 远程监测与数据分析

从仓库根目录启动雷达运行时，系统默认提供移动端 WebSocket 页面：

```powershell
python main.py --web-port 8765
```

手机和电脑访问 `http://<运行雷达电脑的局域网 IP>:8765`，即可实时看到状态、置信度和活动量。端口设为 `0` 可关闭 Web 服务。

每一条模型判定同时写入 `results/detection_log.csv` 和 `results/detections.sqlite3`。生成当天或指定日期的统计报告：

```powershell
python daily_report.py --date 2026-07-19
```

报告 `results/daily_report.json` 包含状态占比、按小时平均活动量曲线和健康评分。评分只是设备运行指标，不能用于诊断。

企业微信机器人：在企业微信群创建机器人后，将 Webhook 放到环境变量（避免把密钥写进源码），再启动程序：

```powershell
$env:WECOM_WEBHOOK_URL = 'https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=<你的机器人key>'
python main.py
```

也可临时使用 `--wecom-webhook <url>`。仅在跌倒确认逻辑确认后发送，默认五分钟内不重复告警。小程序/公众号可以使用此移动端页面作为后端实时数据源；若要正式发布小程序，还需要在微信公众平台配置合法域名和业务服务器。
