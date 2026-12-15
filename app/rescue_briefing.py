"""DeepSeek-powered rescue briefing for a planned route.

The optimal path itself is computed by ``RescuePlanner`` (A*) — deterministic
geometry beats an LLM at path finding.  This module only turns the already
planned route plus the observed room structure into a short, readable Chinese
briefing for the rescuer.  It reuses the same DeepSeek wire format as
``Visual_recognition/host_action/action_web_server.py``: OpenAI-compatible
``/chat/completions``, key from ``DEEPSEEK_API_KEY`` or a local
``.deepseek_key`` file that never enters version control.
"""

from __future__ import annotations

import collections
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
KEY_FILE = PROJECT_DIR / ".deepseek_key"
DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"

SYSTEM_PROMPT = (
    "你是室内应急救援行动参谋。用户已通过毫米波雷达获得房间俯视布局"
    "和一条由 A* 算法计算好的避障路线（坐标单位为米，以雷达为原点，"
    "雷达正前方为 +y，右侧为 +x）。你只能依据给定数据用中文写一段"
    "不超过 180 字的行动简报：先用方位描述入口到目标的大致走法，"
    "再指出途中需要避开的障碍物，最后给出一句到达后的处置建议。"
    "不要编造数据中没有的信息，不要建议绕过算法给出的路线，"
    "不要声称你能控制任何设备。直接输出简报正文，不要标题。"
)


class BriefingUnavailable(RuntimeError):
    """Raised when no API key is configured or the API call fails."""


def load_api_key() -> str:
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if key:
        return key
    try:
        return KEY_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def describe_obstacles(occupancy: list[float], width: int, height: int,
                       cell: float, max_range: float,
                       threshold: float = 0.5,
                       max_clusters: int = 6) -> list[str]:
    """Group occupied cells into connected clusters and describe each as metres.

    Output lines like ``障碍物1: 横向 -2.0~-1.2 m（左），纵深 0.4~0.7 m，约 0.6 ㎡``.
    """
    blocked = [value >= threshold for value in occupancy]
    seen = [False] * len(blocked)
    clusters: list[list[tuple[int, int]]] = []
    for start_index in range(len(blocked)):
        if not blocked[start_index] or seen[start_index]:
            continue
        queue = collections.deque([start_index])
        seen[start_index] = True
        cells: list[tuple[int, int]] = []
        while queue:
            index = queue.popleft()
            row, col = divmod(index, width)
            cells.append((row, col))
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                r, c = row + dr, col + dc
                if 0 <= r < height and 0 <= c < width:
                    neighbour = r * width + c
                    if blocked[neighbour] and not seen[neighbour]:
                        seen[neighbour] = True
                        queue.append(neighbour)
        clusters.append(cells)
    clusters.sort(key=len, reverse=True)

    lines: list[str] = []
    for index, cells in enumerate(clusters[:max_clusters], start=1):
        rows = [row for row, _ in cells]
        cols = [col for _, col in cells]
        x_min = min(cols) * cell - max_range
        x_max = max(cols) * cell - max_range
        y_min = max_range - max(rows) * cell
        y_max = max_range - min(rows) * cell
        centre_x = (x_min + x_max) / 2
        side = "左侧" if centre_x < -0.3 else "右侧" if centre_x > 0.3 else "正前方"
        area = len(cells) * cell * cell
        lines.append(
            f"障碍物{index}: 横向 {x_min:+.1f}~{x_max:+.1f} m（{side}），"
            f"纵深 {y_min:.1f}~{y_max:.1f} m，约 {area:.1f} 平方米"
        )
    return lines


def build_context(route: dict, obstacle_lines: list[str]) -> str:
    """Compose the scene + route digest sent as DeepSeek context."""
    parts = ["房间地图（10 cm 栅格，雷达在(0,0)，正前方 +y，右 +x）："]
    parts.extend(obstacle_lines or ["未检测到明显障碍物"])
    if route.get("reachable"):
        path = route.get("path") or []
        waypoints = path[::max(1, len(path) // 8)] + [path[-1]] if path else []
        route_line = "；".join(f"({x:+.1f},{y:.1f})" for x, y in waypoints)
        parts.append(
            f"A* 规划路线：入口 {tuple(route['start'])} -> 跌倒人员 {tuple(route['goal'])}，"
            f"全程 {route['length_m']} m，按 1.2 m/s 步行预计 {route['eta_s']} 秒。"
            f"路线关键点：{route_line}"
        )
    else:
        parts.append(
            f"入口 {tuple(route['start'])} 到跌倒人员 {tuple(route['goal'])} "
            "未找到可行路线（障碍物可能封死了通路）。"
        )
    return "\n".join(parts)


class BriefingService:
    """Thin blocking DeepSeek client; call from a worker thread only."""

    def __init__(self, base_url: str | None = None, model: str | None = None,
                 timeout_s: float = 45.0) -> None:
        self.base_url = (base_url or os.environ.get("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL)).rstrip("/")
        self.model = model or os.environ.get("DEEPSEEK_MODEL", DEFAULT_MODEL)
        self.timeout_s = timeout_s
        self.key = load_api_key()

    def configured(self) -> bool:
        return bool(self.key)

    def request(self, route: dict, obstacle_lines: list[str]) -> str:
        if not self.configured():
            raise BriefingUnavailable(
                "已规划 A* 路线；未配置 DeepSeek API Key（DEEPSEEK_API_KEY 或 .deepseek_key），大模型简报不可用。"
            )
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_context(route, obstacle_lines)},
            ],
            "stream": False,
            "max_tokens": 600,
        }
        request = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "Authorization": "Bearer " + self.key},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = ""
            try:
                body = json.loads(error.read().decode("utf-8"))
                detail = (body.get("error") or {}).get("message", "")
            except Exception:
                pass
            raise BriefingUnavailable(f"DeepSeek 接口返回 HTTP {error.code}{'：' + detail if detail else ''}")
        except urllib.error.URLError as error:
            raise BriefingUnavailable(f"无法连接 DeepSeek：{error.reason}")
        except TimeoutError:
            raise BriefingUnavailable("DeepSeek 响应超时")
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise BriefingUnavailable("DeepSeek 返回了无法解析的数据")
        try:
            return data["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, TypeError):
            raise BriefingUnavailable("DeepSeek 返回结构异常")
