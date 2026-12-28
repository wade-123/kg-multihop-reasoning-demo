"""Generate the two vector-like PNG figures used in the course paper."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
FONT_REGULAR = r"C:\Windows\Fonts\msyh.ttc"
FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"

INK = "#162321"
MUTED = "#647471"
TEAL = "#0d7468"
TEAL_DARK = "#07564e"
ORANGE = "#d96b38"
GOLD = "#c59534"
LINE = "#dce2dc"
PAPER = "#fbfaf6"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REGULAR, size)


def rounded(draw: ImageDraw.ImageDraw, box: Tuple[int, int, int, int], radius: int, fill: str, outline: str | None = None, width: int = 1) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def wrap_text(text: str, max_chars: int) -> List[str]:
    lines: List[str] = []
    while len(text) > max_chars:
        lines.append(text[:max_chars])
        text = text[max_chars:]
    if text:
        lines.append(text)
    return lines


def draw_architecture() -> None:
    width, height = 1800, 760
    image = Image.new("RGB", (width, height), PAPER)
    draw = ImageDraw.Draw(image)

    draw.text((70, 48), "知识图谱多跳推理原型：问题—方法—验证闭环", font=font(32, True), fill=INK)
    draw.text((70, 98), "离线可复现 · 每个模块可单独替换 · 输出附带证据与拒答理由", font=font(19), fill=MUTED)

    cards = [
        ("01", "查询理解", ["实体链接", "目标类型推断", "关系线索抽取"], "#e7f1ee"),
        ("02", "混合路径搜索", ["贪心 / Beam", "加权 A*", "MCTS 候选池"], "#e9f0f7"),
        ("03", "语义与结构重排", ["TF-IDF 语义", "覆盖度 / 对比边界", "关系顺序一致性"], "#f5efe4"),
        ("04", "小样本校准", ["GA 进化 5 维权重", "Platt 候选校准", "查询级门限选择"], "#f3ecef"),
        ("05", "风险门控与解释", ["拒答低置信 / 错序", "逐边证据回传", "候选排序可视化"], "#fbeee7"),
    ]
    card_w, card_h, gap, left, top = 286, 300, 48, 70, 165
    centers: List[int] = []
    for index, (number, title, bullets, fill) in enumerate(cards):
        x = left + index * (card_w + gap)
        centers.append(x + card_w // 2)
        rounded(draw, (x, top, x + card_w, top + card_h), 24, fill, LINE, 2)
        draw.ellipse((x + 22, top + 22, x + 68, top + 68), fill=TEAL_DARK)
        draw.text((x + 45, top + 45), number, font=font(17, True), fill="white", anchor="mm")
        draw.text((x + 22, top + 88), title, font=font(24, True), fill=INK)
        for j, bullet in enumerate(bullets):
            y = top + 145 + j * 43
            draw.ellipse((x + 24, y + 13, x + 32, y + 21), fill=ORANGE if index == 4 else TEAL)
            draw.text((x + 44, y), bullet, font=font(18), fill="#445653")
        if index < len(cards) - 1:
            x1 = x + card_w + 8
            x2 = x + card_w + gap - 8
            y = top + card_h // 2
            draw.line((x1, y, x2 - 8, y), fill="#9fb0ab", width=3)
            draw.polygon([(x2, y), (x2 - 12, y - 7), (x2 - 12, y + 7)], fill="#9fb0ab")

    # Bottom band: what is verified and returned.
    band_top = 530
    rounded(draw, (70, band_top, 1730, 690), 22, "#ffffff", LINE, 2)
    draw.text((98, band_top + 24), "输出与验证", font=font(20, True), fill=TEAL_DARK)
    items = [
        ("答案", "仅当证据通过校验", TEAL),
        ("证据链", "实体—关系—实体逐边可追溯", "#315d8b"),
        ("校准置信度", "开发集 24 条查询拟合", GOLD),
        ("风险标记", "无证据 / 低置信 / 错序 → 拒答", ORANGE),
    ]
    positions = [430, 760, 1090, 1390]
    widths = [180, 330, 290, 330]
    for (title, desc, color), pos, w in zip(items, positions, widths):
        draw.ellipse((pos, band_top + 31, pos + 12, band_top + 43), fill=color)
        draw.text((pos + 22, band_top + 22), title, font=font(19, True), fill=INK)
        draw.text((pos + 22, band_top + 54), desc, font=font(16), fill=MUTED)
    draw.text((98, band_top + 92), "开发集拟合 GA 权重与 Platt 校准；固定测试集仅用于最终比较。", font=font(16), fill=MUTED)

    OUT.mkdir(parents=True, exist_ok=True)
    image.save(OUT / "fig_architecture.png", quality=95)


def draw_benchmark() -> None:
    metrics_payload = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))
    metrics = metrics_payload["metrics"]
    modes = ["greedy", "beam", "astar", "ensemble", "ensemble_ga", "hybrid"]
    labels = ["贪心", "集束", "加权A*", "候选集成", "集成+GA", "完整混合"]
    series = [
        ("Hit@1", "hit1", "#168577"),
        ("不可答拒答率", "unanswerable_rejection_rate", "#315d8b"),
        ("选择性准确率", "selective_accuracy", "#c59534"),
        ("幻觉率↓", "hallucination_rate", "#d96b38"),
    ]
    width, height = 1800, 840
    image = Image.new("RGB", (width, height), PAPER)
    draw = ImageDraw.Draw(image)
    draw.text((72, 40), "固定测试集上的方法对比（128 条查询）", font=font(30, True), fill=INK)
    draw.text((72, 86), "数值越低越好：幻觉率；其余越高越好。所有数据来自 results/metrics.json。", font=font(17), fill=MUTED)

    # Legend
    legend_x = 72
    for label, _key, color in series:
        rounded(draw, (legend_x, 126, legend_x + 22, 148), 5, color)
        draw.text((legend_x + 31, 123), label, font=font(17), fill="#495b58")
        legend_x += 190

    plot_left, plot_right, plot_top, plot_bottom = 95, 1730, 196, 708
    chart_h = plot_bottom - plot_top
    # Grid and y labels
    for tick in [0.0, 0.25, 0.5, 0.75, 1.0]:
        y = plot_bottom - int(chart_h * tick)
        draw.line((plot_left, y, plot_right, y), fill=LINE, width=1)
        draw.text((plot_left - 14, y), f"{tick:.2f}", font=font(14), fill="#8b9995", anchor="rm")
    group_w = (plot_right - plot_left) / len(modes)
    bar_w = 38
    gap = 12
    group_inner = len(series) * bar_w + (len(series) - 1) * gap
    for group_index, (mode, label) in enumerate(zip(modes, labels)):
        center = plot_left + group_w * (group_index + 0.5)
        start_x = center - group_inner / 2
        for series_index, (_series_label, key, color) in enumerate(series):
            value = float(metrics[mode][key])
            bar_height = max(2, int(chart_h * value))
            x = start_x + series_index * (bar_w + gap)
            y0 = plot_bottom - bar_height
            rounded(draw, (int(x), y0, int(x + bar_w), plot_bottom), 7, color)
            draw.text((x + bar_w / 2, y0 - 8), f"{value:.2f}", font=font(13, True), fill="#435653", anchor="mb")
        draw.text((center, plot_bottom + 18), label, font=font(17, True), fill=INK, anchor="ma")
        if mode == "hybrid":
            draw.line((center - 48, plot_bottom + 46, center + 48, plot_bottom + 46), fill=ORANGE, width=3)
            draw.text((center, plot_bottom + 54), "本文方案", font=font(14, True), fill=ORANGE, anchor="ma")

    draw.text((72, 792), "注：合成基准仅用于验证工程闭环，不代表真实开放世界图谱上的性能。", font=font(15), fill=MUTED)
    image.save(OUT / "fig_benchmark.png", quality=95)


if __name__ == "__main__":
    draw_architecture()
    draw_benchmark()
    print("Saved figures to", OUT)

