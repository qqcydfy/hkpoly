from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .backtesting import BacktestResult


def _markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    selected = frame[columns].copy()
    for column in selected.columns:
        if pd.api.types.is_float_dtype(selected[column]):
            selected[column] = selected[column].map(
                lambda value: "" if pd.isna(value) else f"{value:.3f}"
            )
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    rows = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in selected.itertuples(index=False, name=None)
    ]
    return "\n".join([header, separator, *rows])


def write_quality_report(quality: dict[str, dict], destination: str | Path) -> Path:
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# HKO最高温预测数据质量报告",
        "",
        "所有气象特征均以文件内容中的香港本地时间作为 event time；文件名只用于估计 available time。",
        "",
        "| 数据源 | 行数 | 天数 | 冲突 | 数值格式修复 | 回退可获得时间 | 可获得延迟中位数(分钟) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for source, item in quality.items():
        if source == "daily":
            continue
        lines.append(
            f"| {source} | {item.get('rows', 0)} | {item.get('days', '')} | "
            f"{item.get('conflict_rows', 0)} | {item.get('repaired_numeric_values', 0) or 0} | "
            f"{item.get('availability_fallback_rows', 0)} | "
            f"{item.get('median_availability_delay_min', '')} |"
        )
    lines.extend(["", "## 缺失日期", ""])
    for source, item in quality.items():
        missing = item.get("missing_days", [])
        if missing:
            lines.append(f"- {source}: {', '.join(missing)}")
    lines.extend(["", "## 字段级缺失", ""])
    for source, item in quality.items():
        missing_values = item.get("missing_values") or {}
        if missing_values:
            details = ", ".join(f"{name}={count}" for name, count in missing_values.items())
            lines.append(f"- {source}: {details}")
    daily = quality.get("daily", {})
    lines.extend(
        [
            "",
            "## 每日目标与官方预报",
            "",
            f"- 日期范围：{daily.get('date_min', '')} 至 {daily.get('date_max', '')}",
            f"- 行数：{daily.get('rows', 0)}",
            f"- 实际最高温缺失：{daily.get('actual_missing', 0)}",
            f"- 官方预报缺失：{daily.get('official_forecast_missing', 0)}",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_reliability_svg(reliability: pd.DataFrame, destination: str | Path) -> Path:
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    width, height = 760, 540
    left, top, plot_w, plot_h = 80, 40, 600, 420
    colors = {"1200": "#2563eb", "1230": "#0f766e", "1300": "#d97706", "1330": "#dc2626"}

    def xy(x: float, y: float) -> tuple[float, float]:
        return left + x * plot_w, top + (1 - y) * plot_h

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="380" y="24" text-anchor="middle" font-family="Arial" font-size="18">Probability interval reliability</text>',
    ]
    for tick in [0, 0.25, 0.5, 0.75, 1.0]:
        x, y = xy(tick, tick)
        svg.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left+plot_w}" y2="{y:.1f}" stroke="#e5e7eb"/>')
        svg.append(f'<text x="{left-12}" y="{y+4:.1f}" text-anchor="end" font-family="Arial" font-size="12">{tick:.2f}</text>')
        svg.append(f'<text x="{x:.1f}" y="{top+plot_h+20}" text-anchor="middle" font-family="Arial" font-size="12">{tick:.2f}</text>')
    x0, y0 = xy(0, 0)
    x1, y1 = xy(1, 1)
    svg.append(f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}" stroke="#6b7280" stroke-dasharray="5,5"/>')
    primary = reliability[
        (reliability["variant"] == "core") & (reliability["model_kind"] == "hgb")
    ]
    for index, (cutoff, group) in enumerate(primary.groupby("cutoff")):
        group = group.sort_values("nominal_coverage")
        points = " ".join(
            f"{xy(float(row.nominal_coverage), float(row.observed_coverage))[0]:.1f},"
            f"{xy(float(row.nominal_coverage), float(row.observed_coverage))[1]:.1f}"
            for row in group.itertuples()
        )
        color = colors.get(str(cutoff), "#111827")
        svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"/>')
        for row in group.itertuples():
            x, y = xy(float(row.nominal_coverage), float(row.observed_coverage))
            svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}"/>')
        legend_y = 70 + index * 24
        svg.append(f'<line x1="690" y1="{legend_y}" x2="715" y2="{legend_y}" stroke="{color}" stroke-width="3"/>')
        svg.append(f'<text x="722" y="{legend_y+4}" font-family="Arial" font-size="12">{cutoff}</text>')
    svg.extend(
        [
            f'<text x="{left+plot_w/2}" y="{height-24}" text-anchor="middle" font-family="Arial" font-size="14">Nominal coverage</text>',
            f'<text x="22" y="{top+plot_h/2}" text-anchor="middle" transform="rotate(-90 22 {top+plot_h/2})" font-family="Arial" font-size="14">Observed coverage</text>',
            "</svg>",
        ]
    )
    path.write_text("\n".join(svg), encoding="utf-8")
    return path


def write_backtest_report(result: BacktestResult, destination: str | Path) -> Path:
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    main = result.metrics[
        result.metrics["variant"].isin(
            ["core", "baseline_official", "baseline_sofar"]
        )
    ].copy()
    columns = [
        "cutoff",
        "variant",
        "model_kind",
        "n",
        "mae",
        "rmse",
        "bias",
        "within_0_5",
        "interval_80_coverage",
        "crps",
    ]
    lines = [
        "# 香港天文台每日最高温滚动预测回测",
        "",
        "采用月度扩展窗口：核心模型从2022年训练并逐月预测2023–2025；每个测试月只使用此前数据。",
        "概率区间由此前月份的真实走步残差校准，首月使用训练期末留出段初始化。",
        "",
        "## 核心结果",
        "",
        _markdown_table(main, columns),
        "",
        "## 验收",
        "",
        "```json",
        json.dumps(result.acceptance, ensure_ascii=False, indent=2),
        "```",
        "",
        "## 降雨增强模型上线门槛",
        "",
        "```json",
        json.dumps(result.rain_gate, ensure_ascii=False, indent=2),
        "```",
        "",
        "## 概率校准",
        "",
        "详见 `reliability.csv` 和 `reliability_curve.svg`。",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
