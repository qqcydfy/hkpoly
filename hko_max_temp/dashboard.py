from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

from hko_max_temp.data import TIMEZONE
from hko_max_temp.live import hk_now, select_live_cutoff
from hko_max_temp.live_config import load_live_config
from hko_max_temp.live_storage import LiveStore


FIELD_HELP = {
    "full_collector": "使用11:25起本地预采集序列；只有完整且无关键质量错误时才生成。",
    "click_only": "只使用点击启动后首次获得的数据，用于监控晚启动造成的特征缺失。",
    "P10/P90": "中央80%预测区间边界；长期约80%的实况应落在区间内。",
    "模型改善": "官方预报绝对误差减模型绝对误差；正值表示模型更准。",
}


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--live-dir", default="outputs/live")
    parser.add_argument("--model-dir", default="outputs/models")
    parser.add_argument("--config", default="live_config.toml")
    values, _ = parser.parse_known_args(sys.argv[1:])
    return values


def _start_background_prediction(args: argparse.Namespace) -> None:
    command = [
        sys.executable,
        "-m",
        "hko_max_temp",
        "live-run",
        "--live-dir",
        str(Path(args.live_dir).resolve()),
        "--model-dir",
        str(Path(args.model_dir).resolve()),
        "--config",
        str(Path(args.config).resolve()),
    ]
    kwargs = {"cwd": str(Path.cwd())}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]
    subprocess.Popen(command, **kwargs)


def _render_health(store: LiveStore) -> None:
    health = store.health()
    st.subheader("数据源健康度")
    if health.empty:
        st.info("尚未采集数据。启动预测或运行 live-collect 后会显示。")
        return
    now = hk_now()
    health["内容时间"] = pd.to_datetime(health["event_time"], errors="coerce", utc=True).dt.tz_convert(TIMEZONE)
    health["最近请求"] = pd.to_datetime(health["fetched_at"], errors="coerce", utc=True).dt.tz_convert(TIMEZONE)
    health["内容年龄(分钟)"] = (now - health["内容时间"]).dt.total_seconds().div(60).round(1)
    health["状态"] = health.apply(
        lambda row: "正常" if bool(row["ok"]) and (pd.isna(row["内容年龄(分钟)"]) or row["内容年龄(分钟)"] <= 20) else "异常/陈旧",
        axis=1,
    )
    st.dataframe(
        health[["source", "状态", "内容时间", "内容年龄(分钟)", "最近请求", "error"]],
        use_container_width=True,
        hide_index=True,
    )


def _render_predictions(store: LiveStore) -> None:
    predictions = store.predictions()
    st.subheader("纸面实盘预测")
    if predictions.empty:
        st.info("尚无预测结果。")
        return
    for column in ("generated_at", "started_at"):
        predictions[column] = pd.to_datetime(predictions[column], errors="coerce", utc=True).dt.tz_convert(TIMEZONE)
    display_columns = [
        "forecast_date",
        "cutoff",
        "mode",
        "run_kind",
        "current_max_c",
        "official_forecast_c",
        "point_c",
        "p10_c",
        "p90_c",
        "actual_max_c",
        "absolute_error_c",
        "improvement_c",
        "model_variant",
        "model_version",
        "generated_at",
    ]
    st.dataframe(predictions[display_columns], use_container_width=True, hide_index=True)
    st.download_button(
        "导出全部预测 CSV",
        predictions.to_csv(index=False).encode("utf-8-sig"),
        file_name="hko_live_predictions.csv",
        mime="text/csv",
    )

    settled = predictions[
        (predictions["mode"] == "full_collector")
        & predictions["actual_max_c"].notna()
    ].copy()
    if settled.empty:
        st.caption("次日结算后将在这里显示累计真实表现。")
        return
    # One locked shadow result per date/cutoff is the primary performance series.
    settled = settled.sort_values("generated_at").drop_duplicates(
        ["forecast_date", "cutoff", "model_version"], keep="first"
    )
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("完整实盘 MAE", f"{settled['absolute_error_c'].mean():.3f}°C")
    col2.metric("误差≤0.5°C", f"{(settled['absolute_error_c'] <= 0.5).mean():.1%}")
    coverage = ((settled["actual_max_c"] >= settled["p10_c"]) & (settled["actual_max_c"] <= settled["p90_c"])).mean()
    col3.metric("80%区间覆盖", f"{coverage:.1%}")
    col4.metric("平均优于官方", f"{settled['improvement_c'].mean():+.3f}°C")
    chart = settled.assign(date=pd.to_datetime(settled["forecast_date"]))[
        ["date", "absolute_error_c", "cutoff"]
    ].pivot_table(index="date", columns="cutoff", values="absolute_error_c", aggfunc="mean")
    st.line_chart(chart, y_label="绝对误差 (°C)")


def main() -> None:
    args = _arguments()
    config = load_live_config(args.config)
    store = LiveStore(args.live_dir)
    st.set_page_config(page_title="香港最高温纸面实盘", page_icon="🌡️", layout="wide")
    st.title("香港天文台每日最高温纸面实盘")

    @st.fragment(run_every="1s")
    def live_controls() -> None:
        # Keep the clock and time-dependent cutoff button current without
        # rerunning the heavier database tables on every second.
        now = hk_now()
        st.caption(
            f"香港时间：{now.strftime('%Y-%m-%d %H:%M:%S')} · 不连接交易或资金账户"
        )

        try:
            target = select_live_cutoff(now, config.cutoffs)
            target_text = f"当前点击将选择 {target[:2]}:{target[2:]} 快照"
            allowed = True
        except ValueError:
            target_text = "启动窗口为香港时间12:00–13:30"
            allowed = False
        st.info(target_text)
        if st.button(
            "启动今日预测",
            type="primary",
            disabled=not allowed,
            use_container_width=True,
        ):
            _start_background_prediction(args)
            st.success("预测任务已在后台启动；页面会自动刷新等待状态和结果。")

    live_controls()

    with st.expander("字段说明"):
        for name, description in FIELD_HELP.items():
            st.markdown(f"- **{name}**：{description}")

    @st.fragment(run_every="5s")
    def live_panels() -> None:
        runs = store.runs(10)
        st.subheader("任务状态")
        if runs.empty:
            st.caption("尚无任务。")
        else:
            st.dataframe(runs, use_container_width=True, hide_index=True)
        _render_health(store)
        _render_predictions(store)

    live_panels()


if __name__ == "__main__":
    main()
