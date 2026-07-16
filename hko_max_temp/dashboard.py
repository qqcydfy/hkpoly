from __future__ import annotations

import argparse
import json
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
from hko_max_temp.polymarket import (
    fetch_hong_kong_order_books,
    fetch_hong_kong_settlement,
)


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


def _predictions_for_date(
    predictions: pd.DataFrame,
    selected_date: object,
) -> pd.DataFrame:
    forecast_dates = pd.to_datetime(
        predictions["forecast_date"], errors="coerce"
    ).dt.date
    return predictions.loc[forecast_dates == selected_date].copy()


def _temperature_probability_table(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    bin_order: list[str] = []
    for _, prediction in predictions.iterrows():
        try:
            payload = json.loads(str(prediction.get("prediction_json", "{}")))
            probabilities = payload.get("temperature_bin_probabilities") or {}
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
        if not isinstance(probabilities, dict) or not probabilities:
            continue
        for label in probabilities:
            if label not in bin_order:
                bin_order.append(label)
        row: dict[str, object] = {
            "cutoff": prediction.get("cutoff"),
            "mode": prediction.get("mode"),
            "run_kind": prediction.get("run_kind"),
        }
        for label, probability in probabilities.items():
            try:
                row[label] = round(float(probability) * 100, 3)
            except (TypeError, ValueError):
                row[label] = None
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).reindex(columns=["cutoff", "mode", "run_kind", *bin_order])


def _render_predictions(store: LiveStore, selected_date: object) -> None:
    predictions = store.predictions()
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
    selected = _predictions_for_date(predictions, selected_date).sort_values(
        ["cutoff", "mode", "generated_at"]
    )
    if selected.empty:
        st.info(f"{selected_date} 暂无预测记录，请在日历中选择其他日期。")
    else:
        st.caption(f"{selected_date} · 共 {len(selected)} 条预测记录")
        st.dataframe(
            selected[display_columns],
            use_container_width=True,
            hide_index=True,
        )
        st.download_button(
            f"导出 {selected_date} 预测 CSV",
            selected.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"hko_live_predictions_{selected_date}.csv",
            mime="text/csv",
        )
        probability_table = _temperature_probability_table(selected)
        if not probability_table.empty:
            st.markdown("#### 各温度档位预测概率")
            st.caption("每行对应上方一条预测；概率单位为%。")
            probability_columns = {
                column: st.column_config.NumberColumn(column, format="%.2f%%")
                for column in probability_table.columns[3:]
            }
            st.dataframe(
                probability_table,
                hide_index=True,
                width="stretch",
                column_config=probability_columns,
            )

    with st.expander("导出完整历史数据"):
        st.caption("完整历史包含所有日期、时点和模型版本，不受上方日历筛选影响。")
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
    st.markdown("#### 累计结算表现（全部日期）")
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


@st.cache_data(ttl=12, show_spinner=False)
def _load_polymarket_order_books(target_date_iso: str):
    return fetch_hong_kong_order_books(target_date=target_date_iso)


@st.cache_data(ttl=300, show_spinner=False)
def _load_polymarket_settlement(target_date_iso: str):
    return fetch_hong_kong_settlement(target_date_iso)


def _polymarket_date_mode(selected_date: object, today: object) -> str:
    offset = (pd.Timestamp(selected_date).date() - pd.Timestamp(today).date()).days
    if 0 <= offset <= 2:
        return "live"
    if -3 <= offset < 0:
        return "settlement"
    return "unavailable"


def _render_polymarket_order_books(selected_date: object) -> None:
    selected = pd.Timestamp(selected_date).date()
    today = hk_now().date()
    day_offset = (selected - today).days
    mode = _polymarket_date_mode(selected, today)
    if mode == "settlement":
        st.subheader("Polymarket 香港最高温结算结果")
        st.caption("仅读取公开事件元数据，不读取历史订单簿")
        try:
            settlement = _load_polymarket_settlement(selected.isoformat())
        except Exception as error:
            st.warning(
                f"暂时无法读取 {selected} 的 Polymarket 结算信息："
                f"{type(error).__name__}: {error}"
            )
            return
        st.markdown(f"**[{settlement.event_title}]({settlement.event_url})**")
        if settlement.resolved:
            st.success(f"正式结算档位：{settlement.winning_tier}")
        else:
            st.info("该事件尚未完成 Polymarket 正式结算。")
        st.caption(
            "结算判据：事件已关闭、全部子市场状态为 resolved，且只有一个 Yes=1 档位。"
        )
        return
    if mode == "unavailable":
        st.subheader("Polymarket 香港最高温市场")
        if day_offset < -3:
            st.info("历史结算结果仅读取今天之前的最近三天。")
        else:
            st.info("实时订单簿仅支持香港时间的今天、明天和后天。")
        return
    st.subheader("Polymarket 香港最高温实时订单簿")
    st.caption("公开只读行情 · Yes 代币 · 不连接钱包、不下单")
    try:
        snapshot = _load_polymarket_order_books(selected.isoformat())
    except Exception as error:
        st.warning(
            f"暂时无法读取 {selected} 的 Polymarket 行情："
            f"{type(error).__name__}: {error}"
        )
        return
    st.markdown(f"**[{snapshot.event_title}]({snapshot.event_url})**")
    time_text = (
        snapshot.book_time.strftime("%Y-%m-%d %H:%M:%S")
        if snapshot.book_time is not None
        else snapshot.fetched_at.strftime("%Y-%m-%d %H:%M:%S")
    )
    st.caption(
        f"市场日期：{snapshot.market_date} · 订单簿时间（香港）：{time_text} · 每15秒刷新"
    )
    frame = pd.DataFrame(snapshot.rows).rename(
        columns={
            "temperature_tier": "温度档位",
            "best_bid_cents": "最高买价(¢)",
            "best_ask_cents": "最低卖价(¢)",
        }
    )
    st.dataframe(
        frame,
        hide_index=True,
        width="stretch",
        column_config={
            "温度档位": st.column_config.TextColumn("温度档位"),
            "最高买价(¢)": st.column_config.NumberColumn("最高买价(¢)", format="%.1f"),
            "最低卖价(¢)": st.column_config.NumberColumn("最低卖价(¢)", format="%.1f"),
        },
    )
    st.caption("空白价格表示该档位的 Yes 代币当前没有对应方向的挂单。")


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
    def live_status_panels() -> None:
        runs = store.runs(10)
        st.subheader("任务状态")
        if runs.empty:
            st.caption("尚无任务。")
        else:
            st.dataframe(runs, use_container_width=True, hide_index=True)
        _render_health(store)

    live_status_panels()

    initial_predictions = store.predictions()
    if initial_predictions.empty:
        default_prediction_date = hk_now().date()
    else:
        default_prediction_date = pd.to_datetime(
            initial_predictions["forecast_date"], errors="coerce"
        ).dt.date.max()
    st.subheader("纸面实盘预测")
    selected_prediction_date = st.date_input(
        "选择预测日期",
        value=default_prediction_date,
        format="YYYY-MM-DD",
        key="prediction_calendar_date",
        help="点击输入框可按月份浏览日历，再选择需要查看的预测日期。",
    )

    @st.fragment(run_every="5s")
    def prediction_panel() -> None:
        _render_predictions(store, selected_prediction_date)

    prediction_panel()

    @st.fragment(run_every="15s")
    def polymarket_panel() -> None:
        _render_polymarket_order_books(selected_prediction_date)

    polymarket_panel()


if __name__ == "__main__":
    main()
