from __future__ import annotations

import json
import os
from datetime import datetime
from io import StringIO
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
DATA_FILE = DATA_DIR / "submissions.csv"

ADMIN_USER = os.getenv("ADMIN_USER", "admin")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "admin123")
DEEPSEEK_API_URL = "https://api.deepseek.com/chat/completions"


QUESTIONS = [
    {"id": "q1", "text": "最近两周，我经常感到紧张、担心或坐立不安。", "dim": "anxiety"},
    {"id": "q2", "text": "我会反复担心考试、成绩或老师评价。", "dim": "anxiety"},
    {"id": "q3", "text": "遇到小问题时，我也容易往坏处想。", "dim": "anxiety"},
    {"id": "q4", "text": "我感觉最近学习任务压得我喘不过气。", "dim": "pressure"},
    {"id": "q5", "text": "我很难在学习和休息之间找到平衡。", "dim": "pressure"},
    {"id": "q6", "text": "我最近容易烦躁，情绪恢复比较慢。", "dim": "pressure"},
    {"id": "q7", "text": "我入睡困难，或夜里容易醒来。", "dim": "sleep"},
    {"id": "q8", "text": "即使睡了一晚，我白天仍然觉得疲惫。", "dim": "sleep"},
    {"id": "q9", "text": "我会因为学习或人际问题影响睡眠。", "dim": "sleep"},
    {"id": "q10", "text": "我不太愿意主动和同学交流。", "dim": "social"},
    {"id": "q11", "text": "在小组活动中，我常常担心自己说错话。", "dim": "social"},
    {"id": "q12", "text": "我觉得自己很难融入班级或同伴圈。", "dim": "social"},
    {"id": "q13", "text": "上课或写作业时，我很容易分心。", "dim": "attention"},
    {"id": "q14", "text": "我经常拖延重要的学习任务。", "dim": "attention"},
    {"id": "q15", "text": "我最近很难保持持续的学习动力。", "dim": "attention"},
    {"id": "q16", "text": "当别人批评我时，我会持续难受很久。", "dim": "self"},
    {"id": "q17", "text": "我经常觉得自己不够好。", "dim": "self"},
    {"id": "q18", "text": "我遇到压力时，不太知道该向谁求助。", "dim": "support"},
    {"id": "q19", "text": "我很少主动告诉家长或老师自己的真实感受。", "dim": "support"},
    {"id": "q20", "text": "最近两周，我有过不想上学或逃避一切的念头。", "dim": "risk"},
]

DIMENSION_NAMES = {
    "anxiety": "焦虑倾向",
    "pressure": "情绪压力",
    "sleep": "睡眠质量风险",
    "social": "社交退缩倾向",
    "attention": "学习专注波动",
    "self": "自我评价压力",
    "support": "求助支持不足",
    "risk": "回避/危机信号",
}

PRESSURE_SOURCES = ["学业任务", "考试压力", "同伴关系", "家庭沟通", "睡眠不足", "自我期待", "暂不确定"]
LIKERT = {
    "1 从不": 1,
    "2 偶尔": 2,
    "3 有时": 3,
    "4 经常": 4,
    "5 总是": 5,
}


def configure_page() -> None:
    st.set_page_config(page_title="AI 心理测评系统", page_icon="🧠", layout="wide")
    st.markdown(
        """
        <style>
        .main .block-container { max-width: 1240px; padding-top: 1.2rem; }
        div[data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #d9dee8;
            border-radius: 8px;
            padding: 14px 16px;
        }
        .notice {
            border: 1px solid #d9dee8;
            background: #ffffff;
            border-radius: 8px;
            padding: 14px 16px;
            line-height: 1.7;
        }
        .risk-high { color: #b42318; font-weight: 700; }
        .risk-mid { color: #b54708; font-weight: 700; }
        .risk-low { color: #067647; font-weight: 700; }
        .small { color: #5f6675; font-size: 13px; }
        .stButton > button { border-radius: 6px; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def ensure_data_file() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    if not DATA_FILE.exists():
        pd.DataFrame(columns=submission_columns()).to_csv(DATA_FILE, index=False, encoding="utf-8-sig")


def submission_columns() -> list[str]:
    score_cols = list(DIMENSION_NAMES.keys())
    q_cols = [q["id"] for q in QUESTIONS]
    return [
        "submit_id",
        "submitted_at",
        "student_id",
        "name",
        "class_name",
        "gender",
        "main_source",
        "overall_score",
        "risk_level",
        "ai_report",
        *score_cols,
        *q_cols,
    ]


def load_submissions() -> pd.DataFrame:
    ensure_data_file()
    return pd.read_csv(DATA_FILE, encoding="utf-8-sig")


def save_submission(record: dict) -> None:
    ensure_data_file()
    df = load_submissions()
    df = pd.concat([df, pd.DataFrame([record])], ignore_index=True)
    df.to_csv(DATA_FILE, index=False, encoding="utf-8-sig")


def calculate_scores(answers: dict[str, int]) -> dict[str, int]:
    scores = {}
    for dim in DIMENSION_NAMES:
        items = [q for q in QUESTIONS if q["dim"] == dim]
        if not items:
            continue
        raw = sum(answers[q["id"]] for q in items)
        min_score = len(items) * 1
        max_score = len(items) * 5
        scores[dim] = round((raw - min_score) / (max_score - min_score) * 100)
    return scores


def classify_risk(scores: dict[str, int]) -> tuple[str, int]:
    weighted = (
        scores["anxiety"] * 0.18
        + scores["pressure"] * 0.22
        + scores["sleep"] * 0.14
        + scores["social"] * 0.14
        + scores["attention"] * 0.10
        + scores["self"] * 0.10
        + scores["support"] * 0.06
        + scores["risk"] * 0.06
    )
    overall = round(weighted)
    if scores["risk"] >= 75 or scores["pressure"] >= 80 or (scores["anxiety"] >= 75 and scores["sleep"] >= 65):
        return "重点关注", overall
    if overall >= 65 or scores["social"] >= 75 or scores["support"] >= 75:
        return "持续观察", overall
    return "状态稳定", overall


def local_report(student: dict, scores: dict[str, int], risk_level: str) -> str:
    high_dims = [name for key, name in DIMENSION_NAMES.items() if scores.get(key, 0) >= 65]
    focus = "、".join(high_dims[:4]) if high_dims else "整体心理状态"
    return f"""### 问题定位
{student['name']}本次测评风险等级为 **{risk_level}**，综合风险分为 **{student['overall_score']}**。当前需要重点关注：{focus}。

### 原因分析
学生自评显示主要压力源为 **{student['main_source']}**。若高分集中在焦虑、压力和睡眠维度，可能与阶段性学习负荷、考试期待、作息不足有关；若高分集中在社交或求助维度，可能存在表达顾虑、同伴支持不足或不愿主动求助。

### 可执行建议
建议班主任先进行一次低压力、非评判式沟通，确认最近一周睡眠、学习任务和同伴关系变化。若为“重点关注”，建议 48 小时内转介心理老师复核；若为“持续观察”，建议 7 到 14 天后复测，并安排同伴支持或学习任务拆分。
"""


def call_deepseek(api_key: str, student: dict, scores: dict[str, int], answers: dict[str, int]) -> str:
    payload = {
        "model": "deepseek-chat",
        "temperature": 0.3,
        "messages": [
            {
                "role": "system",
                "content": (
                    "你是学校心理测评辅助分析助手。请基于学生自评量表生成教育场景可用的心理反馈。"
                    "不能做医学诊断，不能贴标签。输出必须包含：问题定位、原因分析、可执行建议。"
                    "如果存在明显危机或极高压力信号，要建议班主任和心理老师尽快人工复核。"
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "学生信息": student,
                        "维度分数_0到100_越高风险越高": scores,
                        "题目作答_1到5_越高越符合": answers,
                        "题目文本": {q["id"]: q["text"] for q in QUESTIONS},
                    },
                    ensure_ascii=False,
                ),
            },
        ],
    }
    response = requests.post(
        DEEPSEEK_API_URL,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=payload,
        timeout=45,
    )
    response.raise_for_status()
    data = response.json()
    return data["choices"][0]["message"]["content"].strip()


def get_deepseek_key() -> str:
    try:
        secret_key = st.secrets.get("DEEPSEEK_API_KEY", "")
    except Exception:
        secret_key = ""
    return os.getenv("DEEPSEEK_API_KEY", "") or secret_key or st.session_state.get("deepseek_api_key", "")


def render_sidebar() -> str:
    with st.sidebar:
        st.title("AI 心理测评")
        page = st.radio("入口", ["学生测评", "管理员后台"], label_visibility="collapsed")
        st.divider()
        st.markdown("**DeepSeek 配置**")
        key_input = st.text_input("DeepSeek API Key", type="password", help="也可以设置环境变量 DEEPSEEK_API_KEY")
        if key_input:
            st.session_state.deepseek_api_key = key_input
        st.caption("学生提交后会调用 DeepSeek 生成分析。未配置 Key 时，只能保存测评分数，不能生成 DeepSeek 报告。")
    return page


def render_student_page() -> None:
    st.title("学生心理测评")
    st.caption("请根据最近两周真实感受作答。结果将用于班主任和心理老师做支持性跟进。")

    with st.form("student_form"):
        col1, col2, col3 = st.columns(3)
        student_id = col1.text_input("学号", placeholder="例如 S01")
        name = col2.text_input("姓名", placeholder="请输入真实姓名")
        class_name = col3.text_input("班级", value="高一（3）班")

        col4, col5 = st.columns(2)
        gender = col4.selectbox("性别", ["男", "女", "其他/不便透露"])
        main_source = col5.selectbox("当前主要压力源", PRESSURE_SOURCES)

        st.markdown("#### 测评题目")
        answers: dict[str, int] = {}
        for index, question in enumerate(QUESTIONS, start=1):
            label = f"{index}. {question['text']}"
            selected = st.radio(label, list(LIKERT.keys()), horizontal=True, key=question["id"])
            answers[question["id"]] = LIKERT[selected]

        submitted = st.form_submit_button("提交测评并生成 AI 分析", use_container_width=True)

    if not submitted:
        st.markdown(
            "<div class='notice small'>提示：本测评不是医学诊断。若你正在经历强烈痛苦、失眠、持续低落或安全风险，请及时联系班主任、心理老师或可信任的成年人。</div>",
            unsafe_allow_html=True,
        )
        return

    if not student_id.strip() or not name.strip():
        st.error("请填写学号和姓名后再提交。")
        return

    scores = calculate_scores(answers)
    risk_level, overall = classify_risk(scores)
    student = {
        "student_id": student_id.strip(),
        "name": name.strip(),
        "class_name": class_name.strip() or "未填写",
        "gender": gender,
        "main_source": main_source,
        "overall_score": overall,
        "risk_level": risk_level,
    }

    api_key = get_deepseek_key()
    if not api_key:
        st.error("未配置 DeepSeek API Key，无法调用 AI 生成报告。请在左侧输入 Key，或设置环境变量 DEEPSEEK_API_KEY。")
        return

    with st.spinner("正在调用 DeepSeek 分析测评结果..."):
        try:
            ai_report = call_deepseek(api_key, student, scores, answers)
        except Exception as exc:
            st.error(f"DeepSeek 调用失败：{exc}")
            st.info("下面显示本地规则分析预览，便于排查接口前先查看测评分数。")
            ai_report = local_report(student, scores, risk_level)

    record = {
        "submit_id": datetime.now().strftime("%Y%m%d%H%M%S%f"),
        "submitted_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        **student,
        "ai_report": ai_report,
        **scores,
        **answers,
    }
    save_submission(record)

    st.success("测评已提交，AI 分析已生成并保存。")
    render_result(record)


def render_result(record: dict) -> None:
    cols = st.columns(4)
    cols[0].metric("综合风险分", record["overall_score"])
    cols[1].metric("风险等级", record["risk_level"])
    cols[2].metric("主要压力源", record["main_source"])
    cols[3].metric("提交时间", record["submitted_at"])

    score_df = pd.DataFrame(
        [{"指标": DIMENSION_NAMES[key], "分数": record[key]} for key in DIMENSION_NAMES if key in record]
    )
    chart = (
        alt.Chart(score_df)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("分数:Q", scale=alt.Scale(domain=[0, 100])),
            y=alt.Y("指标:N", sort=None, title=None),
            color=alt.Color("指标:N", legend=None, scale=alt.Scale(scheme="tableau10")),
            tooltip=["指标", "分数"],
        )
        .properties(height=280)
    )
    st.altair_chart(chart, use_container_width=True)
    st.markdown("#### DeepSeek 心理反馈")
    st.markdown(record["ai_report"])


def login_admin() -> bool:
    if st.session_state.get("admin_logged_in"):
        return True

    st.title("管理员登录")
    with st.form("admin_login"):
        username = st.text_input("账号")
        password = st.text_input("密码", type="password")
        submitted = st.form_submit_button("登录")

    if submitted:
        if username == ADMIN_USER and password == ADMIN_PASSWORD:
            st.session_state.admin_logged_in = True
            st.rerun()
        else:
            st.error("账号或密码错误。")
    st.caption("默认演示账号：admin，密码：admin123。正式使用请通过环境变量 ADMIN_USER、ADMIN_PASSWORD 修改。")
    return False


def latest_by_student(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    work = df.sort_values("submitted_at")
    return work.groupby("student_id", as_index=False).tail(1)


def render_admin_page() -> None:
    if not login_admin():
        return

    st.title("班级心理测评管理后台")
    st.caption("仅管理员可查看学生提交记录、班级统计、重点关注名单和导出数据。")

    if st.button("退出登录"):
        st.session_state.admin_logged_in = False
        st.rerun()

    df = load_submissions()
    if df.empty:
        st.info("暂无学生提交记录。请先从学生测评入口提交一次。")
        return

    latest = latest_by_student(df)
    high_pressure = latest[latest["pressure"] >= 80]
    weak_social = latest[latest["social"] >= 75]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("已测学生", f"{len(latest)} 人")
    col2.metric("提交次数", f"{len(df)} 次")
    col3.metric("情绪压力偏高", f"{len(high_pressure)} 人")
    col4.metric("社交倾向偏弱", f"{len(weak_social)} 人")

    tab1, tab2, tab3, tab4 = st.tabs(["班级统计", "重点学生", "AI 报告", "导出"])
    with tab1:
        render_class_stats(latest)
    with tab2:
        render_focus_students(latest)
    with tab3:
        render_reports(df)
    with tab4:
        render_exports(df, latest)


def render_class_stats(df: pd.DataFrame) -> None:
    score_df = pd.DataFrame(
        [{"指标": DIMENSION_NAMES[key], "班级均值": round(float(df[key].mean()), 1)} for key in DIMENSION_NAMES]
    )
    chart = (
        alt.Chart(score_df)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("指标:N", title=None),
            y=alt.Y("班级均值:Q", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("指标:N", legend=None, scale=alt.Scale(scheme="tableau10")),
            tooltip=["指标", "班级均值"],
        )
        .properties(height=320)
    )
    st.altair_chart(chart, use_container_width=True)

    source = df.groupby("main_source", as_index=False).size().rename(columns={"main_source": "压力源", "size": "人数"})
    source_chart = (
        alt.Chart(source)
        .mark_arc(innerRadius=55)
        .encode(theta="人数:Q", color=alt.Color("压力源:N", scale=alt.Scale(scheme="set2")), tooltip=["压力源", "人数"])
        .properties(height=300)
    )
    st.altair_chart(source_chart, use_container_width=True)


def render_focus_students(df: pd.DataFrame) -> None:
    focus = df[(df["risk_level"].isin(["重点关注", "持续观察"])) | (df["pressure"] >= 80) | (df["social"] >= 75)].copy()
    focus = focus.sort_values(["risk_level", "overall_score"], ascending=[True, False])
    st.dataframe(
        focus[
            [
                "submitted_at",
                "student_id",
                "name",
                "class_name",
                "risk_level",
                "overall_score",
                "anxiety",
                "pressure",
                "sleep",
                "social",
                "main_source",
            ]
        ],
        use_container_width=True,
        hide_index=True,
        column_config={
            "submitted_at": "提交时间",
            "student_id": "学号",
            "name": "姓名",
            "class_name": "班级",
            "risk_level": "风险等级",
            "overall_score": "综合分",
            "anxiety": "焦虑",
            "pressure": "压力",
            "sleep": "睡眠",
            "social": "社交",
            "main_source": "压力源",
        },
    )


def render_reports(df: pd.DataFrame) -> None:
    sorted_df = df.sort_values("submitted_at", ascending=False).reset_index(drop=True)
    options = [f"{r.student_id} {r.name} {r.submitted_at}" for r in sorted_df.itertuples()]
    selected = st.selectbox("选择学生报告", options)
    row = sorted_df.iloc[options.index(selected)]
    st.markdown(f"#### {row['name']} 的 DeepSeek 分析")
    st.markdown(row["ai_report"])


def render_exports(df: pd.DataFrame, latest: pd.DataFrame) -> None:
    csv_buffer = StringIO()
    df.to_csv(csv_buffer, index=False, encoding="utf-8-sig")
    st.download_button("导出全部测评记录 CSV", csv_buffer.getvalue(), "心理测评提交记录.csv", "text/csv")

    report = build_class_report(latest)
    st.text_area("班级汇报预览", report, height=260)
    st.download_button("导出班级汇报 Markdown", report, "AI心理测评班级汇报.md", "text/markdown")


def build_class_report(df: pd.DataFrame) -> str:
    high_pressure = df[df["pressure"] >= 80]
    weak_social = df[df["social"] >= 75]
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        "# AI 心理测评班级汇报",
        "",
        f"- 导出时间：{now}",
        f"- 已测学生：{len(df)} 人",
        f"- 情绪压力偏高：{len(high_pressure)} 人",
        f"- 社交倾向偏弱：{len(weak_social)} 人",
        "",
        "## 指标均值",
    ]
    for key, name in DIMENSION_NAMES.items():
        lines.append(f"- {name}：{round(float(df[key].mean()), 1)}")
    lines.extend(["", "## 建议"])
    lines.append("1. 对重点关注学生进行人工访谈复核，避免仅凭量表结论贴标签。")
    lines.append("2. 对压力、睡眠和社交维度高分学生建立 7 到 14 天跟踪记录。")
    lines.append("3. 班级层面结合压力源分布调整学习任务节奏和同伴支持安排。")
    return "\n".join(lines)


def main() -> None:
    configure_page()
    page = render_sidebar()
    if page == "学生测评":
        render_student_page()
    else:
        render_admin_page()


if __name__ == "__main__":
    main()
