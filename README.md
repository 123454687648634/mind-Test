# AI 心理测评系统

Streamlit Web 应用，包含学生测评端和管理员后台。

## 功能

- 学生填写 20 道心理测评题。
- 系统计算焦虑、压力、睡眠、社交、专注、自我评价、求助支持、危机信号等维度分数。
- 提交后调用 DeepSeek 生成“问题定位 + 原因分析 + 可执行建议”心理反馈。
- 管理员登录后查看班级统计、重点学生、AI 报告和导出数据。
- 测评结果保存到 `data/submissions.csv`。

## 运行

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 配置

DeepSeek API Key 可通过两种方式配置：

```powershell
$env:DEEPSEEK_API_KEY="你的Key"
```

也可以在页面左侧输入 Key。

管理员默认演示账号：

- 账号：`admin`
- 密码：`admin123`

正式使用建议设置环境变量：

```powershell
$env:ADMIN_USER="admin"
$env:ADMIN_PASSWORD="更安全的密码"
```

## 说明

本系统用于学校心理健康筛查和教育支持，不替代医疗诊断。高风险结果必须由班主任和心理老师人工复核。
