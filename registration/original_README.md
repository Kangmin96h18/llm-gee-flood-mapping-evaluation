# llm-codegen-eval：LLM 洪水算法代码生成测试框架

本框架此阶段对应的试点方案为 [v1.3 原件](../work/llm_gee_v13_materials/LLM_GEE_Flood_Mapping_Pilot_Protocol_v1.3.docx)。试点 v1.5 及后续主研究版本见[版本说明](../项目文档/研究设计与协议/试点协议与评估设计版本说明.md)。

流程：给 LLM 一份任务说明 → LLM 写代码 → 程序自动运行 → 公开检查不通过就把报错反馈给 LLM 修改（最多 2 次）→ 结束后用隐藏测试离线打分。

## 当前状态

| 部分 | 状态 |
|---|---|
| 统一 LLM 调用层（OpenAI / Anthropic / Google / OpenRouter） | 完成，只用 Python 标准库；接口已用模拟数据测试，**尚未用真实 API 调用过** |
| 代码提取、沙箱执行、反馈修复循环、运行记录 | 完成 |
| L1 任务包（Kittler 数值核心） | 完成：任务说明、Otsu 示例、2 项公开检查、17 个隐藏测试（两个独立参考实现交叉核对） |
| 隐藏打分与汇总 CSV | 完成 |
| P/R/F1/IoU 与 unknown 指标、栅格格网检查 | 完成（栅格部分需要 rasterio） |
| L3 任务包（GEE 全流程） | **未开始**：需要 runner_io、子区域、参考结果，见下文 |

## 环境

不需要安装新依赖。直接用 Agent 后端已有的 Python 环境（已含 numpy、rasterio、earthengine-api）：

```powershell
Set-Location SOURCE_WORKSPACE/llm-codegen-eval
$py = "SOURCE_WORKSPACE/flood-mapping-agent\backend\.venv\Scripts\python.exe"
& $py -m floodeval selftest                 # 离线自检：不调用 API、不用 GEE
& $py -m unittest discover -s tests -t .    # 全部单元测试
```

## 正式跑 L1 pilot

1. 复制 `.env.example` 为 `.env`，填入要用的 API 密钥。
2. 复制 `config/models.example.json` 为 `config/models.json`，填入准确的模型 ID（Gemini 和开源模型那两项必须改）。
3. 复制 `config/pilot.example.json` 为 `config/pilot.json`，选择模型（默认 M1、M2）。
4. 运行并打分：

```powershell
& $py -m floodeval run --plan config/pilot.json --models config/models.json
& $py -m floodeval grade --run runs/pilot_L1
```

结果在 `runs/pilot_L1/`：
- `summary.csv`：每条轨迹一行，含首次和最终的严格成功、通过的隐藏测试数、token 和费用；
- `trajectories/<任务>__<模型>__<prompt>__r<次>/`：每个版本的 prompt、原始回复、提取的代码、公开检查和隐藏测试明细；
- `manifest.json`：冻结的模型配置、prompt 和任务文件哈希。中途中断可以直接重跑同一命令续跑；如果冻结内容被改过，程序会拒绝续跑。

单独检查一份代码：`& $py -m floodeval check-l1-code path\to\solution.py`

## 目录

```
floodeval/        框架代码（llm, extract, prompts, sandbox, trajectory, runner, l1, grade, metrics, raster_grade）
prompts/          共同指令、P1、P3、修复指令
tasks/L1_kittler/ 模型可见：任务说明、Otsu 示例、公开检查
evaluator_only/   模型不可见：两个参考实现、隐藏测试生成脚本、hidden_tests.json
tests/            单元测试（含故意写错的版本：Otsu 替换、数值方差陷阱、并列取大、阈值错位、样本方差、NaN、崩溃）
runs/             运行结果（不纳入版本管理）
```

`evaluator_only/` 绝不能复制进运行目录或 prompt。重新生成隐藏测试：`& $py evaluator_only/L1_kittler/make_hidden_tests.py`（两个参考实现不一致时会报错退出）。

## 安全说明

生成的代码在单独子进程里运行，有超时，环境变量只保留白名单（API 密钥不会传进去）。这**不是**操作系统级隔离，程序仍以你的用户身份运行。L3 接入 GEE 前，按 v1.3 第 7 节使用专用服务账号。

## L3 待办（下一阶段）

1. 选定并冻结 4096×4096 子区域（v1.3 第 5.2 节）。
2. 写 `runner_io.py`：`get_inputs()` 在子进程内初始化 GEE 并提供 county_mask 和永久水体源；`save_raster()` 复用 `flood-mapping-agent/backend/app/services/county_export.py` 的下载逻辑。
3. 用 `county_method.py` + `county_gee.py` 在子区域上生成参考结果（若采用现有 5 km Kittler 作为参考，L3 任务说明需按它的全部规则改写）。
4. 增加 `floodeval/l3.py`：公开检查 + 用 `raster_grade.py` 对比参考结果和 CEMS。

## 以后整合进 Agent

`floodeval/llm.py`、`floodeval/metrics.py` 不依赖框架其他部分，可以直接被 `flood-mapping-agent/backend` 导入，用来替换后端目前只支持 OpenAI 的调用方式。
