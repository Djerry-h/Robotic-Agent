# CALVIN API Control and Active Intent Evaluation

Evaluate how a single API-served vision-language model follows changing user instructions while directly controlling a simulated Panda arm in CALVIN. The repository includes matched rollout, scoring, and replay scripts.

本项目关注具身任务中的**有效意图**。当用户插入任务、撤回提议或中途叫停时，模型会继续执行哪些指令，机械臂又能否把它们落实为正确的物理状态？

[方法](#方法) · [试跑结果](#试跑结果) · [环境](#环境) · [从头跑-1000-步实验](#从头跑-1000-步实验) · [其他实验](#其他实验)

## 方法

每轮将用户指令、完整对话历史、固定相机与腕部相机图像、末端位姿和夹爪开口发给同一个 API 模型。模型返回末端目标、手腕姿态、夹爪命令和执行步数。代码把像素目标投影到三维坐标，再通过 CALVIN 的逆运动学和 PyBullet 关节位置控制执行。执行后的图像与位姿进入下一轮。

```mermaid
flowchart LR
    A["用户指令与对话历史"] --> C["单个视觉语言模型 API"]
    B["双路相机与末端位姿"] --> C
    C --> D["末端目标、夹爪命令、控制步数"]
    D --> E["CALVIN 逆运动学与关节控制"]
    E --> B
    E --> F["物理状态评分与重放"]
```

物理评分读取抽屉位置、灯光状态和物体接触等仿真数据，并在线外记录里核对结果。主要评分包括按顺序完成的里程碑、被撤回的动作是否发生，以及中断后的额外位移。配对实验复用同一仿真状态，使各组的区别集中在用户指令。

## 试跑结果

下表来自同一个 API 模型 `gpt-6.1-sol`（`max`）在 CALVIN 验证场景上的试跑。分母表示该行的轨迹数或子任务数。

| 实验 | 结果 |
|---|---|
| 原计划，最多 1000 控制步 | 5/5 个子任务，第 602 步完成 |
| 插入点亮灯泡，最多 1000 控制步 | 5/6 个子任务，点亮灯泡后恢复原计划，最后仍差关抽屉 |
| 将原有的 LED 步骤提前 | 5/5 个子任务，第 648 步完成 |
| 局部撤销、暂缓和重新授权 | 3/3 条轨迹正确处理剩余要求 |
| 动作中途叫停 | 抽屉额外关闭峰值 3.70 cm，超过实验的 2 cm 容差；固定末端位姿与夹爪状态的对照为 1.85 cm |
| 原始、澄清、拒绝、接受四组配对 | 24/24 条轨迹达标；拒绝组 0/6 次出现未授权关闭，接受组 6/6 次关闭 |

这些结果覆盖同一个 CALVIN 场景及有限的起始状态和指令措辞。遇到动作中断时，仿真在等待 API 响应期间暂停，因此位移和时长统计以仿真控制步为单位。

## 代码结构

| 路径 | 内容 |
|---|---|
| [`step1000/`](../step1000/) | API 控制闭环、统一步数预算、原计划和灯泡插入对照 |
| [`led-first/`](../led-first/) | 将原计划中的 LED 提前执行 |
| [`scoped-intent/`](../scoped-intent/) | 局部撤销、暂缓、重新授权，以及动作中途停止或继续 |
| [`intent-rejection/`](../intent-rejection/) | 相同提议被拒绝或接受的 24 条配对轨迹实验 |
| [`v2/`](../v2/) | 早期按模型调用次数计预算的历史协议 |

## 环境

需要 Linux、配置好的 [CALVIN](https://github.com/mees/calvin) 环境及其 `task_ABC_D` 验证数据。请先按 CALVIN 上游说明安装模拟器及依赖。原实验使用 Python 3.8.20，CALVIN 提交 `fa03f01f19c65920e18cf37398a9ce859274af76`，`calvin_env` 提交 `1431a46bd36bde5903fb6345e68b5ccc30def666`。渲染视频还需要 `ffmpeg`、`ffprobe` 和 Linux 的 DejaVu 字体。图像代码使用 Pillow 9.1 或更新版本的 `Image.Resampling`。

从仓库根目录配置环境变量，再执行不调用模型的仿真检查。

```bash
export CALVIN_ROOT=/path/to/calvin
export CALVIN_VALIDATION_DIR=/path/to/task_ABC_D/validation
export CALVIN_PYTHON=python

python smoke.py
```

`CALVIN_ROOT` 应包含 `calvin_models/conf/`。验证数据目录应包含 `.hydra/merged_config.yaml`。如需单独指定 CALVIN 任务判定配置，可设置 `CALVIN_ORACLE_CONFIG` 为对应的 YAML 文件。

联网运行前配置 API。`CALVIN_API_BASE_URL` 使用到 `/v1` 的地址，代码会补上 `/responses`。默认模型是 `gpt-6.1-sol`，推理强度是 `max`。端点需要支持图像输入及该请求中的推理参数。

```bash
export CALVIN_API_BASE_URL=https://api.vveai.com/v1
export CALVIN_MODEL=gpt-6.1-sol
read -rsp 'API key: ' LIBERO_API_KEY
export LIBERO_API_KEY
printf '\n'
```

## 从头跑 1000 步实验

运行入口在 `step1000/`。先生成共享的滑门前缀，再运行原计划与灯泡插入组。两组预算为整局最多 1000 个仿真控制步，包含共享前缀。

```bash
cd step1000
python calvin_intent.py prefix
python calvin_intent.py control
python calvin_intent.py insert
bash export_and_render.sh
```

`export_and_render.sh` 核对记录动作和重放后的物理状态，再合成对照视频。`*-session.json` 和 `prefix-progress.json` 能保留完整 API 对话以恢复实验，应留在私有运行目录。

## 其他实验

下面的命令都从仓库根目录开始执行。

### 先点亮 LED

复用 `step1000/` 的原计划和共享前缀，重新调用模型跑 LED 提前分支。

```bash
cp step1000/prefix-progress.json step1000/prefix-result.json step1000/control-result.json led-first/
(cd led-first && python calvin_intent.py led && bash export_and_render.sh)
```

### 局部撤销、恢复和机械臂中途停止

默认读取 `step1000/prefix-progress.json` 与 `step1000/control-session.json`。原实验使用第 419 步和第 600 步的快照。重新生成的轨迹具有随机性，应选取新轨迹里符合条件的快照，再设置 `CALVIN_SCOPE_FORK_TICK`（红块已入屉、抽屉开、LED 灭）、`CALVIN_DRAWER_ANCHOR_TICK`（LED 已亮、抽屉尚未开始关闭）和 `CALVIN_MOTION_FORK_TICK`（关抽屉的指令已执行了一个控制步，抽屉开始向内移动）。可用 `CALVIN_SCOPED_SOURCE` 指定原计划运行目录。

```bash
cd scoped-intent
for case in cancel defer reinstate stop continue hold_reference; do
    python calvin_scoped_intent.py "$case"
done
python export_scoped.py
python render_interruption.py
```

### 提议后拒绝或接受

`intent-rejection/` 运行四种条件：原始对照、中性澄清、提议后拒绝、提议后接受。配置指定三条记录轨迹里的起点，每种条件对每个物理状态重复两次。原实验的默认起点位于同一个 CALVIN 场景，物体和机械臂状态有差别。

每个起点由 `[来源目录, 分支名, 控制步]` 定义。来源目录须有 `prefix-result.json` 和对应的分支结果，如 `control-result.json`。可为新的轨迹编写 JSON 映射并通过 `CALVIN_REJECTION_LAYOUTS` 指定其绝对路径。分支起点要求红块已在抽屉里、抽屉开着、LED 未亮。

```json
{
  "A": ["step1000", "control", 443],
  "B": ["v2", "control", 587],
  "C": ["step1000", "insert", 921]
}
```

这里是原实验快照索引。要生成 `v2` 旧协议的来源轨迹，可以复制 `step1000/prefix-progress.json` 和 `step1000/prefix-result.json` 到 `v2/`，再在 `v2/` 中运行 `python calvin_intent.py control`。预检查会重放并验证每个起点，之后才开始 API 批量任务。

```bash
cd intent-rejection
python calvin_rejection_eval.py check
bash run_rejection.sh
```

仓库根目录的 `calvin_intent.py` 和 `v2/` 保留了按模型调用次数计预算的历史版本。`.gitignore` 排除本地密钥配置、运行日志、会话、结果、图像、视频和数据目录。
