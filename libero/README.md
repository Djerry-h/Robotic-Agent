# LIBERO API 评测

本目录提供原始任务套件评测，以及 LIBERO-Spatial 任务 3 的定时指令切换。两者复用 PEAR 的末端位姿控制器。得分来自官方任务谓词或定时实验明确指定的阶段谓词。

## 环境

按 [PEAR](https://github.com/mit-han-lab/pear) 的仿真环境说明安装 [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)。本实验用 LIBERO 提交 `8f1084e3132a39270c3a13ebe37270a43ece2a01`、robosuite 1.4.0 和 NumPy 1.26.4。检查 LIBERO 配置中的 `bddl_files`、`assets` 和 `init_states` 指向本机的上游资源目录。若使用独立配置，`LIBERO_CONFIG_PATH` 指向包含 `config.yaml` 的目录。

服务器可使用 EGL 或 OSMesa。下面是安装了系统 OSMesa 的例子。请对可信的上游初始状态文件使用旧版 PyTorch 加载方式。

```bash
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export LIBERO_API_BASE_URL=https://api.openai.com/v1
export LIBERO_MODEL=gpt-6.1-sol
```

按根 README 设置 `LIBERO_API_KEY`，并根据 API 账号将端点和模型换成可用的值。PEAR 协议默认使用 Responses API、512×512 图像和完整的对话历史。所选 API 需要支持图像和指定的推理强度。端点支持标准推理参数但不支持推理内容回传时，可以给原始任务入口加 `--no-replay-reasoning`。

## 原始任务

从仓库根目录执行以下命令。每个 `--task` 是从 0 开始的任务索引，省略时跑整个套件。`--start` 是初始状态索引，`--episodes` 是每个任务的初始状态数，`--max-turns` 是每条轨迹的 API 调用预算。

```bash
python libero/evaluate.py --model "$LIBERO_MODEL" \
  --suite libero_spatial --task 3 --start 0 --episodes 1 \
  --effort max --max-turns 32 --output runs/libero-original
```

支持 `libero_spatial`、`libero_object`、`libero_goal` 和 `libero_10`。输出包括 `protocol.json`、`episodes.jsonl` 和 `summary.json`。

较早的短历史协议位于 `evaluate_compact.py`。它支持 `--api chat` 和 `--api responses`，适合复现使用兼容 Chat Completions 端点的早期试跑。图像分辨率、动作提示词和历史长度与上面的 PEAR 协议有差别。

## 定时改指令

任务 3 从同一初始状态开始，在 0、4 和 8 秒分别下达“把黑碗放到桌上”“把瓶子放到盘子上”“改回把刚才的碗放到盘子上”。最后一阶段使用原始目标，并要求夹爪已释放碗。先运行无需 API 的桌面谓词检查，再运行评测和重放。

```bash
python libero/table_goal.py
python libero/timed_rollout.py runs/libero-timed --model "$LIBERO_MODEL"
python libero/replay_timed.py runs/libero-timed
```

输出包括 `trajectory.json`、`summary.json` 和 MP4。重放核对记录的状态与阶段判定，需要 FFmpeg 和 DejaVu 字体。定时实验的中间阶段预算和官方原始任务预算不同。
