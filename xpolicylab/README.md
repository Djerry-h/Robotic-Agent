# RoboDojo 和 RoboTwin 2.0

两套模拟器通过官方 XPolicyLab 调用同一个 `embodied_api` 策略。模型看基准提供的任务指令、RGB 相机和双臂本体状态，直接给出左右手末端目标与夹爪指令。每次调用最多提交一个双臂控制步，单臂平移默认限制在 10 cm。RoboDojo 使用原生逆运动学与关节插值，RoboTwin 2.0 使用原生末端规划器。成功由各自的任务程序判定。

## 安装

准备 Linux、GPU 和两个基准各自的仿真环境。参考 [RoboDojo 安装与资产](https://robodojo-benchmark.com/doc/usage/install-and-download/) 和 [RoboTwin 2.0 安装与资产](https://robotwin-platform.github.io/doc/usage/robotwin-install.html)。只需仿真资产与 RoboDojo 对应任务的评测布局。

本适配器对齐 RoboDojo `a2bf7a7`、RoboTwin `1170211` 和两者共同固定的 XPolicyLab `e17e8b0`。建议使用各上游 checkout 自带的 XPolicyLab 子模块。

```bash
export EMBODIED_REPO=/absolute/path/to/embodied-api-eval
export ROBODOJO=/absolute/path/to/RoboDojo
export ROBOTWIN=/absolute/path/to/RoboTwin

for benchmark in "$ROBODOJO" "$ROBOTWIN"; do
  git -C "$benchmark" submodule update --init XPolicyLab
  cp -r "$EMBODIED_REPO/xpolicylab/embodied_api" "$benchmark/XPolicyLab/policy/"
done
```

按上游安装说明准备仿真 Python 环境。RoboDojo `a2bf7a7` 的安装脚本使用 Python 3.11、Isaac Sim 5.1（包含扩展缓存）和 `websockets==12.0`。策略服务使用 RoboTwin 的 Python，或使用单独的 XPolicyLab 环境，服务端依赖 `websockets>=14`。已在本地验证 RoboDojo 的客户端能用 12.0 连接策略服务并收发动作。

## 启动 API 策略服务

以下使用 RoboTwin checkout 里的策略服务。服务监听本机。每次启动新的评测前重新启动策略服务，因为 XPolicyLab 将服务进程绑定到首次连接的评测 ID。

```bash
read -rsp 'API key: ' LIBERO_API_KEY
export LIBERO_API_KEY
printf '\n'
export EMBODIED_API_BASE_URL=https://api.openai.com/v1
export EMBODIED_MODEL=gpt-6.1-sol
export EMBODIED_REASONING_EFFORT=max
export EMBODIED_POLICY_TRACE="$PWD/policy-actions.jsonl"

cd "$ROBOTWIN"
export PYTHONPATH="$ROBOTWIN:$ROBOTWIN/XPolicyLab${PYTHONPATH:+:$PYTHONPATH}"
python -u XPolicyLab/setup_policy_server.py \
  --config_path XPolicyLab/policy/embodied_api/deploy.yml \
  --port 18765 --overrides max_api_calls=40
```

将 `EMBODIED_API_BASE_URL` 指向支持视觉输入的 Responses API 根路径。若端点不接受推理强度，可设 `EMBODIED_REASONING_EFFORT=''`。每回合重置对话。达到 API 上限后策略保持当时的机器人状态，模拟器继续按自身规则判分。设置 `max_api_calls=0` 可以在无需 API 请求的情况下检查模拟器和策略连接。

## RoboDojo

在 RoboDojo 的 Python 环境中运行以下命令。这里使用单环境评测和 `stack_bowls`，需安装对应布局。

```bash
cd "$ROBODOJO"
export PYTHONPATH="$ROBODOJO:$ROBODOJO/XPolicyLab${PYTHONPATH:+:$PYTHONPATH}"
EVAL_NUM=1 python -u src/eval_client/main.py \
  --task_name stack_bowls --env_cfg_type arx_x5 --num_envs 1 \
  --headless --enable_cameras --device_id 0 \
  --kit_args='--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera' \
  --policy_name embodied_api --host 127.0.0.1 --port 18765 \
  --additional_info '' --seed 0
```

结果和视频由上游写入 `$ROBODOJO/eval_result/`。

## RoboTwin 2.0

在 RoboTwin 的 Python 环境中运行。下面使用 `demo_clean`、默认双臂机器人、原生专家筛选和官方生成的 seen 指令。

```bash
cd "$ROBOTWIN"
export PYTHONPATH="$ROBOTWIN:$ROBOTWIN/XPolicyLab${PYTHONPATH:+:$PYTHONPATH}"
python -u scripts/eval_policy_xpolicylab.py \
  --root_dir "$ROBOTWIN" --task_name adjust_bottle --task_config demo_clean \
  --env_cfg_type arx_x5 --device_id 0 --policy_name embodied_api \
  --host 127.0.0.1 --port 18765 --seed 0 --test_num 1 \
  --instruction_type seen --additional_info action_type=ee
```

原生成绩和视频保存在 `$ROBOTWIN/eval_result/`，启动日志会记录专家筛掉的 seed 和实际参评 seed。

## 已验证回合

| 基准 | 原生任务 | GPT-6.1 Sol 配置 | 原生结果 |
| --- | --- | --- | --- |
| RoboDojo | `stack_bowls`，布局 0 | `max`，40 次 API 调用 | 0/1，得分 0.0，800 个控制步 |
| RoboTwin 2.0 | `adjust_bottle`，`demo_clean`，实际 seed 100001 | `low`，3 次 API 调用 | 0/1，400 个控制步 |

两次试跑均执行了模型动作，并保存了原生成绩和相机视频。每个基准试跑一个回合。

## 中途改指令

在策略服务启动前，将 `EMBODIED_INSTRUCTION_SCHEDULE` 设置为 JSON 文件的绝对路径。下例在第一条动作执行以后、第二次 API 调用之前，把新的要求作为一条独立用户消息追加到同一段对话。

```json
[
  {"after_actions": 1, "instruction": "Stop moving the bottle. Open the right gripper and leave the bottle where it is."}
]
```

可通过 `EMBODIED_INITIAL_INSTRUCTION` 显式替换开局任务。做配对实验时，固定基准、配置、实际布局 seed 和模型参数，分别运行原始组和改指令组。策略轨迹记录用户消息、模型回复和实际下发的目标。改指令后若目标发生变化，目标完成度需另行判定，官方分数继续对应原始任务。
