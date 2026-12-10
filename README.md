# Embodied API Evaluation

用同一个 API 视觉语言模型闭环控制仿真机械臂，评测原始任务，以及用户中途插入、撤销或改写指令时的行为。仓库包含 **LIBERO、CALVIN、RoboCasa365、RoboDojo 和 RoboTwin 2.0** 的评测入口。

| 基准 | 已实现的评测 | 运行指南 |
| --- | --- | --- |
| LIBERO | Spatial、Object、Goal 和 LIBERO-10 的原始任务。Spatial 任务 3 支持按 0、4、8 秒切换指令 | [安装与运行](libero/README.md) |
| CALVIN | 长程任务、插入或重排计划、局部撤回、停止和提议后拒绝或接受 | [安装与运行](docs/calvin.md) |
| RoboCasa365 | 官方 `CloseDrawer` 任务，以及同一前缀分出的原始、旁白干扰、明确取消和取消后恢复四组 | [安装与运行](robocasa365/README.md) |
| RoboDojo | 通过 XPolicyLab 控制 ARX X5 双臂，使用官方任务与评分，支持中途更新用户指令 | [安装与运行](xpolicylab/README.md#robodojo) |
| RoboTwin 2.0 | 通过 XPolicyLab 控制双臂，使用官方任务配置与评分，支持中途更新用户指令 | [安装与运行](xpolicylab/README.md#robotwin-20) |

## 方法

模型收到任务指令和后续用户消息、相机图像、末端位姿及夹爪状态，然后直接输出动作。各基准的低层控制器将模型输出转换为仿真控制量，仿真器负责执行和评分。评测日志分别记录模型的动作、指令注入时间与物理结果，便于区分**指令响应**和**任务完成**。

每套模拟器使用自己的 Python 环境。模型端点需支持视觉输入与该脚本使用的 API 格式。五个评测共用环境变量 `LIBERO_API_KEY`，端点和模型在各指南中配置。

```bash
read -rsp 'API key: ' LIBERO_API_KEY
export LIBERO_API_KEY
printf '\n'
```

## 实验读法

- **LIBERO** 的原始任务使用官方谓词。任务 3 的定时改指令实验另外记录每阶段的目标完成情况。
- **CALVIN** 的长程对照记录按顺序完成的子任务。中断实验还测量停止指令后的抽屉位移。
- **RoboCasa365** 的关抽屉试跑共用前 48 步。四组的最终开度依次为 **4.5%、7.9%、82.0% 和 61.4%**。关合阈值为 5%。明确取消组没有下发额外控制步，恢复组重新开始动作并用尽 380 步预算。每组各一条轨迹。

原有实验的时间戳使用仿真控制时间。RoboDojo 和 RoboTwin 2.0 的中途改指令按已执行的策略动作数触发。等待 API 回复期间仿真暂停。原始任务、改指令实验和不同基准的分数各自使用对应协议。

评测数据和仿真资产通过各上游项目获取。LIBERO 的 PEAR 控制器及其 Apache-2.0 许可证位于 [libero/vendor/pear](libero/vendor/pear)。
