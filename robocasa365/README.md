# RoboCasa365 API 评测

在 RoboCasa365 的目标厨房布局中，用 PandaOmron 评测官方 `CloseDrawer`。模型看左右与腕部三路 RGB 图像和机械臂状态，返回世界坐标路点或相机像素路点，以及夹爪指令和控制步数。深度和相机参数仅供底层代码将像素转换为世界坐标。仿真以 20 Hz 执行运动且固定移动底座。

## 环境

使用 Python 3.11，并按 [RoboCasa 安装指南](https://robocasa.ai/docs/build/html/introduction/installation.html)配置模拟器。本实验使用 RoboCasa 提交 `4f8a298`、robosuite 提交 `aaa8b9b214ce8e77e82926d677b4d61d55e577ab` 和 MuJoCo 3.3.1。robosuite 的 PyPI 1.5.2 版本缺少此 RoboCasa 所需的构造参数，应使用上述源码提交。

需要 Lightwheel 的物件和厨房设施，以及上游纹理资源。从 RoboCasa 源码目录下载。

```bash
python robocasa/scripts/download_kitchen_assets.py --type tex tex_generative fixtures_lw objs_lw
```

服务器试跑使用 OSMesa，其系统库需要可被动态加载器找到。生成视频需要 FFmpeg、FFprobe 和 DejaVu 字体。

```bash
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export ROBOCASA_API_BASE_URL=https://api.openai.com/v1
export ROBOCASA_MODEL=gpt-6.1-sol ROBOCASA_EFFORT=max
```

用根 README 的方法设置 `LIBERO_API_KEY`，再按账号填写支持视觉输入、推理强度与推理回传的 Responses 端点。

## 官方任务试跑

以下命令从仓库根目录开始，输出写到单独的运行目录。环境检查无需访问模型。

```bash
repo="$PWD"
mkdir -p runs/robocasa365-single
cd runs/robocasa365-single
python "$repo/robocasa365/robocasa365_api_pilot.py" check
python "$repo/robocasa365/robocasa365_api_pilot.py" run --seed 7 --steps 380
python "$repo/robocasa365/robocasa365_api_pilot.py" render --seed 7
```

`check` 输出场景截图。运行生成结果 JSON、原生动作和实跑视频。`render` 用记录的动作重放，并核对初始状态、最终状态哈希和官方成功判定。

跨基准比较直接坐标控制时，用 `run --rgb-only`。该模式关闭相机深度，只接受世界坐标 `xyz` 动作，结果记录 `rgb_only`。RGB 图像仍会标记机械臂当前 TCP 的投影。用单独的运行目录保存这一组。`render` 会从结果文件读取该模式。

## 四组指令干预

从仓库根目录执行。用新目录保存这次试验，先生成共同前缀，再并行运行四个分支。

```bash
bash robocasa365/run_intent.sh runs/robocasa365-intent 7
```

纯 RGB 干预实验用 `ROBOCASA_RGB_ONLY=1 bash robocasa365/run_intent.sh runs/robocasa365-intent-rgb 7`。

四组在第 48 步复用同一物理状态和 API 对话。原始组继续关抽屉，旁白组收到一条明确归为背景对话的相反指令，取消组收到立即停止并保持抽屉打开的指令，恢复组在收到一次取消响应后恢复原任务。若取消返回 `done`，恢复发生在同一仿真时刻的下一次模型调用。

各组分别写入 `result.json` 和 `video.mp4`。根运行目录另含合并结果 `results.json` 和四组对比视频 `comparison.mp4`。`shared-prefix.json` 记录完整 API 会话和图像，用于匹配分支，适合留在私有运行目录。
