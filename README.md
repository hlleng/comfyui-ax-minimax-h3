# comfyui-ax-minimax-h3

ComfyUI custom nodes for running **MiniMax-H3** video & image generation on **AXERA AX8860 / AX8860P NPU** via [`axdiffusion-server`](https://github.com/hlleng/axdiffusion.cpp).

宿主机无需 GPU（ComfyUI `--cpu` 模式即可），通过 HTTP API 将推理调度至 AX8860 开发板，完整支持：
- 文生视频（`txt2video`）、首帧 / 首尾双关键帧生视频（`img2video`）、文生图（`AXMiniMaxImageGen`）
- **三模态 Ref2VA（`ref2video`）**：1–3 张人物/场景参考图 + 参考运动/白模视频（`reference_video_path`）+ 参考音频（`reference_audio_path`）
- **动态视频 LoRA 与多 LoRA 堆叠**：节点内直接填 `loras`（如 `minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16:1.0,h3_character_swap_v1.5:0.5`）与 `steps`（`1..50`）
- **低内存单阶段 768p 开关**：`single_stage=True` 跳过 LTX-2.5 两阶段精修，直接走纯 H3 FP8 + Sol VAE 高清出片
- **多 Seed 自动抽卡选优（`AXMiniMaxMultiSeedGacha`）**：先低步数/低分辨率批量采样并自动质量打分，再对胜出 seed 升级 768p 精绘
- **多镜头拼接与混音（`AXVideoConcat`）**、尾帧提取续拍（`AXVideoExtractFrame`）与实时进度/Cancel 取消透传

## 配套仓库（拉下来即可用）

- **AX8860 推理后端（含三阶段增强）**：[`hlleng/axdiffusion.cpp`](https://github.com/hlleng/axdiffusion.cpp)
- **AX8860 预打包模型与二进制**：[`hlleng/MiniMax-H3-AX8860`](https://huggingface.co/hlleng/MiniMax-H3-AX8860)

## 快速安装

### 1. 安装 ComfyUI 自定义节点

```bash
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/hlleng/comfyui-ax-minimax-h3.git
pip install -r comfyui-ax-minimax-h3/requirements.txt
```

需要宿主机 `PATH` 中包含 `ffmpeg` / `ffprobe`（用于视频解码、抽帧与多镜头拼接混音）。

### 2. 启动 AX8860 板端推理服务

在 AX8860 开发板上（下载 [`hlleng/MiniMax-H3-AX8860`](https://huggingface.co/hlleng/MiniMax-H3-AX8860) 后）：

```bash
./bin/native/axdiffusion-server \
    --model ./MiniMax-H3-AX8860 \
    --memory low \
    --lora-dir ./loras \
    --port 18501 \
    --out-dir ./output
```

### 3. 启动 ComfyUI 并导入示例工作流

重启 ComfyUI 后，在菜单 `Workflow -> Open` 中直接导入本仓库 [`workflows/`](workflows/) 下的 5 个示例工作流：

| 工作流 | 说明 |
| --- | --- |
| [`workflows/01_txt2video_single.json`](workflows/01_txt2video_single.json) | 单镜头文生视频快速验证 |
| [`workflows/02_short_drama_3shots_chain.json`](workflows/02_short_drama_3shots_chain.json) | 3 镜头尾帧接力短剧 + `AXVideoConcat` 自动拼接 |
| [`workflows/03_ref2video_character_consistency.json`](workflows/03_ref2video_character_consistency.json) | 角色一致多镜头 Ref2V 工作流 |
| [`workflows/04_image_to_first_last_keyframe.json`](workflows/04_image_to_first_last_keyframe.json) | 首尾双关键帧精确转场 |
| [`workflows/05_multi_seed_gacha.json`](workflows/05_multi_seed_gacha.json) | 多 Seed 自动打分抽卡 + 胜出 Seed 高清重绘 |

## 自定义节点一览（分类：`AXERA/MiniMax-H3`）

| 节点类名 | 用途 |
| --- | --- |
| `AXMiniMaxHealthCheck` | 检查板端 `/health`、已加载模型、可用任务（`txt2video/img2video/ref2video`）与预设 |
| `AXMiniMaxText2Video` | 文生视频（支持 `loras`、`steps`、`single_stage`） |
| `AXMiniMaxImg2Video` | 首帧 / 首尾双帧生视频（支持 `loras`、`steps`、`single_stage`） |
| `AXMiniMaxRef2Video` | 三模态 Ref2VA：1–3 张参考图 + `reference_video_path` + `reference_audio_path` + `loras` + `single_stage` |
| `AXMiniMaxImageGen` | 文生图 / 参考图编辑（需服务端加载 `MiniMax-H3-Image`） |
| `AXMiniMaxMultiSeedGacha` | 多 Seed 批量抽卡、质量自动评分、拼图预览与可选 768p Hero 重绘 |
| `AXVideoExtractFrame` | 从视频张量或本地 MP4 提取首帧 / 尾帧 / 任意帧用于断点续拍 |
| `AXVideoConcat` | 多镜头统一分辨率/帧率/音频规格拼接，支持可选 BGM 混音 |

## 本地测试

不依赖真实开发板（内置 Mock HTTP 服务与自动合成样本 MP4）：

```bash
pip install -e ".[test]"
pytest -q
```

## 许可

代码采用 [MIT License](LICENSE)。
