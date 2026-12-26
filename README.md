# FastNomas

独立的 HY-NOMAS 交互世界引擎。C++17 和 CUDA 执行 Qwen 文本编码、参考图编码、DiT、相机条件和 PixelUMM 解码。每个世界保留随机噪声时间线、相机历史、最近六段 KV 缓存与解码上下文。原生服务、批量路线工具和浏览器页面可直接运行。推理不依赖 FastLLM 仓库、PyTorch 或 Python。

## 构建

Linux，CMake 3.24+、CUDA Toolkit、C++17 编译器、Ninja 和带 libx264 的 FFmpeg。NCCL 在配置时自动检测，多卡模式需要它。默认针对本机 GPU 构建，跨机部署请明确指定目标架构。以 SM120 为例，使用 CUDA 13.5 和 `-DCMAKE_CUDA_ARCHITECTURES=120`，会生成 120f 代码。

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 8
ctest --test-dir build --output-on-failure
cmake --install build --prefix "$PWD/install"
```

可选 `-DNOMAS_NATIVE=ON` 针对构建机 CPU 优化。只有测试脚本用 Python 3 标准库。请保留安装目录的 bin 和 share 相对布局。

## 权重和运行

```text
Hy-Nomas/
  DiT/distilled/diffusion_pytorch_model_ema_0_995.safetensors
  VAE/PixelUMM_FT/diffusion_pytorch_model.safetensors
  text_encoder/
    tokenizer.json
    model.safetensors.index.json
    model-00001-of-00005.safetensors ... model-00005-of-00005.safetensors
```

如果文本编码器另存，用 `--text-encoder DIR`。直接输入场景描述或已整理好的结构化提示词。当前没有加载可选的 PE 提示词增强模型。

```bash
export MODEL=/data/models/Hy-Nomas
export CUDA_VISIBLE_DEVICES=0
install/bin/fastnomas --model "$MODEL" --port 8007
```

访问 [本机漫游页面](http://127.0.0.1:8007/demo)。输入描述，也可选 RGB 或 RGBA PNG。上传后先居中裁切再缩放。WASD 控制平移，方向键控制视角。修改描述后下一步使用新描述。回看时间线不会倒退模型状态。结束前请下载所需片段。

默认监听回环地址。部署在共享主机上建议加 `--api-key-file /private/key`，非回环地址强制鉴权。接口使用 `Authorization: Bearer <key>`，服务自身只提供 HTTP，跨机器请用 SSH 转发或受信 TLS 代理。页面不持久化密钥。

### 直接生成连续路线

以下命令单独加载模型，请先退出同一张卡上的服务。输出目录必须是新目录。每一段输出一个 MP4，标准输出逐行打印结果。加 `--image start.png` 可用图片起步。加 `--raw` 时保存未压缩 RGB24，用于对照测试。

```bash
install/bin/fastnomas-generate --model "$MODEL" \
  --prompt 'First-person view on a wooden bridge over a misty alpine lake at sunrise.' \
  --seed 73 --width 384 --height 224 --steps 8 \
  --actions forward,look_right,forward,look_left,backward --output lake
```

两种程序均支持 `--devices 0,1`，索引相对于可见 GPU。默认单卡、BF16，`--weight-residency auto` 按可用显存决定是否常驻。显存分配失败时若自动常驻已开启，则释放常驻权重并重试一次。可显式选 `on` 或 `off`。首次使用权重有加载成本。模型文件合计约 77 GiB，文件系统带宽明显影响首次加载。

## HTTP 接口

| 方法 | 路径 | 用途 |
|---|---|---|
| GET | `/health`、`/v1/models`、`/v1/plugin` | 服务、模型与工具发现 |
| POST | `/v1/worlds` | 必填 prompt，选填 width、height、seed、steps。返回 id 和 current_job |
| GET | `/v1/worlds/{id}` | 当前帧数、段数、状态与最近片段 ID |
| POST | `/v1/worlds/{id}/actions` | 必填 action，选填替换的 prompt。返回视频任务 id |
| GET | `/v1/videos/{id}` | 进度、状态、相机动作、片段序号、起始帧、推理耗时 |
| GET | `/v1/videos/{id}/content` | 完成后的无声 H.264 MP4 |
| POST | `/v1/videos/{id}/cancel` | 取消当前任务并释放该世界 |
| DELETE | `/v1/worlds/{id}` | 结束世界，忙时先请求取消 |

创建支持 JSON 或 multipart/form-data，图片通过 multipart 的 image 字段传入，最大 18 MiB、最多 4096² 像素。服务只接收上传内容。默认 384×224、8 步、seed 42。长宽为 64 至 1280 的 32 倍数，面积不超过 1280×704。种子范围为 0 至 2147483647，步数 1 至 32。提示词不超过 16384 UTF-8 字节和 1200 个编码 token。

```bash
base=http://127.0.0.1:8007
curl -s "$base/v1/worlds" -H 'Content-Type: application/json' -d '{"prompt":"A quiet forest path at dawn."}'
# 将上一步 id 和 current_job 分别赋给 WORLD 和 JOB。轮询至 completed。
curl -s "$base/v1/videos/$JOB"
curl -fsS "$base/v1/videos/$JOB/content" -o first.mp4
curl -s "$base/v1/worlds/$WORLD/actions" -H 'Content-Type: application/json' -d '{"action":"forward"}'
# 使用本次动作返回的 id 继续查询并下载，最后释放。
curl -s -X DELETE "$base/v1/worlds/$WORLD"
```

支持 stay、forward、backward、left、right、look_left、look_right、look_up、look_down、follow_prompt。每段 20 帧、24 fps。图片起步返回 12 帧预览，在模型时间线占 120 帧。一个世界最多使用 2880 个模型帧。

每个服务实例同时维护一个世界和一个生成任务。繁忙时移动返回 409，已有世界时新建返回 429。每次生成完成后默认保留世界 600 秒，可用 `--idle-seconds` 修改。服务仅在内存中保留最近 8 段的下载结果，浏览器回看最多 12 段。失败或取消后请重建世界。它按动作分段生成，播放帧率和实际推理速度是两个指标。

## FastPlugin 和测试

FastPlugin 通过 `world.create` 与 `world.move` 调用服务。同一个 MCP 或 JS 会话内，先用 `world_create`，再用它返回的 world_id 调用 `world_move`。浏览器不依赖 FastPlugin。

```bash
# 需要专用的运行中服务。启用鉴权时加 --key-file FILE
python3 test/test_server.py --port 8007
# 与原始独立编译的 FastLLM 动态库顺序比较，需先释放测试用卡
python3 test/compare.py --library /path/to/libfastllm_nomas.so \
  --cli install/bin/fastnomas-generate --model "$MODEL" --report comparison.json
```

对照为 BF16、384×224、8 步、seed 42。每次比较连续 8 段、160 帧的 RGB24 SHA-256。计时从建场或移动开始到拿到 RGB，排除模型对象构造、哈希、写盘和 MP4 编码。首段包含首次权重传输。三轮 RTX PRO 5000 单卡实测共 24 段哈希相同，去掉各轮首段后 FastNomas 568.8 ms/段，FastLLM 567.6 ms/段。结果只代表本次配置。

模型内核基于 FastLLM 的 `78e13179c21f34b5a4fd8f0cefb5c4a0bf692ef9`。代码及第三方来源见 LICENSE、NOTICE、THIRD_PARTY.txt。权重需自行提供。

## GPU 架构与验证

使用 CUDA 12.8 与 Ninja 可以在同一个 Linux 构建里包含六种架构的机器码。只需部署一款卡时，传入单个架构号即可。CUDA 13 工具链不再生成 SM70 机器码。

```bash
cmake -S . -B build-multi -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES='70-real;75-real;80-real;86-real;89-real;120-real'
cmake --build build-multi -j8
CUDA_VISIBLE_DEVICES=0,1 ctest --test-dir build-multi --output-on-failure
cmake --install build-multi --prefix "$PWD/dist"
```

- SM70/75 跑原始 BF16 权重时保留存储格式，矩阵乘采用带缩放的 FP16 和 FP32 累加，注意力按块计算。输出和 SM80+ 的原生 BF16 路径可能有数值差异。
- SM80/86/89/120 保留原生 BF16 路径。六架构覆盖指的是原始权重，不承诺所有量化格式。多卡需要匹配的 NCCL 库。换卡数可能改变浮点归约顺序。
- `-DFASTDIT_TEST_LEGACY=ON` 只用于在新卡验证兼容算子，不模拟旧卡的速度、显存和驱动。部署时保持关闭。生成包的编译参数记录在 `share/fastnomas/BUILD.txt`。
- 架构兼容不代表显存足够。启动前要分别核对 GPU 显存、主机内存和权重大小。本文性能数据来自 SM120，其他架构需要真机复测。

通过 `--devices 0,1` 启用张量并行。首段包含建场，移动延迟请从下一段开始统计。384×224、8 步在 RTX PRO 5000 72 GB 上双卡比单卡快，四卡收益很小。分辨率和动作历史会影响耗时及画面差异。
