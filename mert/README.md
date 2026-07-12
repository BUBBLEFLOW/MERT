# MERT Spatial Mapper MVP

这个项目实现一个最小可用的“音乐内容到空间音频参数”映射系统：预训练
MERT 负责提取音乐特征，小型 MLP 负责预测空间音频 Renderer 的控制参数。

```text
原始音频分析副本
  -> 预训练 MERT（冻结，不训练）
  -> 每个片段一个 1024 维 embedding
  -> Mapping MLP（需要用标注数据训练）
  -> preset + width/distance/room/reverb
  -> 平滑后的 automation JSON
  -> 外部 Renderer 渲染原始 stereo/stem/object 音频
```

本仓库不包含 Renderer，也不会直接生成空间音频。它输出 Renderer 可以读取的
automation JSON。

## MVP 范围

第一版只预测一个离散参数和四个连续参数：

| 类型 | 字段 | 范围 | 含义 |
|---|---|---:|---|
| 分类 | `scene_preset` | 8 个候选类别 | 主歌、副歌、氛围等空间场景 |
| 连续 | `global.width` | `[0, 1]` | 整体空间宽度 |
| 连续 | `global.distance_m` | `[0.5, 5.0]` | 感知距离，单位米 |
| 连续 | `global.room_size` | `[0, 1]` | 房间大小 |
| 连续 | `global.reverb_send` | `[0, 1]` | 混响发送量 |

`motion_amount`、stem/object spread、azimuth 和 elevation 不属于 MVP。若 Renderer
暂时要求这些字段，应先使用固定默认值，不要混进这一版模型的训练目标。

## 代码结构

```text
configs/label_schema_v0.json     参数顺序、范围、preset 和模型尺寸的唯一配置
src/mert_mapper/
  audio.py                       音频读取、分析用 mono downmix、24 kHz 重采样
  mert.py                        加载并冻结预训练 MERT，输出 mean/frame embedding
  schema.py                      schema、标签、归一化和反归一化校验
  dataset.py                     manifest、embedding、label 加载及同歌泄漏检查
  model.py                       1024 -> 256 -> 128 的多任务 MLP
  checkpoint.py                  保存模型，同时固化完整 schema
  automation.py                  参数限幅、EMA 平滑、automation JSON 组装
scripts/
  serve_mert.py                  常驻的 POST /embed 服务
  extract_embeddings.py          为 manifest 中所有片段离线提取特征
  validate_dataset.py            训练前严格校验数据
  train_mapper.py                训练 Mapping MLP
  generate_automation.py         用 checkpoint 生成 Renderer automation
examples/                        manifest 和 label 格式示例
tests/                           不依赖真实音频的轻量测试
```

## 核心代码说明

### `mert.py`：让 MERT 只负责“听懂音乐”

`MERTEmbedder` 使用 Hugging Face 的 `AutoModel.from_pretrained()` 加载
`m-a-p/MERT-v1-330M`。初始化时执行：

```python
self.model.eval()
self.model.requires_grad_(False)
```

因此 MERT 始终处于推理模式，参数不会参与 Mapping 模型训练。`embed()` 可以返回：

- `output="mean"`：形状为 `[1024]`，用于当前 MLP。
- `output="frames"`：形状为 `[time, 1024]`，留给后续时序模型。

默认使用最后一层 `layer=-1`。模型仓库包含自定义 Python 模型代码，因此必须使用
`trust_remote_code=True`；代码将默认 revision 固定到一个明确提交，升级前应先审查
新的远程代码。

### `audio.py`：准备 MERT 的分析副本

MERT 按 24 kHz 单声道音频工作。`audio.py` 会读取指定时间段，把多声道平均为 mono，
再用多相滤波重采样到 24 kHz。

这个 downmix 只用于 MERT 分析。Renderer 仍然必须读取原始 stereo、4ch、stem 或
object 音频，否则空间信息会被永久丢失。

### `model.py`：真正需要训练的模型

`SpatialMappingMLP` 的共享主干是：

```text
1024 -> Linear(256) -> LayerNorm -> ReLU -> Dropout(0.1)
     -> Linear(128) -> ReLU
```

随后分成两个输出头：

- `continuous_head` 输出 4 个值，经过 sigmoid 后固定在 `[0, 1]`。
- `preset_head` 输出每个 preset 的 logits，训练时使用交叉熵。

连续标签先按照 schema 做仿射归一化。例如距离：

```text
distance_norm = (distance_m - 0.5) / (5.0 - 0.5)
```

推理时再转换回米。这样距离参数不会因为数值范围更大而支配损失。

### `schema.py`：防止训练和推理字段错位

四个连续值的 tensor 顺序固定为：

```text
width, distance_m, room_size, reverb_send
```

所有代码都从 `configs/label_schema_v0.json` 读取这个顺序，而不是在不同脚本中重复
硬编码。标签缺字段、包含未知 preset、越界或出现 NaN/Inf 时会直接报错。只有模型
预测在输出前允许限幅。

### `dataset.py`：严格按歌曲划分

manifest 是 JSONL，每行代表一个音乐片段。加载时会检查：

- `sample_id` 是否唯一。
- 时间范围是否合法。
- embedding 是否严格为 `float32[1024]` 且全部有限。
- label 的 `sample_id` 是否和 manifest 一致。
- 同一个 `song_id` 是否只属于一个 split。

最后一条非常重要：同一首歌的不同片段不能同时出现在训练集和测试集，否则测试
结果会虚高。

### `automation.py`：把逐片段预测变成 Renderer 控制曲线

MLP 对每个片段独立预测。`build_automation()` 会按时间排序，并在归一化空间内执行
指数移动平均：

```text
smooth[t] = alpha * prediction[t] + (1 - alpha) * smooth[t-1]
```

默认 `alpha=0.4`。较小的值更平滑，较大的值响应更快。随后参数被限幅、反归一化并
写成 JSON。Renderer 端仍建议额外执行 100–500 ms 插值。

### `checkpoint.py`：模型和 schema 必须一起保存

checkpoint 不只保存权重，还保存完整 schema、preset 顺序、模型版本、随机种子和最佳
validation loss。推理从 checkpoint 恢复 schema，避免更改外部配置后静默解释错模型
输出。

## 安装

建议使用 Python 3.10–3.12。Windows PowerShell 示例：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

如果需要 NVIDIA GPU，请先按照 PyTorch 官方安装选择器安装与本机 CUDA 匹配的
`torch`，再执行 `python -m pip install -e .`。CPU 也可以运行，但 MERT-330M 提取
特征会明显更慢。

第一次运行会从 Hugging Face 下载模型配置、自定义代码和权重，之后使用本机缓存。
模型权重约 1.3 GB。若服务器必须完全离线，先把模型下载进缓存，再设置：

```powershell
$env:MERT_LOCAL_FILES_ONLY = "1"
```

## 方式一：把 MERT 部署成常驻服务

启动一个 worker。不要随意增加 worker 数量，因为每个进程都会复制一份 330M 模型：

```powershell
uvicorn scripts.serve_mert:app --host 127.0.0.1 --port 8000 --workers 1
```

健康检查：

```powershell
curl.exe http://127.0.0.1:8000/health
```

上传音频并取得一个 1024 维 mean embedding：

```powershell
curl.exe -X POST "http://127.0.0.1:8000/embed?layer=-1&max_seconds=5" `
  -F "file=@demo.wav"
```

返回结构：

```json
{
  "model_id": "m-a-p/MERT-v1-330M",
  "layer": -1,
  "sample_rate": 24000,
  "embedding_shape": [1024],
  "embedding": [0.01, -0.03, 0.02]
}
```

示例只截取了 `embedding` 数组；真实响应包含 1024 个浮点数。需要帧级特征时增加
`return_frames=true`，但 JSON 会很大，不建议用于普通 MVP 训练。

可用环境变量：

| 变量 | 默认值 | 作用 |
|---|---|---|
| `MERT_DEVICE` | `auto` | 自动选择 `cuda` 或 `cpu` |
| `MERT_MODEL_ID` | `m-a-p/MERT-v1-330M` | 模型仓库 |
| `MERT_MODEL_REVISION` | 代码内固定提交 | 模型代码版本 |
| `MERT_LOCAL_FILES_ONLY` | `0` | 设置为 `1` 后只读取本地缓存 |

## 方式二：离线制作训练特征

### 1. 准备 manifest

参考 `examples/manifest.before_embeddings.example.jsonl`。每行是一个独立 JSON：

```json
{"sample_id":"song001_000000_000005","song_id":"song001","audio_path":"audio/song001.wav","start_sec":0.0,"end_sec":5.0,"target_path":"labels/song001_000000_000005.json","split":"train"}
```

相对路径以 manifest 所在目录为基准。推荐 5 秒窗口、无重叠，并按 `song_id` 提前完成
`train/validation/test` 划分。

### 2. 准备 label

参考 `examples/labels/`：

```json
{
  "schema_version": "mert_spatial_label_v0",
  "sample_id": "song001_000000_000005",
  "scene_preset": "verse_narrow",
  "global": {
    "width": 0.35,
    "distance_m": 1.0,
    "room_size": 0.25,
    "reverb_send": 0.18
  }
}
```

### 3. 批量提取 MERT embedding

下面的命令只加载一次 MERT，然后依次处理所有片段：

```powershell
python -m scripts.extract_embeddings `
  --manifest examples/manifest.before_embeddings.example.jsonl `
  --output-manifest data/manifest.jsonl `
  --embedding-dir data/features
```

脚本输出每个片段的 `.npy` 文件，并在新 manifest 中写入
`mert_embedding_path`。示例 manifest 指向占位音频，运行前需要替换成真实文件。

### 4. 训练前校验

```powershell
python -m scripts.validate_dataset --manifest data/manifest.jsonl
```

有越界标签、坏 embedding、路径错误或同歌跨 split 时，校验会失败，不应继续训练。

### 5. 训练 Mapping MLP

```powershell
python -m scripts.train_mapper `
  --manifest data/manifest.jsonl `
  --output-dir runs/mvp `
  --epochs 50 `
  --batch-size 32 `
  --device auto
```

训练损失是：

```text
SmoothL1(normalized continuous parameters)
+ 0.3 * CrossEntropy(scene preset)
```

输出文件：

```text
runs/mvp/best.pt                 validation loss 最低的 checkpoint
runs/mvp/schema_snapshot.json   本次训练使用的 schema
runs/mvp/training_history.json  每轮指标
```

### 6. 生成 Renderer automation

```powershell
python -m scripts.generate_automation `
  --manifest data/manifest.jsonl `
  --checkpoint runs/mvp/best.pt `
  --split test `
  --output-dir automation `
  --ema-alpha 0.4
```

输出示例：

```json
{
  "schema_version": "mert_spatial_label_v0",
  "model_version": "mert_spatial_mapper_v0.1",
  "audio_id": "song001",
  "analysis_window_sec": 5.0,
  "events": [
    {
      "sample_id": "song001_000000_000005",
      "time_sec": 0.0,
      "duration_sec": 5.0,
      "scene_preset": "verse_narrow",
      "global": {
        "width": 0.38,
        "distance_m": 1.05,
        "room_size": 0.22,
        "reverb_send": 0.18
      }
    }
  ]
}
```

Renderer 接入层需要读取事件、在片段之间插值、执行 bass/vocal 保护和 loudness
compensation，再作用到原始音频。

## 直接在 Python 中提取特征

```python
from mert_mapper.audio import load_audio_segment
from mert_mapper.mert import MERTEmbedder

embedder = MERTEmbedder(device="auto")
waveform, sample_rate = load_audio_segment(
    "demo.wav",
    start_sec=0.0,
    end_sec=5.0,
    target_sample_rate=embedder.sample_rate,
)
result = embedder.embed(waveform, sample_rate, layer=-1, output="mean")
print(result.shape)  # (1024,)
```

同一个 `MERTEmbedder` 实例应重复使用，不要为每个片段重新加载模型。

## 运行测试

安装项目后执行：

```powershell
python -m unittest discover -s tests -v
python -m compileall -q src scripts
```

这些测试验证 schema、参数归一化、automation 平滑和模型输出形状。真实 MERT 推理需要
下载大模型，因此不放进普通单元测试。

## 上线前仍需确认

1. Renderer 最终接受的 JSON 字段、插值方式和参数语义。
2. v0 是否真的保留全部 8 个 preset；没有训练样本的类别应在冻结 schema 时删除。
3. 数值指标相对固定/均值基线是否改善。
4. 20–50 个固定测试片段的 A/B 听感和回归测试。
5. 音频素材以及 MERT 模型的授权是否符合目标用途。

## 授权提醒

Hugging Face 模型卡当前将 `m-a-p/MERT-v1-330M` 标记为
[`CC-BY-NC-4.0`](https://huggingface.co/m-a-p/MERT-v1-330M)。该许可包含非商业限制，
因此商业产品上线前必须由项目方确认模型权重和训练素材的授权；本仓库代码本身不能
替代这项授权审查。

