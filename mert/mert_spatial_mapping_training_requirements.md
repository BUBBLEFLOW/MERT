# MERT 到空间音频 Renderer Mapping 层训练需求文档

## 1. 目标

训练一个轻量 mapping 模型，把音乐内容特征转换成空间音频 renderer 的控制参数。

```text
音频片段 -> MERT embedding -> mapping 模型 -> renderer 参数/自动化曲线 -> 空间音频输出
```

本方案不训练 MERT，也不替代 renderer。MERT 负责音乐语义分析，renderer 负责实际空间化，mapping 层负责把“这段音乐像什么、处于什么段落、能量/密度如何”转换成“怎么摆位、扩宽、拉近、加混响、选 preset”。

## 2. 当前基础能力

- 已部署模型：`m-a-p/MERT-v1-330M`。
- MERT 输入：服务会把输入音频解码为 mono，重采样到 24 kHz。
- 默认 MERT 输出：`embedding_shape=[1024]`，表示一个片段的时间平均音乐 embedding。
- 帧级 MERT 输出：`return_frames=true` 时得到 `[time, 1024]`，适合生成随时间变化的 renderer automation。
- 当前 API：`POST /embed?layer=-1&max_seconds=30`。

重要约束：MERT 分析链路可以 downmix，但空间渲染链路不应该使用 downmix 后的 mono 作为唯一输入。原始 stereo、4ch、stem 或 object audio 应直接进入 renderer。

## 3. 系统链路

### 3.1 离线训练链路

```text
训练音频
  -> 切片 2-8 秒
  -> 提取 MERT embedding
  -> 人工标注/调参得到 renderer target
  -> 训练 mapping 模型
  -> 验证预测参数
  -> renderer 听感回放评估
```

### 3.2 在线/生产推理链路

```text
输入音频或工程 session
  -> 分析副本送入 MERT
  -> mapping 模型预测参数
  -> 参数平滑、限幅、规则保护
  -> renderer 渲染原始音频/stem/object
  -> binaural/stereo/spatial 输出
```

### 3.3 推荐实时性策略

- MERT 与 mapping 建议先做离线或准实时分析，不放在 audio callback 线程内。
- Renderer 只接收已经预测并平滑后的参数曲线。
- 参数更新周期建议 1-5 秒；renderer 内部做 100-500 ms smoothing，避免声像跳变。

## 4. Renderer 假设与必要细节

本需求假设 renderer 是 object/stem based spatial renderer。若你的 renderer 是 Ambisonics/HOA 或固定 4ch bed，可在第 4.5 节替换输出参数。

### 4.1 Renderer 输入

支持以下至少一种输入形式：

| 输入类型 | 形状/格式 | 用法 |
|---|---:|---|
| stereo mix | `[samples, 2]` | 只做整体空间增强，控制 width、room、distance |
| mono/stem | `[samples]` 或 `[samples, stems]` | 推荐，分别控制 vocal、bass、drums、pad 等对象 |
| 4ch wav | `[samples, 4]` | 可作为 4 个源或 4ch bed，需明确 channel layout |
| object audio | 多个 mono object + metadata | 最适合直接预测 object 参数 |

### 4.2 坐标约定

推荐统一采用：

- 右手坐标或 renderer 现有坐标，但必须固定。
- `azimuth_deg`: 水平角，单位度，范围 `[-180, 180]`。
- `elevation_deg`: 仰角，单位度，范围 `[-45, 45]` 或 renderer 支持范围。
- `distance_m`: 距离，单位米，建议范围 `[0.5, 5.0]`。
- `spread`: 声源扩散/宽度，归一化 `[0, 1]`。
- `gain_db`: 对象增益，建议范围 `[-24, 6]`。
- `reverb_send`: 混响发送，归一化 `[0, 1]`。
- `early_reflection_send`: 早反射发送，归一化 `[0, 1]`。

角度训练时不直接回归角度，改为预测：

```text
azimuth_sin = sin(azimuth)
azimuth_cos = cos(azimuth)
```

推理后再还原：

```text
azimuth = atan2(azimuth_sin, azimuth_cos)
```

### 4.3 Renderer 输出格式

最小推荐 target schema：

```json
{
  "segment_id": "song001_000030_000035",
  "start_sec": 30.0,
  "end_sec": 35.0,
  "scene_preset": "chorus_wide",
  "global": {
    "width": 0.85,
    "distance_m": 1.2,
    "room_size": 0.45,
    "reverb_send": 0.35,
    "motion_amount": 0.1
  },
  "objects": {
    "vocal": {
      "azimuth_deg": 0.0,
      "elevation_deg": 0.0,
      "distance_m": 1.0,
      "spread": 0.15,
      "gain_db": 0.0,
      "reverb_send": 0.18
    },
    "bass": {
      "azimuth_deg": 0.0,
      "elevation_deg": 0.0,
      "distance_m": 1.0,
      "spread": 0.05,
      "gain_db": -1.0,
      "reverb_send": 0.05
    },
    "music_bed": {
      "azimuth_deg": 0.0,
      "elevation_deg": 0.0,
      "distance_m": 1.4,
      "spread": 0.8,
      "gain_db": -2.0,
      "reverb_send": 0.35
    }
  }
}
```

### 4.4 Renderer 保护规则

即使模型预测，也要加规则保护：

- Bass/kick 默认保持中央低扩散，避免低频声像漂移。
- Lead vocal 默认居中或小范围偏移，避免主唱不稳。
- `width`、`spread`、`reverb_send` 做限幅。
- 相邻片段参数做平滑，避免空间跳变。
- 所有增益变化做 loudness compensation，避免“更宽=更响”的错觉。
- 对耳机 binaural 输出，HRTF/HRIR 插值和距离变化不能在 audio thread 分配内存。

### 4.5 如果 renderer 是 Ambisonics/HOA

若 renderer 输出 Ambisonics，需要另行固定：

- channel order：ACN 或 FuMa。
- normalization：SN3D 或 N3D。
- order：FOA 为 1 阶 4 通道，HOA 通道数为 `(order + 1)^2`。
- mapping 输出可改为 object positions + encoder order，renderer 内部再编码为 Ambisonics。

## 5. Mapping 模型输入

### 5.1 单片段输入

最小输入：

```text
x_mert: float32[1024]
```

增强输入，推荐用于产品版：

```text
x = concat(
  MERT_layer_24_mean[1024],
  MERT_layer_12_mean[1024],
  loudness_features,
  tempo_or_onset_features,
  stem_type_embedding,
  previous_renderer_params
)
```

第一版不要太复杂，建议先用最后一层 1024 维 embedding。

### 5.2 时间序列输入

用于生成 automation：

```text
x_seq: float32[T, 1024]
```

其中 `T` 是片段数，例如 5 秒一个 window，3 分钟歌曲约 36 个片段。

## 6. Mapping 模型输出

### 6.1 连续参数

推荐首版输出：

```text
global_width: [0, 1]
global_distance_m: [0.5, 5.0]
room_size: [0, 1]
reverb_send: [0, 1]
motion_amount: [0, 1]
vocal_spread: [0, 1]
music_bed_spread: [0, 1]
bass_spread: [0, 0.3]
```

如果训练 object 位置，再增加：

```text
azimuth_sin, azimuth_cos
elevation_norm
object_distance_m
object_gain_db
object_reverb_send
```

### 6.2 离散参数

scene preset 分类：

```text
intro_narrow
verse_narrow
prechorus_build
chorus_wide
bridge_far
ambient_deep
drop_immersive
vocal_focus
```

离散 preset 可以作为单独分类头，也可以只作为人工标注辅助，不进入最终模型。

## 7. 模型结构

### 7.1 MVP 模型

适合几百到几千条样本：

```text
Input 1024
Linear 1024 -> 256
LayerNorm
ReLU
Dropout 0.1
Linear 256 -> 128
ReLU
Continuous head -> N continuous params
Preset head -> K classes
```

### 7.2 时间序列模型

适合生成稳定 automation：

```text
MERT embeddings [T, 1024]
Projection 1024 -> 256
Temporal Conv / GRU / Transformer Encoder
Continuous head per time step
Preset head per time step
Smoothing loss
```

第一阶段建议先训练 MVP 模型，然后用后处理平滑生成 automation。等标签量足够再训练序列模型。

## 8. Loss 设计

连续参数：

```text
L_cont = SmoothL1(pred_cont, target_cont)
```

preset 分类：

```text
L_preset = CrossEntropy(pred_preset, target_preset)
```

角度：

```text
L_angle = MSE(pred_sin_cos, target_sin_cos)
```

时间平滑：

```text
L_smooth = mean(abs(pred[t] - pred[t - 1]))
```

总 loss：

```text
L = 1.0 * L_cont + 0.3 * L_preset + 0.5 * L_angle + 0.05 * L_smooth
```

权重需要根据听感和各参数尺度调参。

## 9. 训练集定义

### 9.1 样本单位

推荐样本单位是 2-8 秒音乐片段，而不是整首歌。

建议默认：

```text
window_sec = 5
hop_sec = 5
```

对结构变化较快的音乐可以用：

```text
window_sec = 3
hop_sec = 3
```

### 9.2 每条样本包含

```json
{
  "sample_id": "song001_000030_000035",
  "song_id": "song001",
  "audio_path": "dataset/audio/song001.wav",
  "stem_paths": {
    "vocal": "dataset/stems/song001/vocal.wav",
    "bass": "dataset/stems/song001/bass.wav",
    "drums": "dataset/stems/song001/drums.wav",
    "other": "dataset/stems/song001/other.wav"
  },
  "start_sec": 30.0,
  "end_sec": 35.0,
  "mert_embedding_path": "dataset/features/song001_000030_000035.npy",
  "target_path": "dataset/labels/song001_000030_000035.json",
  "split": "train"
}
```

### 9.3 标签来源

标签优先级：

1. 专业调音/空间音频设计师人工调参。
2. 人工选择 preset，再由 preset 展开为参数。
3. 规则生成伪标签，人工抽查修正。
4. 从已有工程 session 或 renderer automation 导出。

MVP 可先用 preset 标注加少量连续参数，降低标注成本。

## 10. 训练集制作流程

### 10.1 准备音频

收集曲库并记录元数据：

```text
song_id, title, artist, genre, bpm, source_format, license, split_group
```

优先使用有 stem 的素材。没有 stem 时，先做整体 mix 级 mapping。

### 10.2 切片

每首歌按固定窗口切片：

```text
5 秒 window，无重叠
跳过静音、过短片段、坏文件
保存 start/end 时间
```

### 10.3 提取 MERT 特征

对每个片段提取：

```text
MERT layer -1 mean embedding: float32[1024]
可选：layer 12 mean embedding
可选：frame-level embedding 用于序列模型
```

### 10.4 生成初始标签

使用规则或 preset 模板初始化：

| 场景 | width | distance | reverb | 备注 |
|---|---:|---:|---:|---|
| verse_narrow | 0.35 | 1.0 | 0.18 | 主歌收窄 |
| prechorus_build | 0.55 | 1.1 | 0.25 | 预副歌渐宽 |
| chorus_wide | 0.85 | 1.2 | 0.35 | 副歌展开 |
| bridge_far | 0.65 | 1.8 | 0.5 | 桥段拉远 |
| ambient_deep | 0.9 | 2.5 | 0.7 | 氛围/空间感强 |
| vocal_focus | 0.45 | 0.9 | 0.2 | 人声突出 |

### 10.5 人工调参

标注工具需要支持：

- 加载原始音频或 stem。
- 实时调用 renderer。
- 调整 global 参数和 object 参数。
- A/B 原始 preset 与人工修正。
- 导出 JSON label。
- 记录标注员、版本、备注。

### 10.6 质量审核

每条样本至少校验：

- 参数范围合法。
- 相邻片段无极端跳变。
- bass/vocal 保护规则未违反。
- 输出响度无明显偏移。
- 同一首歌不跨 train/test 泄漏。

### 10.7 数据划分

必须按 song_id 划分：

```text
train: 70%
validation: 15%
test: 15%
```

不能把同一首歌的不同片段同时放进训练和测试。

## 11. 训练集体量估算

### 11.1 MVP 体量

目标：验证 mapping 层有效，能自动选择宽窄/混响/preset。

```text
歌曲数：50-100 首
每首有效片段：8-20 段
总样本：500-1500 条
标注方式：preset + 少量连续参数
适合模型：MLP
预计用途：内部 demo、方向验证
```

### 11.2 可用版体量

目标：能覆盖常见音乐类型，预测参数相对稳定。

```text
歌曲数：300-800 首
每首有效片段：12-30 段
总样本：5000-20000 条
标注方式：preset + global 参数 + 关键 object 参数
适合模型：MLP 或轻量 temporal model
预计用途：可调试产品原型
```

### 11.3 产品版体量

目标：跨 genre、制作风格、响度、结构都有泛化。

```text
歌曲数：2000-5000 首
每首有效片段：20-40 段
总样本：50000-200000 条
标注方式：混合人工、工程导出、伪标签、人审
适合模型：temporal model + 多任务头
预计用途：稳定产品能力
```

### 11.4 标注工时估算

若使用 preset 初始化再人工微调：

```text
MVP：500-1500 段，每段 20-60 秒，约 5-25 小时
可用版：5000-20000 段，每段 15-45 秒，约 25-250 小时
产品版：50000+ 段，必须依赖伪标签、主动学习和抽检
```

建议先做 100 首歌 MVP，不要一开始追求全量数据。

## 12. 训练流程

1. 收集并清洗音频。
2. 切片并建立 manifest。
3. 调用 MERT 服务提取 embedding。
4. 生成 preset 初始标签。
5. 人工调参和审核。
6. 训练 MLP baseline。
7. 在 validation set 上看数值指标。
8. 用 renderer 批量渲染 test clips。
9. 做听感 A/B 测试。
10. 选定模型版本并导出推理文件。

## 13. 评估指标

### 13.1 数值指标

- 连续参数 MAE：`width`、`distance`、`reverb_send`。
- preset accuracy / macro F1。
- 角度误差：单位度。
- 相邻片段参数变化量。

### 13.2 听感指标

至少做 5 分制主观评分：

- 空间感是否符合音乐段落。
- 主体是否稳定。
- 低频是否扎实。
- 副歌/高潮是否有展开感。
- 是否出现声像跳变。
- 是否比固定 preset 更好。

### 13.3 回归测试

建立 20-50 条固定 test clips，每次模型更新都渲染并检查：

- 参数曲线没有异常尖峰。
- 响度变化在可接受范围。
- renderer 没有崩溃、爆音、NaN。

## 14. 部署输出

模型推理输出建议不是直接音频，而是 renderer automation：

```json
{
  "model_version": "mert_spatial_mapper_v0.1",
  "audio_id": "song001",
  "analysis_window_sec": 5.0,
  "events": [
    {
      "time_sec": 0.0,
      "duration_sec": 5.0,
      "scene_preset": "verse_narrow",
      "global": {
        "width": 0.38,
        "distance_m": 1.05,
        "room_size": 0.22,
        "reverb_send": 0.18,
        "motion_amount": 0.03
      }
    },
    {
      "time_sec": 60.0,
      "duration_sec": 5.0,
      "scene_preset": "chorus_wide",
      "global": {
        "width": 0.86,
        "distance_m": 1.2,
        "room_size": 0.42,
        "reverb_send": 0.36,
        "motion_amount": 0.08
      }
    }
  ]
}
```

Renderer 读取 automation 后负责：

- 参数插值。
- 对 object/stem 应用空间化。
- 输出 binaural、stereo spatial 或 Ambisonics。

## 15. 风险与对策

| 风险 | 影响 | 对策 |
|---|---|---|
| 训练标签主观性强 | 模型学习到标注员偏好 | 统一标注指南，多人抽检 |
| 同歌片段泄漏 | 测试指标虚高 | 按 song_id 划分数据 |
| MERT downmix 丢空间信息 | 无法理解原始 4ch 声场 | MERT 只做语义，renderer 用原始多通道 |
| 参数跳变 | 声像不稳定 | 序列平滑、renderer smoothing |
| 低频被错误拉宽 | 听感发虚 | bass/kick 保护规则 |
| commercial license | 商用风险 | 核查 MERT license 和素材授权 |
| renderer API 不稳定 | 标签和模型失效 | 先冻结 v0 参数 schema |

## 16. MVP 里程碑

### Milestone 1: Schema 冻结

- 确认 renderer 参数范围。
- 确认 preset 列表。
- 确认输入音频类型：mix、stem、4ch 或 object。
- 输出 `label_schema_v0.json`。

### Milestone 2: 100 首歌数据集

- 100 首歌。
- 约 1000 条 5 秒片段。
- 提取 MERT embedding。
- 完成 preset 与 global 参数标注。

### Milestone 3: Baseline 模型

- 训练 MLP。
- 输出连续参数和 preset。
- 在 test songs 上生成 automation。

### Milestone 4: Renderer 集成

- renderer 读取 automation JSON。
- 批量渲染 test clips。
- 完成 A/B 听感评估。

### Milestone 5: 迭代到可用版

- 扩到 500+ 首歌。
- 增加 stem/object 参数。
- 增加序列平滑或 temporal model。

## 17. 最小可执行训练需求

第一版需要准备：

```text
音频：50-100 首，授权清楚
切片：5 秒，不重叠，约 500-1500 条
特征：每条一个 MERT 1024 维 embedding
标签：scene_preset + width + distance_m + reverb_send + room_size
模型：MLP，多任务输出
验证：按 song_id 划分，保留 15% test songs
集成：输出 automation JSON 给 renderer
```

这版先不预测复杂 object azimuth。先把“段落变宽/变窄、远近、混响、preset”跑通，再进入多 stem/object 的空间位置预测。
