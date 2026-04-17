# 演唱会视频字幕生成方案

## 视频信息

| 项目 | 值 |
|------|-----|
| 文件 | `videos/龙卷风邓紫棋.mp4` |
| 时长 | 00:01:10.83（约 71 秒） |
| 分辨率 | 720×1280（竖屏） |
| 视频编码 | H.264 |
| 音频编码 | AAC 44100Hz Stereo 128kbps |

---

## 核心挑战

| 挑战 | 具体表现 | 影响 |
|------|---------|------|
| 演唱会噪音 | 背景音乐、观众掌声/欢呼声叠加人声 | Whisper `no_speech_prob` 普遍在 0.68–0.81，大量段落无法识别 |
| 速度变化 | 现场演唱节奏与录音室版本不同 | LRC 时间戳不能直接用于视频 |
| 片段从中间开始 | 视频不从歌曲第一句开始 | 需要定位视频对应歌曲哪个区段 |
| 副歌重复 | 相同歌词出现多次 | 锚点匹配容易跨段落错位 |
| 中文 ASR | 演唱会噪音下中文识别率低 | 识别结果多为繁体/幻觉，需容错匹配 |

---

## 方案演进

### 最初设想：aeneas DTW 强制对齐

**思路**：用 aeneas 的动态时间规整（DTW）算法，直接把歌词文本对齐到音频。

**遇到的问题**：
- aeneas 的 `setup.py` 在 Python 3.14 下无法构建（检测 numpy 的逻辑与新版不兼容）
- aeneas 中文支持需要 `espeak-ng` 的普通话语音包，对齐精度依赖 TTS 质量

**结论**：在 Python 3.14 环境下不可用，放弃。

---

### 尝试：ctc-forced-aligner

**思路**：用基于 CTC 的强制对齐器，支持通过 uroman 罗马化处理中文。

**遇到的问题**：
1. `Alignment` 类的 `generate_srt` 实现有 bug——内部把 `InferenceSession` 当成有状态对象访问，导致 `AttributeError`
2. 正确入口是 `AlignmentSingleton`，但其默认模型（1.26GB ONNX）下载时网络中断
3. `MMS_FA` 模型字典只有 28 个拉丁字母，不支持汉字，需走 uroman 罗马化路线

**结论**：API 可用，但模型体积大、网络依赖强，不适合作为主流程。

---

### 最终方案：Whisper 锚点 + LRC 线性插值

**核心洞察**：
- LRC 文件已有完整的**相对时间间隔**信息（歌词内部节奏）
- Whisper 即使在演唱会噪音下，也能识别出**部分**歌词段（尤其是副歌，噪音相对少）
- 只需找到几个**锚点**（Whisper 识别结果 ↔ LRC 行的对应关系），就能用 LRC 时间比例推算其余所有行

**流程**：
```
LRC 解析 → 提取歌词行 + 相对时间戳
    ↓
ffmpeg 提取 16kHz WAV
    ↓
faster-whisper 转录（低过滤阈值，尽量多捞段落）
    ↓
SequenceMatcher 匹配每个 Whisper 段 → LRC 行（多锚点候选）
    ↓
一致性过滤（速率检验 + 方向检验）→ 可靠锚点集合
    ↓
分段线性插值（锚点间用 LRC 时间比例，锚点外侧外推）
    ↓
过滤超出视频时长的行 → 写 SRT
```

---

## 各步骤设计细节

### Step 1：LRC 解析

LRC 格式：`[mm:ss.xx]歌词文本`，元信息行（作词/作曲/编曲）需过滤。

每行保留两个字段：
- `text`：歌词原文
- `lrc_t`：LRC 时间戳转换为秒（仅作相对间隔用，不代表视频时间）

```python
{"text": "爱情来的太快就像龙卷风", "lrc_t": 60.33}
```

---

### Step 2：音频提取

统一转为 **16kHz 单声道 PCM WAV**，这是 Whisper 和大多数对齐工具的标准输入格式。

```
ffmpeg -ar 16000 -ac 1 -c:a pcm_s16le
```

---

### Step 3：Whisper 转录参数选择

演唱会场景下的关键参数决策：

| 参数 | 值 | 原因 |
|------|-----|------|
| `model` | `large-v2` | 中文识别最准确的开源模型 |
| `compute_type` | `int8` | CPU 推理节省内存，精度损失可接受 |
| `vad_filter` | `False` | 演唱会噪音会被 VAD 误判为非语音，关闭后才能识别到歌词 |
| `condition_on_previous_text` | `False` | 避免前一段幻觉带偏后续识别 |
| `no_speech_threshold` | `0.99` | 尽量保留所有段，依靠后续一致性检查过滤幻觉 |
| `initial_prompt` | 不使用 | 实测会导致模型将 prompt 内容直接作为转录结果输出 |

**过滤阈值**：识别结果中保留 `no_speech_prob < 0.85` 的段。

**实际识别结果**（本视频）：
```
[0.0s-7.0s]   作詞 作曲 編曲 演唱 製作人（幻觉，对应视频水印音频）
[30.0s-36.0s] 我會努力 全力奮鬥（幻觉，后续被一致性检查过滤）
[36.0s-41.0s] 我會試著不後悔（幻觉）
[49.0s-52.0s] 我不能再想 我不能再想 ✓ 有效锚点
[52.0s-56.0s] 我不 我不 我不能 ✓ 有效锚点
[60.0s-68.0s] 我不要再想（多段） ✓ 有效锚点
```

---

### Step 4：多锚点构建与一致性过滤

#### 匹配算法

对每个 Whisper 段，用滑动窗口（1–3 行合并）在 LRC 中搜索最高 `SequenceMatcher.ratio()`：

```
Whisper: "我不能再想 我不能再想"
候选1:   "我不能再想我不能再想"  → ratio = 0.95 ✓
候选2:   "我不要再想我不要再想"  → ratio = 0.76
```

阈值 0.3 以下的匹配丢弃（幻觉段通常与任何歌词相似度都很低）。

#### 一致性检验

目的：过滤掉副歌重复导致的跨段落错位锚点，以及幻觉段的错误匹配。

对每个候选锚点 `c`，与已接受的锚点集合中每个 `r` 做三项检验：

**1. LRC 时间间隔检验**
```
lrc_dt = |lrc_rows[c.lrc_idx].lrc_t - lrc_rows[r.lrc_idx].lrc_t|
若 lrc_dt < 0.1 → 两个锚点对应 LRC 时间几乎相同，是重复行，丢弃
```

**2. 速率合理性检验**
```
ratio = video_dt / lrc_dt  （video秒 / lrc秒）
正常范围：0.3 ≤ ratio ≤ 3.0
```
- `ratio < 0.3`：视频速度远快于 LRC，说明跨了多个段落（如从第一副歌跳到第二副歌）
- `ratio > 3.0`：视频速度远慢于 LRC，说明匹配到了错误的重复行

**3. 方向一致性检验**
```
(c.lrc_idx > r.lrc_idx) 必须与 (c.video_start > r.video_start) 方向相同
```
演唱顺序不会倒退，若 LRC 行号增大但视频时间减小（或反之），说明匹配错误。

**基准锚点选择**：以 Whisper 相似度得分最高的候选作为基准，其余锚点须与基准一致才被接受。

---

### Step 5：分段线性插值

#### 控制点构建

将锚点集合扩展为完整的控制点序列，覆盖所有 LRC 行：

```
ctrl = [
  (0,        video_t_of_row_0),   # 首行：由首锚点反推
  (lrc_idx1, video_start1),        # 锚点1
  (lrc_idx2, video_start2),        # 锚点2
  ...
  (n-1,      video_t_of_last_row), # 末行：由末锚点外推
]
```

**首行时间推算**：
```
video_t[0] = anchor[0].video_start - anchor[0].lrc_t + lrc_rows[0].lrc_t
```
即假设首锚点处 LRC 时间和视频时间的"偏移量"在整个前段保持不变。

**末行时间推算**：
```
video_t[n-1] = anchor[-1].video_start + (lrc_rows[-1].lrc_t - anchor[-1].lrc_t)
```

#### 插值公式

对 LRC 行 `i`，找其所在的控制点区间 `[ctrl[k], ctrl[k+1]]`：

```
lrc_ratio = (lrc_rows[i].lrc_t - lrc_rows[i0].lrc_t)
          / (lrc_rows[i1].lrc_t - lrc_rows[i0].lrc_t)

video_t[i] = ctrl[k].video_t + lrc_ratio × (ctrl[k+1].video_t - ctrl[k].video_t)
```

用 LRC 时间比例（而非行号比例）插值，能更准确地反映歌词内部的节奏变化。

**每行显示时长**：`end[i] = start[i+1]`，最后一行 `end = video_duration`，最小保证 0.5s。

---

### Step 6：可见性过滤

只输出 `0 ≤ start < video_duration` 的行，过滤掉插值外推到视频范围之外的行。

---

## 依赖

```toml
# pyproject.toml（由 uv 管理）
dependencies = [
    "faster-whisper>=1.2.1",
    "numpy>=2.4.4",
    # ctc-forced-aligner、librosa、soundfile、torchaudio、torch
    # 已安装但当前方案未使用（为备用方案保留）
]
```

```bash
# 系统依赖
brew install ffmpeg

# Python 依赖
uv add faster-whisper
```

---

## 已知局限与改进方向

| 局限 | 原因 | 改进方向 |
|------|------|---------|
| 锚点数量少（本视频仅 3 个） | 演唱会噪音重，Whisper 识别率低 | 对音频做人声分离（如 demucs）后再识别 |
| 首段插值依赖单锚点外推 | 视频前 49 秒无有效锚点 | 人声分离后锚点会增多，精度提升 |
| 副歌重复行无法区分 | 相同文本在 LRC 中出现多次 | 结合视频时间位置约束，优先匹配时间最近的重复行 |
| 速率假设为线性 | 演唱者实际速率可能在段内变化 | 引入更多锚点或用 DTW 做非线性对齐 |

---

## 备用方案：ctc-forced-aligner（网络条件好时）

当 ONNX 模型（1.26GB）可以完整下载时，可用 `AlignmentSingleton` 做精确字符级对齐：

```python
from ctc_forced_aligner import AlignmentSingleton

aligner = AlignmentSingleton()  # 自动下载模型到 ~/ctc_forced_aligner/model.onnx
aligner.generate_srt(
    str(wav_path),
    str(lyrics_txt_path),   # 每行一句歌词的纯文本文件
    str(srt_output_path),
    language="zho",
)
```

注意事项：
- 使用 `AlignmentSingleton`，不是 `Alignment`（后者有 API bug）
- 语言代码用 `"zho"`（ISO 639-3），不是 `"zh"`
- 内部通过 uroman 把中文转为拼音罗马化后再对齐，精度受罗马化质量影响
- 需要先用 Whisper 定位人声起始时间，裁剪掉前奏后再传入，否则对齐精度下降
