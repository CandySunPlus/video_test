"""
演唱会视频字幕生成
流程：
  1. 解析 LRC，提取歌词行 + LRC 时间戳（作为相对间隔参考）
  2. faster-whisper 转录，获取可识别句子的视频绝对时间戳（锚点）
  3. 用 SequenceMatcher 把 Whisper 识别的每段文本匹配到 LRC 对应行（多锚点）
  4. 在锚点之间做线性插值，推算所有歌词行的视频时间戳
  5. 输出 SRT
"""

import re
from difflib import SequenceMatcher
from pathlib import Path

VIDEO_PATH = Path("videos/龙卷风邓紫棋.mp4")
LRC_PATH   = Path("videos/longjuanfeng.lrc")
SRT_PATH   = Path("videos/龙卷风邓紫棋.srt")
WAV_PATH   = Path("videos/龙卷风邓紫棋.wav")


# ── Step 1: 解析 LRC ──────────────────────────────────────────────────────────

def lrc_to_seconds(ts: str) -> float:
    """'01:23.45' → 83.45"""
    m, rest = ts.split(":")
    return int(m) * 60 + float(rest)

def parse_lrc(lrc_path: Path) -> list[dict]:
    """
    返回歌词行列表，每项：{"text": str, "lrc_t": float}
    跳过元信息行（作词/作曲等）。
    """
    meta_keywords = {"作词", "作曲", "编曲", "作詞", "作曲", "編曲"}
    pattern = re.compile(r"^\[(\d+:\d+\.\d+)\](.+)")
    rows = []
    for raw in lrc_path.read_text(encoding="utf-8").splitlines():
        m = pattern.match(raw.strip())
        if not m:
            continue
        text = m.group(2).strip()
        if not text or any(k in text for k in meta_keywords):
            continue
        rows.append({"text": text, "lrc_t": lrc_to_seconds(m.group(1))})
    return rows


# ── Step 2: 提取 WAV ──────────────────────────────────────────────────────────

def extract_wav(video: Path, wav: Path) -> None:
    import subprocess
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(video),
         "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(wav)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    print(f"[1/4] 音频提取完成 → {wav}")


# ── Step 3: Whisper 转录，收集锚点 ────────────────────────────────────────────

def transcribe_anchors(wav: Path) -> list[dict]:
    """
    返回 Whisper 识别到的 segment 列表，每项：
      {"text": str, "start": float, "end": float}
    过滤掉 no_speech_prob 过高的段。
    """
    from faster_whisper import WhisperModel

    model = WhisperModel("large-v2", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(
        str(wav),
        language="zh",
        vad_filter=False,
        condition_on_previous_text=False,
        no_speech_threshold=0.99,   # 尽量保留所有段，靠一致性检查过滤幻觉
        word_timestamps=False,
    )
    result = []
    for s in segments:
        if s.no_speech_prob < 0.85 and s.text.strip():
            result.append({
                "text":  s.text.strip(),
                "start": s.start,
                "end":   s.end,
            })
    print(f"[2/4] Whisper 识别到 {len(result)} 个有效段：")
    for seg in result:
        print(f"      [{seg['start']:.1f}s-{seg['end']:.1f}s] {seg['text']}")
    return result


# ── Step 4: 把 Whisper 段匹配到 LRC 行（多锚点） ──────────────────────────────

def match_segment_to_lrc(seg_text: str, lrc_rows: list[dict]) -> int | None:
    """
    在 lrc_rows 中找与 seg_text 相似度最高的行，返回其索引。
    若最高相似度 < 0.3 则返回 None（无法可靠匹配）。
    """
    best_score = 0.0
    best_idx = None
    for i, row in enumerate(lrc_rows):
        # 也尝试把相邻几行合并来匹配（Whisper 一段可能跨多行歌词）
        for window in range(1, 4):
            candidate = "".join(r["text"] for r in lrc_rows[i:i+window])
            score = SequenceMatcher(None, candidate, seg_text).ratio()
            if score > best_score:
                best_score = score
                best_idx = i
    return best_idx if best_score >= 0.3 else None

def build_anchors(whisper_segs: list[dict], lrc_rows: list[dict]) -> list[dict]:
    """
    返回锚点列表，每项：
      {"lrc_idx": int, "video_start": float, "video_end": float}
    按时间顺序处理 Whisper 段，要求 lrc_idx 单调递增（演唱顺序不会倒退）。
    """
    # 第一步：不加单调约束，收集所有候选匹配
    candidates = []
    for seg in whisper_segs:
        best_score = 0.0
        best_idx = None
        for i, row in enumerate(lrc_rows):
            for window in range(1, 4):
                candidate = "".join(r["text"] for r in lrc_rows[i:i+window])
                score = SequenceMatcher(None, candidate, seg["text"]).ratio()
                if score > best_score:
                    best_score = score
                    best_idx = i
        if best_score >= 0.3 and best_idx is not None:
            candidates.append({
                "lrc_idx":     best_idx,
                "video_start": seg["start"],
                "video_end":   seg["end"],
                "score":       best_score,
            })

    if not candidates:
        return []

    # 第二步：找最一致的连续窗口
    # 一致性定义：相邻锚点的 (lrc_idx 差 / lrc_time 差) 和 (video_time 差) 比例相近
    # 先按 video_start 排序
    candidates.sort(key=lambda x: x["video_start"])

    # 用贪心法：从得分最高的候选开始，向前后扩展，
    # 过滤掉导致 lrc/video 速率异常的点（速率偏差超过 3 倍）
    # 先取得分最高的作为基准锚点
    base = max(candidates, key=lambda x: x["score"])
    result = [base]

    for c in candidates:
        if c is base:
            continue
        # 检查与已有锚点的一致性
        consistent = True
        for r in result:
            lrc_dt  = abs(lrc_rows[c["lrc_idx"]]["lrc_t"] - lrc_rows[r["lrc_idx"]]["lrc_t"])
            vid_dt  = abs(c["video_start"] - r["video_start"])
            if lrc_dt < 0.1:
                consistent = False  # lrc 时间相同但 video 时间不同，重复行
                break
            ratio = vid_dt / lrc_dt  # video秒/lrc秒，正常应在 0.3~3.0 之间
            if not (0.3 <= ratio <= 3.0):
                consistent = False
                break
            # lrc_idx 必须与 video 时间方向一致（不能倒退）
            if (c["lrc_idx"] > r["lrc_idx"]) != (c["video_start"] > r["video_start"]):
                consistent = False
                break
        if consistent:
            result.append(c)

    result.sort(key=lambda x: x["lrc_idx"])
    print(f"[3/4] 建立 {len(result)} 个锚点：")
    for a in result:
        print(f"      LRC行[{a['lrc_idx']}] \"{lrc_rows[a['lrc_idx']]['text']}\" "
              f"→ 视频 {a['video_start']:.1f}s")
    return result


# ── Step 5: 线性插值推算所有行的视频时间戳 ────────────────────────────────────

def interpolate_timestamps(
    lrc_rows: list[dict],
    anchors: list[dict],
    video_duration: float,
) -> list[dict]:
    """
    在相邻锚点之间，按 LRC 时间间隔做线性插值，
    推算每一行歌词在视频中的 start/end。

    返回：[{"text": str, "start": float, "end": float}, ...]
    """
    if not anchors:
        raise RuntimeError("没有找到任何锚点，无法生成字幕")

    n = len(lrc_rows)
    # 用锚点建立分段映射：(lrc_idx, video_time) 控制点列表
    # 在首尾各加一个虚拟控制点
    ctrl: list[tuple[int, float]] = []

    # 首锚点之前：用首锚点的 LRC 时间反推视频起点
    first = anchors[0]
    lrc_t0 = lrc_rows[first["lrc_idx"]]["lrc_t"]
    video_t0 = first["video_start"]
    # 假设 LRC 时间和视频时间在首锚点处对齐，推算 lrc_rows[0] 的视频时间
    ctrl.append((0, video_t0 - lrc_t0 + lrc_rows[0]["lrc_t"]))

    for a in anchors:
        ctrl.append((a["lrc_idx"], a["video_start"]))

    # 末锚点之后：用末锚点推算到最后一行
    last = anchors[-1]
    lrc_t_last = lrc_rows[last["lrc_idx"]]["lrc_t"]
    video_t_last = last["video_start"]
    lrc_t_end = lrc_rows[-1]["lrc_t"]
    ctrl.append((n - 1, video_t_last + (lrc_t_end - lrc_t_last)))

    # 对每一行，找它所在的控制点区间做线性插值
    def interp(row_idx: int) -> float:
        for i in range(len(ctrl) - 1):
            i0, t0 = ctrl[i]
            i1, t1 = ctrl[i + 1]
            if i0 <= row_idx <= i1:
                if i1 == i0:
                    return t0
                ratio = (row_idx - i0) / (i1 - i0)
                lrc_ratio = (
                    (lrc_rows[row_idx]["lrc_t"] - lrc_rows[i0]["lrc_t"])
                    / max(lrc_rows[i1]["lrc_t"] - lrc_rows[i0]["lrc_t"], 0.001)
                )
                return t0 + lrc_ratio * (t1 - t0)
        return ctrl[-1][1]

    result = []
    for i, row in enumerate(lrc_rows):
        start = interp(i)
        # end = 下一行的 start，最后一行用 video_duration
        end = interp(i + 1) if i + 1 < n else video_duration
        # 保证最小显示时长 0.5s
        end = max(end, start + 0.5)
        result.append({"text": row["text"], "start": start, "end": end})
    return result


# ── Step 6: 写 SRT ────────────────────────────────────────────────────────────

def write_srt(rows: list[dict], srt_out: Path) -> None:
    def fmt(s: float) -> str:
        s = max(0.0, s)
        h  = int(s // 3600)
        m  = int((s % 3600) // 60)
        ss = int(s % 60)
        ms = int(round((s % 1) * 1000))
        return f"{h:02d}:{m:02d}:{ss:02d},{ms:03d}"

    with srt_out.open("w", encoding="utf-8") as f:
        for i, row in enumerate(rows, 1):
            f.write(f"{i}\n{fmt(row['start'])} --> {fmt(row['end'])}\n{row['text']}\n\n")
    print(f"[4/4] 字幕已生成 → {srt_out}（共 {len(rows)} 条）")


# ── 主流程 ────────────────────────────────────────────────────────────────────

def get_duration(wav: Path) -> float:
    import subprocess, json
    r = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json",
         "-show_format", str(wav)],
        capture_output=True, text=True,
    )
    return float(json.loads(r.stdout)["format"]["duration"])


def main() -> None:
    lrc_rows = parse_lrc(LRC_PATH)
    print(f"LRC 解析完成，共 {len(lrc_rows)} 行歌词")

    extract_wav(VIDEO_PATH, WAV_PATH)

    whisper_segs = transcribe_anchors(WAV_PATH)

    anchors = build_anchors(whisper_segs, lrc_rows)

    duration = get_duration(WAV_PATH)
    timed_rows = interpolate_timestamps(lrc_rows, anchors, duration)

    # 只保留视频时间范围内的行（start >= 0 且 start < duration）
    visible = [r for r in timed_rows if 0 <= r["start"] < duration]

    write_srt(visible, SRT_PATH)


if __name__ == "__main__":
    main()
