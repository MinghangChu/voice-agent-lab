"""端点检测器：把 VAD 的逐帧「有声 / 无声」变成「开口」「说完」两个事件。

VAD 只回答「这一帧有没有声音」。它会在阈值附近抖动，用户说话时也会有停顿，
所以直接拿 VAD 的结果当「说完」会把一句话切碎。这里做三件事：

  开口防抖    连续有声 ≥ min_speech 才算开口，起点记为这段有声的第一帧。
              中间掉下去不超过 max_gap 帧（默认 2 帧）不算断开：用户说话时某个音节轻一点，
              VAD 会有一两帧判成无声，不该因此从头再数
  收口防抖    开口后，连续无声 ≥ min_silence 才算说完；中途又出声就重新计数
  强制结束    一句话超过 max_utterance 强制判说完

min_speech 可以在运行中改（播放期间调大，用来防自打断），每次判断都用当时的值。
"""

from .audio import FRAME_SEC


class Endpointer:
    def __init__(self, min_speech_sec: float = 0.12, min_silence_sec: float = 0.7,
                 max_utterance_sec: float = 30.0, max_gap: int = 2):
        """
        min_speech_sec     连续有声多久才算开口
        min_silence_sec    开口后连续无声多久才算说完
        max_utterance_sec  一句话最长多久

        min_silence 取 0.7 的依据（W2 实测，见 docs/W2-问题与解决方案.md）：
          0.5  停顿 0.5 秒的句子会被截断
          0.6  停顿最长 0.54 秒的测试集上只有 2 帧余量，线上帧没对齐，出现过一次截断
          0.7  余量 160ms，30 句零截断；端点延迟比 0.6 多约 100ms
        """
        self.min_speech_sec = min_speech_sec
        self.min_silence_sec = min_silence_sec
        self.max_utterance_sec = max_utterance_sec
        self.max_gap = max_gap                     # 开口防抖里允许中途掉下去几帧
        self.reset()

    def reset(self) -> None:
        self.n = 0                    # 一共喂了多少帧
        self.in_speech = False
        self.speech_run = 0           # 当前这段连续有声有多少帧
        self.gap_run = 0              # 这段有声里刚掉下去了几帧
        self.silence_run = 0          # 开口后当前这段连续无声有多少帧
        self.start_idx = 0            # 当前这句话从第几帧开始

    def feed(self, is_speech: bool) -> list[tuple[str, int]]:
        """喂一帧，返回这一帧触发的事件：("speech_start", 起点帧号) 或 ("speech_end", 终点帧号)。

        帧号从 0 起。起点是这段有声的第一帧（不是确认开口的那一帧），终点是说完后的第一帧无声。
        """
        events: list[tuple[str, int]] = []
        idx = self.n
        self.n += 1
        if not self.in_speech:
            need = self._frames(self.min_speech_sec)
            if is_speech:
                if self.speech_run == 0:
                    self.start_idx = idx
                self.speech_run += 1
                self.gap_run = 0
                if self.speech_run >= need:
                    self.in_speech = True
                    self.silence_run = 0
                    events.append(("speech_start", self.start_idx))
            elif self.speech_run > 0:
                self.gap_run += 1
                if self.gap_run > self.max_gap:    # 掉下去太久了，这段才算断开
                    self.speech_run = 0
                    self.gap_run = 0
            return events

        # 正在一句话里
        if is_speech:
            self.silence_run = 0
            if idx - self.start_idx >= self._frames(self.max_utterance_sec):
                self._close()
                events.append(("speech_end", idx + 1))
        else:
            self.silence_run += 1
            if self.silence_run >= self._frames(self.min_silence_sec):
                self._close()
                events.append(("speech_end", idx - self.silence_run + 1))
        return events

    def _close(self) -> None:
        """一句话结束了。开口计数也要清掉：之后又有声是新的一句话，要重新做开口防抖。

        不清的话，判说完之后 2 帧内又开口，会沿用上一句的起点直接判开口
        （起点还是旧帧号，session._listen 在缓存里已经找不到它）。
        """
        self.in_speech = False
        self.speech_run = 0
        self.gap_run = 0

    @property
    def silence_sec(self) -> float:
        """当前这句话里，已经连续无声了多久（没在说话时为 0）。"""
        return self.silence_run * FRAME_SEC if self.in_speech else 0.0

    def close(self) -> None:
        """在外面判定说完时调用（语义端点模型，见 eot.py）：结束当前这句话。"""
        self._close()

    @property
    def speech_sec(self) -> float:
        """当前这句话已经持续了多少秒（没在说话时为 0）。"""
        return (self.n - self.start_idx) * FRAME_SEC if self.in_speech else 0.0

    @staticmethod
    def _frames(sec: float) -> int:
        return max(1, round(sec / FRAME_SEC))


def segments_from_flags(flags: list[bool], frame_sec: float = FRAME_SEC) -> list[tuple[float, float]]:
    """把逐帧的有声/无声合成语音段 [(起点秒, 终点秒)]，用来打印和对照。"""
    out, start = [], None
    for i, f in enumerate(flags):
        if f and start is None:
            start = i
        elif not f and start is not None:
            out.append((start * frame_sec, i * frame_sec))
            start = None
    if start is not None:
        out.append((start * frame_sec, len(flags) * frame_sec))
    return out
