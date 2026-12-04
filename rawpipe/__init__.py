"""rawpipe：裸写的实时语音链路。

W1：最小级联闭环（采集 -> 流式 STT -> 流式 LLM -> 流式 TTS -> 播放），见 pipeline.py。
W2：VAD 端点检测 + 打断状态机（连续会话），见 session.py。
"""

__version__ = "0.2.0"
