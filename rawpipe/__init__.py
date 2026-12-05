"""rawpipe：裸写的实时语音链路。

W1：最小级联闭环（采集 -> 流式 STT -> 流式 LLM -> 流式 TTS -> 播放），见 pipeline.py。
W2：VAD 端点检测 + 打断状态机（连续会话），见 session.py。
浏览器实时对话：麦克风和扬声器在自己的电脑上，模型在服务器上，见 server.py（W3 的传输部分，先做的）。
"""

__version__ = "0.2.0"
