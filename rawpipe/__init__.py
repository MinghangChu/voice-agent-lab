"""rawpipe：裸写的实时语音链路。

连续会话：VAD 端点检测 + 打断状态机，见 dialog/session.py。
浏览器实时对话：麦克风和扬声器在自己的电脑上，模型在服务器上，见 server/websocket.py（W3 的传输部分，先做的）。
"""

__version__ = "0.2.0"
