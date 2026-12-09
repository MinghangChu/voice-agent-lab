"""一次会话用到的全部服务。

会话只认这个对象，不关心各个服务是怎么构造出来的。
"""

from dataclasses import dataclass


@dataclass
class Services:
    stt: object            # 流式识别：reset() / feed() / finish()
    llm: object            # 流式生成：stream() / record()
    tts: object            # 语音合成：sample_rate / synthesize()
    vad: object            # 语音活动检测：feed() / reset()
    two_pass: object | None = None     # 可选的离线识别：recognize()
    eot: object | None = None          # 可选的语义端点模型：prob_end_of_turn()
