"""命令行入口：解析参数，交给 commands 里的实现。各命令的用法见 commands.py。"""

import argparse
import sys

from .. import __version__
from ..core.config import RawpipeConfig, find_config_path, load_config
from ..services.factory import DEFAULT_MODELS_DIR, ServiceSetupError
from .commands import (
    cmd_check,
    cmd_eval_asr,
    cmd_eval_bargein,
    cmd_eval_companion,
    cmd_eval_echo,
    cmd_eval_emotion,
    cmd_eval_endpoint,
    cmd_eval_rag,
    cmd_eval_sweep,
    cmd_eval_tools,
    cmd_make_bargein_set,
    cmd_make_endpoint_set,
    cmd_make_questions,
    cmd_memory,
    cmd_replay,
    cmd_serve,
    cmd_session,
)


def build_parser(cfg: RawpipeConfig | None) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="rawpipe", description="裸写语音链路：W1 级联闭环，W2 端点检测与打断")
    ap.add_argument("--version", action="version", version=__version__)
    ap.set_defaults(cfg=cfg)
    ap.add_argument("--config",
                    help="YAML 配置文件；也可用环境变量 RAWPIPE_CONFIG。命令行显式参数优先")
    ap.add_argument("--models-dir", dest="models_root",
                    help=f"模型目录，默认 $RAWPIPE_MODELS_DIR 或 {DEFAULT_MODELS_DIR}")
    ap.add_argument("--lang", dest="lang", choices=["zh", "en"],
                    help="对话语言（默认 zh）。en 换成英语流式识别、英语音色和英语提示词，"
                         "切句器按词切；模型要先下好（见 README「英语模式」）")
    ap.add_argument("--speaker", help="kokoro 音色（默认：中文 zf_001，没下 v1.1-zh 时 zf_xiaoxiao；"
                                      "英语 af_heart。v1.1-zh 可选 zf_001~、zm_00x，见 check tts）")
    ap.add_argument("--tts-backend", choices=["auto", "sherpa", "torch"],
                    help="TTS 后端（默认 auto）：auto 有 torch 模型就用 GPU，否则 sherpa（CPU）；sherpa（CPU）/ torch（GPU）")
    ap.add_argument("--tts-device", choices=["cuda", "cpu", "auto"],
                    help="torch 后端的设备（默认 cuda；不可用时自动回退 CPU）")
    ap.add_argument("--llm-backend", choices=["local", "vllm"],
                    help="生成后端（默认 local）：local 在进程内跑 transformers；vllm 通过管道调用独立环境里的 "
                         "vLLM worker（需要环境变量 RAWPIPE_VLLM_PYTHON 指向 vLLM 环境的 Python）")
    ap.add_argument("--llm-model-dir", dest="llm_model_dir",
                    help="生成模型目录，相对模型根目录或绝对路径（默认 llm-qwen3-4b-instruct-2507）；"
                         "量化模型（如 AWQ）只能配合 --llm-backend vllm")
    ap.add_argument("--profile", choices=["chat", "support", "companion"],
                    help="场景（默认 chat）：chat 是通用聊天助手；support 是售后助手，带查订单、建工单、转人工"
                         "三个工具和知识库；companion 是陪伴助手，带人设和跨会话长期记忆")
    ap.add_argument("--route", choices=["cascade", "e2e-simplex", "e2e-duplex", "e2e-duplex-gated"],
                    help="技术路线（默认 cascade）：cascade 级联链路；e2e-simplex 单工端到端 + 外部端点；"
                         "e2e-duplex 纯全双工端到端；e2e-duplex-gated 全双工端到端 + VAD 门控（后两者仅 chat/中文）")
    ap.add_argument("--persona", help="陪伴场景的默认人设 id（默认取 configs/personas 下的 xiaoman）")
    ap.add_argument("--memory-db", help="陪伴场景的 SQLite 记忆库路径（默认 data/companion/memory.db）")
    ap.add_argument("--emotion-model", choices=["none", "emotion-zh-bert", "emotion-zh-deberta"],
                    help="陪伴场景的情绪分类模型（默认 emotion-zh-bert；none 表示关闭）")
    ap.add_argument("--speech-emotion-model", choices=["none", "emotion2vec-plus-base"],
                    help="陪伴场景的语音情绪模型（默认 emotion2vec-plus-base；none 表示关闭）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("check", help="单独验证一个模块")
    p.add_argument("what", choices=["asr", "llm", "tts", "vad"])
    p.add_argument("--questions", default="data/questions")
    p.add_argument("--out", default="runs/tts_check")
    p.add_argument("--no-realtime", action="store_true")
    add_asr2_args(p)
    p.set_defaults(fn=cmd_check)

    p = sub.add_parser("make-questions", help="用 kokoro 生成 5 段提问音频")
    p.add_argument("--out", default="data/questions")
    p.set_defaults(fn=cmd_make_questions)

    add_w2_parsers(sub)
    add_eval_asr_parser(sub)
    add_w4_parsers(sub)
    add_companion_eval_parser(sub)
    add_emotion_eval_parser(sub)
    add_memory_parser(sub)
    return ap


def main() -> None:
    try:
        cfg = load_config(find_config_path(sys.argv[1:]))
    except (OSError, ValueError) as exc:
        sys.exit(f"配置读取失败：{exc}")

    args = build_parser(cfg).parse_args()
    # --speaker 保持 None：由各命令按后端/模型版本决定默认值（v1.1-zh 与 v1.0 音色名不通用）
    try:
        args.fn(args)
    except ServiceSetupError as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()


def add_asr2_args(p) -> None:
    """二次识别的三个参数。session / serve / eval-* / check asr 共用。"""
    p.add_argument("--asr-2pass", dest="asr_two_pass", choices=["none", "sensevoice", "paraformer"],
                   help="二次识别：判说完后把整句音频交给离线模型再识别一遍，用它去回复"
                        "（默认 none，只用流式；paraformer 只有中文）")
    p.add_argument("--asr-2pass-threads", dest="asr_threads", type=int, help="二次识别的线程数（默认 4）")
    p.add_argument("--asr-2pass-itn", dest="asr_itn", action=argparse.BooleanOptionalAction,
                   help="二次识别的数字规整（ITN）；默认中文开、英语关")


def add_session_args(p) -> None:
    p.add_argument("--config", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    p.add_argument("--vad", choices=["silero", "energy", "fake"], help="VAD 实现（默认 silero）")
    p.add_argument("--vad-script", help="--vad fake 时哪几段是语音，比如 '1-3,6-8.5'")
    p.add_argument("--threshold", dest="vad_threshold", type=float, help="Silero 的有声阈值（默认 0.5）")
    p.add_argument("--min-speech", dest="min_speech_sec", type=float,
                   help="连续有声多久才算开口（默认 0.12s）")
    p.add_argument("--min-silence", dest="min_silence_sec", type=float,
                   help="开口后连续无声多久才算说完（默认 2.0s）")
    p.add_argument("--max-utterance", dest="max_utterance_sec", type=float,
                   help="一句话最长多久，到了强制判说完（默认 30s）")
    p.add_argument("--preroll", dest="preroll_sec", type=float,
                   help="开口之前缓存多长的音频，用来找回这句话的开头（默认 1.0s）")
    p.add_argument("--entity-silence", dest="entity_silence_sec", type=float,
                   help="句尾像数字/邮箱/地址时，静音放宽到这个上限（默认 3.0s）")
    p.add_argument("--entity-hold", action=argparse.BooleanOptionalAction,
                   help="句尾实体保护，--no-entity-hold 关掉（默认开）")
    p.add_argument("--eot-model", dest="eot_model", choices=["none", "voxturn"],
                   help="语义端点模型：静音 --eot-pause 秒后由模型判断是否说完，--min-silence 变成兜底的上限。"
                        "默认 none，只按静音时长判断")
    p.add_argument("--eot-pause", type=float, help="静音多久后开始问端点模型（默认 0.2s）")
    p.add_argument("--eot-recheck", type=float, help="模型说「没说完」时，隔多久再问一次（默认 0.25s）")
    p.add_argument("--eot-threshold", type=float, help="「说完了」的概率达到多少就判说完（默认 0.8）")
    p.add_argument("--eot-fast", action=argparse.BooleanOptionalAction,
                   help="VoxTurn 服务模式：合并 LoRA + CUDA Graph（默认开；精确评测可关）")
    p.add_argument("--eot-device", dest="eot_device", choices=["cuda", "cpu"], help="VoxTurn 推理设备（默认 cuda）")
    p.add_argument("--eot-model-dir", dest="eot_model_dir",
                   help="相对 --models-dir 的 VoxTurn 权重目录（默认 voxturn）")
    p.add_argument("--eot-backbone-dir", dest="eot_backbone_dir",
                   help="相对 --models-dir 的 Qwen3-ASR-0.6B 目录（默认 qwen3-asr-0.6b-hf）")
    p.add_argument("--first-max", type=int, help="切句器：首句最长多少字（英语按词计；默认中文 24、英语 16）")
    p.add_argument("--soft-min", type=int, help="切句器：首句在逗号前至少多少字才切（英语按词计；默认 2）")
    p.add_argument("--history-turns", type=int,
                   help="发给模型的历史轮数（默认 8）；vLLM 2048 上下文时建议 6")
    p.add_argument("--proactive-opener", action=argparse.BooleanOptionalAction,
                   help="新会话开始时由助手先开口（默认关；演示配置打开）")
    p.add_argument("--backchannel", action=argparse.BooleanOptionalAction,
                   help="用户说话期间播短附和（默认关；演示配置打开）")
    add_asr2_args(p)
    p.add_argument("--guard-min-speech", type=float, help="防自打断·防抖：播放中连续有声多久才算插话（默认 0.2s）")
    p.add_argument("--guard-threshold", type=float, help="防自打断·阈值：播放中 VAD 的阈值（默认 0.5，和平常一样）")
    p.add_argument("--guard-db", type=float, help="防自打断·能量门槛：播放中低于这个 dBFS 不算语音（默认 -35）")
    p.add_argument("--guard-tail", type=float, help="防自打断·尾音：播放结束后关口继续生效多久（默认 0.3s）")
    p.add_argument("--no-energy", action="store_true", help="关掉能量门槛这一层")
    p.add_argument("--no-threshold", action="store_true", help="关掉阈值这一层")


def add_eval_asr_parser(sub) -> None:
    p = sub.add_parser("eval-asr", help="ASR 评测集：中文算 CER、英语算 WER（可同时跑二次识别）")
    p.add_argument("--set", dest="set", required=True,
                   help="数据集目录，里面要有 manifest.json（每项 file + text，file 相对该目录）")
    p.add_argument("--out", default="runs/asr", help="输出目录")
    p.add_argument("--limit", type=int, default=0, help="只跑前 N 条（0 = 全部）")
    p.add_argument("--errors", type=int, default=0,
                   help="打印错误最多的 N 条（0 = 不打印；有二次识别时按二次识别的结果排序）")
    add_asr2_args(p)
    p.set_defaults(fn=cmd_eval_asr)


def add_w2_parsers(sub) -> None:
    p = sub.add_parser("session", help="连续会话：VAD 端点 + 打断（W2）")
    p.add_argument("wav", help="输入 WAV，里面有几句话、中间有静音")
    p.add_argument("--out", default="runs", help="输出目录")
    p.add_argument("--fake", action=argparse.BooleanOptionalAction, help="识别、大模型、合成用假服务")
    p.add_argument("--echo-db", default="-30", help="回声衰减，单位 dB；off 表示不放回声（默认 -30）")
    p.add_argument("--user", default="local", help="陪伴场景的用户 id（默认 local）；同 id 跨会话共享记忆")
    add_session_args(p)
    p.set_defaults(fn=cmd_session)

    p = sub.add_parser("replay", help="录音回放：逐个 WAV 跑连续会话，每个输入一个会话目录")
    p.add_argument("wav", nargs="+", help="WAV 文件或目录（目录取其中的 *.wav）")
    p.add_argument("--out", required=True, help="输出根目录，每个 WAV 写到 <out>/<文件名>/")
    p.add_argument("--fake", action=argparse.BooleanOptionalAction, help="识别、大模型、合成用假服务")
    p.add_argument("--echo-db", default="off", help="回声衰减，单位 dB；off 表示不放回声（默认 off）")
    p.add_argument("--force", action="store_true", help="已有 trace.jsonl 的目录也重跑")
    add_session_args(p)
    p.set_defaults(fn=cmd_replay)

    p = sub.add_parser("serve", help="浏览器实时对话：WebSocket（一条连接 = 一次会话）")
    p.add_argument("--host", help="监听地址（默认 127.0.0.1，只允许本机 / 隧道访问）")
    p.add_argument("--port", type=int, help="监听端口（默认 8000）")
    p.add_argument("--out", help="输出目录（默认 runs）")
    p.add_argument("--fake", action=argparse.BooleanOptionalAction,
                   help="识别、大模型、合成用假服务（不加载模型，用来试通道）")
    p.add_argument("--user", default="local",
                   help="浏览器没有带 user_id 时用的默认用户（默认 local）；同 id 跨会话共享记忆")
    add_session_args(p)
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("make-endpoint-set", help="生成端点测试集（30 句合成音 + 静音）")
    p.add_argument("--out", default="data/endpoint", help="输出目录")
    p.set_defaults(fn=cmd_make_endpoint_set)

    p = sub.add_parser("make-bargein-set", help="生成打断测试集（10 例）")
    p.add_argument("--out", default="data/bargein", help="输出目录")
    p.set_defaults(fn=cmd_make_bargein_set)

    p = sub.add_parser("eval-sweep", help="离线扫参：min_silence × 阈值（不加载大模型）")
    p.add_argument("--config", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    p.add_argument("--set", dest="set", default="data/endpoint", help="端点集目录")
    p.add_argument("--out", default="runs", help="输出目录")
    p.add_argument("--silences", default="0.3,0.5,0.6,0.7,0.8", help="要试的 min_silence，逗号分隔")
    p.add_argument("--thresholds", default="0.4,0.5,0.6", help="要试的阈值，逗号分隔")
    p.set_defaults(fn=cmd_eval_sweep)

    p = sub.add_parser("eval-endpoint", help="端点集跑数：截断率、误断率、端点延迟")
    p.add_argument("--set", dest="set", default="data/endpoint", help="端点集目录")
    p.add_argument("--out", default="runs/w2", help="输出目录")
    p.add_argument("--fake", action=argparse.BooleanOptionalAction, help="识别、大模型、合成用假服务（假的合成不发声，回声测不了）")
    p.add_argument("--echo-db", default="-30", help="回声衰减，单位 dB；off 表示不放回声（默认 -30）")
    add_session_args(p)
    p.set_defaults(fn=cmd_eval_endpoint)

    p = sub.add_parser("eval-bargein", help="打断集跑数：10 次主动打断")
    p.add_argument("--set", dest="set", default="data/bargein", help="打断集目录")
    p.add_argument("--out", default="runs/w2", help="输出目录")
    p.add_argument("--cases", default="", help="只跑哪几例，比如 '1,3,5'；默认全部")
    p.set_defaults(long_replies=True)
    p.add_argument("--short-replies", action="store_false", dest="long_replies",
                   help="用平时的提示词（回答不超过两句话）。默认用长回答，否则回答在插话之前就播完了")
    p.add_argument("--echo-db", default="-30", help="回声衰减，单位 dB；off 表示不放回声（默认 -30）")
    add_session_args(p)
    p.set_defaults(fn=cmd_eval_bargein)

    p = sub.add_parser("eval-echo", help="回声对照组：会不会自己打断自己")
    p.add_argument("--set", dest="set", default="data/bargein", help="取第一句提问用的目录")
    p.add_argument("--out", default="runs/w2", help="输出目录")
    p.add_argument("--db", default="-60,-54,-48,-42,-36,-30,-24,-18,-12,-6,0", help="要试的回声衰减，逗号分隔")
    p.add_argument("--layers", action="store_true", help="改成把关口的几层逐个关掉（回声大小用 --echo-db）")
    p.add_argument("--echo-db", default="-30", help="--layers 时的回声衰减，单位 dB（默认 -30）")
    p.set_defaults(long_replies=True)
    p.add_argument("--short-replies", action="store_false", dest="long_replies",
                   help="用平时的提示词（回答不超过两句话）。默认用长回答，回声暴露得更久")
    add_session_args(p)
    p.set_defaults(fn=cmd_eval_echo)


def add_companion_eval_parser(sub) -> None:
    p = sub.add_parser("eval-companion", help="陪伴助手多会话记忆评测（文本直连 LLM）")
    p.add_argument("--set", dest="set", default="data/companion",
                   help="场景目录（含 scenarios.json）或文件路径")
    p.add_argument("--out", default="runs/companion", help="输出目录")
    p.add_argument("--limit", type=int, default=0, help="只跑前 N 个场景（0 = 全部）")
    p.add_argument("--history-turns", type=int, help="发给模型的历史轮数")
    p.set_defaults(profile_eval="companion", fn=cmd_eval_companion)


def add_emotion_eval_parser(sub) -> None:
    p = sub.add_parser("eval-emotion", help="情绪分类模型评测：准确率、macro-F1、耗时")
    p.add_argument("--set", dest="set", default="data/emotion",
                   help="情绪评测集目录（含 utterances.json）或文件路径")
    p.add_argument("--out", default="runs/emotion", help="输出目录")
    p.set_defaults(profile_eval="companion", fn=cmd_eval_emotion)


def add_memory_parser(sub) -> None:
    p = sub.add_parser("memory", help="查看、删除或重建陪伴记忆")
    p.add_argument("action", choices=["list", "forget", "clear", "reindex"])
    p.add_argument("memory_id", nargs="?", type=int, help="forget 时要删除的记忆 id")
    p.add_argument("--user", default="local", help="用户 id（默认 local）")
    p.add_argument("--yes", action="store_true", help="clear 时确认删除")
    p.set_defaults(fn=cmd_memory)


def add_w4_parsers(sub) -> None:
    p = sub.add_parser("eval-rag", help="知识问答评测：检索召回、答案是否符合要点、范围外的问题有没有编造")
    p.add_argument("--set", dest="set", default="data/kb", help="评测集目录，里面要有 questions.json")
    p.add_argument("--out", default="runs/w4", help="输出目录")
    p.set_defaults(profile_eval="support", fn=cmd_eval_rag)

    p = sub.add_parser("eval-tools", help="工具调用评测：查订单、建工单、转人工（文本直接输入，不经过语音）")
    p.add_argument("--set", dest="set", default="data/tools", help="评测集目录，里面要有 tools_set.json")
    p.add_argument("--out", default="runs/w4", help="输出目录")
    p.set_defaults(profile_eval="support", fn=cmd_eval_tools)
