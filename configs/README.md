# rawpipe 配置

入口在 `rawpipe.cli.main()`：先扫 `--config` 或环境变量 `RAWPIPE_CONFIG`，读 YAML，再作为
argparse 默认值。优先级：

```
命令行显式参数  >  --config / RAWPIPE_CONFIG  >  代码默认值
```

`--config` 可以放在子命令前，也可以放在 `session` / `serve` / `eval-*` 子命令后：

```bash
python -m rawpipe --config configs/voxturn.zh.yaml eval-endpoint
python -m rawpipe eval-endpoint --config configs/voxturn.zh.yaml
RAWPIPE_CONFIG=configs/voxturn.zh.yaml python -m rawpipe eval-endpoint
```

显式参数照样覆盖配置，例如：

```bash
python -m rawpipe --config configs/voxturn.zh.yaml eval-endpoint --eot-threshold 0.75
```

## 字段

| 配置 | 对应 CLI | 默认 |
|---|---|---|
| `models.root` | `--models-dir` | `$RAWPIPE_MODELS_DIR` 或 `/root/autodl-tmp/voice-agent-models` |
| `general.lang` | `--lang` | `zh` |
| `endpoint.vad` | `--vad` | `silero` |
| `endpoint.vad_threshold` | `--threshold` | `0.5` |
| `endpoint.min_speech` | `--min-speech` | `0.12` |
| `endpoint.min_silence` | `--min-silence` | `2.0` |
| `endpoint.entity_silence` | `--entity-silence` | `3.0` |
| `endpoint.entity_hold` | `--no-entity-hold`（false） | `true` |
| `eot.model` | `--eot-model` | `none` |
| `eot.pause_sec` | `--eot-pause` | `0.2` |
| `eot.recheck_sec` | `--eot-recheck` | `0.25` |
| `eot.threshold` | `--eot-threshold` | `0.8` |
| `eot.fast` | `--eot-fast/--no-eot-fast` | `true` |
| `eot.device` | `--eot-device` | `cuda` |
| `eot.model_dir` | `--eot-model-dir` | `voxturn` |
| `eot.backbone_dir` | `--eot-backbone-dir` | `qwen3-asr-0.6b-hf` |

`model_dir` / `backbone_dir` 支持相对 `models.root` 或绝对路径；`~` 和 `$VAR` 会展开。
未知字段、类型错误、超范围（比如 `threshold: 1.5`）会直接报错，不会静默忽略。

## 现有配置

| 文件 | 用途 |
|---|---|
| `voxturn.zh.yaml` | 中文默认：0.8 / 0.2 / 0.25 / 兜底 2.0 |
| `voxturn.en.yaml` | 英文默认 |
| `voxturn.zh.conservative.yaml` | 严苛集/长停顿：0.9 / 0.3 / 0.5 / 兜底 2.5 |
| `voxturn.zh.aggressive.yaml` | 简单集/短停顿：0.6 / 0.2 / 0.2 / 兜底 1.5 |
| `fixed-silence.yaml` | 不开端点模型，固定静音 2.0 秒的对照组 |
