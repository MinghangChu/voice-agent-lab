# Kokoro-82M v1.1-zh 中文音色试听（归档）

2026-12-09 归档。中文默认 TTS 从 v1.0（8 个音色）切到 v1.1-zh 后，把 100 个中文音色的
试听音频留在这里，避免 `runs/` 被清理后又要重新合成。

- 模型：`hexgrad/Kokoro-82M-v1.1-zh`，Apache 2.0；100 个中文音色（`zf_*` 女声、`zm_*` 男声）
- 文本：`你好，我是一个语音助手，很高兴认识你。`
- 格式：24kHz 单声道 16-bit WAV，每个音色一个文件（`voice_<音色名>.wav`）
- **试听**：用浏览器打开 [index.html](index.html)（支持按音色名过滤），或直接播放 WAV
- 默认音色：`zf_001`；选定后可用 `--speaker zf_xxx`，或改 `configs/voxturn.zh.yaml` 的 `tts.speaker`
- 重新生成：

  ```bash
  python -m rawpipe check tts --out runs/tts_check   # 生成全部音色试听
  # 产物在 runs/tts_check/（runs/ 在 .gitignore 里，所以归档到了 docs/）
  ```

- 客观参考（同一批 5 句，SenseVoice 转写 CER）：v1.1-zh 中文 8.3%~12.7%，v1.0 `zf_xiaoxiao` 11.8%；
  耗时和显存与 v1.0 持平。详见 [../GPU-TTS实测与接入.md](../GPU-TTS实测与接入.md) 文末。
- 许可：模型 Apache 2.0（音色数据来自龙猫数据）；这里的音频只用于本项目内选音色，不单独分发。
