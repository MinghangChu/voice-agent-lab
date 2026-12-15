# 人设

每个 YAML 一个角色，字段见 `rawpipe/companion/models.py` 的 `Persona`。`id` 必须唯一，
目录在 `companion.persona_dir` 里配置，默认 `configs/personas`。

`voice.speaker` 不写时用命令行/默认音色；写了且命令行没有显式 `--speaker` 时，会话会切到这个音色。
`reply_chars` 控制每次回答的字数上限，会写进系统提示词。
