# 情绪分类评测集

`utterances.json` 是手写的中文对话情绪评测集：6 类各 8 句，共 48 句。每项 `id`、`text`、`label`。

```bash
python -m rawpipe eval-emotion --set data/emotion
```

`eval-emotion` 还会用 `--emotion-model` 或 `configs/companion.yaml` 的 `companion.emotion.model` 选模型；
输出准确率、macro-F1、混淆矩阵和每句耗时。
