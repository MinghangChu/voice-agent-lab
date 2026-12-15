# W7 端到端模型实测

- 模型：MiniCPM-o 4.5 Q4_K_M
- 生成时间：2026-12-14T11:20:48Z
- 轮数：1

## 延迟

| turn | first_audio_ms | last_audio_ms | tts_audio_sec | tts_rtf_mean | tts_chunks | prefill_mean_ms | decode_sec |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 807.0 | 1840.0 | 5.16 | 0.118 | 6 | 22.4 | 0.45 |

## 资源

| sample_count | gpu_mem_peak_mib | gpu_mem_mean_mib | gpu_util_peak_pct | gpu_util_mean_pct | process_cpu_peak_pct | process_cpu_mean_pct | process_rss_peak_mib |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 59 | 9731 | 6695.8 | 59 | 22.2 | 211.8 | 109.7 | 5049.1 |
