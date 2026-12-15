# W7 端到端模型实测

- 模型：MiniCPM-o 4.5 Q4_K_M
- 生成时间：2026-12-14T11:20:29Z
- 轮数：5

## 延迟

| turn | first_audio_ms | last_audio_ms | tts_audio_sec | tts_rtf_mean | tts_chunks | prefill_mean_ms | decode_sec |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 724.0 | 2122.0 | 6.96 | 0.107 | 7 | 21.1 | 0.95 |
| 2 | 589.0 | 1298.0 | 4.24 | 0.100 | 4 | 16.2 | 0.29 |
| 3 | 573.0 | 1231.0 | 4.04 | 0.102 | 4 | 18.0 | 0.25 |
| 4 | 623.0 | 2460.0 | 9.04 | 0.105 | 9 | 17.3 | 0.92 |
| 5 | 557.0 | 1230.0 | 4.12 | 0.102 | 4 | 16.2 | 0.24 |

## 资源

| sample_count | gpu_mem_peak_mib | gpu_mem_mean_mib | gpu_util_peak_pct | gpu_util_mean_pct | process_cpu_peak_pct | process_cpu_mean_pct | process_rss_peak_mib |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 114 | 9739 | 8160.1 | 72 | 41.7 | 188.4 | 122.0 | 5049.0 |
