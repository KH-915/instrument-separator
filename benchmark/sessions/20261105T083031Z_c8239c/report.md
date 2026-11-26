# Audio Separation Benchmark - 20261105T083031Z_c8239c

Status: completed | started 2026-11-05T08:30:31.652244+00:00 UTC (2026-11-05T15:30:31.652244+07:00 local, SE Asia Standard Time) | duration 1054.7 s | app v0.2.0 | git: n/a

## 1. Executive summary

Objective: compare audio source-separation models on (1) processing speed, (2) computational resource use and (3) separation quality, under identical inputs and measurement boundaries. All numbers are measured on this machine; metrics that could not be measured are shown as n/a with the reason given in the relevant section.

- Models configured/tested: 4/4
- Measured executions: 24 (successful 24, failed 0, skipped 0); warm-up executions (excluded from statistics): 4
- Repetitions per input: 3, warm-up runs per model: 1
- Inputs: AM Contra - Heart Peripheral (20.0 s, 44100 Hz, 2 ch); Al James - Schoolboy Facination (20.0 s, 44100 Hz, 2 ch)

Best by category (independent rankings; no overall winner is defined):

- Fastest (lowest RTF): center_cancel (0.000246)
- Best quality (highest instrumental SI-SDR): htdemucs_ft/residual (14.40)
- Lowest memory (peak RSS): center_cancel (1015.48)
- Best quality-to-speed trade-off: Pareto set ['htdemucs_ft/residual', 'htdemucs/residual', 'htdemucs/direct', 'center_cancel']; best dB-per-RTF: htdemucs/direct

## 2. Benchmark environment

*Hardware that EXISTS (detected)*

| Component | Detected | Notes / unavailable |
|---|---|---|
| CPU | GenuineIntel 11th Gen Intel(R) Core(TM) i5-11320H @ 3.20GHz |  |
| CPU architecture / cores | AMD64; 4 physical / 8 logical |  |
| CPU frequency | max 2496 MHz |  |
| GPU(s) detected | Intel(R) Iris(R) Xe Graphics [Intel] (1,024 MB) |  AdapterRAM is a 32-bit WMI field and under-reports GPUs with >4 GiB; may be shared system memory |
| RAM | 16,123 MB total; 2,989 MB available at detection |  |
| Storage (output drive) | SSD NVMe KBG40ZNS512G NVMe KIOXIA 512GB |  |
| OS | Windows-11-10.0.22621-SP0 (10.0.22621) |  |

| Software | Version / value | Notes |
|---|---|---|
| Python | 3.12.8 | CPython |
| PyTorch | 2.14.1+cpu |  |
| CUDA | n/a | cuda: PyTorch build has no CUDA support (CPU-only wheel) |
| ONNX Runtime | 1.30.0 |  |
| NumPy | 2.3.5 |  |
| Audio/support libs | scipy 1.18.1, soundfile 0.14.0, demucs 4.1.0, psutil 7.2.2, matplotlib 3.10.8, libsndfile 1.2.2 |  |
| Inference backend | PyTorch eager (no torch.compile / ONNX / TensorRT) |  |

*Hardware actually used for inference*

| Model | Device ACTUALLY used | Threads | Precision | Detected-but-unused |
|---|---|---|---|---|
| center_cancel | cpu | n/a | n/a |  |
| htdemucs/direct | cpu | 4 | FP32 |  |
| htdemucs_ft/residual | cpu | 4 | FP32 |  |
| htdemucs/residual | cpu | 4 | FP32 |  |

*Resource monitoring capabilities (sampling interval 0.25 s; mean actual 0.270 s; sampler thread CPU fraction of one core 0.0152)*

| Sensor | Supported | Reason if not |
|---|---|---|
| cpu_utilization | True |  |
| per_core_utilization | True |  |
| cpu_time | True |  |
| cpu_frequency | True |  |
| ram | True |  |
| gpu | False | nvidia-smi not found (no NVIDIA GPU/driver) |
| cpu_temperature | False | no OS-exposed CPU temperature sensor (psutil.sensors_temperatures unsupported on this OS/hardware) |
| system_temperature | False | no OS-exposed CPU temperature sensor (psutil.sensors_temperatures unsupported on this OS/hardware) |
| power_consumption | False | no portable power counter (RAPL / vendor SDK not accessed) |
| thermal_throttling | False | no throttle flag exposed; only CPU frequency samples (cpu_freq_mhz) are recorded as an indirect indicator |

## 3. Input audio

| Input | File | Format | Size (B) | Duration (s) | Rate (Hz) | Ch | Bit depth | Peak | RMS (dBFS) | Clipping | SHA-256 | Raw tensor |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AM Contra - Heart Peripheral | mixture.wav | WAV | 3,528,044 | 20.00 | 44100 | 2 | 16 (PCM_16) | 0.673 | -19.0 | 0.00000% / run-clipping=False | 1c9c7b6519fbdf14... | [2, 882000] float32 stereo 7,056,000 B |
| Al James - Schoolboy Facination | mixture.wav | WAV | 3,528,044 | 20.00 | 44100 | 2 | 16 (PCM_16) | 0.797 | -19.1 | 0.00000% / run-clipping=False | 39de86abad6b17e3... | [2, 882000] float32 stereo 7,056,000 B |

Reference alignment: AM Contra - Heart Peripheral: ["bass", "drums", "instrumental", "mixture", "other", "vocals"]; Al James - Schoolboy Facination: ["bass", "drums", "instrumental", "mixture", "other", "vocals"]

*Preprocessing configuration per model (first successful run)*

| Model | Preprocessing sub-stages (s, measured) | Not applicable / not separable (reason) |
|---|---|---|
| htdemucs/direct | channel_conversion=0.0000, normalization=0.0195 | resampling: not needed: input already 44100 Hz; padding: performed inside demucs.apply_model; not separable without modifying inference; chunk_preparation: segmenting is performed inside demucs.apply_model; see inference.non_forward_overhead |
| htdemucs/residual | channel_conversion=0.0000, normalization=0.0127 | resampling: not needed: input already 44100 Hz; padding: performed inside demucs.apply_model; not separable without modifying inference; chunk_preparation: segmenting is performed inside demucs.apply_model; see inference.non_forward_overhead |
| htdemucs_ft/residual | channel_conversion=0.0000, normalization=0.0079 | resampling: not needed: input already 44100 Hz; padding: performed inside demucs.apply_model; not separable without modifying inference; chunk_preparation: segmenting is performed inside demucs.apply_model; see inference.non_forward_overhead |
| center_cancel | channel_conversion=0.0000, chunk_preparation=0.0000 | resampling: not needed: operates at the file's own sample rate; normalization: none applied; padding: none applied |

## 4. Model configurations

| Model | Field | Value | Unavailable reason |
|---|---|---|---|
| center_cancel | model_name | center_cancel |  |
| center_cancel | architecture | mid/side centre-channel cancellation (signal processing) |  |
| center_cancel | model_family | classical DSP |  |
| center_cancel | model_variant | L-R |  |
| center_cancel | checkpoint_id | n/a | no checkpoint: signal-processing baseline |
| center_cancel | checkpoint_sha256 | n/a | no checkpoint |
| center_cancel | parameters | 0 |  |
| center_cancel | trainable_parameters | 0 |  |
| center_cancel | model_file_size_bytes | n/a | no model file |
| center_cancel | precision | FP32 |  |
| center_cancel | execution_device | cpu |  |
| center_cancel | batch_size | 1 |  |
| center_cancel | segment_size_s | 10.00 |  |
| center_cancel | chunk_size_s | 10.00 |  |
| center_cancel | overlap | 0.00 |  |
| center_cancel | shifts | 0 |  |
| center_cancel | inference_passes | 1 |  |
| center_cancel | output_stems | ["instrumental", "vocals"] |  |
| center_cancel | output_channels | 2 |  |
| center_cancel | model_specific | {"chunk_s": 10.0} |  |
| htdemucs/direct | model_name | htdemucs |  |
| htdemucs/direct | architecture | HTDemucs |  |
| htdemucs/direct | model_family | Demucs (Meta AI) |  |
| htdemucs/direct | model_variant | single model |  |
| htdemucs/direct | checkpoint_id | ["955717e8.safetensors"] |  |
| htdemucs/direct | parameters | 41,984,456 |  |
| htdemucs/direct | trainable_parameters | 41,984,456 |  |
| htdemucs/direct | precision | FP32 |  |
| htdemucs/direct | execution_device | cpu |  |
| htdemucs/direct | batch_size | 1 |  |
| htdemucs/direct | segment_size_s | 7.80 |  |
| htdemucs/direct | chunk_size_s | n/a | Demucs uses 'segment' (reported as segment_size_s); there is no separate chunk size |
| htdemucs/direct | overlap | 0.25 |  |
| htdemucs/direct | shifts | 0 |  |
| htdemucs/direct | inference_passes | 1 |  |
| htdemucs/direct | output_stems | ["drums", "bass", "other", "vocals", "instrumental"] |  |
| htdemucs/direct | output_channels | 2 |  |
| htdemucs/direct | model_specific | {"method": "direct", "native_sample_rate": 44100, "split": true, "sources": ["drums", "bass", "other", "vocals"]} |  |
| htdemucs/direct | model_file_size_bytes | 84,025,440 |  |
| htdemucs/direct | checkpoint_sha256 | {"955717e8.safetensors": "d9fa14133cfcc034a6758923bb3a8ca9f8dfd0b582134643bbf83f72c17576dd"} |  |
| htdemucs_ft/residual | model_name | htdemucs_ft |  |
| htdemucs_ft/residual | architecture | HTDemucs |  |
| htdemucs_ft/residual | model_family | Demucs (Meta AI) |  |
| htdemucs_ft/residual | model_variant | bag of 4 models |  |
| htdemucs_ft/residual | checkpoint_id | ["04573f0d.safetensors", "92cfc3b6.safetensors", "d12395a8.safetensors", "f7e0c4bc.safetensors"] |  |
| htdemucs_ft/residual | parameters | 167,937,824 |  |
| htdemucs_ft/residual | trainable_parameters | 167,937,824 |  |
| htdemucs_ft/residual | precision | FP32 |  |
| htdemucs_ft/residual | execution_device | cpu |  |
| htdemucs_ft/residual | batch_size | 1 |  |
| htdemucs_ft/residual | segment_size_s | 7.80 |  |
| htdemucs_ft/residual | chunk_size_s | n/a | Demucs uses 'segment' (reported as segment_size_s); there is no separate chunk size |
| htdemucs_ft/residual | overlap | 0.25 |  |
| htdemucs_ft/residual | shifts | 0 |  |
| htdemucs_ft/residual | inference_passes | 4 |  |
| htdemucs_ft/residual | output_stems | ["drums", "bass", "other", "vocals", "instrumental"] |  |
| htdemucs_ft/residual | output_channels | 2 |  |
| htdemucs_ft/residual | model_specific | {"method": "residual", "native_sample_rate": 44100, "split": true, "sources": ["drums", "bass", "other", "vocals"]} |  |
| htdemucs_ft/residual | model_file_size_bytes | 336,101,760 |  |
| htdemucs_ft/residual | checkpoint_sha256 | {"04573f0d.safetensors": "68854b0d7c2b3274723b5761f6fd9f5aec5f1bcd3f0de7c1669546fdb7871b7c", "92cfc3b6.safetensors": "a241863551f30d01c42bd7b97da40839922ead3acb0f1fcab25682f55b4eeb59", "d12395a8.safetensors": "5b01a97567ae9a3178a6236fb520251045c03eb8834bc8c24a4eec11d6c8fb56", "f7e0c4bc.safetensors": "2c85ab3c62dd6edd8e0b965e38b16fd1cdde357cc25de6b6bc9ce7c83f60925f"} |  |
| htdemucs/residual | model_name | htdemucs |  |
| htdemucs/residual | architecture | HTDemucs |  |
| htdemucs/residual | model_family | Demucs (Meta AI) |  |
| htdemucs/residual | model_variant | single model |  |
| htdemucs/residual | checkpoint_id | ["955717e8.safetensors"] |  |
| htdemucs/residual | parameters | 41,984,456 |  |
| htdemucs/residual | trainable_parameters | 41,984,456 |  |
| htdemucs/residual | precision | FP32 |  |
| htdemucs/residual | execution_device | cpu |  |
| htdemucs/residual | batch_size | 1 |  |
| htdemucs/residual | segment_size_s | 7.80 |  |
| htdemucs/residual | chunk_size_s | n/a | Demucs uses 'segment' (reported as segment_size_s); there is no separate chunk size |
| htdemucs/residual | overlap | 0.25 |  |
| htdemucs/residual | shifts | 0 |  |
| htdemucs/residual | inference_passes | 1 |  |
| htdemucs/residual | output_stems | ["drums", "bass", "other", "vocals", "instrumental"] |  |
| htdemucs/residual | output_channels | 2 |  |
| htdemucs/residual | model_specific | {"method": "residual", "native_sample_rate": 44100, "split": true, "sources": ["drums", "bass", "other", "vocals"]} |  |
| htdemucs/residual | model_file_size_bytes | 84,025,440 |  |
| htdemucs/residual | checkpoint_sha256 | {"955717e8.safetensors": "d9fa14133cfcc034a6758923bb3a8ca9f8dfd0b582134643bbf83f72c17576dd"} |  |

*Initialization (measured, once per model)*

| Model | Load time (s) | Warm-up (s) | Checkpoint load memory overhead (MB) |
|---|---|---|---|
| center_cancel | 3.2e-06 | n/a | 0.0 |
| htdemucs/direct | 1.895 | 5.754 | 180.3 |
| htdemucs_ft/residual | 4.680 | 22.760 | 497.7 |
| htdemucs/residual | 1.536 | 6.401 | 36.9 |

## 5. Performance results

*Stage-level timing, mean over measured runs on common inputs*

| Model | Load (s) | Preprocess (s) | Inference (s) | Post-process (s) | Pipeline excl. load (s) | Pipeline incl. load (s) | RTF | Throughput (x RT) | E2E RTF excl/incl load | Inference s per audio min |
|---|---|---|---|---|---|---|---|---|---|---|
| htdemucs/direct | 1.895 | 0.011 | 21.716 | 0.245 | 21.972 | 23.867 | 1.086 | 0.94 | 1.099 / 1.193 | 65.15 |
| htdemucs/residual | 1.536 | 0.015 | 22.337 | 0.194 | 22.547 | 24.082 | 1.117 | 0.90 | 1.127 / 1.204 | 67.01 |
| htdemucs_ft/residual | 4.680 | 0.009 | 86.990 | 0.218 | 87.217 | 91.897 | 4.349 | 0.23 | 4.361 / 4.595 | 260.97 |
| center_cancel | 3.2e-06 | 4.46e-05 | 0.005 | 0.224 | 0.229 | 0.229 | 0.000246 | 4162.59 | 0.011 / 0.011 | 0.01 |

*Chunk statistics (chunk = one forward() call; each cell is the mean over runs of that per-run statistic)*

| Model | Chunks (forward calls) | Chunk mean (s) | Chunk median (s) | Chunk min (s) | Chunk max (s) | Non-forward overhead (s, ESTIMATED) |
|---|---|---|---|---|---|---|
| htdemucs/direct | 4.0 | 5.3898 | 5.1674 | 4.8356 | 6.3886 | 0.1574 |
| htdemucs/residual | 4.0 | 5.5540 | 5.4620 | 5.1404 | 6.1516 | 0.1211 |
| htdemucs_ft/residual | 16.0 | 5.4070 | 5.3763 | 4.5285 | 6.6486 | 0.4773 |
| center_cancel | 2.0 | 0.0024 | 0.0024 | 0.0022 | 0.0026 | 0.0001 |

*Sub-stage timings (repetition 1)*

| Model | Input | Stage | Sub-stage | Seconds | Kind / reason |
|---|---|---|---|---|---|
| htdemucs/direct | AM Contra - Heart Peripheral | preprocessing | channel_conversion | 0.0000 | measured |
| htdemucs/direct | AM Contra - Heart Peripheral | preprocessing | normalization | 0.0195 | measured |
| htdemucs/direct | AM Contra - Heart Peripheral | preprocessing | resampling | n/a | not needed: input already 44100 Hz |
| htdemucs/direct | AM Contra - Heart Peripheral | preprocessing | padding | n/a | performed inside demucs.apply_model; not separable without modifying inference |
| htdemucs/direct | AM Contra - Heart Peripheral | preprocessing | chunk_preparation | n/a | segmenting is performed inside demucs.apply_model; see inference.non_forward_overhead |
| htdemucs/direct | AM Contra - Heart Peripheral | postprocessing | output_normalization | 0.0387 | measured |
| htdemucs/direct | AM Contra - Heart Peripheral | postprocessing | stem_reconstruction | 0.0315 | measured |
| htdemucs/direct | AM Contra - Heart Peripheral | postprocessing | resample_to_input_rate_and_fit_length | 0.0100 | measured |
| htdemucs/direct | AM Contra - Heart Peripheral | postprocessing | audio_encoding | 0.3735 | measured |
| htdemucs/direct | AM Contra - Heart Peripheral | postprocessing | chunk_reconstruction | n/a | performed inside demucs.apply_model; included in inference.non_forward_overhead |
| htdemucs/direct | AM Contra - Heart Peripheral | postprocessing | overlap_add | n/a | performed inside demucs.apply_model; included in inference.non_forward_overhead |
| htdemucs/direct | AM Contra - Heart Peripheral | inference | non_forward_overhead | 0.3827 | estimated (inference - sum of forward times) |
| htdemucs/direct | Al James - Schoolboy Facination | preprocessing | channel_conversion | 0.0000 | measured |
| htdemucs/direct | Al James - Schoolboy Facination | preprocessing | normalization | 0.0078 | measured |
| htdemucs/direct | Al James - Schoolboy Facination | preprocessing | resampling | n/a | not needed: input already 44100 Hz |
| htdemucs/direct | Al James - Schoolboy Facination | preprocessing | padding | n/a | performed inside demucs.apply_model; not separable without modifying inference |
| htdemucs/direct | Al James - Schoolboy Facination | preprocessing | chunk_preparation | n/a | segmenting is performed inside demucs.apply_model; see inference.non_forward_overhead |
| htdemucs/direct | Al James - Schoolboy Facination | postprocessing | output_normalization | 0.0085 | measured |
| htdemucs/direct | Al James - Schoolboy Facination | postprocessing | stem_reconstruction | 0.0129 | measured |
| htdemucs/direct | Al James - Schoolboy Facination | postprocessing | resample_to_input_rate_and_fit_length | 0.0097 | measured |
| htdemucs/direct | Al James - Schoolboy Facination | postprocessing | audio_encoding | 0.1297 | measured |
| htdemucs/direct | Al James - Schoolboy Facination | postprocessing | chunk_reconstruction | n/a | performed inside demucs.apply_model; included in inference.non_forward_overhead |
| htdemucs/direct | Al James - Schoolboy Facination | postprocessing | overlap_add | n/a | performed inside demucs.apply_model; included in inference.non_forward_overhead |
| htdemucs/direct | Al James - Schoolboy Facination | inference | non_forward_overhead | 0.0819 | estimated (inference - sum of forward times) |
| htdemucs/residual | AM Contra - Heart Peripheral | preprocessing | channel_conversion | 0.0000 | measured |
| htdemucs/residual | AM Contra - Heart Peripheral | preprocessing | normalization | 0.0127 | measured |
| htdemucs/residual | AM Contra - Heart Peripheral | preprocessing | resampling | n/a | not needed: input already 44100 Hz |
| htdemucs/residual | AM Contra - Heart Peripheral | preprocessing | padding | n/a | performed inside demucs.apply_model; not separable without modifying inference |
| htdemucs/residual | AM Contra - Heart Peripheral | preprocessing | chunk_preparation | n/a | segmenting is performed inside demucs.apply_model; see inference.non_forward_overhead |
| htdemucs/residual | AM Contra - Heart Peripheral | postprocessing | output_normalization | 0.0169 | measured |
| htdemucs/residual | AM Contra - Heart Peripheral | postprocessing | stem_reconstruction | 0.0127 | measured |
| htdemucs/residual | AM Contra - Heart Peripheral | postprocessing | resample_to_input_rate_and_fit_length | 0.0110 | measured |
| htdemucs/residual | AM Contra - Heart Peripheral | postprocessing | audio_encoding | 0.1580 | measured |
| htdemucs/residual | AM Contra - Heart Peripheral | postprocessing | chunk_reconstruction | n/a | performed inside demucs.apply_model; included in inference.non_forward_overhead |
| htdemucs/residual | AM Contra - Heart Peripheral | postprocessing | overlap_add | n/a | performed inside demucs.apply_model; included in inference.non_forward_overhead |
| htdemucs/residual | AM Contra - Heart Peripheral | inference | non_forward_overhead | 0.1158 | estimated (inference - sum of forward times) |
| htdemucs/residual | Al James - Schoolboy Facination | preprocessing | channel_conversion | 0.0000 | measured |
| htdemucs/residual | Al James - Schoolboy Facination | preprocessing | normalization | 0.0121 | measured |
| htdemucs/residual | Al James - Schoolboy Facination | preprocessing | resampling | n/a | not needed: input already 44100 Hz |
| htdemucs/residual | Al James - Schoolboy Facination | preprocessing | padding | n/a | performed inside demucs.apply_model; not separable without modifying inference |
| htdemucs/residual | Al James - Schoolboy Facination | preprocessing | chunk_preparation | n/a | segmenting is performed inside demucs.apply_model; see inference.non_forward_overhead |
| htdemucs/residual | Al James - Schoolboy Facination | postprocessing | output_normalization | 0.0094 | measured |
| htdemucs/residual | Al James - Schoolboy Facination | postprocessing | stem_reconstruction | 0.0123 | measured |
| htdemucs/residual | Al James - Schoolboy Facination | postprocessing | resample_to_input_rate_and_fit_length | 0.0092 | measured |
| htdemucs/residual | Al James - Schoolboy Facination | postprocessing | audio_encoding | 0.1593 | measured |
| htdemucs/residual | Al James - Schoolboy Facination | postprocessing | chunk_reconstruction | n/a | performed inside demucs.apply_model; included in inference.non_forward_overhead |
| htdemucs/residual | Al James - Schoolboy Facination | postprocessing | overlap_add | n/a | performed inside demucs.apply_model; included in inference.non_forward_overhead |
| htdemucs/residual | Al James - Schoolboy Facination | inference | non_forward_overhead | 0.1176 | estimated (inference - sum of forward times) |
| htdemucs_ft/residual | AM Contra - Heart Peripheral | preprocessing | channel_conversion | 0.0000 | measured |
| htdemucs_ft/residual | AM Contra - Heart Peripheral | preprocessing | normalization | 0.0079 | measured |
| htdemucs_ft/residual | AM Contra - Heart Peripheral | preprocessing | resampling | n/a | not needed: input already 44100 Hz |
| htdemucs_ft/residual | AM Contra - Heart Peripheral | preprocessing | padding | n/a | performed inside demucs.apply_model; not separable without modifying inference |
| htdemucs_ft/residual | AM Contra - Heart Peripheral | preprocessing | chunk_preparation | n/a | segmenting is performed inside demucs.apply_model; see inference.non_forward_overhead |
| htdemucs_ft/residual | AM Contra - Heart Peripheral | postprocessing | output_normalization | 0.0547 | measured |
| htdemucs_ft/residual | AM Contra - Heart Peripheral | postprocessing | stem_reconstruction | 0.0079 | measured |
| htdemucs_ft/residual | AM Contra - Heart Peripheral | postprocessing | resample_to_input_rate_and_fit_length | 0.0093 | measured |
| htdemucs_ft/residual | AM Contra - Heart Peripheral | postprocessing | audio_encoding | 0.2046 | measured |
| htdemucs_ft/residual | AM Contra - Heart Peripheral | postprocessing | chunk_reconstruction | n/a | performed inside demucs.apply_model; included in inference.non_forward_overhead |
| htdemucs_ft/residual | AM Contra - Heart Peripheral | postprocessing | overlap_add | n/a | performed inside demucs.apply_model; included in inference.non_forward_overhead |
| htdemucs_ft/residual | AM Contra - Heart Peripheral | inference | non_forward_overhead | 0.4324 | estimated (inference - sum of forward times) |
| htdemucs_ft/residual | Al James - Schoolboy Facination | preprocessing | channel_conversion | 0.0000 | measured |
| htdemucs_ft/residual | Al James - Schoolboy Facination | preprocessing | normalization | 0.0084 | measured |
| htdemucs_ft/residual | Al James - Schoolboy Facination | preprocessing | resampling | n/a | not needed: input already 44100 Hz |
| htdemucs_ft/residual | Al James - Schoolboy Facination | preprocessing | padding | n/a | performed inside demucs.apply_model; not separable without modifying inference |
| htdemucs_ft/residual | Al James - Schoolboy Facination | preprocessing | chunk_preparation | n/a | segmenting is performed inside demucs.apply_model; see inference.non_forward_overhead |
| htdemucs_ft/residual | Al James - Schoolboy Facination | postprocessing | output_normalization | 0.0209 | measured |
| htdemucs_ft/residual | Al James - Schoolboy Facination | postprocessing | stem_reconstruction | 0.0086 | measured |
| htdemucs_ft/residual | Al James - Schoolboy Facination | postprocessing | resample_to_input_rate_and_fit_length | 0.0095 | measured |
| htdemucs_ft/residual | Al James - Schoolboy Facination | postprocessing | audio_encoding | 0.1274 | measured |
| htdemucs_ft/residual | Al James - Schoolboy Facination | postprocessing | chunk_reconstruction | n/a | performed inside demucs.apply_model; included in inference.non_forward_overhead |
| htdemucs_ft/residual | Al James - Schoolboy Facination | postprocessing | overlap_add | n/a | performed inside demucs.apply_model; included in inference.non_forward_overhead |
| htdemucs_ft/residual | Al James - Schoolboy Facination | inference | non_forward_overhead | 0.4839 | estimated (inference - sum of forward times) |
| center_cancel | AM Contra - Heart Peripheral | preprocessing | channel_conversion | 0.0000 | measured |
| center_cancel | AM Contra - Heart Peripheral | preprocessing | chunk_preparation | 0.0000 | measured |
| center_cancel | AM Contra - Heart Peripheral | preprocessing | resampling | n/a | not needed: operates at the file's own sample rate |
| center_cancel | AM Contra - Heart Peripheral | preprocessing | normalization | n/a | none applied |
| center_cancel | AM Contra - Heart Peripheral | preprocessing | padding | n/a | none applied |
| center_cancel | AM Contra - Heart Peripheral | postprocessing | chunk_reconstruction | 0.0039 | measured |
| center_cancel | AM Contra - Heart Peripheral | postprocessing | audio_encoding | 0.0491 | measured |
| center_cancel | AM Contra - Heart Peripheral | postprocessing | overlap_add | n/a | chunks do not overlap |
| center_cancel | AM Contra - Heart Peripheral | postprocessing | output_normalization | n/a | none applied |
| center_cancel | AM Contra - Heart Peripheral | inference | non_forward_overhead | 0.0001 | estimated (inference - sum of forward times) |
| center_cancel | Al James - Schoolboy Facination | preprocessing | channel_conversion | 0.0000 | measured |
| center_cancel | Al James - Schoolboy Facination | preprocessing | chunk_preparation | 0.0000 | measured |
| center_cancel | Al James - Schoolboy Facination | preprocessing | resampling | n/a | not needed: operates at the file's own sample rate |
| center_cancel | Al James - Schoolboy Facination | preprocessing | normalization | n/a | none applied |
| center_cancel | Al James - Schoolboy Facination | preprocessing | padding | n/a | none applied |
| center_cancel | Al James - Schoolboy Facination | postprocessing | chunk_reconstruction | 0.0033 | measured |
| center_cancel | Al James - Schoolboy Facination | postprocessing | audio_encoding | 1.0484 | measured |
| center_cancel | Al James - Schoolboy Facination | postprocessing | overlap_add | n/a | chunks do not overlap |
| center_cancel | Al James - Schoolboy Facination | postprocessing | output_normalization | n/a | none applied |
| center_cancel | Al James - Schoolboy Facination | inference | non_forward_overhead | 0.0001 | estimated (inference - sum of forward times) |

*Statistics (n/a for P90 when n<10, P95 when n<20, std when n<2). Pooled over common inputs.*

| Model | Metric | n | Mean | Median | Std | Min | Max | P90 | P95 |
|---|---|---|---|---|---|---|---|---|---|
| htdemucs/direct | inference_s | 6 | 21.7165 | 21.2786 | 2.8990 | 17.2329 | 26.0182 | n/a | n/a |
| htdemucs/direct | rtf | 6 | 1.0858 | 1.0639 | 0.1449 | 0.8616 | 1.3009 | n/a | n/a |
| htdemucs/direct | pipeline_excl_load_s | 6 | 21.9724 | 21.5009 | 2.9520 | 17.4029 | 26.2598 | n/a | n/a |
| htdemucs/residual | inference_s | 6 | 22.3371 | 22.5709 | 0.8475 | 20.6879 | 23.0139 | n/a | n/a |
| htdemucs/residual | rtf | 6 | 1.1169 | 1.1285 | 0.0424 | 1.0344 | 1.1507 | n/a | n/a |
| htdemucs/residual | pipeline_excl_load_s | 6 | 22.5465 | 22.7719 | 0.8692 | 20.8616 | 23.2867 | n/a | n/a |
| htdemucs_ft/residual | inference_s | 6 | 86.9896 | 87.7843 | 3.0747 | 82.4313 | 90.3407 | n/a | n/a |
| htdemucs_ft/residual | rtf | 6 | 4.3495 | 4.3892 | 0.1537 | 4.1216 | 4.5170 | n/a | n/a |
| htdemucs_ft/residual | pipeline_excl_load_s | 6 | 87.2168 | 88.0081 | 3.0651 | 82.7176 | 90.5172 | n/a | n/a |
| center_cancel | inference_s | 6 | 0.0049 | 0.0047 | 0.0008 | 0.0037 | 0.0061 | n/a | n/a |
| center_cancel | rtf | 6 | 0.0002 | 0.0002 | 4.2e-05 | 0.0002 | 0.0003 | n/a | n/a |
| center_cancel | pipeline_excl_load_s | 6 | 0.2291 | 0.0637 | 0.4077 | 0.0564 | 1.0611 | n/a | n/a |

![Inference time comparison](visualizations/01_inference_time.png)

![End-to-end execution time](visualizations/02_end_to_end_time.png)

![RTF comparison](visualizations/03_rtf.png)

## 6. Resource utilization

*Inference-window resource use (mean over runs). n/a = unsupported or window shorter than the sampling interval*

| Model | Sys CPU avg (%) | Sys CPU peak (%) | Process CPU avg (% of 1 core) | Process CPU avg (% of all CPUs) | CPU time (s) | RAM initial->avg->peak (MB, RSS) | RAM increase (MB) | Footprint (MB) | GPU util avg (%) | OOM events |
|---|---|---|---|---|---|---|---|---|---|---|
| htdemucs/direct | 41.7 | 88.1 | 167 | 20.9 | 36.30 | 624 / 926 / 1192 | 568 | 821 | n/a | 0 |
| htdemucs/residual | 32.6 | 83.4 | 134 | 16.8 | 30.16 | 618 / 942 / 1202 | 583 | 618 | n/a | 0 |
| htdemucs_ft/residual | 32.6 | 95.2 | 135 | 16.8 | 116.95 | 1100 / 1466 / 1769 | 669 | 1173 | n/a | 0 |
| center_cancel | n/a | n/a | 26 | 3.2 | 0.0026 | 1009 / 1012 / 1015 | 7 | 7 | n/a | 0 |

System CPU % = mean over all logical CPUs from periodic samples. Process CPU % comes from the process's exact CPU-time delta over the window (can exceed 100 % of one core with multi-threading). RAM is process RSS; system-wide RAM is stored per run in resource_summary.json. GPU, temperature, power and throttling: see Section 2 for what this machine can measure; unsupported sensors are never reported as 0.

![CPU utilization over time](visualizations/04_cpu_over_time.png)

![RAM utilization over time](visualizations/05_ram_over_time.png)

Chart '06_gpu_over_time' not generated: no 'gpu_util_pct' samples (unsupported sensor, or runs shorter than the sampling interval)

![Peak memory comparison](visualizations/07_peak_memory.png)

## 7. Separation quality

*Mode A - reference-based (dB, higher is better). Implementation: see metric definitions below*

| Model | Inst SDR | Inst SI-SDR | Inst SI-SDR impr. | Inst SIR | Inst SAR | Vocal SDR | Vocal SI-SDR | Vocal SIR | Vocal SAR | Overall SDR (mean of vocals+inst) | Overall SDR impr. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| htdemucs/direct | 14.04 | 13.85 | 10.34 | 24.42 | 14.27 | 10.65 | 10.25 | 24.31 | 10.51 | 12.35 | 12.35 |
| htdemucs/residual | 14.17 | 13.98 | 10.47 | 24.41 | 14.42 | 10.65 | 10.25 | 24.31 | 10.51 | 12.41 | 12.41 |
| htdemucs_ft/residual | 14.57 | 14.40 | 10.90 | 25.18 | 14.80 | 11.06 | 10.69 | 25.20 | 10.92 | 12.82 | 12.82 |
| center_cancel | -0.86 | -31.82 | -35.33 | -7.76 | -21.17 | -4.38 | -4.36 | -3.68 | 9.36 | -2.62 | -2.62 |

Metric implementation: SDR = 10log10(||ref||^2/||ref-est||^2); SI-SDR uses the optimal scalar a=<est,ref>/||ref||^2; SIR/SAR use a scalar-gain least-squares projection of the estimate onto [target, other source] (BSS-Eval-style WITHOUT time-invariant distortion filters, so values differ numerically from museval/mir_eval). Channels are concatenated: one value per track. Improvement = metric(estimate) - metric(mixture as estimate). Overall = mean over vocals and instrumental. Audio is verified aligned (rate, length) before evaluation; the exported WAV files are what is scored.

*Mode B - reference-free PROXIES. These are NOT equivalent to SDR/SI-SDR and must not be ranked against them.*

| Model | Vocal-leakage proxy (spectral corr., lower=better) | Instrumental<->mixture corr. | Vocal stem level vs mixture | Vocal-band (200-4k) retention (dB) | High-band (8-20k) retention (dB) | Noise floor (dBFS) | Loudness variation std (dB) | Mixture reconstruction err (dB) |
|---|---|---|---|---|---|---|---|---|
| htdemucs/direct | 0.086 | 0.847 | 0.531 | -5.773 | -1.366 | -31.869 | 0.678 | -28.945 |
| htdemucs/residual | 0.087 | 0.848 | 0.531 | -5.636 | -1.232 | -31.747 | 0.699 | -119.625 |
| htdemucs_ft/residual | 0.090 | 0.846 | 0.533 | -5.574 | -1.239 | -31.770 | 0.690 | -119.626 |
| center_cancel | 0.709 | -0.043 | 1.073 | -7.232 | -4.493 | -34.764 | 1.142 | -143.423 |

Subjective listening: no human ratings loaded. A rubric and a ratings template (listening files listed) are in metrics/human_eval_template.json; pass it back via --human-eval.

Instrumental focus: vocal leakage suppression = inst SIR / vocal-band proxy; instrumental detail = inst SDR/SI-SDR + high-band retention; artifacts = inst SAR; overall listening quality requires human rating.

![SDR / SI-SDR comparison](visualizations/08_sdr_si_sdr.png)

![Quality vs inference time](visualizations/09_quality_vs_time.png)

![Quality vs memory consumption](visualizations/10_quality_vs_memory.png)

## 8. Output validation

*Per-execution validation (file exists/readable, WAV, rate, channels, duration, stem count, NaN/Inf, peak, clipping, checksum in validation.json)*

| Model | Kind | Input | Rep | Stems | Valid | Errors | Warnings |
|---|---|---|---|---|---|---|---|
| htdemucs/direct | warmup | AM Contra - Heart Peripheral | 1 | 5 | True | 0 | 0 |
| htdemucs/direct | measured | AM Contra - Heart Peripheral | 1 | 5 | True | 0 | 0 |
| htdemucs/direct | measured | AM Contra - Heart Peripheral | 2 | 5 | True | 0 | 0 |
| htdemucs/direct | measured | AM Contra - Heart Peripheral | 3 | 5 | True | 0 | 0 |
| htdemucs/direct | measured | Al James - Schoolboy Facination | 1 | 5 | True | 0 | 0 |
| htdemucs/direct | measured | Al James - Schoolboy Facination | 2 | 5 | True | 0 | 0 |
| htdemucs/direct | measured | Al James - Schoolboy Facination | 3 | 5 | True | 0 | 0 |
| htdemucs/residual | warmup | AM Contra - Heart Peripheral | 1 | 5 | True | 0 | 0 |
| htdemucs/residual | measured | AM Contra - Heart Peripheral | 1 | 5 | True | 0 | 0 |
| htdemucs/residual | measured | AM Contra - Heart Peripheral | 2 | 5 | True | 0 | 0 |
| htdemucs/residual | measured | AM Contra - Heart Peripheral | 3 | 5 | True | 0 | 0 |
| htdemucs/residual | measured | Al James - Schoolboy Facination | 1 | 5 | True | 0 | 0 |
| htdemucs/residual | measured | Al James - Schoolboy Facination | 2 | 5 | True | 0 | 0 |
| htdemucs/residual | measured | Al James - Schoolboy Facination | 3 | 5 | True | 0 | 0 |
| htdemucs_ft/residual | warmup | AM Contra - Heart Peripheral | 1 | 5 | True | 0 | 0 |
| htdemucs_ft/residual | measured | AM Contra - Heart Peripheral | 1 | 5 | True | 0 | 0 |
| htdemucs_ft/residual | measured | AM Contra - Heart Peripheral | 2 | 5 | True | 0 | 0 |
| htdemucs_ft/residual | measured | AM Contra - Heart Peripheral | 3 | 5 | True | 0 | 0 |
| htdemucs_ft/residual | measured | Al James - Schoolboy Facination | 1 | 5 | True | 0 | 0 |
| htdemucs_ft/residual | measured | Al James - Schoolboy Facination | 2 | 5 | True | 0 | 0 |
| htdemucs_ft/residual | measured | Al James - Schoolboy Facination | 3 | 5 | True | 0 | 0 |
| center_cancel | warmup | AM Contra - Heart Peripheral | 1 | 2 | True | 0 | 0 |
| center_cancel | measured | AM Contra - Heart Peripheral | 1 | 2 | True | 0 | 0 |
| center_cancel | measured | AM Contra - Heart Peripheral | 2 | 2 | True | 0 | 0 |
| center_cancel | measured | AM Contra - Heart Peripheral | 3 | 2 | True | 0 | 0 |
| center_cancel | measured | Al James - Schoolboy Facination | 1 | 2 | True | 0 | 0 |
| center_cancel | measured | Al James - Schoolboy Facination | 2 | 2 | True | 0 | 0 |
| center_cancel | measured | Al James - Schoolboy Facination | 3 | 2 | True | 0 | 0 |

- No validation errors or warnings.

*Failed / skipped executions (reported separately, never silently dropped)*

| Model | Kind | Input | Rep | Status | Stage | Error |
|---|---|---|---|---|---|---|
| - |  |  |  | none |  |  |

## 9. Comparative analysis

Methodology: statistics: mean/median/sample-std/min/max/P90/P95 over measured successful runs on common inputs; P90 needs n>=10, P95 n>=20 | common_inputs: comparable models (>=1 successful run) are compared only on inputs where each of them has a successful measured run; models with no successful run are listed separately | no_overall_winner: no weighted overall score is computed; rankings below are independent per criterion | ranking_fastest: lowest mean RTF (inference_time / audio_duration) | ranking_best_quality: highest mean instrumental SI-SDR (dB) against ground truth; unavailable without references | ranking_lowest_memory: lowest mean peak process RSS during inference (MB). Models run sequentially in one process, so RSS can include allocator residue from earlier models; 'footprint' = peak - RSS before load is also reported | ranking_tradeoff: quality-to-speed: Pareto-optimal set on (instrumental SI-SDR up, RTF down), listed by quality; plus efficiency = instrumental SI-SDR improvement over the mixture (dB) per unit RTF, defined only when the improvement is > 0

*Common inputs: ['AM Contra - Heart Peripheral', 'Al James - Schoolboy Facination']; not comparable (no successful run): []*

| Model | Runs in comparison | Failed | Skipped |
|---|---|---|---|
| htdemucs/direct | 6 | 0 | 0 |
| htdemucs/residual | 6 | 0 | 0 |
| htdemucs_ft/residual | 6 | 0 | 0 |
| center_cancel | 6 | 0 | 0 |

*Independent rankings*

| Ranking | Order (best first) |
|---|---|
| Fastest | center_cancel (0.0002463) > htdemucs/direct (1.086) > htdemucs/residual (1.117) > htdemucs_ft/residual (4.349) |
| Best quality | htdemucs_ft/residual (14.4) > htdemucs/residual (13.98) > htdemucs/direct (13.85) > center_cancel (-31.82) |
| Lowest memory | center_cancel (1015) > htdemucs/direct (1192) > htdemucs/residual (1202) > htdemucs_ft/residual (1769) |
| Quality-to-speed trade-off | Pareto set ['htdemucs_ft/residual', 'htdemucs/residual', 'htdemucs/direct', 'center_cancel']; best dB/RTF: htdemucs/direct |

*Efficiency: instrumental SI-SDR improvement relative to cost (n/a when improvement <= 0 or quality unavailable)*

| Model | SI-SDR improvement (dB) | dB per RTF unit | dB per GB peak RAM | dB per busy core |
|---|---|---|---|---|
| htdemucs/direct | 10.342 | 9.524 | 8.886 | 6.184 |
| htdemucs/residual | 10.474 | 9.378 | 8.927 | 7.789 |
| htdemucs_ft/residual | 10.896 | 2.505 | 6.306 | 8.095 |
| center_cancel | -35.330 | n/a | n/a | n/a |

## 10. Conclusion

Recommended model: htdemucs_ft/residual. Rule: eligible = positive instrumental SI-SDR improvement; among eligible Pareto-optimal models (none reaches RTF <= 1.0, so speed could not be a criterion on this hardware), the highest instrumental SI-SDR. Eligible Pareto set: ['htdemucs_ft/residual', 'htdemucs/residual', 'htdemucs/direct']; its mean RTF = 4.35.

Hardware limitations: inference ran on ['cpu']; no CUDA-capable GPU was used, so GPU speed/utilization/VRAM are not measured. Unsupported sensors (temperature, power, throttling) are listed in Section 2. Models run sequentially in one process, so RSS-based memory can include allocator residue from earlier models.

- htdemucs/direct: average process CPU is 21% of all logical CPUs with 4 compute threads: testing other torch_threads values may help (verify output is unchanged).
- htdemucs/residual: average process CPU is 17% of all logical CPUs with 4 compute threads: testing other torch_threads values may help (verify output is unchanged).
- htdemucs_ft/residual: average process CPU is 17% of all logical CPUs with 4 compute threads: testing other torch_threads values may help (verify output is unchanged).
- Test GPU/FP16 execution where hardware allows; compare shifts/overlap settings (quality vs time); evaluate on more tracks to tighten the statistics.

Limitations: sample size and input diversity bound every conclusion; only the listed inputs were used. See metrics/*.json for raw data.
