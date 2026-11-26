# Benchmark results

Dataset: SYNTHETIC fixture (plumbing smoke test only, not representative of real music)

Hardware: `{"platform": "Windows-11-10.0.22621-SP0", "cpu_count": 8, "ram_gb": 15.7, "cuda": false, "gpu": null, "torch": "2.14.1+cpu"}`

| model | method | n | inst SI-SDR | dSI-SDR | SIR | SAR | leak red. (dB) | vocal gain left | LSD | Q | RTF | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| htdemucs | direct | 2 | 7.23 | -0.11 | 7.4 | 22.4 | 0.0 | 0.995 | 11.61 | 0.401 | 1.22 | REJECTED: no positive instrumental SI-SDR improvement; vocal leakage reduced < 3.0 dB |
| htdemucs | residual | 2 | 7.30 | -0.04 | 7.3 | 30.2 | -0.0 | 1.000 | 9.62 | 0.454 | 1.22 | REJECTED: no positive instrumental SI-SDR improvement; vocal leakage reduced < 3.0 dB |

Note: these numbers do not demonstrate *complete* vocal removal; residual vocal gain > 0 means audible leakage may remain. Subjective listening of shortlisted configs is still required.