# Benchmark results

Dataset: MUSDB18-HQ (test split), first 5 tracks, 30.0s excerpts

Hardware: `{"platform": "Windows-11-10.0.22621-SP0", "cpu_count": 8, "ram_gb": 15.7, "cuda": false, "gpu": null, "torch": "2.14.1+cpu"}`

| model | method | n | inst SI-SDR | dSI-SDR | SIR | SAR | leak red. (dB) | vocal gain left | LSD | Q | RTF | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| htdemucs | direct | 5 | 18.57 | +11.89 | 31.4 | 19.0 | 24.9 | 0.072 | 4.48 | 0.873 | 0.89 | accepted |
| htdemucs | residual | 5 | 19.01 | +12.33 | 31.2 | 19.4 | 24.7 | 0.074 | 3.24 | 0.886 | 0.89 | accepted |
| htdemucs_ft | direct | 5 | 17.32 | +10.65 | 32.5 | 17.6 | 26.1 | 0.062 | 4.60 | 0.868 | 3.60 | REJECTED: instrumental SI-SDR dropped > 1.0 dB vs baseline |
| htdemucs_ft | residual | 5 | 19.57 | +12.89 | 33.0 | 19.9 | 26.5 | 0.058 | 3.13 | 0.906 | 3.60 | **WINNER** |

Note: these numbers do not demonstrate *complete* vocal removal; residual vocal gain > 0 means audible leakage may remain. Subjective listening of shortlisted configs is still required.