# Float64 control: MACE bond scans in single and double precision


## MACE-OMol

| molecule | bond | \|E\| (eV) | rounding RMS (meV) | residual f32 (meV) | residual f64 (meV) | f32/f64 | RMS(E32 - E64) (meV) | lag-1 autocorr of E32 - E64 | slope roughness: energy f32 | energy f64 | force f64 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| water | H-O | 2077 | 0.071 | 0.347 | 0.226 | 1.5 | 0.748 | +0.88 | 0.0014 | 0.0003 | 0.0003 |
| methanol | C-H | 3146 | 0.107 | 0.264 | 0.163 | 1.6 | 0.340 | +0.35 | 0.0010 | 0.0002 | 0.0002 |
| methanol | C-O | 3145 | 0.107 | 0.390 | 0.333 | 1.2 | 1.143 | +0.95 | 0.0011 | 0.0004 | 0.0005 |
| methanol | H-O | 3146 | 0.107 | 0.309 | 0.220 | 1.4 | 0.761 | +0.87 | 0.0011 | 0.0002 | 0.0003 |
| acetonitrile | C-C | 3608 | 0.123 | 0.550 | 0.470 | 1.2 | 0.537 | +0.55 | 0.0011 | 0.0004 | 0.0004 |
| acetonitrile | C-H | 3610 | 0.123 | 0.287 | 0.179 | 1.6 | 0.291 | +0.32 | 0.0010 | 0.0002 | 0.0003 |
| acetonitrile | C-N | 3604 | 0.123 | 1.373 | 1.121 | 1.2 | 0.796 | +0.10 | 0.0062 | 0.0058 | 0.0061 |
| carbon_tetrachloride | C-Cl | 51122 | 1.738 | 1.228 | 0.397 | 3.1 | 1.466 | -0.05 | 0.0045 | 0.0007 | 0.0008 |

- Median residual: float32 0.369 meV, float64 0.279 meV (ratio 1.5). RMS(E32 - E64) over rounding RMS: median 5.4; log-log slope of RMS(E32 - E64) vs |E| +0.29. Slope roughness, energy-derived over force-derived: float32 2.9, float64 0.9.

## MACE-POLAR

| molecule | bond | \|E\| (eV) | rounding RMS (meV) | residual f32 (meV) | residual f64 (meV) | f32/f64 | RMS(E32 - E64) (meV) | lag-1 autocorr of E32 - E64 | slope roughness: energy f32 | energy f64 | force f64 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| water | H-O | 2101 | 0.071 | 0.351 | 0.236 | 1.5 | 0.575 | +0.55 | 0.0015 | 0.0003 | 0.0004 |
| methanol | C-H | 3146 | 0.107 | 0.268 | 0.166 | 1.6 | 0.505 | +0.62 | 0.0014 | 0.0003 | 0.0004 |
| methanol | C-O | 3145 | 0.107 | 0.488 | 0.349 | 1.4 | 0.479 | +0.42 | 0.0018 | 0.0006 | 0.0007 |
| methanol | H-O | 3118 | 0.106 | 0.377 | 0.202 | 1.9 | 0.608 | +0.55 | 0.0017 | 0.0003 | 0.0003 |
| acetonitrile | C-C | 3608 | 0.123 | 1.055 | 0.892 | 1.2 | 0.531 | +0.25 | 0.0030 | 0.0021 | 0.0027 |
| acetonitrile | C-H | 3610 | 0.123 | 0.337 | 0.200 | 1.7 | 0.535 | +0.58 | 0.0015 | 0.0003 | 0.0004 |
| acetonitrile | C-N | 3586 | 0.122 | 2.142 | 2.108 | 1.0 | 0.457 | +0.06 | 0.0020 | 0.0021 | 0.0020 |
| carbon_tetrachloride | C-Cl | 51005 | 1.734 | 1.720 | 0.385 | 4.5 | 1.970 | -0.16 | 0.0069 | 0.0004 | 0.0005 |

- Median residual: float32 0.432 meV, float64 0.292 meV (ratio 1.5). RMS(E32 - E64) over rounding RMS: median 4.4; log-log slope of RMS(E32 - E64) vs |E| +0.45. Slope roughness, energy-derived over force-derived: float32 3.8, float64 0.8.