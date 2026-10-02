LIVE zone = true target projected into 224x126, >= 20 px from every border. Reconstruction self-check across all cells: max |dr| 8.52e-05 m, max |dtheta| 2.57e-02 deg = 0.038 px at f = 85.51 (the measurement is a border distance in px; float32 storage is the floor). Bars: 1e-3 m and 0.5 px.

| J6 | A | **LIVE-zone frac** | >= 0.95 | in-image frac | worst env | envs < 0.95 (per seed) | border p05 px | target behind camera |
|---|---|---|---|---|---|---|---|---|
| free | 0 | **0.9926-0.9994** | **PASS** | 0.9987-1.0000 | 0.516 | 6/0/3 | 31.0097-35.2049 | 0.0000-0.0000 |
| free | 0.20 | **0.9824-0.9900** | **PASS** | 1.0000-1.0000 | 0.709 | 10/9/13 | 26.9781-28.8242 | 0.0000-0.0000 |
| free | 0.30 | **0.9188-0.9229** | FAIL | 0.9914-0.9938 | 0.344 | 55/44/42 | 15.2655-15.8513 | 0.0000-0.0000 |
| free | 0.45 | **0.9081-0.9162** | FAIL | 0.9785-0.9906 | 0.502 | 76/68/68 | 11.8061-14.1639 | 0.0000-0.0000 |
| locked | 0.30 | **0.9391-0.9641** | FAIL | 0.9588-0.9817 | 0.207 | 21/19/23 | 14.7341-29.3133 | 0.0000-0.0042 |
