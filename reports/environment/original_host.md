# Environment evidence

| Item | Value | Source |
|---|---|---|
| Original Python | 3.11.6 | .venv/pyvenv.cfg version field |
| Original package inventory | See original_packages.csv | .venv/Lib/site-packages/*.dist-info/METADATA and WHEEL |
| Original interpreter validation | Interpreter process could not start; configured base Python was unavailable | .venv/Scripts/python.exe -B -V |
| Host OS observed on 2026-12-17 | Windows 11 Professional, 24H2, build 26100 | Windows registry and Environment.OSVersion |
| Host GPU and driver observed on 2026-12-17 | NVIDIA GeForce RTX 4060 Laptop GPU, 8188 MiB, driver 566.24 | nvidia-smi query |
| Exact historical Windows build / driver / runtime availability | unknown | Per-run logs did not bind these fields to each experiment |

The host observations describe the machine queried during this task. Installed metadata identifies the original virtual environment's recorded packages. It does not prove that every native extension can currently load.
