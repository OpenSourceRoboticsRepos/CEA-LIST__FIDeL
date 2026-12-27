# FIDeL

Failure identification for imitation-learning policies (ICRA 2026, arXiv 2604.13788).
A frozen encoder (ResNet18 or DINOv2) turns the frames of nominal demonstrations into
a memory (mean and standard deviation per frame index and patch). At run time a frame
is scored by its distance to the closest memory frame, thresholds come from conformal
prediction, and an optional vision-language model separates failures from benign anomalies.
No network is trained.

## Layout

- `src/main.py`: runs the three steps below; Hydra overrides are passed on.
- `src/store_memory_data.py`: expert features and memory.
- `src/eval.py`, `src/dataset_eval.py`: score per test frame, thresholds.
- `src/plot/compute_threshold_score.py`: AUROC, F1, TPR/TNR against `Labels/`.
- `src/anomaly_detection/Representation.py`: the memory and the distances
  (`euclidean` default, `euclidean_matrix`, `cosine`, `optimal_transport`).
- `src/threshold/`: conformal and Gaussian thresholds.
- `src/VLM_qwen.py`: semantic filter (Qwen2.5-VL-7B), off by default.
- `src/lerobot/`: vendored LeRobot dataset reader.
- `src/cfgs/config.yaml`: task, camera (`logitech_1`, or `logitech_2` for robothon and
  screws) and encoder.

## Data

- Real-pi soldering (`soldering_2`): `download_data.sh`, 0.9 GB from Google Drive.
- BotFails (10 tasks): Hugging Face `kantine/BotFails`, linked from `index.html`.

## Docker (added for the replication)

- `Dockerfile`: Python 3.10, PyTorch 2.5.1 cu118, pinned packages (`docker/requirements.lock.txt`).
- `docker/shims/`: placeholders for two threshold modules that `eval.py` imports and the
  repository does not contain.
- `docker/patches/small_fixes.patch`: applied to the copy in the image; ResNet18
  preprocessing of the expert frames and the memory display without a GPU.
- `docker/fast_eval.py`: the same `euclidean` score, computed for all memory frames at once.
- `docker/score_table.py`: AUROC and best F1 per task next to Table I of the paper.
