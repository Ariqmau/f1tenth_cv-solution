# f1tenth_cv-solution

**Solution repo / kunci jawaban** untuk tutorial Computer Vision F1TENTH.

Isi sama dengan [f1tenth_cv](https://github.com/Ariqmau/f1tenth_cv) (student version) **plus**:

- `src/f1tenth_vision_solution/` - proper ROS package implementasi Steering + Safety (Step 5)
- `sandbox/mini_autonomy_local.py` - script lengkap Step 3-4 (simple brake)
- `sandbox/mini_autonomy_optical_flow.py` - versi advanced brake dengan optical flow (stretch goal)
- `sandbox/gate_only_local.py` & `gate_only_roboflow.py` - varian Steering-only untuk test isolated

> Repo ini referensi. **Coba sendiri dulu** di student repo. Buka kunci jawaban kalau benar-benar mentok atau untuk verifikasi setelah selesai.

## Quick start

Setup sama dengan student repo - lihat [README di f1tenth_cv](https://github.com/Ariqmau/f1tenth_cv#quick-start).

Setelah build + venv siap:

```bash title="Terminal 1 - sim"
ros2 launch TutorialF1tenth cv_practice.launch.py
```

```bash title="Terminal 2 - run Mini-Autonomy lengkap"
cd ~/dev/f1tenth_cv-solution/sandbox
python mini_autonomy_local.py /path/to/best.pt
```

```bash title="Terminal 3 - debug"
ros2 run rqt_image_view rqt_image_view /minicv/debug
```

Mobil akan jalan, follow gerbang orange+blue, brake di yellow obstacle.

## Struktur

```
f1tenth_cv-solution/
├── src/
│   ├── TutorialF1tenth/              # Sim infrastructure (sama dengan student repo)
│   └── f1tenth_vision_solution/      # Solution ROS package (Step 5 reference)
│       ├── f1tenth_vision_solution/
│       │   ├── core_flow_base.py
│       │   ├── gate_runner.py        # Steering isolated
│       │   ├── ghost_brake.py        # Safety advanced (optical flow)
│       │   └── mini_autonomy.py      # Combined (advanced)
│       ├── launch/
│       └── scripts/
│           ├── train_yolo.py         # Training script
│           └── extract_frames_from_bag.py
├── sandbox/                           # Script working complete
│   ├── mini_autonomy_local.py        # MAIN - gabungan Steering + Safety simple
│   ├── mini_autonomy_optical_flow.py # Advanced brake stretch goal
│   ├── gate_only_local.py            # Steering-only test
│   ├── gate_only_roboflow.py         # Steering-only via Roboflow
│   ├── record_frames.py              # Tool capture frame
│   └── test_roboflow_workflow.py     # Diagnostik Step 1
```

## Build solution package

Kalau mau pakai proper ROS package (Step 5):

```bash title="Terminal"
cd ~/dev/f1tenth_cv-solution
colcon build --symlink-install
source install/setup.bash
```

```bash title="Terminal - run"
ros2 launch f1tenth_vision_solution mini_autonomy.launch.py \
    model_path:=/path/to/best.pt
```

Detail di [`src/f1tenth_vision_solution/README.md`](src/f1tenth_vision_solution/README.md).

## Sandbox lengkap

| Script | Fungsi |
|---|---|
| `mini_autonomy_local.py` | **MAIN** - Gabungan GATE + BRAKE, default jalan terus, simple brake (Step 3-4) |
| `mini_autonomy_optical_flow.py` | Advanced brake pakai Lucas-Kanade looming (stretch) |
| `gate_only_local.py` | Steering-only, YOLO local |
| `gate_only_roboflow.py` | Steering-only, Roboflow hosted (lambat) |
| `record_frames.py` | Capture frame untuk dataset |
| `test_roboflow_workflow.py` | Diagnostik Roboflow workflow (Step 1) |

Tune konstanta di top tiap file (`KP`, `LINEAR_X`, `BRAKE_Y2_THRESHOLD_RATIO`, dst.).

## Hubungan dengan repo lain

| Repo | Apa isinya |
|---|---|
| [Ariqmau/f1tenth_cv](https://github.com/Ariqmau/f1tenth_cv) | Student-facing, tanpa solusi. Kerangka yang harus diisi sendiri. |
| **Ariqmau/f1tenth_cv-solution** (kamu di sini) | Solution, jawaban lengkap untuk semua Step. |
| [Ariqmau/gladiatos-docs](https://github.com/Ariqmau/gladiatos-docs) | Docusaurus docs tutorial (Indonesian). |

## Catatan

Kalau kamu staf yang sedang menjalankan tutorial, **clone yang student version** ([f1tenth_cv](https://github.com/Ariqmau/f1tenth_cv)). Repo ini cuma buka kalau perlu lihat reference setelah mencoba.
