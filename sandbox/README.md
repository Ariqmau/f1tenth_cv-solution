# sandbox/

Folder eksperimen. Script Python di sini **bukan ROS package** - jalankan langsung dengan `python <file>.py`. Tidak butuh `colcon build`.

## Yang ada di sini

- **`mini_autonomy_local.py`** - Gabungan GATE + BRAKE. Default jalan terus (CRUISE), follow gate (STEER), brake kalau yellow dekat. **Script utama Step 3-4-5.**
- **`record_frames.py`** - Save frame dari `/camera/image_raw` ke folder, untuk capture dataset training (opsional kalau pakai dataset Roboflow yang sudah disiapkan).
- **`gate_only_local.py`** - GATE-only controller, tanpa BRAKE. Pakai YOLO local. Berguna kalau mau isolasi Steering layer.
- **`gate_only_roboflow.py`** - Sama dengan `gate_only_local.py` tapi pakai Roboflow hosted API. Loop laggy ~1 Hz, untuk demo Step 1 tanpa training.
- **`test_roboflow_workflow.py`** - Subscribe topic kamera, panggil Roboflow workflow setiap 10 frame, publish bbox ke `/minicv/debug`. Diagnostik Step 1 (opsional).
- **`mini_autonomy_optical_flow.py`** - Versi advanced brake pakai sparse optical flow (Lucas-Kanade looming). Lihat [Stretch goal](../gladiatos-docs/docs-cv/proyek-mini-autonomy/stretch.md). Optional.

## Quick start (main flow)

Pre-req: venv `cv` sudah ada dengan `--system-site-packages`, ultralytics terinstall, `best.pt` siap (dari Step 2 training).

```bash title="Terminal 1 - sim"
ros2 launch TutorialF1tenth cv_practice.launch.py
```

```bash title="Terminal 2 - controller (default Mini-Autonomy)"
cd ~/dev/f1tenth_cv/sandbox
python mini_autonomy_local.py /path/to/best.pt
```

```bash title="Terminal 3 - debug image"
ros2 run rqt_image_view rqt_image_view /minicv/debug
```

Mobil akan jalan, follow gerbang, brake di yellow. Tune di [`mini_autonomy_local.py`](./mini_autonomy_local.py) konstanta-konstantanya (KP, LINEAR_X, BRAKE_Y2_THRESHOLD_RATIO).

## Step 1 (opsional) - coba Roboflow hosted

```bash title="Terminal"
source ~/venvs/cv/bin/activate
pip install inference-sdk
export ROBOFLOW_API_KEY="your_key_here"
```

```bash title="Terminal - jalankan workflow diagnostic"
cd ~/dev/f1tenth_cv/sandbox
python test_roboflow_workflow.py
```

## Capture dataset (opsional)

Kalau mau bikin dataset tambahan dari sim:

```bash title="Terminal - drive mobil pelan"
ros2 topic pub /cmd_vel geometry_msgs/msg/Twist '{linear: {x: 0.2}}' --rate 5
```

```bash title="Terminal - recorder"
cd ~/dev/f1tenth_cv/sandbox
python record_frames.py frames 10     # save tiap 10 frame ke folder frames/
```

Ctrl+C untuk stop. Output di `frames/sim_0000.jpg`, `sim_0001.jpg`, dst.

## Kenapa pakai sandbox, bukan langsung bikin ROS package

Bikin ROS package full overhead (`colcon build`, package.xml, setup.py, install/source) untuk script sekali-pakai. Sandbox cocok untuk:
- Quick test idea sebelum struktur permanen
- Script yang cuma dipakai sekali (rekam dataset, batch analysis rosbag)

Begitu script jadi bagian dari pipeline kontrol mobil yang serius (Step 5), pindahkan ke proper ROS package. Lihat [Step 5: Integrasi ke package ROS](../gladiatos-docs/docs-cv/proyek-mini-autonomy/fase-e-integrasi-sim.md).
