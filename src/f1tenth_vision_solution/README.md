# f1tenth_vision_solution

Reference implementation untuk proyek F1TENTH Mini-Autonomy. Package ROS 2 berisi node Steering + Safety dengan launch file dan training scripts.

Repo ini = **kunci jawaban** untuk tutorial di docs. Buka kalau benar-benar mentok atau untuk verifikasi setelah mencoba sendiri. Tutorial flow di docs sengaja punya kerangka dengan TODO supaya kamu belajar dengan ngoding sendiri.

## Isi

```
f1tenth_vision_solution/
├── f1tenth_vision_solution/        # Python source
│   ├── core_flow_base.py           # Base class: image → custom_process → cmd_vel
│   ├── gate_runner.py              # Steering isolated (Step 3)
│   ├── ghost_brake.py              # Safety advanced (optical flow looming) - stretch goal
│   └── mini_autonomy.py            # Combined Steering + Safety
├── launch/
│   ├── gate_runner.launch.py
│   ├── ghost_brake.launch.py
│   └── mini_autonomy.launch.py
├── scripts/
│   ├── train_yolo.py               # Train YOLO 3-class
│   └── extract_frames_from_bag.py  # Extract frame dari rosbag
├── setup.py, package.xml
```

Note: `ghost_brake.py` dan `mini_autonomy.py` di sini pakai **sparse optical flow** (Lucas-Kanade growth ratio) untuk Safety - versi advanced. Versi simple (threshold y2 bbox) ada di `sandbox/mini_autonomy_local.py` yang lebih mudah pahami dan jalan baik di sim primitif. Pilih sesuai kebutuhan.

## Build & run

Prasyarat: ROS 2 Humble + sim package + venv CV. Lihat [docs setup](https://github.com/Ariqmau/f1tenth_cv/blob/main/gladiatos-docs/docs-cv/0-setup-workspace.md).

```bash title="Terminal"
cd ~/dev/f1tenth_cv
colcon build --packages-select f1tenth_vision_solution --symlink-install
source install/setup.bash
```

```bash title="Terminal 1 - sim"
ros2 launch TutorialF1tenth cv_practice.launch.py
```

```bash title="Terminal 2 - combined node"
ros2 launch f1tenth_vision_solution mini_autonomy.launch.py \
    model_path:=/path/to/best.pt
```

```bash title="Terminal 3 - debug"
ros2 run rqt_image_view rqt_image_view /mini_autonomy/debug
```

Atau test layer terpisah:

```bash title="Terminal"
ros2 launch f1tenth_vision_solution gate_runner.launch.py model_path:=...
ros2 launch f1tenth_vision_solution ghost_brake.launch.py model_path:=...
```

## Model weights

Tidak di-commit. Pass path via parameter:

```bash title="Terminal"
ros2 launch f1tenth_vision_solution mini_autonomy.launch.py \
    model_path:=/path/ke/best.pt
```

Untuk training, lihat `scripts/train_yolo.py` atau ikuti [Step 2 di docs](https://github.com/Ariqmau/f1tenth_cv/blob/main/gladiatos-docs/docs-cv/proyek-mini-autonomy/fase-b-latih-model.md) (Colab + dataset Roboflow yang sudah disiapkan).

## Mock mode

Untuk verify pipeline tanpa load model:

```bash title="Terminal"
ros2 launch f1tenth_vision_solution mini_autonomy.launch.py mock:=true
```

Output `linear_x=0, angular_z=0` regardless of image, tapi pipeline subscribe/publish jalan.
