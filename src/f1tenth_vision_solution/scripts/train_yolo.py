#!/usr/bin/env python3
"""
Skrip training YOLO untuk Mini-Autonomy.

Default config train 3-class cone (orange_cone/blue_cone/yellow_cone)
mengikuti konvensi Roboflow cone-detector-zruok.

Usage:
    python train_yolo.py --data path/to/data.yaml --name cone3class_v1

REFERENSI INTERNAL - staf, baca docs Step 2 dulu, jangan langsung pakai script.
"""

import argparse
import sys


# Default training config untuk cone 3-class.
# Di-tune untuk dataset kecil (~80-150 frame): epochs/patience tinggi,
# augmentation cukup agresif. Untuk dataset > 200 frame, kamu bisa
# turunkan epochs ke ~80 dan hsv_s/degrees sedikit.
CONFIG = dict(
    model_arch='yolov8n.pt',
    epochs=120,
    imgsz=640,
    batch=16,
    patience=40,
    # PENTING: jangan flip horizontal!
    # Class color asymmetric: orange-kiri vs blue-kanan akan tertukar kalau di-flip.
    kwargs=dict(
        fliplr=0.0,
        flipud=0.0,
        mosaic=1.0,
        mixup=0.0,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=5.0,
        translate=0.1,
        scale=0.4,
    ),
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, help='Path ke data.yaml dari Roboflow export')
    ap.add_argument('--name', required=True, help='Nama run (jadi folder runs/detect/<name>)')
    ap.add_argument('--device', default='', help='cuda device (default auto)')
    ap.add_argument('--epochs', type=int, default=CONFIG['epochs'])
    ap.add_argument('--imgsz', type=int, default=CONFIG['imgsz'])
    ap.add_argument('--batch', type=int, default=CONFIG['batch'])
    ap.add_argument('--export-ncnn', action='store_true',
                    help='Export ke NCNN setelah training (untuk hardware path opsional)')
    args = ap.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        print('ultralytics belum terinstall. Run: pip install ultralytics', file=sys.stderr)
        sys.exit(1)

    print('Training config (cone 3-class untuk Mini-Autonomy):')
    print(f'  data: {args.data}')
    print(f'  name: {args.name}')
    print(f'  epochs: {args.epochs}')
    print(f'  imgsz:  {args.imgsz}')
    print(f'  batch:  {args.batch}')
    for k, v in CONFIG['kwargs'].items():
        print(f'  {k}: {v}')

    model = YOLO(CONFIG['model_arch'])
    train_kwargs = dict(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=CONFIG['patience'],
        name=args.name,
        **CONFIG['kwargs'],
    )
    if args.device:
        train_kwargs['device'] = args.device

    model.train(**train_kwargs)

    if args.export_ncnn:
        print('Exporting ke NCNN...')
        best_path = f'runs/detect/{args.name}/weights/best.pt'
        m = YOLO(best_path)
        m.export(format='ncnn', imgsz=args.imgsz)
        print(f'NCNN model exported next to: {best_path}')


if __name__ == '__main__':
    main()
