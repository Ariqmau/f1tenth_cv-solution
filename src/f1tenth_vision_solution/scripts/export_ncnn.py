#!/usr/bin/env python3
"""
Export .pt YOLO weights ke folder NCNN.

Usage:
    python export_ncnn.py path/to/best.pt [--imgsz 640]
"""

import argparse
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('weights', help='Path ke best.pt')
    ap.add_argument('--imgsz', type=int, default=640)
    args = ap.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        print('ultralytics belum terinstall', file=sys.stderr)
        sys.exit(1)

    model = YOLO(args.weights)
    model.export(format='ncnn', imgsz=args.imgsz)
    print(f'NCNN model exported next to: {args.weights}')


if __name__ == '__main__':
    main()
