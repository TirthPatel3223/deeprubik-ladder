rem Sizing rule check 2a: the 15-puzzle teacher at 512x3 (class M), 30 min.
python -u scripts/train_tile_teacher.py --n 4 --minutes 30 --res-dim 512 --blocks 3 --out data/universal/size_probe/tiles_15/512x3
