rem 15-puzzle teacher: whole-puzzle DAVI under the slide rule, 512x3 (class M), up to 180 min, stops early on a plateau. Pause: data/universal/teachers/tiles_15/teacher.pause.
python -u scripts/train_tile_teacher.py --n 4 --minutes 180
