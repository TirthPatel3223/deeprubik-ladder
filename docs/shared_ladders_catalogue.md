# Catalogue of the shared ladders

Written by `python -m deeprubik shared --report`; do not edit. What the columns mean is in shared_ladders.md.

- 155 puzzles, 155 with a ladder that is proven complete; 672 rungs, 460 of them learned, the others exact tables.
- Rungs per puzzle: 1 on 14, 2 on 32, 3 on 32, 4 on 35, 5 on 18, 6 on 6, 7 on 8, 8 on 4, 9 on 1, 10 on 1, 17 on 2, 34 on 1, 57 on 1.
- The learned rungs are of 134 types. How many share theirs depends on how strictly one counts. An app is a series of near relatives: all cuboids are one, and all mixup cubes.
- 150 ladders have a certificate for the design as it is now.
- 97 puzzles change shape: their ladder starts from the solved shape, which something else has to restore first.

## How much is shared

| Of the same type as a rung of | Learned rungs (of 460) | Puzzles with only such rungs (of 125) |
|---|---|---|
| another puzzle | 372 | 69 |
| another puzzle, with the same families solved before | 274 | 43 |
| a puzzle of another app of Cube_Modeling | 320 | 45 |
| a puzzle of another app, with the same families solved before | 205 | 13 |

## Families

| Family | Puzzles | Rungs | Learned | Types | Bits of the learned | Mixed in |
|---|---|---|---|---|---|---|
| centre | 97 | 227 | 202 | 46 | 27-100 | 7-233 |
| wing | 105 | 176 | 152 | 48 | 24-76 | 5-221 |
| corner+ | 73 | 82 | 49 | 16 | 28-103 | 2-38 |
| corner | 77 | 80 | 12 | 11 | 29-67 | 8-39 |
| edge+ | 59 | 72 | 42 | 13 | 24-69 | 3-40 |
| face | 35 | 35 | 2 | 1 | 28-28 | 13-26 |
| spin | 21 | 21 | 0 | 0 |  |  |
| block | 14 | 14 | 4 | 2 | 29-29 | 7-26 |
| gear | 2 | 2 | 0 | 0 |  |  |

## Learned rungs that puzzles share

| Family | Pieces | Bits | Puzzles | Which |
|---|---|---|---|---|
| centre | 24s1f1t1 x4 | 52 | 28 | 3x3-mixup-30deg, 3x3-mixup-plus, 4x4-mixup, 4x4-mixup-edge-split, 4x4-mixup-plus, davids_gear and 22 more |
| corner+ | 8s3f3t3 | 28 | 19 | 3x3x4-mixup, 3x3x4-mixup-edge-split, 3x3x4-mixup-plus, 4x4x3-mixup, 4x4x3-mixup-edge-split, 4x4x3-mixup-plus and 13 more |
| wing | 24s2f2t1 | 39 | 13 | 4x4-mixup, 4x4-mixup-plus, cuboid-3x3x5-cross, dayan-bagua-cube, lanlan-andromeda-cube, lanlan-butterflower-cube and 7 more |
| wing | 24s2f2t1 | 40 | 13 | 4x4-mixup, 4x4-mixup-plus, cuboid-3x3x5-cross, dayan-bagua-cube, lanlan-andromeda-cube, lanlan-butterflower-cube and 7 more |
| edge+ | 12s2f2t2 | 41 | 12 | 3x3-mixup, 3x3-mixup-30deg, 3x3-mixup-edge-split, 3x3-mixup-plus, dayan-bagua-cube, lanlan-andromeda-cube and 6 more |
| wing | 8s2f2t1 + 8s2f2t1 | 31 | 8 | cuboid-2x2x6, cuboid-3x3x13-ii, cuboid-3x3x15-i, cuboid-3x3x4, cuboid-3x3x5, cuboid-3x3x5-cubic and 2 more |
| wing | 12s2f2t1 | 29 | 7 | dayan-biyiniao, lanlan-mosaic-cube, limcube-discrete-pyraminx, master-pyraminx, mf8-quantum-cube-v1, mf8-quantum-cube-v4 and 1 more |
| wing | 8s2f2t1 + 8s2f2t1 + 8s2f2t1 + 8s2f2t1 | 61 | 7 | cuboid-3x3x17-ii, cuboid-3x3x8, cuboid-3x3x9, cuboid-3x3x9-cubic, cuboid-3x3x9-ii, cuboid-4x4x6 and 1 more |
| corner+ | 20s3f3t3 | 45 | 6 | gigaminx, megaminx, megaminx-faces, mf8-sunminx, petaminx, teraminx |
| corner+ | 20s3f3t3 | 48 | 6 | gigaminx, megaminx, megaminx-faces, mf8-sunminx, petaminx, teraminx |
| edge+ | 30s2f2t2 | 46 | 6 | gigaminx, megaminx, megaminx-faces, mf8-sunminx, petaminx, teraminx |
| wing | 12s2f2t1 + 12s2f2t1 | 58 | 6 | dayan-7x7-skewb, dayan-shuangfeiyan, elite-skewb, lanlan-mosaic-cube, mfjs-meilong-polaris, tangram_extreme |
| wing | 8s2f2t1 + 8s2f2t1 + 8s2f2t1 | 46 | 6 | cuboid-3x3x15-ii, cuboid-3x3x17-i, cuboid-3x3x6, cuboid-3x3x7, cuboid-3x3x7-cubic, cuboid-5x5x3 |
| centre | 60s1f1t1 x5 | 58 | 5 | gigaminx, master-kilominx, mf8-sunminx, petaminx, teraminx |
| centre | 60s1f1t1 x5 | 65 | 5 | gigaminx, master-kilominx, mf8-sunminx, petaminx, teraminx |
| centre | 60s1f1t1 x5 | 66 | 5 | gigaminx, master-kilominx, mf8-sunminx, petaminx, teraminx |
| centre | 8s1f1t1 x2 + 8s1f1t1 x2 + 8s1f1t1 x2 | 34 | 5 | cuboid-3x3x10-i, cuboid-3x3x8, cuboid-3x3x9, cuboid-3x3x9-cubic, gear-5x5 |
| wing | 4s2f2t1 + 8s2f2t1 + 8s2f2t1 + 8s2f2t1 | 50 | 4 | cuboid-3x3x11-ii, cuboid-3x3x13-ii, cuboid-3x3x15-ii, cuboid-3x3x17-ii |
| wing | 60s2f2t1 | 52 | 4 | gigaminx, master-kilominx, petaminx, teraminx |
| wing | 60s2f2t1 | 55 | 4 | gigaminx, master-kilominx, petaminx, teraminx |
| wing | 60s2f2t1 | 56 | 4 | gigaminx, master-kilominx, petaminx, teraminx |
| wing | 60s2f2t1 | 57 | 4 | gigaminx, master-kilominx, petaminx, teraminx |
| wing | 8s2f2t1 + 8s2f2t1 + 8s2f2t1 + 8s2f2t1 + 8s2f2t1 | 76 | 4 | cuboid-3x3x11-i, cuboid-3x3x13-i, cuboid-3x3x15-i, cuboid-3x3x17-i |
| centre | 12s1f1t1 x3 + 12s1f1t1 x3 | 37 | 3 | aj-clover-mastermorphix-plus, cuboid-3x3x7-roadblock-v2, limcube-discrete-pyraminx |
| centre | 24s1f0t1 x4 | 52 | 3 | curvy_copter_home, curvy_copter_plus_home, skewby_copter_plus_home |
| centre | 24s1f1t1 x4 + 6s1f1t1 x6 + 6s1f1t1 x6 + 6s1f1t1 x6 + 6s1f1t1 x6 + 8s1f1t1 x8 | 52 | 3 | mf8-quantum-cube-v1, mf8-quantum-cube-v2, mf8-quantum-cube-v3 |
| centre | 48s1f1t1 x8 | 55 | 3 | dayan-bagua-cube, mf8-sun-cube, mf8-sun-cube-bandaged |
| centre | 48s1f1t1 x8 | 56 | 3 | dayan-bagua-cube, mf8-sun-cube, mf8-sun-cube-bandaged |
| centre | 60s1f1t1 x5 | 41 | 3 | gigaminx, petaminx, teraminx |
| centre | 60s1f1t1 x5 | 44 | 3 | gigaminx, petaminx, teraminx |
| centre | 60s1f1t1 x5 | 49 | 3 | gigaminx, petaminx, teraminx |
| centre | 60s1f1t1 x5 | 55 | 3 | gigaminx, petaminx, teraminx |
| corner+ | 8s3f0t3 | 28 | 3 | curvy_copter_home, curvy_copter_plus_home, skewby_copter_plus_home |
| wing | 16s2f2t1 | 44 | 3 | 4x4x3-mixup, 4x4x3-mixup-plus, cuboid-3x3x5-crossoid |
| block | 12s4f4t1 | 29 | 2 | tangram_extreme, yuxin-multi-skewb-cube |
| block | 12s5f5t1 | 29 | 2 | mf8-quantum-cube-v1, mf8-quantum-cube-v3 |
| centre | 12s1f1t1 x2 + 12s1f1t1 x2 + 12s1f1t1 x2 | 69 | 2 | dayan-7x7-skewb, elite-skewb |
| centre | 12s1f1t1 x4 + 12s1f1t1 x4 + 8s1f1t1 x2 + 8s1f1t1 x2 + 8s1f1t1 x2 | 69 | 2 | cuboid-3x3x15-ii, cuboid-3x3x17-ii |
| centre | 24s1f1t1 x4 + 8s1f1t1 x8 | 52 | 2 | lanlan-butterflower-cube, lanlan-sunflower-cube |
| centre | 24s2f1t1 x4 | 52 | 2 | lanlan-master-clover-cube, mf8-twins-skewb |
| corner | 12s3f3t1 | 29 | 2 | cuboid-3x3x5-t-cube, cuboid-3x3x5-trio |
| corner+ | 19s3f3t3 | 43 | 2 | kilominx, master-kilominx |
| corner+ | 19s3f3t3 | 44 | 2 | kilominx, master-kilominx |
| corner+ | 4s6f6t3 + 4s6f6t3 + 4s6f6t3 | 33 | 2 | gear-barrel, gear-egg |
| edge+ | 1s2f2t2 + 8s2f2t2 | 24 | 2 | 3x3x4-mixup, 3x3x4-mixup-plus |
| face | 6s1f1t1 + 6s1f1t1 + 6s1f1t1 | 28 | 2 | mf8-quantum-cube-v3, mf8-quantum-cube-v4 |
| wing | 3s2f2t1 + 8s2f2t1 + 8s2f2t1 | 33 | 2 | cuboid-2x2x7, cuboid-4x4x3 |
| wing | 4s2f2t1 + 4s2f2t1 + 4s2f2t1 + 4s2f2t1 + 4s2f2t1 + 4s2f2t1 | 28 | 2 | cuboid-2x4x6, cuboid-3x4x5 |
| wing | 4s2f2t1 + 4s2f2t1 + 4s2f2t1 + 4s2f2t1 + 4s2f2t1 + 4s2f2t1 + 4s2f2t1 + 4s2f2t1 + 4s2f2t1 | 41 | 2 | cuboid-3x5x7-extended, cuboid-4x5x6 |
| wing | 4s2f2t1 + 8s2f2t1 + 8s2f2t1 | 35 | 2 | cuboid-2x2x7-shifted, cuboid-3x3x7-roadblock-v1 |

## Puzzles

Complete: proven by the designer. Certificate: proven again by counting states. Group: how sure it is that the moves of the ladder generate everything the puzzle can do (section 4 of shared_ladders.md): *proven*; *cores*, that can lack a parity or a turn sum but no more, unless kinds that were found apart belong together; *found*, as far as the search went. Shape: the puzzle changes shape, and the ladder solves the states of the solved shape.

| Puzzle | Moves | Rungs | Learned | Order | Complete | Certificate | Group | Shape | Families in order (t: table) |
|---|---|---|---|---|---|---|---|---|---|
| 3x3-mixup | 96 | 3 | 1 | dear | yes | yes | cores | changes | face (t) > edge+ > corner+ (t) |
| 3x3-mixup-30deg | 668 | 5 | 3 | dear | yes | yes | cores | changes | face (t) > edge+ > centre > centre > corner+ (t) |
| 3x3-mixup-edge-split | 96 | 3 | 1 | dear | yes | yes | cores | changes | face (t) > edge+ > corner+ (t) |
| 3x3-mixup-plus | 221 | 4 | 2 | dear | yes | yes | cores | changes | face (t) > edge+ > centre > corner+ (t) |
| 3x3x4-mixup | 124 | 3 | 2 | dear | yes | yes | cores | changes | edge+ > wing/centre (t) > corner+ |
| 3x3x4-mixup-edge-split | 160 | 3 | 2 | dear | yes | yes | cores | changes | wing (t) > centre > corner+ |
| 3x3x4-mixup-plus | 344 | 4 | 3 | dear | yes | yes | cores | changes | edge+ > wing (t) > centre > corner+ |
| 4x4-mixup | 192 | 4 | 3 | dear | yes | yes | cores | changes | wing > wing > centre > corner+ (t) |
| 4x4-mixup-edge-split | 263 | 4 | 3 | dear | yes | yes | cores | changes | centre > centre > centre > corner+ (t) |
| 4x4-mixup-plus | 532 | 6 | 5 | back | yes | yes | cores | changes | wing > wing > centre > centre > centre > corner+ (t) |
| 4x4x3-mixup | 208 | 4 | 2 | dear | yes | yes | cores | changes | edge+ (t) > wing > centre (t) > corner+ |
| 4x4x3-mixup-edge-split | 190 | 3 | 3 | dear | yes | yes | cores | changes | centre > centre > corner+ |
| 4x4x3-mixup-plus | 326 | 5 | 3 | dear | yes | yes | cores | changes | edge+ (t) > wing > centre > centre (t) > corner+ |
| aj-clover-mastermorphix-plus | 202 | 2 | 1 | dear | yes | yes | cores | changes | face/edge+ (t) > centre |
| brams-gear-2x2 | 141 | 2 | 1 | dear | yes | yes | proven |  | corner (t) > corner+ |
| brams-gear-2x2-plus | 182 | 2 | 1 | dear | yes | yes | proven |  | corner (t) > corner+ |
| carls-bubbloid-4x4x5 | 102 | 3 | 2 | dear | yes | yes | proven |  | spin (t) > wing > wing |
| carls-bubbloid-5x5x4 | 118 | 3 | 2 | dear | yes | yes | proven |  | spin (t) > wing > wing |
| cuboid-1x1x2 | 1 | 1 | 0 | dear | yes | yes | proven |  | spin (t) |
| cuboid-1x1x3 | 2 | 1 | 0 | dear | yes | yes | proven |  | spin (t) |
| cuboid-1x2x3 | 4 | 1 | 0 | dear | yes | yes | proven |  | block (t) |
| cuboid-1x3x3 | 4 | 1 | 0 | dear | yes | yes | proven |  | spin/block (t) |
| cuboid-1x3x3-super | 8 | 1 | 0 | dear | yes | yes | proven |  | spin/block (t) |
| cuboid-1x4x4 | 8 | 1 | 0 | dear | yes | yes | proven |  | block/wing/corner (t) |
| cuboid-1x5x5 | 18 | 2 | 0 | dear | yes | yes | proven |  | spin/block/wing (t) > corner (t) |
| cuboid-1x6x6 | 26 | 2 | 0 | dear | yes | yes | proven |  | block/wing (t) > corner (t) |
| cuboid-1x7x7 | 42 | 3 | 0 | dear | yes | yes | proven |  | spin/block (t) > wing (t) > corner (t) |
| cuboid-2x2x1 | 2 | 1 | 0 | dear | yes | yes | proven |  | block (t) |
| cuboid-2x2x3 | 10 | 1 | 0 | dear | yes | yes | proven |  | wing/corner (t) |
| cuboid-2x2x3-shifted | 18 | 1 | 0 | dear | yes | yes | proven | changes | wing/corner/corner+ (t) |
| cuboid-2x2x4 | 20 | 2 | 0 | dear | yes | yes | proven | changes | wing (t) > corner (t) |
| cuboid-2x2x5 | 20 | 2 | 0 | dear | yes | yes | proven |  | wing (t) > corner (t) |
| cuboid-2x2x5-shifted | 44 | 2 | 0 | dear | yes | yes | proven | changes | wing (t) > corner (t) |
| cuboid-2x2x6 | 26 | 2 | 1 | dear | yes | yes | proven | changes | wing > corner (t) |
| cuboid-2x2x6-shifted | 47 | 2 | 1 | dear | yes | yes | proven | changes | wing > corner (t) |
| cuboid-2x2x7 | 20 | 2 | 1 | dear | yes | yes | proven |  | wing > corner (t) |
| cuboid-2x2x7-shifted | 54 | 2 | 1 | dear | yes | yes | proven | changes | wing > corner (t) |
| cuboid-2x3x4 | 28 | 1 | 0 | dear | yes | yes | proven | changes | wing/corner/centre (t) |
| cuboid-2x3x5 | 46 | 2 | 0 | dear | yes | yes | cores | changes | wing (t) > corner/centre (t) |
| cuboid-2x4x6 | 97 | 2 | 1 | dear | yes | yes | cores | changes | wing > corner/centre (t) |
| cuboid-3x3x10-i | 240 | 4 | 2 | dear | yes | yes | cores | changes | face/edge+ (t) > wing > corner (t) > centre |
| cuboid-3x3x10-ii | 242 | 4 | 2 | dear | yes | yes | cores | changes | face (t) > wing > corner (t) > centre |
| cuboid-3x3x11-i | 128 | 4 | 2 | dear | yes | yes | cores | changes | edge+ (t) > wing > corner (t) > centre |
| cuboid-3x3x11-ii | 167 | 4 | 2 | dear | yes | yes | cores | changes | wing > wing (t) > corner (t) > centre |
| cuboid-3x3x13-i | 166 | 5 | 2 | dear | yes | yes | cores | changes | edge+ (t) > wing > wing (t) > corner (t) > centre |
| cuboid-3x3x13-ii | 196 | 4 | 3 | dear | yes | yes | cores | changes | wing > wing > corner (t) > centre |
| cuboid-3x3x15-i | 192 | 5 | 3 | dear | yes | yes | cores | changes | edge+ (t) > wing > wing > corner (t) > centre |
| cuboid-3x3x15-ii | 215 | 4 | 3 | dear | yes | yes | cores | changes | wing > wing > corner (t) > centre |
| cuboid-3x3x17-i | 202 | 5 | 3 | dear | yes | yes | cores | changes | edge+ (t) > wing > wing > corner (t) > centre |
| cuboid-3x3x17-ii | 232 | 5 | 3 | back | yes | yes | cores | changes | wing > wing > corner (t) > centre > centre (t) |
| cuboid-3x3x2 | 28 | 2 | 0 | dear | yes | yes | proven |  | wing (t) > corner (t) |
| cuboid-3x3x2-camouflage | 57 | 2 | 0 | dear | yes | yes | proven | changes | edge+/corner (t) > corner+ (t) |
| cuboid-3x3x4 | 58 | 3 | 1 | dear | yes | yes | proven |  | wing > corner (t) > centre (t) |
| cuboid-3x3x4-icube | 139 | 4 | 0 | dear | yes | yes | cores | changes | face (t) > edge+ (t) > wing/corner (t) > corner+ (t) |
| cuboid-3x3x5 | 66 | 4 | 1 | dear | yes | yes | cores | changes | edge+ (t) > wing > corner (t) > centre (t) |
| cuboid-3x3x5-cross | 161 | 4 | 4 | dear | yes | yes | proven |  | wing > wing > corner > corner |
| cuboid-3x3x5-crossoid | 103 | 3 | 2 | dear | yes | yes | cores | changes | wing > corner > centre (t) |
| cuboid-3x3x5-cubic | 66 | 4 | 1 | dear | yes | yes | cores | changes | edge+ (t) > wing > corner (t) > centre (t) |
| cuboid-3x3x5-l-cube | 134 | 3 | 0 | dear | yes | yes | cores | changes | edge+ (t) > wing (t) > corner/centre (t) |
| cuboid-3x3x5-roadblock-v1 | 91 | 4 | 0 | dear | yes | yes | cores | changes | face (t) > edge+ (t) > wing (t) > corner (t) |
| cuboid-3x3x5-roadblock-v2 | 103 | 3 | 1 | dear | yes | yes | cores | changes | wing > corner (t) > centre (t) |
| cuboid-3x3x5-shifted | 176 | 4 | 0 | dear | yes | yes | cores | changes | face (t) > edge+ (t) > wing/corner (t) > corner+ (t) |
| cuboid-3x3x5-t-cube | 198 | 4 | 2 | dear | yes | yes | cores | changes | edge+ (t) > wing > corner > centre (t) |
| cuboid-3x3x5-temple | 131 | 2 | 2 | dear | yes | yes | cores | changes | wing > corner |
| cuboid-3x3x5-trio | 158 | 4 | 2 | dear | yes | yes | cores | changes | face/edge+ (t) > wing > corner > centre (t) |
| cuboid-3x3x6 | 77 | 3 | 1 | dear | yes | yes | proven |  | wing > corner (t) > centre (t) |
| cuboid-3x3x6-shifted | 215 | 3 | 1 | dear | yes | yes | cores | changes | face/edge+ (t) > wing > corner/centre (t) |
| cuboid-3x3x7 | 88 | 4 | 1 | dear | yes | yes | cores | changes | edge+ (t) > wing > corner (t) > centre (t) |
| cuboid-3x3x7-cubic | 88 | 4 | 1 | dear | yes | yes | cores | changes | edge+ (t) > wing > corner (t) > centre (t) |
| cuboid-3x3x7-roadblock-v1 | 123 | 4 | 1 | dear | yes | yes | cores | changes | face (t) > edge+ (t) > wing > corner (t) |
| cuboid-3x3x7-roadblock-v2 | 187 | 3 | 2 | dear | yes | yes | cores | changes | wing > corner (t) > centre |
| cuboid-3x3x8 | 92 | 3 | 2 | dear | yes | yes | proven |  | wing > corner (t) > centre |
| cuboid-3x3x9 | 110 | 4 | 2 | dear | yes | yes | cores | changes | edge+ (t) > wing > corner (t) > centre |
| cuboid-3x3x9-cubic | 110 | 4 | 2 | dear | yes | yes | cores | changes | edge+ (t) > wing > corner (t) > centre |
| cuboid-3x3x9-ii | 148 | 4 | 2 | dear | yes | yes | cores | changes | edge+ (t) > wing > corner (t) > centre |
| cuboid-3x4x5 | 105 | 2 | 1 | dear | yes | yes | cores | changes | wing > corner/centre (t) |
| cuboid-3x5x7-extended | 111 | 3 | 2 | dear | yes | yes | cores | changes | wing > corner (t) > centre |
| cuboid-4x4x2 | 40 | 2 | 1 | dear | yes | yes | proven |  | wing > corner/centre (t) |
| cuboid-4x4x2-camouflage | 56 | 2 | 1 | dear | yes | yes | cores | changes | wing > corner/centre (t) |
| cuboid-4x4x3 | 75 | 3 | 1 | dear | yes | yes | proven |  | wing > corner (t) > centre (t) |
| cuboid-4x4x5 | 101 | 3 | 2 | dear | yes | yes | proven |  | wing > corner (t) > centre |
| cuboid-4x4x5-crazybad | 390 | 5 | 2 | dear | yes | yes | cores | changes | face (t) > wing > corner (t) > centre > corner+ (t) |
| cuboid-4x4x6 | 160 | 3 | 2 | dear | yes | yes | cores | changes | wing > corner (t) > centre |
| cuboid-4x5x6 | 143 | 3 | 2 | dear | yes | yes | cores | changes | wing > corner (t) > centre |
| cuboid-5x5x3 | 128 | 4 | 1 | dear | yes | yes | cores | changes | edge+ (t) > wing > corner (t) > centre (t) |
| cuboid-5x5x4 | 118 | 3 | 2 | dear | yes | yes | proven |  | wing > corner (t) > centre |
| curvy_copter_home | 97 | 3 | 2 | dear | yes | yes | proven | changes | spin (t) > centre > corner+ |
| curvy_copter_plus_home | 327 | 4 | 3 | dear | yes | yes | cores | changes | spin (t) > centre > centre > corner+ |
| davids_gear | 80 | 2 | 2 | corners first | yes | yes | proven |  | corner+ > centre |
| dayan-7x7-skewb | 268 | 4 | 3 | dear | yes | yes | proven |  | face (t) > wing > centre > centre/corner+ |
| dayan-bagua-cube | 3454 | 8 | 8 | dear | yes | yes | cores | changes | edge+ > wing > wing > centre > centre > centre > centre > corner+ |
| dayan-biyiniao | 168 | 3 | 1 | dear | yes | yes | cores | changes | face (t) > wing > corner+ (t) |
| dayan-shuangfeiyan | 261 | 4 | 2 | dear | yes | yes | found | changes | spin (t) > wing > centre > corner+ (t) |
| elite-skewb | 253 | 5 | 3 | dear | yes | yes | proven |  | face (t) > wing > centre > centre > corner+ (t) |
| galaxy-hexastar-prism | 2326 | 8 | 7 | dear | yes | yes | cores | changes | face (t) > edge+ > centre > centre > centre > centre > centre > centre |
| gear-5x5 | 146 | 3 | 3 | dear | yes | yes | proven |  | wing/corner > centre > centre |
| gear-ball | 109 | 2 | 1 | dear | yes | yes | proven |  | edge+/corner (t) > corner+ |
| gear-barrel | 67 | 3 | 1 | dear | yes | yes | proven |  | corner (t) > gear (t) > corner+ |
| gear-egg | 67 | 3 | 1 | dear | yes | yes | proven |  | corner (t) > gear (t) > corner+ |
| gear-mastermorphix | 74 | 2 | 1 | dear | yes | yes | proven |  | corner (t) > corner+ |
| gear-shift | 7 | 1 | 0 | dear | yes | yes | proven |  | spin (t) |
| geared-mixup | 170 | 2 | 1 | found | yes | yes | proven |  | corner+ (t) > corner+ |
| gigaminx | 953 | 17 | 17 | centres first | yes |  | proven |  | centre > centre > centre > centre > centre > centre > centre > edge+ > edge+ > edge+ > wing > wing > wing > wing > wing > corner+ > corner+ |
| kilominx | 34 | 2 | 2 | dear | yes | yes | proven |  | corner+ > corner+ |
| lanlan-andromeda-cube | 516 | 7 | 7 | dear | yes | yes | cores | changes | edge+ > wing > wing > wing > wing > centre > corner+ |
| lanlan-butterflower-cube | 196 | 5 | 4 | dear | yes | yes | cores | changes | spin (t) > wing > wing > centre > centre |
| lanlan-flower-copter | 201 | 5 | 5 | dear | yes | yes | cores | changes | edge+ > centre > centre > centre > corner+ |
| lanlan-master-clover-cube | 163 | 4 | 3 | dear | yes | yes | cores | changes | spin (t) > centre > centre > centre |
| lanlan-mosaic-cube | 70 | 3 | 2 | dear | yes | yes | proven |  | spin (t) > wing > wing |
| lanlan-sunflower-cube | 203 | 2 | 2 | dear | yes | yes | cores | changes | edge+ > centre |
| limcube-3x3-dreidel | 870 | 8 | 8 | dear | yes | yes | proven |  | edge+ > wing > wing > wing > corner > corner > corner > corner+ |
| limcube-discrete-pyraminx | 154 | 3 | 2 | dear | yes | yes | cores | changes | face (t) > wing > centre |
| limcube-skewby-copter-extreme | 484 | 8 | 7 | dear | yes | yes | cores | changes | face (t) > wing > wing > centre > centre > centre > centre > corner+ |
| maltese | 538 | 4 | 3 | corners first | yes | yes | proven |  | corner+ (t) > edge+ > edge+ > centre |
| master-kilominx | 531 | 10 | 10 | dear | yes | yes | proven |  | wing > wing > wing > wing > wing > centre > centre > centre > corner+ > corner+ |
| master-pyraminx | 48 | 3 | 1 | dear | yes | yes | proven |  | spin/face (t) > edge+ (t) > wing |
| megaminx | 203 | 5 | 5 | dear | yes | yes | proven |  | edge+ > edge+ > edge+ > corner+ > corner+ |
| megaminx-faces | 205 | 5 | 5 | dear | yes | yes | proven |  | edge+ > edge+ > edge+ > corner+ > corner+ |
| mf8-deceth-cube | 705 | 5 | 4 | corners first | yes | yes | found | changes | face (t) > corner+/edge+ > centre > centre > centre |
| mf8-duo-axis-cube | 24 | 1 | 0 | dear | yes | yes | cores | changes | spin (t) |
| mf8-grilles-2 | 423 | 7 | 7 | dear | yes | yes | proven |  | edge+ > wing > wing > wing > wing > centre > corner+ |
| mf8-quantum-cube-v1 | 2472 | 6 | 5 | centres first | yes | yes | cores | changes | face (t) > block > centre > wing > wing > corner+ |
| mf8-quantum-cube-v2 | 1053 | 6 | 4 | dear | yes | yes | cores | changes | face (t) > block (t) > wing > corner > centre > corner+ |
| mf8-quantum-cube-v3 | 5477 | 7 | 5 | corners first | yes | yes | cores | changes | face > block > corner+ > wing > wing (t) > corner (t) > centre |
| mf8-quantum-cube-v4 | 1472 | 6 | 4 | centres first | yes | yes | cores | changes | face > block (t) > centre (t) > corner > wing > corner+ |
| mf8-son-mum-4x4-v1 | 947 | 7 | 6 | dear | yes | yes | cores | changes | wing > wing > centre > centre > centre > centre > corner+ (t) |
| mf8-son-mum-4x4-v2 | 947 | 7 | 6 | dear | yes | yes | cores | changes | wing > wing > centre > centre > centre > centre > corner+ (t) |
| mf8-son-mum-4x4-v3 | 612 | 5 | 3 | dear | yes | yes | cores | changes | face (t) > edge+ > centre > centre > corner+ (t) |
| mf8-son-mum-cube-v1 | 610 | 5 | 3 | dear | yes | yes | cores | changes | face (t) > edge+ > centre > centre > corner+ (t) |
| mf8-son-mum-v2 | 588 | 5 | 3 | dear | yes | yes | cores | changes | face (t) > edge+ > centre > centre > corner+ (t) |
| mf8-sun-cube | 820 | 6 | 6 | dear | yes | yes | cores | changes | edge+ > centre > centre > centre > centre > corner+ |
| mf8-sun-cube-bandaged | 629 | 5 | 5 | dear | yes | yes | cores | changes | wing > centre > centre > centre > corner+ |
| mf8-sunminx | 13378 | 17 | 17 | dear | yes |  | cores | changes | edge+ > edge+ > edge+ > centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > corner+ > corner+ |
| mf8-twins-skewb | 435 | 7 | 6 | dear | yes | yes | cores | changes | wing > wing > centre > centre > centre > centre > corner+ (t) |
| mfjs-meilong-polaris | 424 | 3 | 1 | dear | yes | yes | proven | changes | face (t) > wing > corner+ (t) |
| mfjs-meilong-skewb-mixup-1 | 96 | 3 | 1 | dear | yes | yes | proven | changes | face (t) > centre > corner+ (t) |
| mfjs-meilong-skewb-mixup-2 | 241 | 4 | 2 | dear | yes | yes | found | changes | face (t) > centre > centre > corner+ (t) |
| mfjs-meilong-skewb-mixup-3 | 377 | 5 | 3 | dear | yes | yes | found | changes | face (t) > centre > centre > centre > corner+ (t) |
| moyu-puppet-cube-1 | 90 | 2 | 1 | dear | yes | yes | cores | changes | edge+ > corner (t) |
| moyu-puppet-cube-2 | 74 | 2 | 1 | dear | yes | yes | cores | changes | edge+ > corner (t) |
| petaminx | 4325 | 57 | 57 | centres first | yes |  | proven |  | centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > edge+ > edge+ > edge+ > wing > wing > wing > wing > wing > wing > wing > wing > wing > wing > wing > wing > wing > wing > wing > corner+ > corner+ |
| pg_2x2x2 | 12 | 1 | 0 | dear | yes | yes | proven |  | corner+ (t) |
| pg_3x3x3 | 55 | 2 | 2 | dear | yes | yes | proven |  | edge+ > corner+ |
| pg_4x4x4 | 168 | 4 | 3 | dear | yes | yes | proven |  | wing > wing > centre > corner+ (t) |
| pg_5x5x5 | 273 | 6 | 6 | dear | yes | yes | proven |  | edge+ > wing > wing > centre > centre > corner+ |
| pg_6x6x6 | 548 | 9 | 8 | dear | yes | yes | proven |  | wing > wing > wing > wing > centre > centre > centre > centre > corner+ (t) |
| pitcher-insanity-cube | 28 | 1 | 0 | dear | yes | yes | cores | changes | wing/corner+ (t) |
| pyraminx | 17 | 2 | 0 | dear | yes | yes | proven |  | spin (t) > edge+ (t) |
| skewby_copter_plus_home | 731 | 7 | 7 | dear | yes | yes | cores | changes | wing > wing > centre > centre > centre > centre > corner+ |
| square-1 | 97 | 2 | 0 | dear | yes | yes | proven | changes | wing (t) > corner (t) |
| tangram_extreme | 171 | 4 | 2 | dear | yes | yes | proven |  | spin (t) > block > edge+ (t) > wing |
| tangram_original | 27 | 2 | 0 | dear | yes | yes | proven |  | spin/face/edge+ (t) > corner (t) |
| teraminx | 2334 | 34 | 34 | centres first | yes |  | proven |  | centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > centre > edge+ > edge+ > edge+ > wing > wing > wing > wing > wing > wing > wing > wing > wing > wing > corner+ > corner+ |
| time-machine | 359 | 7 | 6 | corners first | yes |  | proven |  | corner+ (t) > wing > wing > wing > wing > wing > wing |
| yuxin-multi-skewb-cube | 140 | 4 | 2 | dear | yes | yes | proven |  | spin/face (t) > block > centre > corner+ (t) |
