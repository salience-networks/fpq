# YOLO26 task datasets: validation data for all seven task families

Status: complete (2026-12-13). Ultralytics 8.4.234, torch 2.15.0+cpu, checkpoints `models/yolo26n-*.pt`.
All reference runs are fp32 PyTorch on CPU through Ultralytics' own validator (`YOLO(model).val(...)`), 6 intra-op
threads, while other jobs shared the CPU. Runtimes in `research/results/tasks_ref_fp32.jsonl` only record how long a
run took. They are not latency measurements.

## Summary

| Task | Docs benchmark | Prepared here | Images | fp32 n-scale here | Docs n-scale | Comparable to docs? |
|---|---|---|---|---|---|---|
| Detection | COCO val2017 | already in place (`research/eval/coco_val.yaml`) | 5000 | 40.8 NMS head (`rect=True`) / 40.3 E2E (`rect=False`), both from `map.jsonl` | 40.9 NMS / 40.1 E2E | yes |
| Instance seg | COCO val2017, box / mask mAP50-95 E2E | `datasets/coco-seg` (polygons converted from the local COCO JSON) | 5000 | 39.7 / 33.7 (`rect=False`); 39.8 / 33.9 with the docs' `rect=True` | 39.6 / 33.9 | yes |
| Pose | COCO val2017 keypoints, mAP50-95 E2E | `datasets/coco-pose` (Ultralytics pose labels, val only) | 2346 | 56.9 (`rect=False`); 57.2 with the docs' `rect=True` | 57.2 | yes |
| OBB | DOTAv1 **test**, multi-scale, DOTA server | DOTAv1 **val**, 1024 crops (`datasets/DOTAv1-split`) | 5297 crops (458 images) | 45.4 mAP50-95 / 71.6 mAP50 (val crops) | 52.4 / 78.9 (test) | no: other split and protocol |
| Classification | ImageNet val, top-1 / top-5 | **ImageNetV2 MatchedFrequency** (ImageNet is gated) | 10000 | 58.2 / 80.6 | 71.4 / 90.1 | no: other test set |
| Semantic | Cityscapes val, mIoU | **cityscapes8** sample (Cityscapes is gated) + 200 unlabeled street crops | 4 (+200) | 73.5 mIoU (4 images, Cityscapes train-split frames) | 78.3 (500 images) | no: smoke test only |
| Depth | NYU Depth V2, Eigen test | NYU Eigen test split (`datasets/nyu-depth-png`) | 654 | delta1 0.783, AbsRel 0.156, RMSE 0.570 | delta1 0.783 single-scale (0.882 with TTA) | delta1 yes; AbsRel/RMSE no (docs use TTA) |

Bottom line: on the official data and with the docs settings (`rect=True`, `nms=False`), instance segmentation
(39.8 / 33.9 against 39.6 / 33.9), pose (57.2 / 83.3, exact) and depth (single-scale delta1 0.783, exact) reproduce
the docs to within 0.2 points. OBB, classification and semantic segmentation run on public stand-ins, because the docs data are
either a different split (DOTA test) or registration-gated (ImageNet, Cityscapes). The pipelines are proven, but
their absolute numbers must not be compared with the docs tables.

How to rebuild and rerun (every script is idempotent and only downloads an archive when its dataset folder is
missing):

```
toolchain/py/Scripts/python.exe -I research/eval/data/prepare_coco_seg.py
toolchain/py/Scripts/python.exe -I research/eval/data/prepare_coco_pose.py
toolchain/py/Scripts/python.exe -I research/eval/data/prepare_dota_val.py
toolchain/py/Scripts/python.exe -I research/eval/data/prepare_imagenetv2.py
toolchain/py/Scripts/python.exe -I research/eval/data/prepare_semantic.py
toolchain/py/Scripts/python.exe -I research/eval/data/prepare_nyu_depth.py
toolchain/py/Scripts/python.exe -I research/eval/data/run_tasks_ref_fp32.py --runs seg,pose,obb,cls,sem,depth --threads 6
```

Ultralytics run folders, including COCO `predictions.json` (328 MB for segmentation), go to
`artifacts/tasks_ref_runs/` unless the environment variable `TASKS_REF_RUNS` points elsewhere. This session's run
folders were kept in the session scratchpad.

## 1. Detection (already in place, not rerun)

`research/eval/coco_val.yaml` points at `datasets/coco` (box labels, 5000 images, `annotations/instances_val2017.json`).
`research/results/map.jsonl` holds the existing fp32 records:

- `variant: fp32`, 5000 images, `rect: 1`: 0.408 mAP50-95 with the default one-to-many head plus NMS. That matches the
  docs' non-E2E column (40.9).
- `variant: e2e_fp32_torch`, 5000 images, `rect: 0`: 0.403. Compare it with the docs' E2E column (40.1).

With Ultralytics' validator, `nms=False` selects the E2E head.

## 2. Instance segmentation: COCO val2017

- **Source:** `datasets/coco/annotations/instances_val2017.json`, the official COCO 2017 annotations, already on disk.
  Nothing was downloaded. License: the COCO annotations are CC BY 4.0. The images are Flickr images under the
  Flickr terms of use.
- **Prepared** (`research/eval/data/prepare_coco_seg.py`):
  - `datasets/coco-seg/labels/val2017` (15 MB): Ultralytics `convert_coco(use_segments=True, cls91to80=True)`
    polygons, 36,335 instances. That is every non-crowd instance in the JSON. The 446 `iscrowd` regions are skipped,
    as Ultralytics' converter does, and 48 images have no objects. Multi-part objects become one joined polygon.
  - `datasets/coco-seg/images/val2017`: 5000 NTFS hard links to `datasets/coco/images/val2017` (no extra disk).
  - `datasets/coco-seg/annotations/instances_val2017.json`: hard link to the same JSON.
  - `val2017.txt` (all 5000 images) and `val2017_yololabels.txt` (the same list).
- **Label checks:** all 4952 label files have the same class sequence as the existing box-only labels in
  `datasets/coco/labels`. Polygon extents match the COCO boxes of the same instances (median IoU 1.000, 5th
  percentile 0.9999).
- **YAMLs:**
  - `research/eval/data/coco-seg-val.yaml`: a list named `val2017.txt` plus the JSON switches Ultralytics to scoring
    against the official COCO annotations (faster-coco-eval, which also forces `save_json`). This is how the docs
    numbers are produced.
  - `research/eval/data/coco-seg-val-yololabels.yaml`: Ultralytics' own matcher scores against the converted
    polygons. Use this for any harness that only has the YOLO labels.

| Run | Settings | Box mAP50-95 | Mask mAP50-95 | Box / mask mAP50 |
|---|---|---|---|---|
| `seg` | 640, `rect=False`, `nms=False` (E2E), COCO JSON | **39.67** | **33.75** | 55.49 / 52.85 |
| `seg-yololabels` | as `seg`, scored on the converted polygons | 39.20 | 33.67 | 54.81 / 53.11 |
| `seg-rect` | docs CLI defaults (`rect=True`, batch 16), `nms=False`, COCO JSON | **39.81** | **33.88** | 55.66 / 52.92 |
| docs n | COCO val2017, E2E | 39.6 | 33.9 | - |

With the docs settings, mask mAP matches the docs (33.88 against 33.9) and box mAP is 0.2 higher. The fixed square
input (`rect=False`) costs 0.1 to 0.15 mAP.

The converted labels agree with the official JSON to within 0.5 box and 0.1 mask mAP. The small box gap comes from
crowd regions: the JSON path treats them as ignore regions, while the YOLO labels have none, so detections on crowds
count as false positives there. Ultralytics' matcher also interpolates differently from COCOeval.

## 3. Pose: COCO val2017 person keypoints

- **Source:** the archive Ultralytics' `coco-pose.yaml` downloads,
  `https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels-pose.zip` (39.5 MB). Only its val2017
  members were extracted. The 19 GB of COCO train images that `coco-pose.yaml` would also fetch were not downloaded.
  License: the labels derive from the COCO annotations (CC BY 4.0) and are redistributed by Ultralytics.
- **Prepared** (`prepare_coco_pose.py`), in `datasets/coco-pose`:
  - `labels/val2017`: 2346 label files with 6352 persons and 68,215 labeled keypoints. These counts equal the
    official JSON's non-crowd persons with at least one keypoint, and the images that have them.
  - `annotations/person_keypoints_val2017.json`, the official COCO keypoint annotations.
  - 2346 hard-linked images.
  - `val2017.txt`, Ultralytics' list of val images that contain labeled persons.
- **YAMLs:** `research/eval/data/coco-pose-val.yaml` (scored against the JSON, as the docs are) and
  `coco-pose-val-yololabels.yaml` (scored against the YOLO labels). Both use `kpt_shape [17, 3]` and the same
  `flip_idx` as Ultralytics' `coco-pose.yaml`.

| Run | Settings | Pose mAP50-95 | Pose mAP50 |
|---|---|---|---|
| `pose` | 640, `rect=False`, `nms=False`, COCO JSON | **56.85** | 82.49 |
| `pose-yololabels` | as `pose`, scored on the YOLO labels | 56.75 | 82.12 |
| `pose-rect` | docs command (`yolo pose val data=coco-pose.yaml nms=False`: `rect=True`, batch 16) | **57.18** | **83.35** |
| docs n | COCO val2017 keypoints, E2E | 57.2 | 83.3 |

With the docs command settings, the docs number is reproduced exactly. The fixed square input (`rect=False`) costs
0.3 mAP.

The box metrics in the two scoring paths differ (50.0 vs 65.8 box mAP50-95) for a known reason. The JSON path scores
boxes against every annotated person, including those with no labeled keypoints, which the YOLO pose labels leave
out. The pose metric, which is the docs metric, agrees.

## 4. Oriented boxes: DOTAv1 val, 1024 crops

- **Source:** the archive Ultralytics' `DOTAv1.yaml` downloads,
  `https://github.com/ultralytics/assets/releases/download/v0.0.0/DOTAv1.zip` (1.99 GB). It is the only archive that
  YAML offers, and it combines train (1411), val (458) and test (937) images. It was downloaded whole, only the val
  members were extracted, and the archive was then deleted. License: DOTA images and annotations are for academic use
  only, and commercial use is prohibited (DOTA site). The Google Earth images are also subject to Google Earth's
  terms.
- **Prepared** (`prepare_dota_val.py`):
  - `datasets/DOTAv1` (320 MB):
    - `images/val`: 458 PNGs, 353 to 13,383 px per side.
    - `labels/val`: YOLO OBB labels with 28,853 objects (the 'difficult' flag is dropped).
    - `labels/val_original`: DOTA-format labels, in which 1909 objects are marked difficult.
  - `datasets/DOTAv1-split` (1.19 GB): `ultralytics.data.split_dota.split_images_and_labels` with
    `split_trainval`'s defaults (crop 1024, gap 200, rate 1.0, objects kept at IoF >= 0.7 and clipped to the crop).
    It holds 5297 crops (3066 with objects) and 55,804 crop instances, at most 616 in one crop.
- **YAML:** `research/eval/data/dota-val.yaml` (val: `DOTAv1-split/images/val`).

| Run | Settings | mAP50-95 | mAP50 |
|---|---|---|---|
| `obb` | 1024, `rect=False`, `nms=False`, conf 0.01, max_det 616 (auto-raised) | **45.4** | **71.6** |
| docs n | DOTAv1 **test**, multi-scale, merged, DOTA server | 52.4 | 78.9 |

Per class (mAP50-95), the sizes look plausible: tennis court 0.84, plane 0.70, ship 0.61, large vehicle 0.55,
small vehicle 0.42, bridge 0.20.

Not comparable. The docs number is on the test split with multi-scale inference, after merging crop detections back
to full images, scored by the DOTA evaluation server, which ignores difficult objects. Here, Ultralytics scores each
val crop on its own, at one scale, and counts difficult objects as ground truth. The run proves that the crops and
labels are right. Use it as the fp32 reference for int8 comparisons on the same crops.

## 5. Classification: ImageNetV2 instead of ImageNet val

- **Why a substitute:**
  - Ultralytics' `ImageNet.yaml` runs `data/scripts/get_imagenet.sh`, which wgets
    `https://image-net.org/data/ILSVRC/2012/ILSVRC2012_img_val.tar` (6.3 GB).
  - image-net.org serves the ILSVRC2012 files only to logged-in users who have accepted its terms of access. This
    was confirmed by web search, because the site itself was unreachable from this machine (TCP connect timeout on
    port 443).
  - So the official val set was not obtained, and no credentials were used.
- **Source:** ImageNetV2 MatchedFrequency (Recht, Roelofs, Schmidt, Shankar, ICML 2019), from the location the authors'
  repository (github.com/modestyachts/ImageNetV2) links to:
  `https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/main/imagenetv2-matched-frequency.tar.gz`.
  - Size: 1.26 GB, a plain tar despite the name.
  - Its SHA-256 equals the hash Hugging Face publishes for the file.
  - Contents: 10,000 images, 10 per class, in folders 0-999 by standard ImageNet class index.
  - License: the repository code is MIT. The images come from Flickr and may be used on the same terms as ImageNet
    (non-commercial research and education).
- **Prepared** (`prepare_imagenetv2.py`), in `datasets/imagenetv2-mf` (1.19 GB):
  - `val/<wnid>/`: archive folder i goes to the wnid of class i of `yolo26n-cls.pt`. Ultralytics maps wnid folders
    to model classes by name, so the folder order does not matter.
  - `train/`: 1000 empty folders plus one synthetic gray PNG, because `check_cls_dataset()` refuses a dataset without
    a non-empty train split. It is not training data, and `README.txt` says so.
  - `research/eval/data/imagenetv2-mf-classmap.csv` lists index, archive folder, wnid, Ultralytics name and
    torchvision name for all 1000 classes.
- **Class-mapping check (all passed):**
  - the checkpoint stores 1000 wnids in sorted order, identical to the key order of Ultralytics' `ImageNet.yaml` map,
    and the names the loaded model reports equal the map's names;
  - the map's simple names agree index by index with torchvision's ImageNet category list (the standard 0-999 order
    that ImageNetV2's folder numbers follow): 998 exact and 1000 word-overlap matches, against 0 when shifted by one
    index;
  - empirically, per-class top-1 has a median of 6/10, only 4 classes get 0/10, and 34 get 10/10. A wrong mapping
    would put almost every class at 0/10.

| Run | Settings | top-1 | top-5 |
|---|---|---|---|
| `cls` | 224 (`classify_transforms`: short side 224 then center crop), batch 64 | **58.2** | **80.6** |
| docs n | ImageNet val (50,000 images) | 71.4 | 90.1 |

The 13.2-point top-1 gap is the known ImageNet-to-ImageNetV2 shift (the authors report 11-14 point drops on
MatchedFrequency). It does not indicate a pipeline error. Absolute accuracy here must not be compared with
ImageNet-val numbers, but int8 against fp32 on this set is a valid comparison.

## 6. Semantic segmentation: cityscapes8 smoke test and a street-scene fidelity set

- **Cityscapes is registration-gated** (cityscapes-dataset.com accounts), so it was not obtained. A full Cityscapes
  mIoU (docs: val, 500 images, 1024x2048) is not possible here.
- **cityscapes8:**
  - Source: the archive of Ultralytics' `cityscapes8.yaml`, which is the semantic task's TASK2DATA default,
    `https://github.com/ultralytics/assets/releases/download/v0.0.0/cityscapes8.zip` (17.5 MB).
  - Contents: 4 "val" and 4 "train" images at 1024x2048, with labelId masks mapped to the 19 train classes by the
    YAML's `label_mapping`. License: Cityscapes terms (non-commercial).
  - All 8 are `aachen_00000x_000019` frames. Aachen belongs to the Cityscapes **train** split; Cityscapes val is
    Frankfurt, Lindau and Munster. So the "val" images are most likely in the model's training data, and the
    score is not a held-out measurement.
  - YAML: `research/eval/data/cityscapes8-val.yaml`.

| Run | Settings | mIoU | pixel acc |
|---|---|---|---|
| `sem` | docs command `imgsz=2048` (rect=True): 1024x2048 input, batch 1 | **73.5** | 97.5 |
| `sem-1024` | training imgsz 1024, `rect=False` (square letterbox, 512x1024 content, scored at that size) | 61.0 | 96.5 |
| docs n | Cityscapes val, 500 images, imgsz 2048 | 78.3 | - |

Only 16 of the 19 classes occur in the 4 images, and some occur in tiny areas. For example, motorcycle covers 1790
pixels and gets IoU 0.05. Per-class IoUs are in the JSONL. The run proves that the masks, label mapping and validator
path work. It is not a benchmark: there are only 4 images, and they are likely training images.

- **Street-fidelity set (no labels), for int8 against fp32 class maps.** Built by `prepare_semantic.py`:
  `datasets/street-fidelity/images/*.png` (200 PNGs, 71 MB), with `sources.csv` (COCO id, crop box, object counts)
  and the list `research/eval/data/street-fidelity-200.txt`.
  - Selection, deterministic, from landscape COCO val2017 images, filled in tier order and by image id within a
    tier:
    - 55 images with a car, a traffic light and a person (only 58 landscape images in all of val2017 qualify, and 3
      of them fail the crop filter);
    - 89 with a vehicle and street furniture (traffic light, stop sign, hydrant or parking meter), which is all that
      qualify;
    - 56 of the 124 that qualify with a car and a person, where vehicle boxes cover at least 5% of the image.
  - Each image is cropped to H:W = 1:2 (172 of them are 640x320). The crop slides to keep street-object boxes,
    keeping 96.6% of their area on average.
  - The crops are not upscaled. Run them with `rect=True` at imgsz 1024 or 2048 to get 512x1024 or 1024x2048
    inputs without padding.
  - fp32 sanity check (`check_street_fidelity.py`, imgsz 1024, 512x1024 inputs, 6 threads):
    - pixel shares of the predicted maps: building 23.5%, road 16.9%, vegetation 14.2%, car 9.7%, sky 8.7%,
      person 7.3%, bus 4.3%, sidewalk 3.0%;
    - all 19 classes occur;
    - images in which a class covers more than 0.1% of pixels: road 188/200, building 191, car 173, pole 156,
      person 144, sidewalk 139, traffic sign 122, traffic light 44, rider 27, train 9.

    The set therefore exercises the street classes the int8-against-fp32 comparison needs. Rare classes (train,
    rider, motorcycle) cover few pixels, so judge them by per-class agreement, not by their pixel share.

## 7. Depth: NYU Depth V2, Eigen test split

- **Source:** the archive Ultralytics' `nyu-depth.yaml` downloads,
  `https://github.com/ultralytics/assets/releases/download/v0.0.0/nyu-depth-png.zip`. It is 441.5 MB, although the
  YAML comment says about 1.5 GB. It is a combined archive with 795 train and 654 val images. Only val (the 654-image
  Eigen test split) was extracted, and the archive was then deleted. License: the NYU page states no license and asks
  users to cite Silberman et al., ECCV 2012.
- **Prepared** (`prepare_nyu_depth.py`): `datasets/nyu-depth-png/{images,depth}/val` (194 MB). It holds 654 RGB
  images at 640x480 and 654 uint16 depth PNGs in millimetres. The depth maps are dense (no holes) and range from
  0.71 to 9.98 m.
- **YAML:** `research/eval/data/nyu-depth-val.yaml`. It has the same keys as Ultralytics' `nyu-depth.yaml` (`nc 1`,
  `depth_scale 1000`, no `max_depth`).

| Run | Settings | delta1 | AbsRel | RMSE (m) | delta2 / delta3 | SILog |
|---|---|---|---|---|---|---|
| `depth` | 768x768 stretch, single-scale, per-image median alignment | **0.783** | 0.156 | 0.570 | 0.933 / 0.977 | 20.5 |
| docs n, single-scale | imgsz 768, no TTA, median alignment | 0.783 | not published | not published | - | - |
| docs n, table | multi-scale + flip TTA, log-least-squares alignment | 0.882 | 0.109 | 0.414 | - | - |

Single-scale delta1 matches the docs. The table's AbsRel and RMSE come from the TTA protocol, which stock Ultralytics
validation cannot run: with `augment=True` the depth model falls back to single-scale, because the depth head is not
a `Detect` head. So no AbsRel or RMSE reference exists for single-scale.

## Validator settings that matter

These come from reading the Ultralytics 8.4.234 code and from the values each run actually used, which are recorded
in the JSONL under `resolved`.

- **Head selection (`nms`).** `nms=False` selects the one-to-one (E2E) head, which the docs E2E columns use (the
  pose and OBB docs commands say `nms=False`). The default `nms=None` keeps the checkpoint's one-to-many head with
  NMS (IoU 0.7), which is the detection docs' non-E2E column. All detection-style runs here use `nms=False`.
- **`rect`.**
  - `YOLO.val()` defaults to `rect=True`, so the docs commands ran with rectangular batches.
  - The primary runs here use `rect=False`: a fixed square input, like a static-shape int8 engine. The `-rect` rows
    show what that costs.
  - Depth ignores `rect`, because validation always stretches to imgsz x imgsz.
  - Classification ignores it too (resize, then center crop).
  - For semantic segmentation, `rect` decides between 1024x2048 (rect) and a padded square.
- **`imgsz`.** If it is not passed, the checkpoint's training size is used (640; 1024 for OBB and semantic; 224 for
  classification; 768 for depth). The docs semantic number uses `imgsz=2048`, which is not the training size.
- **`conf` / `max_det`.**
  - Validation `conf` defaults to 0.001 (0.01 for OBB).
  - `max_det` defaults to 300, but when unset the validator raises it to the largest object count in the dataset.
    On the DOTA crops that is 616.
  - The E2E head takes the top `max_det` candidates.
- **COCO JSON scoring.** If the val list is named `val2017.txt`, sits under a path containing `coco`, and
  `annotations/instances_val2017.json` (or `person_keypoints_val2017.json` for pose) exists, then the validator:
  - scores in original pixels against the official JSON, so crowd regions are ignore regions;
  - forces `save_json` and reports faster-coco-eval's AP (faster-coco-eval 1.8.1 is installed; nothing was
    installed).

  Otherwise it uses its own matcher on the YOLO labels. The `*-yololabels` YAMLs exist to choose the second path.
- **Semantic.** Ground-truth masks are resized with the image (nearest) and scored at network resolution.
  Letterbox padding is filled with 255 and ignored, as are the Cityscapes void pixels. mIoU is averaged over the
  classes present.
- **Depth.**
  - Metrics are averaged per image after per-image median scale alignment.
  - Ground truth is valid in (0.001, 100) m, because the YAML has no `max_depth`. No Eigen crop is applied.
  - TTA is not available in stock val (see above).
- **Threads.** `select_device('cpu')` calls `torch.set_num_threads(NUM_THREADS)`, which is 8 on this machine and
  silently overrides an earlier `torch.set_num_threads(6)`. `run_tasks_ref_fp32.py` therefore pins Ultralytics'
  `NUM_THREADS`. Every record shows `torch_threads_during_val: 6`. On CPU, Ultralytics forces `workers=0`.
- **Privacy and installs.** All scripts set `YOLO_OFFLINE=true` (no Ultralytics telemetry or online checks; the
  settings file has `sync: true`) and `YOLO_AUTOINSTALL=false`.

## Limitations

1. **Classification is not on ImageNet val.** ImageNet is registration-gated, so ImageNetV2-MF (10,000 images)
   stands in. Absolute accuracy is about 13 points lower than on ImageNet val, and only relative (int8 against fp32)
   comparisons carry over.
2. **Semantic segmentation has no real benchmark.**
   - Cityscapes is registration-gated. cityscapes8 has 4 labelled "val" images: a smoke test with high variance in
     which 3 classes are absent. The images are Aachen frames from the Cityscapes train split, so they are probably
     not held out.
   - The 200-image fidelity set has no labels and is COCO imagery (mixed viewpoints, at most 640 px wide), not
     Cityscapes dash-cam frames. It supports agreement metrics only (pixel agreement, mIoU of int8 maps against fp32
     maps).
3. **OBB is not the docs protocol.** It runs on the val split, not test; on single-scale crops, not multi-scale
   merged full images; scored by Ultralytics, not the DOTA server; with difficult objects counted (1909 of 28,853).
   Objects cut by crop borders are kept at IoF >= 0.7 and clipped.
4. **Pose list.** Like the docs, the pose list has 2346 images, those with labeled persons. The official COCO keypoint
   protocol scores all 5000 val images.
5. **Depth.**
   - Only single-scale delta1 has a docs reference. The docs AbsRel and RMSE need TTA with log-least-squares
     alignment, which the stock validator does not implement.
   - Metrics use median alignment, no Eigen crop, and max depth 100 m (the NYU ground truth ends at 10 m).
6. **Instance-segmentation labels.** The labels join multi-part objects into one polygon and skip crowd regions. The
   docs-path runs score against the JSON and are not affected; `seg-yololabels` is (see its row).
7. **Numerics.** These are fp32 CPU runs; the docs used GPUs. Differences of a few tenths of a point are expected.
8. **Archives deleted.** After extraction and validation, the downloaded archives were deleted. DOTAv1.zip and
   nyu-depth-png.zip also contained train data, and coco2017labels-pose.zip contained train labels. The prepare
   scripts fetch them again (with size checks) only if a dataset folder is missing. Sizes and SHA-256 are below.

## Files

- Datasets:
  - `datasets/coco-seg`, `datasets/coco-pose` (hard-linked images);
  - `datasets/DOTAv1`, `datasets/DOTAv1-split`;
  - `datasets/imagenetv2-mf`;
  - `datasets/cityscapes8`, `datasets/street-fidelity`;
  - `datasets/nyu-depth-png`.

  These scripts and runs did not modify `datasets/coco`. Its label files are unchanged (the newest is from 2022).
  Ultralytics' label cache `datasets/coco/labels/val2017.cache` was rewritten at 07:21 by a detection run outside
  this work. The runs here wrote their caches under `coco-seg/labels` (07:17) and `coco-pose/labels` (07:15).
  Together the new folders take about 3.0 GB of disk; the hard-linked COCO images add nothing.

  Between 07:05 and 07:07, the TASK2DATA sample folders `coco8`, `coco8-seg`, `coco8-pose`, `dota8`, `imagenet10`
  and `depth8-png` (about 4 MB in total) also appeared under `datasets/`, created by Ultralytics' default-data
  downloads. None of the scripts here references them. They most likely come from another agent's runs that used
  default data, and they were left in place.
- YAMLs and lists in `research/eval/data/`:
  - `coco-seg-val.yaml`, `coco-seg-val-yololabels.yaml`;
  - `coco-pose-val.yaml`, `coco-pose-val-yololabels.yaml`;
  - `dota-val.yaml`;
  - `cityscapes8-val.yaml`, `street-fidelity-200.txt`;
  - `nyu-depth-val.yaml`;
  - `imagenetv2-mf-classmap.csv`. Classification takes the folder `datasets/imagenetv2-mf` directly, with no YAML.
- Scripts in `research/eval/data/`:
  - `prepare_coco_seg.py`, `prepare_coco_pose.py`, `prepare_dota_val.py`, `prepare_imagenetv2.py`,
    `prepare_semantic.py`, `prepare_nyu_depth.py`;
  - `run_tasks_ref_fp32.py` (the reference validations);
  - `check_street_fidelity.py`.
- Results: `research/results/tasks_ref_fp32.jsonl`, one line per run. Each line holds:
  - the requested and resolved settings;
  - the image count;
  - the full metrics dict;
  - per-class IoU for semantic, and the per-class top-1 summary for classification;
  - the docs n-scale values;
  - the runtime.

## Downloads (total 3.75 GB)

| Archive (official source) | Bytes | SHA-256 | Kept |
|---|---|---|---|
| Ultralytics `coco2017labels-pose.zip` (coco-pose.yaml) | 39,493,254 | `a088116a01f10202d3697467a1d43b26c1cfe3f76dc997ac3f57f6a0c0bece86` | val2017 labels + keypoint JSON |
| Ultralytics `cityscapes8.zip` (cityscapes8.yaml) | 17,548,180 | `ece03d0c49df70cfa5463919f1e4e7420c545dd91d4af581e144bb422c8d3bb5` | all (8 images) |
| Ultralytics `nyu-depth-png.zip` (nyu-depth.yaml) | 441,534,962 | `860b5afa33b86fb74a7b65035338e8d443f10ef04419cd2f435947adbbb0aa7f` | val (654) |
| ImageNetV2 `imagenetv2-matched-frequency.tar.gz` (authors' HF repo) | 1,264,079,360 | `f0c37fdf925916b19ea1323cd9a2208cdb6959ba2c32eef2a7fc393835c9ca7c` | all (10,000) |
| Ultralytics `DOTAv1.zip` (DOTAv1.yaml) | 1,988,510,024 | `59e84c52a8e7ee0ba89ee0679dc2a95833d6a11d0debba20ca01cbb11d58b816` | val (458) |

No COCO or DOTA train or test images were kept, no ImageNet or Cityscapes data were obtained, and no credentials were
used.
