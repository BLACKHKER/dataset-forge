# SPDX-License-Identifier: AGPL-3.0-only
# Licensed under the GNU Affero General Public License version 3. See LICENSE
"""
@Author  ：Zhao
@Date    ： 14:22
@File    ：deduplicate_frames.py
@Description: 在标注前检测完全重复及静止画面，容忍轻微噪声并检查局部变化，将重复图片移到独立目录
@Version 1.3
"""

import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile

import cv2
import numpy as np

from config import load_config, validate_deduplicate_options


EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def natural_key(path):
    """按文件名和数值帧号排序，优先保留靠前的图片"""
    return [int(part) if part.isdigit() else part.casefold()
            for part in re.split(r"(\d+)", path.name)]


def frame_source(path):
    """从抽帧文件名提取视频名，避免跨视频执行静止画面比较"""
    match = re.fullmatch(r"(.+)_frame_\d+_\d+", path.stem)
    return match.group(1) if match else None


def prepare_static_frame(image):
    """在原分辨率轻度降噪，透明或高位深图片仅进行完全重复检测"""
    if image.dtype != np.uint8 or not (image.ndim == 2 or
                                      (image.ndim == 3 and image.shape[2] == 3)):
        return None
    return cv2.GaussianBlur(image, (5, 5), 0)


def static_difference(reference, current, pixel_noise_threshold, block_size):
    """统计明显变化像素的全图占比及各局部块的最大占比"""
    difference = cv2.absdiff(reference, current)
    if difference.ndim == 3:
        difference = difference.max(axis=2)
    changed = difference > pixel_noise_threshold
    height, width = changed.shape
    rows = np.arange(0, height, block_size)
    columns = np.arange(0, width, block_size)
    counts = np.add.reduceat(
        np.add.reduceat(changed.astype(np.int32), rows, axis=0), columns, axis=1,
    )
    # 边缘不足一个完整块时，按实际像素数计算比例
    areas = np.minimum(block_size, height - rows)[:, None] * np.minimum(block_size, width - columns)
    return float(changed.mean()), float((counts / areas).max())


def validate_directories(images_dir, duplicates_dir):
    """隔离目录不能与输入目录相同或互相包含"""
    if not images_dir.is_dir():
        raise NotADirectoryError("图片目录不存在：{}".format(images_dir))
    if (images_dir == duplicates_dir or images_dir in duplicates_dir.parents
            or duplicates_dir in images_dir.parents):
        raise ValueError("重复帧目录与图片目录不能相同或互相包含")


def move_duplicates(duplicates, duplicates_dir):
    """为本次运行创建独立批次并记录原路径，移动失败时保留恢复线索"""
    duplicates_dir.mkdir(parents=True, exist_ok=True)
    batch = Path(tempfile.mkdtemp(prefix="batch_", dir=str(duplicates_dir)))
    (batch / "images").mkdir()
    manifest_path = batch / "manifest.jsonl"
    with manifest_path.open("x", encoding="utf-8") as manifest:
        for item in duplicates:
            image = Path(item["image"])
            image_out = batch / "images" / image.name
            record = dict(item, image_destination=str(image_out))
            # 移动前记录完整路径，异常中断后仍可查看已计划的操作
            manifest.write(json.dumps(dict(record, status="planned"), ensure_ascii=False) + "\n")
            manifest.flush()
            if image_out.exists():
                raise FileExistsError("隔离目录存在同名文件，停止移动：{}".format(batch))
            shutil.move(str(image), str(image_out))
            manifest.write(json.dumps(dict(record, status="moved"), ensure_ascii=False) + "\n")
            manifest.flush()
    return batch


def deduplicate_frames(images_dir, duplicates_dir, dry_run=False, mode="static",
                       pixel_noise_threshold=12, max_changed_ratio=0.003,
                       block_size=32, max_block_changed_ratio=0.5):
    """先检测完全重复，再与同一视频最近保留画面比较，不读取或处理标注"""
    validate_deduplicate_options(dry_run, mode, pixel_noise_threshold,
                                 max_changed_ratio, block_size, max_block_changed_ratio)
    images_dir = Path(images_dir).resolve()
    duplicates_dir = Path(duplicates_dir).resolve()
    validate_directories(images_dir, duplicates_dir)
    images = sorted(
        (path for path in images_dir.iterdir()
         if path.is_file() and not path.is_symlink() and path.suffix.lower() in EXTENSIONS),
        key=lambda path: (natural_key(path), path.name),
    )
    if not images:
        raise ValueError("图片目录中没有支持的图片：{}".format(images_dir))

    retained = {}
    reference = None
    duplicates = []
    skipped = 0
    for image_path in images:
        try:
            data = image_path.read_bytes()
            image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        except (OSError, cv2.error) as exc:
            print("跳过无法读取的图片：{}，{}".format(image_path.name, exc))
            skipped += 1
            continue
        if image is None:
            print("跳过损坏或无法解码的图片：{}".format(image_path.name))
            skipped += 1
            continue

        # 使用完整像素计算指纹，尺寸、通道和位深也必须一致
        digest = hashlib.sha256(image.tobytes()).digest()
        fingerprint = (image.shape, image.dtype.str, digest)
        match = retained.get(fingerprint)
        reason = "exact"
        changed_ratio = None
        block_changed_ratio = None
        source = frame_source(image_path)
        prepared = prepare_static_frame(image) if mode == "static" else None
        if (match is None and prepared is not None and reference is not None
                and reference[0] == source and reference[2].shape == prepared.shape):
            changed_ratio, block_changed_ratio = static_difference(
                reference[2], prepared, pixel_noise_threshold, block_size,
            )
            if changed_ratio <= max_changed_ratio and block_changed_ratio <= max_block_changed_ratio:
                match = reference[1]
                reason = "static"
        if match is None:
            retained[fingerprint] = image_path
            reference = (source, image_path, prepared) if prepared is not None else None
            continue
        if reason == "exact":
            # 完全相同的画面可更新参考，静止近似匹配不更新以免变化逐帧累积
            reference = (source, match, prepared) if prepared is not None else None

        duplicates.append({
            "image": str(image_path),
            "kept_image": str(match),
            "reason": reason,
            "match_type": "decoded_pixels" if reason == "exact" else "local_pixel_difference",
            "changed_ratio": changed_ratio,
            "max_block_changed_ratio": block_changed_ratio,
        })
        print("{}：{} -> 保留 {}{}".format(
            "完全重复" if reason == "exact" else "静止重复",
            image_path.name, match.name,
            "" if reason == "exact" else "，全图变化 {:.3%}，最大局部变化 {:.2%}".format(
                changed_ratio, block_changed_ratio,
            ),
        ))

    batch = None
    if duplicates and not dry_run:
        batch = move_duplicates(duplicates, duplicates_dir)
    print("扫描 {} 张，保留 {} 张，重复 {} 张，跳过 {} 张".format(
        len(images), len(retained), len(duplicates), skipped,
    ))
    if dry_run:
        print("当前为预览模式，未移动文件")
    elif batch is not None:
        print("重复图片已移动到：{}".format(batch))
    return {"retained": len(retained), "duplicates": duplicates,
            "skipped": skipped, "batch_dir": str(batch) if batch else None}


if __name__ == "__main__":
    try:
        settings = load_config("deduplicate")
        deduplicate_frames(
            settings["images_dir"], settings["duplicates_dir"],
            settings["dry_run"],
            mode=settings["mode"], pixel_noise_threshold=settings["pixel_noise_threshold"],
            max_changed_ratio=settings["max_changed_ratio"], block_size=settings["block_size"],
            max_block_changed_ratio=settings["max_block_changed_ratio"],
        )
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
