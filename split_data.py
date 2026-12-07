# SPDX-License-Identifier: AGPL-3.0-only
# Licensed under the GNU Affero General Public License version 3. See LICENSE
"""
@Author  ：BLACKHKER
@Date    ：2024/7/18 15:26
@File    ：split_data.py
@Description: 按同名图片和 YOLO TXT 标签划分训练集、验证集、测试集
@Version 1.1
"""
import math
import random
import shutil
from pathlib import Path

from config import load_config


def split_data(file_path, xml_path, new_file_path, train_rate, val_rate, test_rate):
    """先校验并按文件名配对，再复制到空的输出目录；不修改原始数据"""
    rates = (train_rate, val_rate, test_rate)
    if not all(math.isfinite(rate) and 0 <= rate <= 1 for rate in rates):
        raise ValueError("划分比例必须是 0～1 之间的有限数值")
    if not math.isclose(sum(rates), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("train_rate、val_rate、test_rate 的总和必须为 1")

    image_dir = Path(file_path).resolve()
    label_dir = Path(xml_path).resolve()  # 保留旧参数名，实际读取 YOLO TXT 标签
    output_dir = Path(new_file_path).resolve()
    for source_dir in (image_dir, label_dir):
        if not source_dir.is_dir():
            raise NotADirectoryError(f"源目录不存在：{source_dir}")
        if output_dir == source_dir or source_dir in output_dir.parents or output_dir in source_dir.parents:
            raise ValueError("输出目录与源目录不能相同，也不能互相包含")
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(f"输出目录必须为空，避免混入旧划分或缓存：{output_dir}")

    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = sorted(
        (path for path in image_dir.iterdir() if path.is_file() and path.suffix.lower() in extensions),
        key=lambda path: path.name.lower(),
    )
    if not images:
        raise ValueError(f"图片目录为空或没有支持的图片：{image_dir}")

    pairs = []
    stems = set()
    missing = []
    for image in images:
        stem = image.stem.lower()
        if stem in stems:
            raise ValueError(f"存在同名但扩展名不同的图片，无法唯一对应标签：{image.name}")
        if stem == "classes":
            raise ValueError("图片不能命名为 classes，以免将 classes.txt 类别列表当成标签")
        stems.add(stem)
        label = label_dir / (image.stem + ".txt")
        if not label.is_file():
            missing.append(image.name)
        else:
            pairs.append((image, label))
    if missing:
        raise FileNotFoundError(f"{len(missing)} 张图片缺少同名 TXT 标签：{', '.join(missing)}")

    # 只打乱已配好的图片/标签对，忽略 classes.txt 和其他无关文件
    random.Random(0).shuffle(pairs)
    total = len(pairs)
    train_end = int(train_rate * total)
    val_end = total if test_rate == 0 else int((train_rate + val_rate) * total)
    splits = {
        "train": pairs[:train_end],
        "val": pairs[train_end:val_end],
        "test": pairs[val_end:],
    }
    for split, items in splits.items():
        images_out = output_dir / split / "images"
        labels_out = output_dir / split / "labels"
        images_out.mkdir(parents=True, exist_ok=True)
        labels_out.mkdir(parents=True, exist_ok=True)
        for image, label in items:
            shutil.copy2(image, images_out / image.name)
            shutil.copy2(label, labels_out / label.name)
        print(f"{split}: {len(items)} 张图片，{len(items)} 份标签")
    print(f"划分完成：{output_dir}")


if __name__ == "__main__":
    try:
        settings = load_config("split")
        split_data(
            settings["images_dir"],
            settings["labels_dir"],
            settings["output_dir"],
            train_rate=settings["train_rate"],
            val_rate=settings["val_rate"],
            test_rate=settings["test_rate"],
        )
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
