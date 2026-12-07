# SPDX-License-Identifier: AGPL-3.0-only
# Licensed under the GNU Affero General Public License version 3. See LICENSE
"""
@Author  ：Zhao
@Date    ：2026/12/08
@File    ：check_unlabeled.py
@Description: 检查抽帧图片是否存在同名 YOLO TXT 标签，仅打印未标注的图片名
@Version 1.0
"""

from pathlib import Path

from config import load_config


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_unlabeled(images_dir, labels_dir):
    """返回缺少同名 TXT 标签的图片名，空标签视为已标注"""
    images_dir = Path(images_dir).resolve()
    labels_dir = Path(labels_dir).resolve()
    if not images_dir.is_dir():
        raise NotADirectoryError("图片目录不存在：{}".format(images_dir))
    if labels_dir.exists() and not labels_dir.is_dir():
        raise NotADirectoryError("标签路径不是目录：{}".format(labels_dir))

    images = sorted(
        (path for path in images_dir.iterdir()
         if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda path: (path.name.casefold(), path.name),
    )
    return [image.name for image in images
            if not (labels_dir / (image.stem + ".txt")).is_file()]


def main():
    """复用抽帧输出目录和标注保存目录配置，只输出缺少标签的图片名"""
    images_dir = load_config("extract")["output_dir"]
    labels_dir = load_config("split")["labels_dir"]
    for name in find_unlabeled(images_dir, labels_dir):
        print(name)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
