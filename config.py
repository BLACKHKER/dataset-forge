# SPDX-License-Identifier: AGPL-3.0-only
# Licensed under the GNU Affero General Public License version 3. See LICENSE
"""
@Author  ：Zhao
@Date    ： 14:22
@File    ：config.py
@Description: 读取并校验 JSON 配置，将相对路径统一解析为项目根目录下的绝对路径
@Version 1.0
"""

import json
import math
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "config.json"
PATH_KEYS = {
    "extract": ("video_dir", "output_dir"),
    "split": ("images_dir", "labels_dir", "output_dir"),
    "deduplicate": ("images_dir", "duplicates_dir"),
    "labelimg": ("classes_file",),
}
DEDUPLICATE_DEFAULTS = {
    "mode": "static",
    "pixel_noise_threshold": 12,
    "max_changed_ratio": 0.003,
    "block_size": 32,
    "max_block_changed_ratio": 0.5,
}


def validate_deduplicate_options(dry_run, mode="static", pixel_noise_threshold=12,
                                 max_changed_ratio=0.003, block_size=32,
                                 max_block_changed_ratio=0.5):
    """校验重复检测模式、噪声容差、变化比例和预览开关"""
    if type(dry_run) is not bool:
        raise ValueError("deduplicate.dry_run 必须是 true 或 false")
    if mode not in ("exact", "static"):
        raise ValueError("deduplicate.mode 必须是 exact 或 static")
    if type(pixel_noise_threshold) is not int or not 0 <= pixel_noise_threshold <= 255:
        raise ValueError("deduplicate.pixel_noise_threshold 必须是 0～255 之间的整数")
    if type(block_size) is not int or not 1 <= block_size <= 1024:
        raise ValueError("deduplicate.block_size 必须是 1～1024 之间的整数")
    for key, value in (("max_changed_ratio", max_changed_ratio),
                       ("max_block_changed_ratio", max_block_changed_ratio)):
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError("deduplicate.{} 必须是 0～1 之间的有限数值".format(key))


def load_config(section):
    """读取并校验指定工具的配置，返回含绝对路径的参数字典"""
    if section not in PATH_KEYS:
        raise ValueError("不支持的配置分组：{}".format(section))

    try:
        with CONFIG_PATH.open("r", encoding="utf-8-sig") as stream:
            config = json.load(stream)
    except FileNotFoundError as exc:
        raise FileNotFoundError("配置文件不存在：{}".format(CONFIG_PATH)) from exc
    except json.JSONDecodeError as exc:
        raise ValueError(
            "config.json 格式错误：第 {} 行，第 {} 列，{}".format(
                exc.lineno, exc.colno, exc.msg
            )
        ) from exc

    if not isinstance(config, dict):
        raise ValueError("config.json 的最外层必须是 JSON 对象")
    settings = config.get(section)
    if not isinstance(settings, dict):
        raise ValueError("配置分组 {} 必须存在且为 JSON 对象".format(section))
    settings = settings.copy()

    for key in PATH_KEYS[section]:
        value = settings.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError("{}.{} 必须是非空路径字符串".format(section, key))
        path = Path(value)
        settings[key] = str((PROJECT_ROOT / path).resolve())

    if section == "extract":
        interval = settings.get("frame_interval")
        if type(interval) is not int or interval <= 0:
            raise ValueError("extract.frame_interval 必须是正整数")
    elif section == "deduplicate":
        for key, value in DEDUPLICATE_DEFAULTS.items():
            settings.setdefault(key, value)
        validate_deduplicate_options(
            settings.get("dry_run"), settings["mode"], settings["pixel_noise_threshold"],
            settings["max_changed_ratio"], settings["block_size"],
            settings["max_block_changed_ratio"],
        )
    elif section == "labelimg":
        executable = settings.setdefault("executable", "auto")
        if not isinstance(executable, str) or not executable.strip():
            raise ValueError("labelimg.executable 必须为 auto、程序名称或程序路径")
    elif section == "split":
        rates = []
        for key in ("train_rate", "val_rate", "test_rate"):
            rate = settings.get(key)
            if type(rate) not in (int, float) or not 0 <= rate <= 1:
                raise ValueError("split.{} 必须是 0～1 之间的有限数值".format(key))
            rates.append(rate)
        if not math.isclose(sum(rates), 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("split 中 train_rate、val_rate、test_rate 的总和必须为 1")

    return settings
