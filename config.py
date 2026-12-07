# SPDX-License-Identifier: AGPL-3.0-only
# Licensed under the GNU Affero General Public License version 3. See LICENSE
"""读取项目配置；所有相对数据路径均以项目根目录为基准"""

import json
import math
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "config.json"
PATH_KEYS = {
    "extract": ("video_path", "output_dir"),
    "split": ("images_dir", "labels_dir", "output_dir"),
}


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
    else:
        rates = []
        for key in ("train_rate", "val_rate", "test_rate"):
            rate = settings.get(key)
            if type(rate) not in (int, float) or not 0 <= rate <= 1:
                raise ValueError("split.{} 必须是 0～1 之间的有限数值".format(key))
            rates.append(rate)
        if not math.isclose(sum(rates), 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("split 中 train_rate、val_rate、test_rate 的总和必须为 1")

    return settings
