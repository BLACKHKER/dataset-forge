# SPDX-License-Identifier: AGPL-3.0-only
# Licensed under the GNU Affero General Public License version 3. See LICENSE
"""
@Author  ：Zhao
@Date    ： 14:22
@File    ：labelimg.py
@Description: 自动查找并启动 LabelImg 标注抽帧图片，读取 classes.txt 并保存到配置的标签目录
@Version 1.1
"""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig

from config import PROJECT_ROOT, load_config


def environment_executables(prefix):
    """查找 Python 环境中的 LabelImg 启动程序"""
    prefix = Path(prefix)
    return (prefix / "Scripts/labelImg.exe", prefix / "bin/labelImg", prefix / "bin/labelimg")


def conda_executables():
    """从当前环境及 PATH 中的 Conda 位置查找已有安装"""
    roots = []
    for command in (os.environ.get("CONDA_EXE"), shutil.which("conda")):
        if command:
            parent = Path(command).resolve().parent
            if parent.name.casefold() in ("scripts", "condabin", "bin"):
                roots.append(parent.parent)
    for location in (sys.prefix, os.environ.get("CONDA_PREFIX")):
        if location:
            prefix = Path(location).resolve()
            if prefix.parent.name.casefold() == "envs":
                roots.append(prefix.parent.parent)
            elif (prefix / "conda-meta").is_dir():
                roots.append(prefix)
    visited = set()
    for root in roots:
        if root in visited:
            continue
        visited.add(root)
        yield from environment_executables(root)
        environments = root / "envs"
        if not environments.is_dir():
            continue
        try:
            prefixes = sorted(
                (path for path in environments.iterdir() if path.is_dir()),
                key=lambda path: (path.name.casefold() != "labelimg", path.name.casefold()),
            )
        except OSError:
            continue
        for prefix in prefixes:
            yield from environment_executables(prefix)


def resolve_executable(executable="auto"):
    """优先当前 Python 环境，再查找 PATH 和 Conda，兼容手动指定路径"""
    if executable != "auto":
        configured = Path(executable).expanduser()
        if configured.is_absolute() or "/" in executable or "\\" in executable:
            candidate = PROJECT_ROOT / configured
        else:
            command = shutil.which(executable)
            candidate = Path(command) if command else PROJECT_ROOT / configured
        candidates = [candidate]
    else:
        scripts = Path(sysconfig.get_path("scripts"))
        candidates = [scripts / "labelImg.exe", scripts / "labelImg", scripts / "labelimg"]
        candidates.extend(environment_executables(sys.prefix))
        for name in ("labelImg.exe", "labelImg", "labelimg"):
            command = shutil.which(name)
            if command:
                candidates.append(Path(command))
        candidates.extend(conda_executables())

    for candidate in candidates:
        path = candidate.resolve()
        # Windows 下文件名大小写不区分，避免将本启动器当作外部程序再次启动
        if path == Path(__file__).resolve():
            continue
        if path.is_file():
            return str(path)
    if executable != "auto":
        raise FileNotFoundError("LabelImg 程序不存在：{}".format(executable))
    raise FileNotFoundError(
        "未找到 LabelImg，请在当前环境执行 python -m pip install -r requirements.txt；"
        "也可激活已安装 LabelImg 的环境，或设置 labelimg.executable"
    )


def prepare_command():
    """读取已有路径配置并校验类别列表，返回 LabelImg 启动参数"""
    settings = load_config("labelimg")
    images_dir = Path(load_config("extract")["output_dir"])
    labels_dir = Path(load_config("split")["labels_dir"])
    executable = resolve_executable(settings["executable"])
    classes_file = Path(settings["classes_file"])

    if not images_dir.is_dir():
        raise NotADirectoryError("图片目录不存在，请先执行抽帧：{}".format(images_dir))
    if not classes_file.is_file():
        raise FileNotFoundError("类别文件不存在，请创建并填写类别：{}".format(classes_file))
    classes = [line.strip() for line in classes_file.read_text(encoding="utf-8-sig").splitlines()
               if line.strip()]
    if not classes:
        raise ValueError("类别文件为空，请每行填写一个类别：{}".format(classes_file))
    if len(set(classes)) != len(classes):
        raise ValueError("类别文件中存在重复名称，请检查：{}".format(classes_file))
    if labels_dir == images_dir or images_dir in labels_dir.parents or labels_dir in images_dir.parents:
        raise ValueError("图片目录和标注目录不能相同或互相包含")

    labels_dir.mkdir(parents=True, exist_ok=True)
    return [executable, str(images_dir), str(classes_file), str(labels_dir)]


def labelimg_environment(executable):
    """为已有 Conda 环境补充 DLL 搜索路径，无需先手动激活环境"""
    environment = os.environ.copy()
    scripts_dir = Path(executable).parent
    prefix = scripts_dir.parent
    if scripts_dir.name.casefold() == "scripts" and (prefix / "python.exe").is_file():
        candidates = (prefix, prefix / "Library/mingw-w64/bin", prefix / "Library/usr/bin",
                      prefix / "Library/bin", scripts_dir, prefix / "bin")
        paths = [str(path) for path in candidates if path.is_dir()]
        environment["PATH"] = os.pathsep.join(paths + [environment.get("PATH", "")])
    return environment


def start_labelimg():
    """通过独立进程启动现有 LabelImg，避免受当前 Python 环境依赖影响"""
    command = prepare_command()
    print("图片目录：{}".format(command[1]))
    print("类别文件：{}".format(command[2]))
    print("标注目录：{}".format(command[3]))
    print("请在 LabelImg 中选择 YOLO 格式，classes.txt 每行一个类别")
    result = subprocess.run(command, cwd=str(PROJECT_ROOT), env=labelimg_environment(command[0]))
    if result.returncode != 0:
        raise RuntimeError("LabelImg 异常退出，退出码：{}".format(result.returncode))
    return result.returncode


if __name__ == "__main__":
    try:
        start_labelimg()
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from None
