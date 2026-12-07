# SPDX-License-Identifier: AGPL-3.0-only
# Licensed under the GNU Affero General Public License version 3. See LICENSE
"""
@Author  ：Zhao
@Date    ： 14:22
@File    ：video_to_images.py
@Description: 遍历指定目录的视频并按固定帧间隔保存为 JPG 图片，全部抽帧完成后统一检测重复画面
@Version 1.4
"""

import os
from pathlib import Path
import cv2
import time

from config import load_config
from deduplicate_frames import deduplicate_frames


VIDEO_EXTENSIONS = {
    ".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".m4v",
    ".webm", ".mpg", ".mpeg", ".mts", ".m2ts", ".ts",
}


def extract_frames(video_path, output_dir, frame_interval=60):
    """按固定帧间隔提取视频，返回成功保存的图片数量"""
    if type(frame_interval) is not int or frame_interval <= 0:
        raise ValueError("frame_interval 必须是正整数")

    # 打开视频文件
    video_path = str(video_path)
    video = cv2.VideoCapture(video_path)

    # 检查视频是否成功打开
    if not video.isOpened():
        video.release()
        raise ValueError("无法打开视频：{}".format(video_path))

    # 获取视频的总帧数
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"总帧数: {total_frames}")

    # 获取视频文件名（去掉扩展名）
    video_filename = os.path.basename(video_path)  # 获取视频文件名
    video_name = os.path.splitext(video_filename)[0]  # 去掉扩展名

    frame_number = 0  # 遍历视频的帧
    saved_frame_count = 0   # 已保存的帧图片
    try:
        # 创建输出文件夹（如果不存在）
        os.makedirs(output_dir, exist_ok=True)
        while True:
            ret, frame = video.read()

            # 如果读取失败，退出循环
            if not ret:
                break

            # 每隔指定的帧数保存一张图片
            if frame_number % frame_interval == 0:
                # 使用视频名和时间戳保证文件名唯一
                timestamp = int(time.time() * 1000)  # 毫秒级时间戳
                output_filename = os.path.join(output_dir, f"{video_name}_frame_{frame_number:04d}_{timestamp}.jpg")

                # 保存失败时停止流程，避免继续对旧图片执行去重
                if not cv2.imwrite(output_filename, frame):
                    raise OSError("图片保存失败：{}".format(output_filename))
                saved_frame_count += 1
                print(f"保存视频的第 {frame_number} 帧图片到文件夹 {output_filename}")

            frame_number += 1
    finally:
        # 释放视频捕捉对象
        video.release()
    print(f"保存了 {saved_frame_count} 个帧图片.")
    return saved_frame_count


def extract_videos(video_dir, output_dir, frame_interval=60):
    """按文件名顺序抽取目录内所有视频，返回成功保存的图片总数"""
    if type(frame_interval) is not int or frame_interval <= 0:
        raise ValueError("frame_interval 必须是正整数")
    video_dir = Path(video_dir).resolve()
    if not video_dir.is_dir():
        raise NotADirectoryError("视频目录不存在：{}".format(video_dir))
    videos = sorted(
        (path for path in video_dir.iterdir()
         if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS),
        key=lambda path: (path.name.casefold(), path.name),
    )
    if not videos:
        raise ValueError("视频目录中没有支持的视频：{}".format(video_dir))

    # 同名不同扩展名的视频会共用图片前缀，需先区分名称以免混淆去重来源
    names = set()
    for path in videos:
        name = path.stem.casefold()
        if name in names:
            raise ValueError("存在同名的不同视频，请先重命名：{}".format(path.stem))
        names.add(name)

    total_saved = 0
    for index, video_path in enumerate(videos, start=1):
        print("[{}/{}] 开始抽帧：{}".format(index, len(videos), video_path.name))
        total_saved += extract_frames(video_path, output_dir, frame_interval)
    print("全部抽帧完成，共处理 {} 个视频，保存 {} 张图片".format(len(videos), total_saved))
    return total_saved


def extract_and_deduplicate():
    """按配置批量抽帧，全部完成后统一清理输出目录，最后由用户自行标注"""
    settings = load_config("extract")
    deduplicate_settings = load_config("deduplicate")
    saved_count = extract_videos(
        settings["video_dir"], settings["output_dir"], settings["frame_interval"],
    )
    if saved_count == 0:
        print("未抽取到图片，跳过去重")
        return None
    print("抽帧完成，开始检测重复图片，模式：{}".format(deduplicate_settings["mode"]))
    # 自动流程始终扫描实际抽帧输出目录，独立运行去重时使用 deduplicate.images_dir
    return deduplicate_frames(
        settings["output_dir"], deduplicate_settings["duplicates_dir"],
        deduplicate_settings["dry_run"],
        mode=deduplicate_settings["mode"],
        pixel_noise_threshold=deduplicate_settings["pixel_noise_threshold"],
        max_changed_ratio=deduplicate_settings["max_changed_ratio"],
        block_size=deduplicate_settings["block_size"],
        max_block_changed_ratio=deduplicate_settings["max_block_changed_ratio"],
    )


if __name__ == "__main__":
    try:
        extract_and_deduplicate()
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
