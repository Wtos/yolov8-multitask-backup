#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
快速预测脚本 - 使用A-YOLOM预训练模型进行推理（带简易距离和追踪ID）
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def estimate_distance(bbox_width, bbox_height):
    """
    简易距离估算：距离与框宽度成反比，假设车辆真实宽度约2m，焦距1000像素。
    """
    focal_length = 1000
    known_width = 2.0
    if bbox_width <= 0:
        return 0.0
    return (known_width * focal_length) / bbox_width


def overlay_mask(frame, mask, color_map=None, alpha=0.4):
    """
    将分割mask覆盖到帧上（自动resize到帧尺寸）。
    """
    if mask is None:
        return frame, None
    mask_np = mask
    if hasattr(mask_np, "cpu"):  # torch.Tensor
        mask_np = mask_np.cpu().numpy()
    mask_np = np.array(mask_np, dtype=np.uint8)
    if mask_np.ndim == 3:
        # 取单通道
        if mask_np.shape[0] == 1:
            mask_np = mask_np[0]
        elif mask_np.shape[2] == 1:
            mask_np = mask_np[..., 0]
    if mask_np.shape[:2] != frame.shape[:2]:
        mask_np = cv2.resize(mask_np, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)

    color_map = color_map or {1: (0, 255, 0), 2: (0, 0, 255), 3: (255, 0, 0)}
    unique_vals = [v for v in np.unique(mask_np) if v != 0]
    for cls_id in unique_vals:
        color = color_map.get(int(cls_id), (255, 255, 0))
        mask_area = mask_np == cls_id
        if mask_area.any():
            frame[mask_area] = (frame[mask_area] * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)
    return frame, mask_np


def dominant_colors(bgr_crop, top_k=2, min_ratio=0.05):
    """
    粗略统计主色：按H直方图取占比最高的色相，低饱和度按亮度判定黑/白/灰。
    返回最多 top_k 个色名。
    """
    if bgr_crop.size == 0:
        return []
    hsv = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    hist_h = cv2.calcHist([h], [0], None, [36], [0, 180])  # 5度一bin
    hist_h = hist_h.flatten()
    total = hist_h.sum() + 1e-6
    ratios = hist_h / total
    top_bins = ratios.argsort()[::-1]  # 从大到小

    def bin_to_color(bin_idx):
        center = (bin_idx + 0.5) * 5  # bin中心角度
        if center < 10 or center >= 170:
            return "red"
        if center < 25:
            return "orange"
        if center < 45:
            return "yellow"
        if center < 85:
            return "green"
        if center < 105:
            return "cyan"
        if center < 135:
            return "blue"
        if center < 165:
            return "purple"
        return "red"

    colors = []
    for b in top_bins:
        if ratios[b] < min_ratio:
            continue
        colors.append(bin_to_color(int(b)))
        if len(colors) >= top_k:
            break

    # 低饱和或特殊情况，用亮度/饱和度判断黑白灰
    mean_s = float(s.mean())
    mean_v = float(v.mean())
    if mean_s < 30:  # 近似灰度
        if mean_v < 50:
            base = "black"
        elif mean_v > 200:
            base = "white"
        else:
            base = "gray"
        if not colors:
            colors.append(base)
        else:
            colors = [base] + colors
            colors = colors[:top_k]

    return colors


def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("A-YOLOM 快速预测")
    print("=" * 60 + "\n")

    # 配置参数
    # ========== 路径配置 ==========
    # 模型路径：下载模型后放到这个位置
    MODEL_PATH = "/home/chengpeng/project/cuda_acceleration/chapter7-deploy-yolo-detection/YOLOv8-multi-task/models/v4.pt"

    # 输入路径：你的视频/图片文件夹
    SOURCE = "/home/chengpeng/project/cuda_acceleration/chapter7-deploy-yolo-detection/ultralytics/ultralytics/assets/car_8.mp4"
    # =============================

    # 高级参数（可选修改）
    IMGSZ = (384, 672)      # 图像尺寸 (官方推荐)
    DEVICE = '0'          # GPU设备 (0, 1, 2...) 或 'cpu' - 根据你的硬件修改
    CONF = 0.25             # 置信度阈值
    IOU = 0.45              # NMS IOU阈值
    SAVE = True             # 保存结果

    # 检查模型文件
    model_path = Path(MODEL_PATH)
    if not model_path.exists():
        print(f"✗ 错误: 找不到模型文件 '{MODEL_PATH}'")
        print("\n请执行以下步骤:")
        print("1. 从以下链接下载预训练模型:")
        print("   https://uwin365-my.sharepoint.com/:f:/g/personal/wang621_uwindsor_ca/EoUsIoFgcEhBgnO4kTjDQG4BUUSHMFXG4ami9qjvTUTofA?e=0xuAJG")
        print(f"2. 将下载的 'best.pt' 放到 '{MODEL_PATH}' 路径")
        print(f"3. 或修改脚本中的 MODEL_PATH 变量\n")
        return

    # 检查输入路径
    source_path = Path(SOURCE)
    if not source_path.exists():
        print(f"✗ 错误: 找不到输入路径 '{SOURCE}'")
        print("\n请修改脚本中的 SOURCE 变量，指向你的图片或视频路径\n")
        return

    # 加载模型
    print(f"加载模型: {MODEL_PATH}")
    try:
        model = YOLO(str(model_path))
        print("✓ 模型加载成功\n")
    except Exception as e:
        print(f"✗ 模型加载失败: {e}\n")
        return

    # 获取视频信息
    cap_probe = cv2.VideoCapture(str(source_path))
    if not cap_probe.isOpened():
        print(f"✗ 无法打开输入: {SOURCE}")
        return
    fps = cap_probe.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap_probe.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap_probe.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap_probe.get(cv2.CAP_PROP_FRAME_COUNT))
    cap_probe.release()

    output_path = None
    writer = None
    if SAVE:
        output_dir = Path("runs/track_distance")
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{source_path.stem}_distance.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    print("开始预测并追踪...")
    print(f"  输入: {SOURCE}")
    print(f"  图像尺寸: {IMGSZ}")
    print(f"  设备: {DEVICE}")
    print(f"  置信度阈值: {CONF}")
    print(f"  IOU阈值: {IOU}")
    print(f"  视频尺寸: {width}x{height} @ {fps:.1f} FPS\n")

    tracker_cfg = Path(__file__).resolve().parent / "ultralytics/tracker/cfg/bytetrack.yaml"
    frame_count = 0
    pending_det = None
    pending_mask = None

    try:
        results_gen = model.track(
            source=str(source_path),
            imgsz=IMGSZ,
            device=DEVICE,
            conf=CONF,
            iou=IOU,
            tracker=str(tracker_cfg),
            stream=True,
            persist=True,
            verbose=False,
            save=False,
            show=False
        )

        for result in results_gen:
            # track 多任务可能返回 list/tuple，里面含检测 Results 和分割 mask
            det_res = None
            mask_res = None
            if isinstance(result, (list, tuple)):
                for item in result:
                    if hasattr(item, 'orig_img') and hasattr(item, 'boxes'):
                        det_res = item
                    else:
                        mask_res = item
            else:
                if hasattr(result, 'orig_img') and hasattr(result, 'boxes'):
                    det_res = result
                else:
                    mask_res = result

            # 如果新检测到来，先输出积压帧（上一帧）
            if det_res is not None:
                if pending_det is not None:
                    frame_count += 1
                    frame = pending_det.plot(labels=False, conf=False)
                    h, w = frame.shape[:2]
                    base_point = (w // 2, h - 1)
                    cv2.circle(frame, base_point, 6, (0, 0, 255), -1)

                    frame, lane_mask = overlay_mask(frame, pending_mask)

                    # 计算车道偏移提示（假设车道/可行驶区域类别id为1）
                    if lane_mask is not None:
                        lane_id = 1
                        mask_area = lane_mask == lane_id
                        if mask_area.any():
                            bottom_slice = mask_area[int(h * 0.8):, :] if h > 0 else mask_area
                            cols = np.where(np.any(bottom_slice, axis=0))[0]
                            if cols.size > 0:
                                left, right = cols[0], cols[-1]
                                center_lane = (left + right) / 2
                                lane_width = max(1, right - left)
                                offset_px = base_point[0] - center_lane
                                offset_pct = offset_px / lane_width
                                left_dist = base_point[0] - left
                                right_dist = right - base_point[0]
                                msg = f"Lane offset: {offset_px:+.0f}px ({offset_pct:+.2f}) L:{left_dist:.0f}px R:{right_dist:.0f}px"
                                cv2.putText(frame, msg, (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                            (0, 255, 255), 2, cv2.LINE_AA)

                    boxes = pending_det.boxes
                    if boxes is not None and len(boxes) > 0:
                        for box in boxes:
                            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                            bbox_w = max(1, x2 - x1)
                            bbox_h = max(1, y2 - y1)
                            distance_m = estimate_distance(bbox_w, bbox_h)
                            track_id = int(box.id.item()) if box.id is not None else -1
                            cx = (x1 + x2) // 2
                            cy = y2
                            dx = cx - base_point[0]
                            dy = cy - base_point[1]
                            dist_px = int((dx * dx + dy * dy) ** 0.5)
                            conf_val = float(box.conf[0]) if hasattr(box, "conf") else 0.0
                            # 颜色提取：裁剪原图区域
                            crop = pending_det.orig_img[y1:y2, x1:x2].copy() if pending_det.orig_img is not None else None
                            color_list = dominant_colors(crop) if crop is not None else []
                            color_text = "/".join(color_list) if color_list else "-"

                            lines = [
                                f"car  conf:{conf_val:.2f}  colors:{color_text}",
                                f"{distance_m:.1f}m   px:{dist_px}"
                            ]
                            for li, txt in enumerate(lines):
                                text_org = (x1, max(20, y1 - 10) + li * 18)
                                cv2.putText(frame, txt, text_org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
                                cv2.putText(frame, txt, text_org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
                            cv2.circle(frame, ((x1 + x2) // 2, y2), 4, (0, 255, 0), -1)

                    if SAVE and writer is not None:
                        writer.write(frame)

                    if total_frames > 0 and frame_count % 30 == 0:
                        progress = (frame_count / total_frames) * 100
                        print(f"  进度: {frame_count}/{total_frames} ({progress:.1f}%)")

                pending_det = det_res
                pending_mask = mask_res
            elif mask_res is not None:
                # 没有检测结果，只有mask时先缓存，等待下一帧检测匹配
                pending_mask = mask_res

        # 处理最后一帧
        if pending_det is not None:
            frame_count += 1
            frame = pending_det.plot(labels=False, conf=False)
            h, w = frame.shape[:2]
            base_point = (w // 2, h - 1)
            cv2.circle(frame, base_point, 6, (0, 0, 255), -1)

            frame, lane_mask = overlay_mask(frame, pending_mask)

            if lane_mask is not None:
                lane_id = 1
                mask_area = lane_mask == lane_id
                if mask_area.any():
                    bottom_slice = mask_area[int(h * 0.8):, :] if h > 0 else mask_area
                    cols = np.where(np.any(bottom_slice, axis=0))[0]
                    if cols.size > 0:
                        left, right = cols[0], cols[-1]
                        center_lane = (left + right) / 2
                        lane_width = max(1, right - left)
                        offset_px = base_point[0] - center_lane
                        offset_pct = offset_px / lane_width
                        left_dist = base_point[0] - left
                        right_dist = right - base_point[0]
                        msg = f"Lane offset: {offset_px:+.0f}px ({offset_pct:+.2f}) L:{left_dist:.0f}px R:{right_dist:.0f}px"
                        cv2.putText(frame, msg, (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                    (0, 255, 255), 2, cv2.LINE_AA)

            boxes = pending_det.boxes
            if boxes is not None and len(boxes) > 0:
                for box in boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                    bbox_w = max(1, x2 - x1)
                    bbox_h = max(1, y2 - y1)
                    distance_m = estimate_distance(bbox_w, bbox_h)
                    track_id = int(box.id.item()) if box.id is not None else -1
                    cx = (x1 + x2) // 2
                    cy = y2
                    dx = cx - base_point[0]
                    dy = cy - base_point[1]
                    dist_px = int((dx * dx + dy * dy) ** 0.5)
                    conf_val = float(box.conf[0]) if hasattr(box, "conf") else 0.0
                    crop = pending_det.orig_img[y1:y2, x1:x2].copy() if pending_det.orig_img is not None else None
                    color_list = dominant_colors(crop) if crop is not None else []
                    color_text = "/".join(color_list) if color_list else "-"

                    lines = [
                        f"car  conf:{conf_val:.2f}  colors:{color_text}",
                        f"{distance_m:.1f}m   px:{dist_px}"
                    ]
                    for li, txt in enumerate(lines):
                        text_org = (x1, max(20, y1 - 10) + li * 18)
                        cv2.putText(frame, txt, text_org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
                        cv2.putText(frame, txt, text_org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
                    cv2.circle(frame, ((x1 + x2) // 2, y2), 4, (0, 255, 0), -1)

            if SAVE and writer is not None:
                writer.write(frame)

        if writer is not None:
            writer.release()

        print("=" * 60)
        print("✓ 预测完成！")
        print(f"  处理帧数: {frame_count}")
        if SAVE and output_path:
            print(f"  结果保存在: {output_path}")
        print("=" * 60 + "\n")

    except Exception as e:
        print(f"✗ 预测失败: {e}\n")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
