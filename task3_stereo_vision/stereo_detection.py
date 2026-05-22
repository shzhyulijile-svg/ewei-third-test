import cv2
import numpy as np
from ultralytics import YOLO
from openpyxl import Workbook
import os

# ══════════════════════════════════════════════════════
#  文件路径配置
# ══════════════════════════════════════════════════════
BASE_DIR     = "C:/Users/ASUS/Desktop/e唯考核"
VIDEO_PATH   = f"{BASE_DIR}/video.mp4"
MODEL_PATH   = f"{BASE_DIR}/yolo26n.pt"
EXCEL_PATH   = f"{BASE_DIR}/detection_results.xlsx"
OUTPUT_VIDEO = f"{BASE_DIR}/output_demo.mp4"

VIDEO_FORMAT = "side_by_side"

# ══════════════════════════════════════════════════════
#  相机参数
# ══════════════════════════════════════════════════════
baseline = 0.06

camera_matrix_left = np.array([
    [424.21728927,   0,           341.106753  ],
    [  0,          424.46025962,  250.35323421],
    [  0,            0,             1         ]
], dtype=np.float64)

camera_matrix_right = np.array([
    [438.51005689,   0,           341.88818478],
    [  0,          437.93360347,  250.25391254],
    [  0,            0,             1         ]
], dtype=np.float64)

dist_left = np.array([
    -4.19347495e-01,  2.39745507e-01,
     5.89055100e-04,  4.05382995e-04, -8.53491128e-02
], dtype=np.float64)

dist_right = np.array([
    -4.41819117e-01,  2.55595592e-01,
    -3.29596734e-03, -2.62472691e-04, -9.90359318e-02
], dtype=np.float64)

focal_length = camera_matrix_left[0, 0]
cx_L = camera_matrix_left[0, 2]
cy_L = camera_matrix_left[1, 2]

# ══════════════════════════════════════════════════════
#  检查文件
# ══════════════════════════════════════════════════════
if not os.path.exists(VIDEO_PATH):
    raise FileNotFoundError(f"找不到视频：{VIDEO_PATH}")
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"找不到模型：{MODEL_PATH}")

print("[1/5] 加载YOLO模型...")
model = YOLO(MODEL_PATH)
print(f"      类别数: {len(model.names)}")
print(f"      前几个类别: {dict(list(model.names.items())[:5])}")

print("[2/5] 打开视频...")
cap = cv2.VideoCapture(VIDEO_PATH)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps          = cap.get(cv2.CAP_PROP_FPS)
w_full       = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h_full       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"      {w_full}x{h_full}, {total_frames}帧, {fps:.1f}fps")

if VIDEO_FORMAT == "side_by_side":
    img_w = w_full // 2
    img_h = h_full
else:
    img_w = w_full
    img_h = h_full // 2

print(f"      单目尺寸: {img_w}x{img_h}")

print("[3/5] 计算去畸变映射...")
map1_L, map2_L = cv2.initUndistortRectifyMap(
    camera_matrix_left, dist_left, None,
    camera_matrix_left, (img_w, img_h), cv2.CV_32FC1
)
map1_R, map2_R = cv2.initUndistortRectifyMap(
    camera_matrix_right, dist_right, None,
    camera_matrix_right, (img_w, img_h), cv2.CV_32FC1
)

stereo = cv2.StereoSGBM_create(
    minDisparity     = 0,
    numDisparities   = 64,
    blockSize        = 9,
    P1               = 8  * 3 * 9 ** 2,
    P2               = 32 * 3 * 9 ** 2,
    disp12MaxDiff    = 1,
    uniquenessRatio  = 10,
    speckleWindowSize= 100,
    speckleRange     = 32,
    mode             = cv2.STEREO_SGBM_MODE_SGBM_3WAY
)

print("[4/5] 初始化Excel...")
wb = Workbook()
ws = wb.active
ws.title = "Detection Results"
ws.append([
    "Frame", "X(m)", "Y(m)", "Z(m)", "Distance(m)",
    "BBox_x1", "BBox_y1", "BBox_x2", "BBox_y2", "Confidence"
])
for col, width in zip("ABCDEFGHIJ", [8,10,10,10,12,9,9,9,9,11]):
    ws.column_dimensions[col].width = width

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out_writer = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (img_w, img_h))

print("[5/5] 开始处理...(按Q退出)")
frame_idx  = 0
excel_rows = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print(f"完毕,共{frame_idx}帧")
        break

    if VIDEO_FORMAT == "side_by_side":
        img_left_raw  = frame[:, :img_w]
        img_right_raw = frame[:, img_w:]
    else:
        img_left_raw  = frame[:img_h, :]
        img_right_raw = frame[img_h:, :]

    img_left  = cv2.remap(img_left_raw,  map1_L, map2_L, cv2.INTER_LINEAR)
    img_right = cv2.remap(img_right_raw, map1_R, map2_R, cv2.INTER_LINEAR)

    gray_L    = cv2.cvtColor(img_left,  cv2.COLOR_BGR2GRAY)
    gray_R    = cv2.cvtColor(img_right, cv2.COLOR_BGR2GRAY)
    disparity = stereo.compute(gray_L, gray_R).astype(np.float32) / 16.0

    results = model(img_left, verbose=False)
    display_img = img_left.copy()

    for result in results:
        for box in result.boxes:
            cls_id   = int(box.cls[0])
            cls_name = model.names[cls_id]
            if cls_name != "person":
                continue

            conf = float(box.conf[0])
            if conf < 0.3:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx_px = (x1 + x2) // 2
            cy_px = (y1 + y2) // 2

            pad = 5
            roi = disparity[
                max(0, cy_px-pad): min(img_h, cy_px+pad),
                max(0, cx_px-pad): min(img_w, cx_px+pad)
            ]
            valid = roi[roi > 1.0]

            if len(valid) == 0:
                cv2.rectangle(display_img, (x1,y1), (x2,y2), (0,0,255), 2)
                cv2.putText(display_img, "No disparity", (x1, y1-8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1)
                continue

            d    = float(np.median(valid))
            Z    = focal_length * baseline / d
            X    = (cx_px - cx_L) * Z / focal_length
            Y    = (cy_px - cy_L) * Z / focal_length
            dist = float(np.sqrt(X**2 + Y**2 + Z**2))

            cv2.rectangle(display_img, (x1,y1), (x2,y2), (0,255,0), 2)
            cv2.putText(display_img, f"person {conf:.2f}",
                        (x1, y1-36), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
            cv2.putText(display_img, f"X:{X:.2f} Y:{Y:.2f} Z:{Z:.2f}m",
                        (x1, y1-20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,0), 1)
            cv2.putText(display_img, f"Dist:{dist:.2f}m",
                        (x1, y1-6),  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 2)
            cv2.circle(display_img, (cx_px, cy_px), 4, (0,0,255), -1)

            if frame_idx % 5 == 0:
                ws.append([
                    frame_idx,
                    round(X,4), round(Y,4), round(Z,4), round(dist,4),
                    x1, y1, x2, y2, round(conf,3)
                ])
                excel_rows += 1

    cv2.putText(display_img,
                f"Frame:{frame_idx}/{total_frames} Excel:{excel_rows}",
                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)

    out_writer.write(display_img)
    cv2.imshow("Stereo YOLO Detection (Q to quit)", display_img)

    if frame_idx % 30 == 0:
        print(f"  进度:{frame_idx}/{total_frames} Excel:{excel_rows}")

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    frame_idx += 1

cap.release()
out_writer.release()
cv2.destroyAllWindows()
wb.save(EXCEL_PATH)

print(f"\n[OK] Excel: {EXCEL_PATH} ({excel_rows}行)")
print(f"[OK] Video: {OUTPUT_VIDEO}")
