import cv2

video_path = "C:/Users/ASUS/Desktop/e唯考核/video.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("❌ 无法打开视频，检查路径是否正确")
    exit()

ret, frame = cap.read()
if not ret:
    print("❌ 无法读取第一帧")
    exit()

print(f"视频分辨率: 宽={frame.shape[1]}, 高={frame.shape[0]}")
print(f"总帧数: {int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}")
print(f"帧率: {cap.get(cv2.CAP_PROP_FPS):.1f} fps")

# 保存第一帧到桌面
output_path = "C:/Users/ASUS/Desktop/e唯考核/first_frame.png"
cv2.imwrite(output_path, frame)
print(f"✅ 已保存 {output_path}")
print("请打开这张图查看是左右拼接、上下拼接，还是单目视频")

cap.release()