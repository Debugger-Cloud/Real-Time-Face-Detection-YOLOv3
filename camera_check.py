import cv2

# 尝试打开摄像头
cap = None
for i in range(10):
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)  # 使用 DirectShow 后端
    if cap.isOpened():
        print(f"摄像头成功打开，设备索引: {i}")
        break
    cap.release()
else:
    print("未找到可用的摄像头")
    exit()

# 检查是否成功打开视频流
if not cap.isOpened():
    print("无法打开摄像头视频流")
    exit()

# 读取摄像头帧
while True:
    ret, frame = cap.read()
    if not ret:
        print("无法读取摄像头视频流")
        break
    cv2.imshow("Camera", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):  # 按 'q' 键退出
        break

cap.release()
cv2.destroyAllWindows()