import cv2
import numpy as np

# 路径配置
Path = '/Users/anthonychan/PyCharmMiscProject/Machine Learning/YOLOv3_model/model_files/'
config_path = Path + "yolov3-face.cfg"  # YOLOv3 配置文件路径
weights_path = Path + "yolov3-wider_16000.weights"  # YOLOv3 权重文件路径
classes_path = Path + "face.names"  # 类别名称文件路径

# 加载类别名称
with open(classes_path, "r") as f:
    classes = [line.strip() for line in f.readlines()]  # 每行读取类别名称，存储为列表

# 加载 YOLO 模型
net = cv2.dnn.readNet(weights_path, config_path)  # 使用配置文件和权重文件加载网络

# 获取输出层的名称（不同 OpenCV 版本处理方式可能不同）
layer_names = net.getLayerNames()  # 获取所有层的名称
try:
    # 新版本 OpenCV (>=4.4)：`getUnconnectedOutLayers` 返回一个 NumPy 数组，需要展平处理
    output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers().flatten()]
except AttributeError:
    # 旧版本 OpenCV (<4.4)：`getUnconnectedOutLayers` 返回一个列表
    output_layers = [layer_names[i[0] - 1] for i in net.getUnconnectedOutLayers()]

# 打开摄像头
# cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # 这个是Windows摄像头
cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)  # 打开Mac摄像头，使用 DirectShow 以避免潜在的错误

if not cap.isOpened():  # 检查摄像头是否成功打开
    print("无法打开摄像头")
    exit()

while True:
    # 从摄像头读取一帧
    ret, frame = cap.read()
    if not ret:  # 如果读取失败，则退出循环
        print("无法读取摄像头视频流")
        break

    # 图像预处理：调整图像大小、归一化
    blob = cv2.dnn.blobFromImage(frame, 0.00392, (320, 320), (0, 0, 0), True, crop=False)
    net.setInput(blob)  # 设置网络的输入
    outs = net.forward(output_layers)  # 获取网络输出层的结果

    # 解析检测结果
    class_ids, confidences, boxes = [], [], []
    height, width, channels = frame.shape
    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if confidence > 0.5:  # 只处理置信度高于50%的检测框
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)
                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    # 非极大值抑制（NMS）处理重叠框
    indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)
    for i in range(len(boxes)):
        if i in indexes:
            x, y, w, h = boxes[i]
            # 确保 class_id 在 classes 列表的有效范围内
            if class_ids[i] < len(classes):
                label = str(classes[class_ids[i]])  # 输出类别（这里会显示“face”）
            else:
                label = "Unknown"  # 如果超出范围，则标记为未知
            confidence = confidences[i]
            if label == 'face':  # 只显示"face"类别
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, f"{label} {confidence:.2f}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0),2)

    # 显示检测结果
    cv2.imshow("YOLOv3 Detection", frame)

    # 按 'q' 键退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 释放资源并关闭窗口
cap.release()
cv2.destroyAllWindows()