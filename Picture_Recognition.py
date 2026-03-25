import cv2
import numpy as np

# 路径配置
Path = "D:/Code/PycharmProjects/pythonProject/Machine Learning/YOLOv3_model/"
config_path = Path + "model_files/yolov3-face.cfg"  # YOLOv3 配置文件路径
weights_path = Path + "model_files/yolov3-wider_16000.weights"  # YOLOv3 权重文件路径
classes_path = Path + "model_files/face.names"  # 类别名称文件路径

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

# 读取图片
image_path = Path + "input_pic/image7.jpg"  # 修改为你的图片路径
frame = cv2.imread(image_path)  # 加载图片
if frame is None:
    print("无法加载图片，请检查路径")
    exit()

# 图像预处理：调整图像大小、归一化
blob = cv2.dnn.blobFromImage(frame, 0.00392, (320, 320), (0, 0, 0), True, crop=False)
net.setInput(blob)
outs = net.forward(output_layers)

# 解析检测结果
class_ids, confidences, boxes = [], [], []
height, width, channels = frame.shape
for out in outs:
    for detection in out:
        scores = detection[5:]
        class_id = np.argmax(scores)
        confidence = scores[class_id]
        if confidence > 0.1:  # 只处理置信度高于10%的检测框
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
indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.1, 0.4)
for i in range(len(boxes)):
    if i in indexes:
        x, y, w, h = boxes[i]
        if class_ids[i] < len(classes):
            label = str(classes[class_ids[i]])  # 输出类别
        else:
            label = "Unknown"
        confidence = confidences[i]
        if label == 'face':  # 只显示"person"类别
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"{label} {confidence:.2f}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

# 显示检测结果
cv2.imshow("YOLOv3 Image Detection", frame)
cv2.waitKey(0)
cv2.destroyAllWindows()