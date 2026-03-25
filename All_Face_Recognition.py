import cv2
import numpy as np
import time

# 路径配置
Path = "D:/Code/PycharmProjects/pythonProject/Machine Learning/YOLOv3_model\\"  # 所有文件路径
config_path = Path + "model_files\\yolov3-face.cfg"  # YOLOv3 配置文件路径
weights_path = Path + "model_files\\yolov3-wider_16000.weights"  # YOLOv3 权重文件路径
classes_path = Path + "model_files\\face.names"  # 类别名称文件路径
video_path = Path + "input_video\\video10.mp4"  # 视频文件路径
image_path = Path + "input_pic\\image8-2.jpg"  # 修改为你的图片路径


def load_yolo_model():  # 加载类别名称和YOLO模型
    with open(classes_path, "r") as f:
        classes = [line.strip() for line in f.readlines()]  # 每行读取类别名称，存储为列表
    net = cv2.dnn.readNet(weights_path, config_path)  # 使用配置文件和权重文件加载网络
    return net, classes


def get_output_layers(net):  # 获取输出层的名称（不同 OpenCV 版本处理方式可能不同）
    layer_names = net.getLayerNames()  # 获取所有层的名称
    try:
        # 新版本 OpenCV (>=4.4)：`getUnconnectedOutLayers` 返回一个 NumPy 数组，需要展平处理
        return [layer_names[i - 1] for i in net.getUnconnectedOutLayers().flatten()]
    except AttributeError:
        # 旧版本 OpenCV (<4.4)：`getUnconnectedOutLayers` 返回一个列表
        return [layer_names[i[0] - 1] for i in net.getUnconnectedOutLayers()]


def detect_objects(frame, net, output_layers, classes):  #  检测对象
    # 图像预处理：调整图像大小、归一化
    start_time = time.time()
    blob = cv2.dnn.blobFromImage(frame, 0.00392, (320, 320), (0, 0, 0), True, crop=False)
    net.setInput(blob)
    outs = net.forward(output_layers)
    end_time = time.time()
    print(f"单帧处理时间: {end_time - start_time:.3f} 秒")

    # 解析检测结果
    class_ids, confidences, boxes = [], [], []
    height, width = frame.shape[:2]

    for out in outs: # 遍历输出层
        for detection in out:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if confidence > 0.1:  # 只处理置信度高于50%的检测框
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
            label = str(classes[class_ids[i]]) if class_ids[i] < len(classes) else "Unknown"  # 如果超出范围，则标记为未知
            if label == 'face':  # 只显示"face"类别
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)  #  绘制检测框
                cv2.putText(frame, f"{label} {confidences[i]:.2f}", (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)  # 在检测框上方绘制类别标签和置信度

    return frame


def open_source(choice): # 打开数据源
    if choice == 1:
        # 打开摄像头
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # 打开摄像头，使用 DirectShow 以避免潜在的错误
        if not cap.isOpened():  # 检查摄像头是否成功打开
            print("无法打开摄像头")
            return None
        return cap

    elif choice == 2:
        # 打开视频文件
        cap = cv2.VideoCapture(video_path)  # 从视频文件读取数据
        if not cap.isOpened():  # 检查视频文件是否成功打开
            print("无法打开视频文件")
            return None
        return cap

    elif choice == 3:
        # 读取图片
        frame = cv2.imread(image_path)  # 加载图片
        if frame is None:  # 检查图片是否成功加载
            print("无法加载图片，请检查路径")
            return None
        return frame

    else:
        print("无效输入")
        return None


def main(): # 主程序
    net, classes = load_yolo_model()  # 加载模型和类别名称
    output_layers = get_output_layers(net)  # 获取输出层名称

    choice = int(input("[1]打开摄像头进行识别\n[2]识别视频流\n[3]识别照片流\n输入数字进行选择："))
    source = open_source(choice)  # 打开数据源

    # 检查数据源是否打开成功
    if source is None:
        return

    if choice == 3:  # 处理照片流

        # 显示检测结果
        result = detect_objects(source, net, output_layers, classes)
        cv2.imshow("YOLOv3 Detection", result)

        # 释放资源并关闭窗口
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    while True:  # 处理视频流
        ret, frame = source.read()
        if not ret:  # 检查是否读取到有效帧
            print("无法读取视频流")
            break

        # 显示检测结果
        result = detect_objects(frame, net, output_layers, classes)
        cv2.imshow("YOLOv3 Detection", result)

        # 按 'q' 键退出
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # 释放资源并关闭窗口
    source.release()
    cv2.destroyAllWindows()

# 主程序入口
if __name__ == "__main__":
    main() #