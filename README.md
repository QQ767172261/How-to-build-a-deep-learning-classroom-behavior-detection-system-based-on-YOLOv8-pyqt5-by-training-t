如何通过训练课堂行为检测数据集 建立深度学习基于YOLOv8 pyqt5的课堂行为检测系统 推理识别检测学生课堂中的 举手阅读写作 玩手机 低头 靠桌子的动作识别
以下文字及代码仅供参考学习。
@[toc]

深度学习基于YOLOv8➕pyqt5的课堂行为检测系统
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/19d5c61291c54ef0b18f8b331887951e.png)
1模型：YOLOV8
软件：Pycharm+Anaconda
环境：python=3.9 opencv_python PyQt5
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/6431d39d60d343ab8b325a385a33ef67.png)基于YOLOv8和PyQt5的课堂行为检测系统，用于识别学生在课堂中的举手、阅读、写作、玩手机、低头和靠桌子等动作，![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/9bad2b42b4a74ed78a8f0959e4f5a020.png)


需要完成以下步骤：数据集准备与预处理、划分数据集、创建YAML配置文件、环境搭建、模型训练、推理与部署、性能评估、模型导出以及GUI开发。以下是详细的步骤和代码示例。

### 1. 数据集准备与预处理

确保你的数据集已经按照YOLO格式标注好，并且图片和标签文件都整理妥当。假设你的目录结构如下：

```
classroom_behavior_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

### 2. 划分数据集

如果还没有划分好训练集、验证集和测试集，可以使用以下Python脚本进行随机划分：

```python
import os
import random
import shutil

def split_dataset(img_dir, label_dir, ratio=(0.7, 0.2, 0.1)):
    files = [f for f in os.listdir(img_dir) if not f.startswith('.')]
    random.shuffle(files)
    
    total_files = len(files)
    train_size = int(total_files * ratio[0])
    val_size = int(total_files * ratio[1])
    
    train_set = files[:train_size]
    val_set = files[train_size:train_size + val_size]
    test_set = files[train_size + val_size:]
    
    return {'train': train_set, 'val': val_set, 'test': test_set}

# 使用该函数
split_result = split_dataset('classroom_behavior_dataset/images', 'classroom_behavior_dataset/labels')
for set_name, file_names in split_result.items():
    os.makedirs(f'classroom_behavior_dataset/{set_name}/images', exist_ok=True)
    os.makedirs(f'classroom_behavior_dataset/{set_name}/labels', exist_ok=True)
    for fn in file_names:
        shutil.move(os.path.join('classroom_behavior_dataset/images', fn),
                    os.path.join(f'classroom_behavior_dataset/{set_name}/images', fn))
        label_fn = fn.replace('.jpg', '.txt')  # 假设是.jpg图像和对应的.txt标签
        shutil.move(os.path.join('classroom_behavior_dataset/labels', label_fn),
                    os.path.join(f'classroom_behavior_dataset/{set_name}/labels', label_fn))
```

### 3. 创建YAML配置文件

创建一个名为`classroom_behavior.yaml`的配置文件，内容如下：

```yaml
path: ./classroom_behavior_dataset
train: ./train/images
val: ./val/images
test: ./test/images

nc: 6  # 类别数量
names: ['raising_hand', 'reading', 'writing', 'using_phone', 'looking_down', 'leaning_on_desk']
```

### 4. 环境搭建

安装必要的依赖项，如PyTorch、YOLOv8和PyQt5：

```bash
pip install torch torchvision torchaudio
git clone https://github.com/ultralytics/ultralytics.git
cd ultralytics
pip install -r requirements.txt
pip install PyQt5
```

### 5. 模型训练

使用下面的命令开始训练：

```bash
yolo task=detect mode=train model=yolov8n.yaml data=classroom_behavior.yaml epochs=100 imgsz=640
```

### 6. 推理与部署

完成训练后，你可以用训练好的权重对新数据进行推理：

```bash
yolo task=detect mode=predict model=runs/train/exp/weights/best.pt source=path/to/new_images
```

### 7. GUI开发

使用PyQt5开发一个简单的GUI界面：

```python
import sys
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QPushButton, QVBoxLayout, QWidget, QFileDialog, QTextEdit
from PyQt5.QtGui import QPixmap
from ultralytics import YOLO

class ClassroomBehaviorDetection(QMainWindow):
    def __init__(self):
        super().__init__()
        self.initUI()
        self.model = YOLO('runs/train/exp/weights/best.pt')

    def initUI(self):
        self.setWindowTitle('基于深度学习的课堂行为检测系统')
        self.setGeometry(100, 100, 800, 600)

        self.image_label = QLabel(self)
        self.image_label.setGeometry(10, 10, 400, 300)

        self.load_button = QPushButton('加载图片', self)
        self.load_button.setGeometry(10, 320, 100, 30)
        self.load_button.clicked.connect(self.load_image)

        self.detect_button = QPushButton('检测行为', self)
        self.detect_button.setGeometry(120, 320, 100, 30)
        self.detect_button.clicked.connect(self.detect_behavior)

        self.result_text = QTextEdit(self)
        self.result_text.setGeometry(420, 10, 370, 580)

    def load_image(self):
        options = QFileDialog.Options()
        file_name, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Images (*.png *.xpm *.jpg *.bmp);;All Files (*)", options=options)
        if file_name:
            pixmap = QPixmap(file_name)
            self.image_label.setPixmap(pixmap.scaled(self.image_label.size(), Qt.KeepAspectRatio))

    def detect_behavior(self):
        image_path = self.image_label.pixmap().toImage()
        results = self.model(image_path)
        detections = results[0].boxes.xyxy.cpu().numpy()
        labels = results[0].names

        self.result_text.clear()
        for det in detections:
            x1, y1, x2, y2 = map(int, det[:4])
            conf = det[4]
            cls_id = int(det[5])
            label = labels[cls_id]

            self.result_text.append(f'{label}: {conf:.2f} [{x1}, {y1}, {x2}, {y2}]')

if __name__ == '__main__':
    app = QApplication(sys.argv)
    ex = ClassroomBehaviorDetection()
    ex.show()
    sys.exit(app.exec_())
```

### 8. 性能评估

YOLOv8会自动生成一些性能指标（如mAP），同学可以在训练完成后查看这些结果。此外，还可以通过绘制PR曲线等方法进一步分析。这个是我跑的，作为参考学习。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/3ac65e095e964611be29211198c3f9ad.png)

### 9. 模型导出

为了将模型部署到不同的平台上，可能需要将其转换为其他格式，例如ONNX：

```bash
yolo task=detect mode=export model=runs/train/exp/weights/best.pt format=onnx
```

以上就是从数据集准备到模型部署的一个完整流程。
仅供参考学习。


### 5. 模型训练

使用下面的命令开始训练：

```bash
yolo task=detect mode=train model=yolov8n.yaml data=classroom_behavior.yaml epochs=100 imgsz=640
```

### 6. 推理与部署

完成训练后，你可以用训练好的权重对新数据进行推理：

```bash
yolo task=detect mode=predict model=runs/train/exp/weights/best.pt source=path/to/new_images
```

### 7. GUI开发

使用PyQt5开发一个简单的GUI界面：

#### 7.1 创建UI文件（`main_window.ui`）

你可以使用Qt Designer来创建UI文件，或者手动编写XML格式的UI文件。以下是一个简单的UI文件示例：

```xml
<ui version="4.0">
 <class>MainWindow</class>
 <widget class="QMainWindow" name="MainWindow">
  <property name="geometry">
   <rect>
    <x>0</x>
    <y>0</y>
    <width>800</width>
    <height>600</height>
   </rect>
  </property>
  <property name="windowTitle">
   <string>基于深度学习的课堂行为检测系统</string>
  </property>
  <widget class="QWidget" name="centralWidget">
   <layout class="QVBoxLayout" name="verticalLayout">
    <item>
     <widget class="QLabel" name="imageLabel">
      <property name="text">
       <string>Select an image or video to start detection.</string>
      </property>
      <property name="alignment">
       <set>Qt::AlignCenter</set>
      </property>
     </widget>
    </item>
    <item>
     <widget class="QPushButton" name="loadImageButton">
      <property name="text">
       <string>Load Image</string>
      </property>
     </widget>
    </item>
    <item>
     <widget class="QPushButton" name="loadVideoButton">
      <property name="text">
       <string>Load Video</string>
      </property>
     </widget>
    </item>
    <item>
     <widget class="QPushButton" name="startCameraButton">
      <property name="text">
       <string>Start Camera</string>
      </property>
     </widget>
    </item>
    <item>
     <widget class="QTextEdit" name="resultText">
      <property name="readOnly">
       <bool>true</bool>
      </property>
     </widget>
    </item>
   </layout>
  </widget>
 </widget>
 <resources/>
 <connections/>
</ui>
```

#### 7.2 将UI文件转换为Python代码

使用`pyuic5`工具将`.ui`文件转换为Python代码：

```bash
pyuic5 main_window.ui -o main_window_ui.py
```

#### 7.3 主程序文件（`main.py`）

```python
import sys
import cv2
from PyQt5.QtWidgets import QApplication, QMainWindow, QFileDialog, QTextEdit
from PyQt5.QtGui import QPixmap, QImage
from main_window_ui import Ui_MainWindow
from ultralytics import YOLO

class ClassroomBehaviorDetection(QMainWindow, Ui_MainWindow):
    def __init__(self):
        super().__init__()
        self.setupUi(self)
        self.model = YOLO('runs/train/exp/weights/best.pt')

        self.loadImageButton.clicked.connect(self.load_image)
        self.loadVideoButton.clicked.connect(self.load_video)
        self.startCameraButton.clicked.connect(self.start_camera)

    def load_image(self):
        options = QFileDialog.Options()
        file_name, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Images (*.png *.xpm *.jpg *.bmp);;All Files (*)", options=options)
        if file_name:
            pixmap = QPixmap(file_name)
            self.imageLabel.setPixmap(pixmap.scaled(self.imageLabel.size(), Qt.KeepAspectRatio))
            self.detect_behavior(file_name)

    def load_video(self):
        options = QFileDialog.Options()
        file_name, _ = QFileDialog.getOpenFileName(self, "选择视频", "", "Videos (*.mp4 *.avi);;All Files (*)", options=options)
        if file_name:
            cap = cv2.VideoCapture(file_name)
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                self.detect_behavior(frame)
                cv2.imshow('Video Detection', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            cap.release()
            cv2.destroyAllWindows()

    def start_camera(self):
        cap = cv2.VideoCapture(0)
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            self.detect_behavior(frame)
            cv2.imshow('Camera Detection', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cap.release()
        cv2.destroyAllWindows()

    def detect_behavior(self, source):
        results = self.model(source)
        detections = results[0].boxes.xyxy.cpu().numpy()
        labels = results[0].names

        self.resultText.clear()
        for det in detections:
            x1, y1, x2, y2 = map(int, det[:4])
            conf = det[4]
            cls_id = int(det[5])
            label = labels[cls_id]

            self.resultText.append(f'{label}: {conf:.2f} [{x1}, {y1}, {x2}, {y2}]')
            if isinstance(source, str):  # 如果是图片
                img = cv2.imread(source)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(img, f'{label} {conf:.2f}', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                cv2.imshow('Image Detection', img)
            elif isinstance(source, np.ndarray):  # 如果是视频或摄像头帧
                cv2.rectangle(source, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(source, f'{label} {conf:.2f}', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

if __name__ == '__main__':
    app = QApplication(sys.argv)
    ex = ClassroomBehaviorDetection()
    ex.show()
    sys.exit(app.exec_())
```


