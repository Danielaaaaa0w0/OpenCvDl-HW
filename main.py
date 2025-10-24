import sys
import cv2
import numpy as np
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
    QPushButton, QGroupBox, QGridLayout, QLabel, QLineEdit, QFileDialog
)
from PyQt5.QtCore import Qt

import q1_image_processing
import q2_image_smoothing
import q3_edge_detection
import q4_transforms
import q5_adaptive_threshold

class Homework1App(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('OpenCvDl Hw1')
        
        # 儲存影像和路徑
        self.path1 = None
        self.img1 = None
        self.path2 = None
        self.img2 = None
        
        # 儲存 Q3 中間結果
        self.sobel_x = None
        self.sobel_y = None
        self.combination_norm = None

        # 初始化 UI
        self.init_ui()

    def init_ui(self):
        # 主佈局
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout()
        main_widget.setLayout(main_layout)

        # --- 左側佈局 (載入影像) ---
        left_layout = QVBoxLayout()
        left_layout.setAlignment(Qt.AlignTop)
        
        self.btn_load_img1 = QPushButton('Load Image 1')
        self.btn_load_img1.clicked.connect(self.load_image_1)
        self.lbl_img1_path = QLabel('No image loaded')
        self.lbl_img1_path.setWordWrap(True)
        
        self.btn_load_img2 = QPushButton('Load Image 2')
        self.btn_load_img2.clicked.connect(self.load_image_2)
        self.lbl_img2_path = QLabel('No image loaded')
        self.lbl_img2_path.setWordWrap(True)

        left_layout.addWidget(self.btn_load_img1)
        left_layout.addWidget(self.lbl_img1_path)
        left_layout.addSpacing(20)
        left_layout.addWidget(self.btn_load_img2)
        left_layout.addWidget(self.lbl_img2_path)
        left_layout.addStretch()

        # --- 中間佈局 (Q1, Q2, Q3) ---
        middle_layout = QVBoxLayout()
        
        # Q1: Image Processing
        q1_group = QGroupBox('1. Image Processing')
        q1_layout = QVBoxLayout()
        self.btn_q1_1 = QPushButton('1.1 Color Separation')
        self.btn_q1_1.clicked.connect(self.run_q1_1) # <---
        self.btn_q1_2 = QPushButton('1.2 Color Transformation')
        self.btn_q1_2.clicked.connect(self.run_q1_2) # <---
        q1_layout.addWidget(self.btn_q1_1)
        q1_layout.addWidget(self.btn_q1_2)
        q1_group.setLayout(q1_layout)
        
        # Q2: Image Smoothing
        q2_group = QGroupBox('2. Image Smoothing')
        q2_layout = QVBoxLayout()
        self.btn_q2_1 = QPushButton('2.1 Gaussian Blur')
        self.btn_q2_1.clicked.connect(self.run_q2_1) # <---
        self.btn_q2_2 = QPushButton('2.2 Bilateral Filter')
        self.btn_q2_2.clicked.connect(self.run_q2_2) # <---
        self.btn_q2_3 = QPushButton('2.3 Median Filter')
        self.btn_q2_3.clicked.connect(self.run_q2_3) # <---
        q2_layout.addWidget(self.btn_q2_1)
        q2_layout.addWidget(self.btn_q2_2)
        q2_layout.addWidget(self.btn_q2_3)
        q2_group.setLayout(q2_layout)
        
        # Q3: Edge Detection
        q3_group = QGroupBox('3. Edge Detection')
        q3_layout = QVBoxLayout()
        self.btn_q3_1 = QPushButton('3.1 Sobel X')
        self.btn_q3_1.clicked.connect(self.run_q3_1) # <---
        self.btn_q3_2 = QPushButton('3.2 Sobel Y')
        self.btn_q3_2.clicked.connect(self.run_q3_2) # <---
        self.btn_q3_3 = QPushButton('3.3 Combination and Threshold')
        self.btn_q3_3.clicked.connect(self.run_q3_3) # <---
        self.btn_q3_4 = QPushButton('3.4 Gradient Angle')
        self.btn_q3_4.clicked.connect(self.run_q3_4) # <---
        q3_layout.addWidget(self.btn_q3_1)
        q3_layout.addWidget(self.btn_q3_2)
        q3_layout.addWidget(self.btn_q3_3)
        q3_layout.addWidget(self.btn_q3_4)
        q3_group.setLayout(q3_layout)

        middle_layout.addWidget(q1_group)
        middle_layout.addWidget(q2_group)
        middle_layout.addWidget(q3_group)
        middle_layout.addStretch()

        # --- 右側佈局 (Q4, Q5) ---
        right_layout = QVBoxLayout()
        
        # Q4: Transforms
        q4_group = QGroupBox('4. Transforms')
        q4_layout = QGridLayout()
        q4_layout.addWidget(QLabel('Rotation:'), 0, 0)
        self.q4_rot_edit = QLineEdit('30')
        q4_layout.addWidget(self.q4_rot_edit, 0, 1)
        q4_layout.addWidget(QLabel('deg'), 0, 2)
        
        q4_layout.addWidget(QLabel('Scaling:'), 1, 0)
        self.q4_scale_edit = QLineEdit('0.9')
        q4_layout.addWidget(self.q4_scale_edit, 1, 1)
        
        q4_layout.addWidget(QLabel('Tx:'), 2, 0)
        self.q4_tx_edit = QLineEdit('535')
        q4_layout.addWidget(self.q4_tx_edit, 2, 1)
        q4_layout.addWidget(QLabel('pixel'), 2, 2)
        
        q4_layout.addWidget(QLabel('Ty:'), 3, 0)
        self.q4_ty_edit = QLineEdit('335')
        q4_layout.addWidget(self.q4_ty_edit, 3, 1)
        q4_layout.addWidget(QLabel('pixel'), 3, 2)
        
        self.btn_q4 = QPushButton('4. Transforms')
        self.btn_q4.clicked.connect(self.run_q4) # <---
        q4_layout.addWidget(self.btn_q4, 4, 0, 1, 3)
        q4_group.setLayout(q4_layout)
        
        # Q5: Adaptive Threshold
        q5_group = QGroupBox('5. Adaptive Threshold')
        q5_layout = QVBoxLayout()
        self.btn_q5_1 = QPushButton('5.1 Global Threshold')
        self.btn_q5_1.clicked.connect(self.run_q5_1) # <---
        self.btn_q5_2 = QPushButton('5.2 Local Threshold')
        self.btn_q5_2.clicked.connect(self.run_q5_2) # <---
        q5_layout.addWidget(self.btn_q5_1)
        q5_layout.addWidget(self.btn_q5_2)
        q5_group.setLayout(q5_layout)
        
        right_layout.addWidget(q4_group)
        right_layout.addWidget(q5_group)
        right_layout.addStretch()

        # --- 組合所有佈局 ---
        main_layout.addLayout(left_layout, 1)
        main_layout.addLayout(middle_layout, 1)
        main_layout.addLayout(right_layout, 1)

    # --- 輔助函式 (讀取影像、檢查影像) ---
    def load_image_1(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open Image", "", "Image Files (*.png *.jpg *.bmp)")
        if path:
            self.path1 = path
            try:
                with open(self.path1, 'rb') as f:
                    file_bytes = np.asarray(bytearray(f.read()), dtype=np.uint8)
                self.img1 = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            except Exception as e:
                print(f"Error reading file with non-ASCII path: {e}")
                self.img1 = None

            if self.img1 is not None:
                self.lbl_img1_path.setText(path.split('/')[-1])
            else:
                self.lbl_img1_path.setText('Failed to load image')
                self.path1 = None

    def load_image_2(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open Image", "", "Image Files (*.png *.jpg *.bmp)")
        if path:
            self.path2 = path
            try:
                with open(self.path2, 'rb') as f:
                    file_bytes = np.asarray(bytearray(f.read()), dtype=np.uint8)
                self.img2 = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            except Exception as e:
                print(f"Error reading file with non-ASCII path: {e}")
                self.img2 = None

            if self.img2 is not None:
                self.lbl_img2_path.setText(path.split('/')[-1])
            else:
                self.lbl_img2_path.setText('Failed to load image')
                self.path2 = None

    def check_image_1(self):
        if self.img1 is None:
            print("Please load an image into 'Load Image 1' first.")
            return False
        return True

    def check_image_2(self):
        if self.img2 is None:
            print("Please load an image into 'Load Image 2' first.")
            return False
        return True

    # --- Q1 Wrapper ---
    def run_q1_1(self):
        if not self.check_image_1(): return
        q1_image_processing.q1_1_color_separation(self.img1)

    def run_q1_2(self):
        if not self.check_image_1(): return
        q1_image_processing.q1_2_color_transformation(self.img1)

    # --- Q2 Wrapper (已修正閃退問題 v2) ---
    def run_q2_1(self):
        if not self.check_image_1(): return
        window_name = 'Gaussian Blur'
        try:
            cv2.namedWindow(window_name)
            cv2.createTrackbar('m', window_name, 0, 5, self.q2_1_on_trackbar)
            self.q2_1_on_trackbar(0)
            
            while True:
                if cv2.waitKey(50) == 27:
                    break

                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
                
            cv2.destroyWindow(window_name)
        
        except cv2.error:
            pass

    def q2_1_on_trackbar(self, m_val):
        try:
            if cv2.getWindowProperty('Gaussian Blur', cv2.WND_PROP_VISIBLE) >= 1:
                blur = q2_image_smoothing.do_gaussian_blur(self.img1, m_val)
                cv2.imshow('Gaussian Blur', blur)
        except cv2.error:
            pass
    
    def run_q2_2(self):
        if not self.check_image_1(): return
        window_name = 'Bilateral Filter'
        try:
            cv2.namedWindow(window_name)
            cv2.createTrackbar('m', window_name, 0, 5, self.q2_2_on_trackbar)
            self.q2_2_on_trackbar(0)

            while True:
                if cv2.waitKey(50) == 27:
                    break
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
            
            cv2.destroyWindow(window_name)
        
        except cv2.error:
            pass

    def q2_2_on_trackbar(self, m_val):
        try:
            if cv2.getWindowProperty('Bilateral Filter', cv2.WND_PROP_VISIBLE) >= 1:
                bilateral = q2_image_smoothing.do_bilateral_filter(self.img1, m_val)
                cv2.imshow('Bilateral Filter', bilateral)
        except cv2.error:
            pass

    def run_q2_3(self):
        if not self.check_image_2(): return
        window_name = 'Median Filter'
        try:
            cv2.namedWindow(window_name)
            cv2.createTrackbar('m', window_name, 0, 5, self.q2_3_on_trackbar)
            self.q2_3_on_trackbar(0)
            
            while True:
                if cv2.waitKey(50) == 27:
                    break
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
            
            cv2.destroyWindow(window_name)
        
        except cv2.error:
            pass

    def q2_3_on_trackbar(self, m_val):
        try:
            if cv2.getWindowProperty('Median Filter', cv2.WND_PROP_VISIBLE) >= 1:
                median = q2_image_smoothing.do_median_blur(self.img2, m_val)
                cv2.imshow('Median Filter', median)
        except cv2.error:
            pass

    # --- Q3 Wrapper ---
    def run_q3_1(self):
        if not self.check_image_1(): return
        self.sobel_x = q3_edge_detection.do_sobel_x(self.img1)

    def run_q3_2(self):
        if not self.check_image_1(): return
        self.sobel_y = q3_edge_detection.do_sobel_y(self.img1)

    def run_q3_3(self):
        if self.sobel_x is None or self.sobel_y is None:
            print("Please run 3.1 Sobel X and 3.2 Sobel Y first.")
            return
        self.combination_norm = q3_edge_detection.do_combination(self.sobel_x, self.sobel_y)

    def run_q3_4(self):
        if self.sobel_x is None or self.sobel_y is None or self.combination_norm is None:
            print("Please run 3.1, 3.2, and 3.3 first.")
            return
        q3_edge_detection.do_gradient_angle(self.sobel_x, self.sobel_y, self.combination_norm)

    # --- Q4 Wrapper ---
    def run_q4(self):
        if not self.check_image_1(): return
        try:
            angle = float(self.q4_rot_edit.text() or 0)
            scale = float(self.q4_scale_edit.text() or 1.0)
            tx = float(self.q4_tx_edit.text() or 0)
            ty = float(self.q4_ty_edit.text() or 0)
        except ValueError:
            print("Invalid input for transforms. Please enter numbers.")
            return
        q4_transforms.do_transforms(self.img1, angle, scale, tx, ty)

    # --- Q5 Wrapper ---
    def run_q5_1(self):
        if not self.check_image_1(): return
        q5_adaptive_threshold.q5_1_global_threshold(self.img1)

    def run_q5_2(self):
        if not self.check_image_1(): return
        q5_adaptive_threshold.q5_2_local_threshold(self.img1)


if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = Homework1App()
    window.show()
    sys.exit(app.exec_())