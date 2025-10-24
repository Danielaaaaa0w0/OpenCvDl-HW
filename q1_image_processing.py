import cv2
import numpy as np

def q1_1_color_separation(image):
    """
    分離 BGR 通道並以彩色顯示。
    返回一個包含 (r_image, g_image, b_image) 的元組。
    """
    b, g, r = cv2.split(image)
    zeros = np.zeros_like(b)
    
    b_image = cv2.merge([b, zeros, zeros])
    g_image = cv2.merge([zeros, g, zeros])
    r_image = cv2.merge([zeros, zeros, r])
    
    cv2.imshow('Red Channel', r_image)
    cv2.imshow('Green Channel', g_image)
    cv2.imshow('Blue Channel', b_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def q1_2_color_transformation(image):
    """
    執行兩種灰階轉換。
    返回一個包含 (cv_gray, avg_gray) 的元組。
    """
    # Q1: 使用 OpenCV 函式
    cv_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Q2: 使用平均法
    b, g, r = cv2.split(image)
    avg_gray = (b.astype(float)/3 + g.astype(float)/3 + r.astype(float)/3).astype(np.uint8)
    
    cv2.imshow('Q1) cv_gray', cv_gray)
    cv2.imshow('Q2) avg_gray', avg_gray)
    cv2.waitKey(0)
    cv2.destroyAllWindows()