import cv2
import numpy as np

def convolve2d(image, kernel):
    """
    手動 2D 卷積函式。
    """
    image = image.astype(np.float32)
    k_h, k_w = kernel.shape
    pad_h = k_h // 2
    pad_w = k_w // 2

    # 使用 'reflect' 方式填充邊界
    padded_image = cv2.copyMakeBorder(image, pad_h, pad_h, pad_w, pad_w, cv2.BORDER_REFLECT)
    output = np.zeros_like(image, dtype=np.float32)
    
    for y in range(image.shape[0]):
        for x in range(image.shape[1]):
            roi = padded_image[y : y + k_h, x : x + k_w]
            output[y, x] = (roi * kernel).sum()
            
    return output

def do_sobel_x(image):
    """
    執行 Sobel X。
    返回 (sobel_x_raw, sobel_x_display)
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0, 0)
    
    sobel_x_kernel = np.array([[-1, 0, 1], 
                               [-2, 0, 2], 
                               [-1, 0, 1]], dtype=np.float32)
    
    sobel_x_raw = convolve2d(blur, sobel_x_kernel)
    
    # 為了「顯示」，取絕對值並轉換
    sobel_x_display = cv2.convertScaleAbs(sobel_x_raw)
    
    cv2.imshow('Sobel X', sobel_x_display)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    return sobel_x_raw

def do_sobel_y(image):
    """
    執行 Sobel Y。
    返回 (sobel_y_raw, sobel_y_display)
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0, 0)
    
    sobel_y_kernel = np.array([[-1, -2, -1], 
                               [ 0,  0,  0], 
                               [ 1,  2,  1]], dtype=np.float32)
    
    sobel_y_raw = convolve2d(blur, sobel_y_kernel)
    
    # 為了「顯示」，取絕對值並轉換
    sobel_y_display = cv2.convertScaleAbs(sobel_y_raw)
    
    cv2.imshow('Sobel Y', sobel_y_display)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    return sobel_y_raw

def do_combination(sobel_x_raw, sobel_y_raw):
    """
    組合 Sobel X 和 Y，並進行閾值處理。
    返回 (combination_norm, result1, result2)
    """
    combination = np.sqrt(sobel_x_raw**2 + sobel_y_raw**2)
    
    combination_norm = cv2.normalize(combination, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    
    _, result1 = cv2.threshold(combination_norm, 128, 255, cv2.THRESH_BINARY)
    _, result2 = cv2.threshold(combination_norm, 28, 255, cv2.THRESH_BINARY)
    
    cv2.imshow('Combination', combination_norm)
    cv2.imshow('Threshold 128', result1)
    cv2.imshow('Threshold 28', result2)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    return combination_norm

def do_gradient_angle(sobel_x_raw, sobel_y_raw, combination_norm):
    """
    計算梯度角度並套用遮罩。
    """
    angle_rad = np.arctan2(sobel_y_raw, sobel_x_raw)
    angle_deg = np.degrees(angle_rad)
    angle_deg[angle_deg < 0] += 360
    
    mask1 = cv2.inRange(angle_deg, 170, 190)
    mask2 = cv2.inRange(angle_deg, 260, 280)
    
    result1 = cv2.bitwise_and(combination_norm, combination_norm, mask=mask1)
    result2 = cv2.bitwise_and(combination_norm, combination_norm, mask=mask2)
    
    cv2.imshow('Angle 170-190', result1)
    cv2.imshow('Angle 260-280', result2)
    cv2.waitKey(0)
    cv2.destroyAllWindows()