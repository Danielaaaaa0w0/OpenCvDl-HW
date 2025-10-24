import cv2

def do_gaussian_blur(image, m_val):
    """
    執行高斯模糊並返回結果。
    """
    kernel_size = 2 * m_val + 1
    # sigmaX 設為 0
    blur = cv2.GaussianBlur(image, (kernel_size, kernel_size), 0, 0)
    return blur

def do_bilateral_filter(image, m_val):
    """
    執行雙邊濾波並返回結果。
    """
    d = 2 * m_val + 1
    # sigmaColor = 90, sigmaSpace = 90
    bilateral = cv2.bilateralFilter(image, d, 90, 90)
    return bilateral

def do_median_blur(image, m_val):
    """
    執行中值濾波並返回結果。
    """
    kernel_size = 2 * m_val + 1
    # 處理 m=0 的情況 (kernel_size = 1)
    if kernel_size < 3:
        median = image.copy()
    else:
        median = cv2.medianBlur(image, kernel_size)
    return median