import cv2

def q5_1_global_threshold(image):
    """
    執行全局閾值。
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, threshold_image = cv2.threshold(gray, 80, 255, cv2.THRESH_BINARY)
    
    cv2.imshow('Original Image (Q5)', image)
    cv2.imshow('Global Threshold', threshold_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def q5_2_local_threshold(image):
    """
    執行局部 (自適應) 閾值。
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    threshold_image = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, 
                                            cv2.THRESH_BINARY, 19, -1)
    
    cv2.imshow('Original Image (Q5)', image)
    cv2.imshow('Local (Adaptive) Threshold', threshold_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()