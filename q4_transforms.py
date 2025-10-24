import cv2

def do_transforms(image, angle, scale, tx, ty):
    """
    執行仿射變換並返回結果。
    """
    output_w, output_h = 1920, 1080 
    center_x, center_y = 240, 200 # 簡報指定的中心點
    
    # 取得旋轉和縮放矩陣
    M = cv2.getRotationMatrix2D(center=(center_x, center_y), angle=angle, scale=scale)
    
    # 加上平移
    M[0, 2] += tx
    M[1, 2] += ty
    
    # 執行仿射變換
    result = cv2.warpAffine(image, M, (output_w, output_h))
    
    cv2.imshow('Transformed Image', result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()