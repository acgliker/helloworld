import cv2
import numpy as np
image_path = '/Users/orange/Downloads/images.jpeg'
frame = cv2.imread(image_path)

if frame is None:
    print("错误：无法读取图片，请检查图片路径是否正确！")
else:
    # 2. 将图片从 BGR 空间转换到 HSV 空间
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # 3. 定义 HSV 中蓝色区域 lower/upper 范围
    lower_orange = np.array([22, 50, 50])
    upper_orange = np.array([42, 255, 255])

    # 4. 构建掩膜（Mask），只保留蓝色
    mask = cv2.inRange(hsv, lower_orange, upper_orange)

    # 5. 将掩膜和原图进行位运算
    res = cv2.bitwise_and(frame, frame, mask=mask)

    # 6. 显示结果窗口
    cv2.imshow('Original Image', frame)
    cv2.imshow('Mask', mask)
    cv2.imshow('Result', res)

    # 7. 等待按键后关闭所有窗口（在图片窗口上按任意键即可退出）
    cv2.waitKey(0)
    cv2.destroyAllWindows()