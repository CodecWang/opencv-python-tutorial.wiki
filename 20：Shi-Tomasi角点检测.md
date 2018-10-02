学习Shi-Tomasi角点检测算法。<!-- more -->图片等可到[源码处](#引用)下载。

## 目标

- Shi-Tomasi角点检测算法的原理
- OpenCV函数：cv2.goodFeaturesToTrack()

## 教程

### 理解算法

> 本节包含MathJax数学公式，如果显示有问题，可尝试更换浏览器噢！

Shi-Tomasi算法是对Harris角点检测的改进，回顾一下，Harris角点响应函数R：
$$
R = detM-k(traceM)^2=\lambda_1\lambda_2-k(\lambda_1+\lambda_2)^2
$$
可以看出Harris角点检测结果和k值有关，而Shi Jianbo和Tomasi两人发现角点的稳定性和M矩阵的较小特征值有关，所以在Shi-Tomasi算法中：
$$
R = min(\lambda_1,\lambda_2)
$$
接下来与Harris一致，将R与阈值比较，大于阈值的就是角点。改进后的算法可以用下图表示：

![](http://pic.ex2tron.top/cv2_shi_tomasi_R_judge.jpg)

- 从图中可以看出当λ1和λ2都大于一个阈值λmin时，才被认为时角点。

###  OpenCV实现

因为Shi Jianbo和Tomasi两人在1994年发表的论文叫["Good features to track."](#引用)，所以OpenCV中用函数`cv2.goodFeaturesToTrack()`来实现Shi-Tomasi算法：

```python
import cv2
import numpy as np

img = cv2.imread('chessboard.png')
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Shi-Tomasi角点检测
corners = cv2.goodFeaturesToTrack(gray, 20, 0.1, 10)
corners = np.int0(corners)  # 12个角点坐标

for i in corners:
    # 压缩至一维：[[62,64]]->[62,64]
    x, y = i.ravel()
    cv2.circle(img, (x, y), 4, (0, 0, 255), -1)

cv2.imshow('dst', img)
cv2.waitKey(0)
```

![](http://pic.ex2tron.top/cv2_corner_detection_shi_tomasi.jpg)

**Shi-Tomasi算法的一个好处是，它可以直接得到角点的坐标值`corners`，**`numpy.ravel()`函数我们之前已经用过了，用于将二维矩阵压缩成一维。由于Shi-Tomasi也是基于灰度图像的，所以图片要先进行颜色转换。

函数原型：`cv2.goodFeaturesToTrack(image,maxCorners,qualityLevel,minDistance)`

- 算法首先进行角点检测，类似Harris算法，返回一个角点检测的浮点型响应结果，浮点值越高，越有可能是角点
- 其次需要指定最多找多少个角点，也就是第2个参数`maxCorners`
- 然后输入阈值参数`qualityLevel`，范围在0~1之间，这个值跟Harris算法中的阈值`0.01×dst.max()`含义相同，可以理解成角点的概率，只有大于这个阈值的点才会被认为是角点
- 最后再指定角点间的最小距离`minDistance`

前面的代码示例中，我们试图在图中寻找20个角点，并且角点之间的距离不小于10个像素，结果我们得到12个角点的坐标，因为最多就找到了12个。

函数还有一些可选参数，并不常用，可参考：[goodFeaturesToTrack()](https://docs.opencv.org/3.4.1/dd/d1a/group__imgproc__feature.html#ga1d6bb77486c8f92d79c8793ad995d541)

## 小结

- Shi-Tomasi角点检测算法是对Harris算法的改进
- Shi-Tomasi算法可以直接得到角点的坐标

## 练习

1. 对同一张图，对比Harris算法和Shi-Tomasi的优缺点

## 引用

- [本节源码](https://github.com/ex2tron/BlogCode/tree/master/Python%2BOpenCV/20.%20Shi-Tomasi角点检测)
- [Shi-Tomasi Corner Detector & Good Features to Track](https://opencv-python-tutroals.readthedocs.io/en/latest/py_tutorials/py_feature2d/py_shi_tomasi/py_shi_tomasi.html)
- [Shi, Jianbo, and Tomasi. "Good features to track." *Computer Vision and Pattern Recognition, 1994. Proceedings CVPR '94.  1994 IEEE Computer Society Conference on* IEEE, 2002:593-600.](http://xueshu.baidu.com/s?wd=paperuri%3A%28464826818a7c84224579a4828f476bc8%29&filter=sc_long_sign&sc_ks_para=q%3DGood%20features%20to%20track&sc_us=&tn=SE_baiduxueshu_c1gjeupa&ie=utf-8)