学习一种角点特征的检测方法：Harris。<!-- more -->图片等可到[源码处](#引用)下载。


## 目标

- Harris角点检测的原理
- OpenCV函数：cv2.cornerHarris()


## 教程

### 角点类型

> 本节包含MathJax数学公式，如果显示有问题，可尝试更换浏览器噢！

[上节](/2018/02/15/Python-OpenCV教程18%EF%BC%9A理解特征/)中，我们知道了在角点处沿各个方向移动，像素值都会变化：

![](http://pic.ex2tron.top/cv2_understand_features.jpg)

![](http://pic.ex2tron.top/cv2_corner_type.jpg)

Harris角点检测算法就是基于这个原理，常见的角点类型如上图。

### 代码示例

我们先来看下OpenCV中Harris角点检测的示例，后面再详细介绍算法的推导。

```python
import cv2
import numpy as np

img = cv2.imread('chessboard.png')

# 1. Harris角点检测基于灰度图像
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
# 2. Harris角点检测
dst = cv2.cornerHarris(gray, 2, 3, 0.04)
# 3. 角点标记为红色（阈值可动态调整）
img[dst > 0.01 * dst.max()] = [0, 0, 255]

cv2.imshow('dst', img)
cv2.waitKey()
```

![](http://pic.ex2tron.top/cv2_corner_detector_chessboard_small.jpg)

使用[`cv2.cornerHarris(src,blockSize,ksize,k,borderType)`](https://docs.opencv.org/3.4.1/dd/d1a/group__imgproc__feature.html#gac1fc3598018010880e370e2f709b4345)函数实现Harris角点检测：

- `src`：单通道8位或浮点型源图片
- `blockSize`：邻域大小(int)
- `ksize`：Sobel算子的孔径参数(int)
- `k`：Harris算子参数(double)
- `borderType`：边框类型，可选参数，之前讲过，参考：[卷积基础-图片边框](/2017/12/14/Python-OpenCV教程番外篇7：卷积基础-图片边框/)

由于**Harris角点检测算法是基于灰度图像的**，所以首先进行了颜色空间转换。函数的后3个参数在之后推导算法时再来解释。函数的输出`dst`是一个浮点型图像，大小跟输入相同，表示Harris角点检测的结果，浮点值越高，表示越可能是角点。所以在角点标记的时候，设定了一个阈值范围：0.01×最高浮点值，只要大于这个阈值就标记为角点。

下面我们来详细看下Harris算法的原理，涉及的数学知识较多，可以作为番外篇阅读：

### 理解算法

#### 数学基础

在推导之前，先来回顾一下简单的数学知识（其实我也早TMD忘光了( ╯□╰ )）。

首先对于一个二阶矩阵：
$$
M = \left[
 \begin{matrix}
   \lambda_1 & 0 \newline
   0 & \lambda_2 
  \end{matrix}
  \right]
$$
λ1和λ2称为M矩阵的特征值，那么M的行列式值和M的迹分别为：
$$
detM = \lambda_1*\lambda_2  ，
traceM = \lambda_1+\lambda_2
$$
再来看下椭圆的表示形式：

![](http://pic.ex2tron.top/cv2_ellipse_curve_demo.jpg)

数学中，我们用\\(\frac{x^2}{a^2}+\frac{y^2}{b^2}=1\\)表示，其实我们可以写成矩阵的形式：
$$
\left[
 \begin{matrix}
   x & y
  \end{matrix}
  \right]\left[
 \begin{matrix}
   \frac{1}{a^2} & 0  \newline
   0 & \frac{1}{b^2}
  \end{matrix}
  \right]\left[
 \begin{matrix}
   x  \newline
   y
  \end{matrix}
  \right]=1
$$
把中间的矩阵当作M，这样我们就可以得到一个椭圆半轴与特征值的关系：显然，特征值λ越大，半轴a或b越短。

另外，我们还要用到泰勒展开，一阶泰勒展开：
$$
f(x+\Delta x) = f(x)+f\prime(x)\Delta x+\cdots+\frac{f\prime^n(x)}{n!}\Delta x+R_n(x)
$$
二阶泰勒展开：
$$
f(x+\Delta x,y+\Delta y)=f(x,y)+f_x(x,y)\Delta x+f_y(x,y)\Delta y+\cdots+R_n(x,y)
$$

#### 数学推导

Harris角点检测简单来说就是先选取一个矩形块，移动这个矩形块，然后计算像素间的差值。这个矩形块称为窗口，一般矩形块内的像素点权重不同，比如中间的像素点权重明显大于周边像素。综上，Harris算法模型可以用如下公式表示：

$$
E(u,v)=\sum\limits_{x,y\in W}w(x,y)[I(x+u,y+v)-I(x,y)]^2
$$
其中W表示窗口，w(x,y)就是窗口内像素点的权重，一般取高斯函数。我们把上面的公式用泰勒级数展开：
$$
I(x+u,y+v)\approx I(x,y)+I_xu+I_yv
$$
那么带入原公式：
$$
E(u,v)=\sum w(x,y)(I_xu+I_yv)^2
$$
其中，后面的一项我们可以展开后用矩阵的方式表示：
$$
(I_xu+I_yv)^2=I_x^2u^2+I_y^2v^2+2I_xI_yuv= \left[
 \begin{matrix}
  u & v
  \end{matrix}
  \right] \left[
 \begin{matrix}
   I_x^2 & I_xI_y \newline
   I_xI_y & I_y^2 
  \end{matrix}
  \right]\left[
 \begin{matrix}
   u  \newline
   v
  \end{matrix}
  \right]
$$
这样：
$$
E(u,v)=  \left[
 \begin{matrix}
  u & v
  \end{matrix}
  \right]\{\sum w(x,y)\left[
 \begin{matrix}
   I_x^2 & I_xI_y \newline
   I_xI_y & I_y^2 
  \end{matrix}
  \right]\}\left[
 \begin{matrix}
   u  \newline
   v
  \end{matrix}
  \right] = \left[
 \begin{matrix}
 u & v
  \end{matrix}
  \right]M\left[
 \begin{matrix}
   u  \newline
   v
  \end{matrix}
  \right]
$$
M矩阵称为梯度协方差矩阵。同样地，我们把上面表达式当作一个椭圆的形式来看，假设λ1和λ2是M矩阵的两个特征值，那么**Harris算法就根据这两个特征值判断角点**：

![](http://pic.ex2tron.top/cv2_harris_theroy_lambda_judge.jpg)

- **λ1和λ2都很小且两个值比较接近时，说明椭圆的两个半轴很长，所以可以视为扁平区域**
- **λ1和λ2一大一小且差距较大时，说明两个半轴一个长一个短，所以是边缘或线段**
- **λ1和λ2都很大时，说明椭圆两个半轴都很短，所以可以看作是角点**

其实E(u,v)的表达式并不是标准的椭圆，但是可以类比理解。

上面的计算量还是很大的，所以为了计算方便，Harris给出了一个角点响应函数R：
$$
R = detM-k(traceM)^2
$$
`k`就是之前`cv2.cornerHarris()`函数中的Harris算子参数，一般取0.04~0.06。而之前的`ksize`参数表示的就是使用Sobel算子计算梯度时的卷积核大小（参考：[番外篇：图像梯度](/2017/12/18/Python-OpenCV%E6%95%99%E7%A8%8B%E7%95%AA%E5%A4%96%E7%AF%878%EF%BC%9A%E5%9B%BE%E5%83%8F%E6%A2%AF%E5%BA%A6/)），`blockSize`表示的就是`blockSize×blockSize`的窗口邻域大小。这样只需判断R的值就好了：

![](http://pic.ex2tron.top/cv2_harris_theroy_R_judge.jpg)

怎么样，看懂了吗？如果不懂也没关系，暂时会用之后，慢慢理解(❤ ω ❤)

## 小结

- Harris角点检测是一种基于灰度图像的角点检测方法
- 其原理是通过移动窗口，计算移动时窗口内像素间的差值来判断

## 引用

- [本节源码](https://github.com/ex2tron/BlogCode/tree/master/Python%2BOpenCV/19.%20Harris角点检测)
- [Harris Corner Detection](https://opencv-python-tutroals.readthedocs.io/en/latest/py_tutorials/py_feature2d/py_features_harris/py_features_harris.html)
- [Harris, C. "A combined corner and edge detector." *Proc Alvey Vision Conf* 1988.3(1988):147-151.](http://xueshu.baidu.com/s?wd=A+Combined+Corner+and+Edge+Detector&rsv_bp=0&tn=SE_baiduxueshu_c1gjeupa&rsv_spt=3&ie=utf-8&f=8&rsv_sug2=1&sc_f_para=sc_tasktype%3D%7BfirstSimpleSearch%7D&rsv_n=2)
- [【特征检测】Harris角点检测中的数学推导](https://blog.csdn.net/hujingshuang/article/details/46829627)
- [[Harris角点算法](http://www.cnblogs.com/polly333/p/5416172.html)]()
- [Harris角点算法PPT](https://wenku.baidu.com/view/b0a2788acc22bcd126ff0c48.html)
