# This is a raw framework for image stitching using Harris corner detection.
# For libraries you can use modules in numpy, scipy, cv2, os, etc.
import numpy as np
from scipy import ndimage, spatial
import cv2
from os import listdir, makedirs, path
import os
import matplotlib.pyplot as plt


IMGDIR = 'Problem2Images'


def gradient_x(img):
    # convert img to grayscale
    # should we use int type to calclate gradient?
    # should we conduct some pre-processing to remove noise? which kernel should we pply?
    # which kernel should we choose to calculate gradient_x?
    # TODO
    #输入为彩色图像，则转换为灰度图
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img  
    gray = gray.astype(np.float32)

    #使用REFLECT边界的高斯模糊
    gray_blur = cv2.GaussianBlur(gray, (3, 3), sigmaX=1, sigmaY=1, borderType=cv2.BORDER_REFLECT)
    #使用Sobel算子计算x方向梯度，导数阶数在x方向为1，y方向为0
    grad_x = cv2.Sobel(gray_blur, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT)
    return grad_x

def gradient_y(img):
    # TODO
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    gray = gray.astype(np.float32)
    gray_blur = cv2.GaussianBlur(gray, (3, 3), sigmaX=1, sigmaY=1, borderType=cv2.BORDER_REFLECT)
    grad_y = cv2.Sobel(gray_blur, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT)
    return grad_y

def harris_response(img, alpha, win_size):
    # In this function you are going to claculate harris response R.
    # Please refer to 04_Feature_Detection.pdf page 32 for details. 
    # You have to discover how to calculate det(M) and trace(M), and
    # remember to smooth the gradients. 
    # Avoid using too much "for" loops to speed up.
    # TODO
    #x方向和y方向梯度
    Ix = gradient_x(img)
    Iy = gradient_y(img)
    Ixx = Ix * Ix
    Iyy = Iy * Iy
    Ixy = Ix * Iy
    #保证窗口大小为奇数
    if win_size % 2 == 0:
        win_size += 1
    sigma = max(1.0, win_size / 6.0)
    #使用Reflect border，对三个梯度乘积项进行高斯模糊平滑
    Ixx_blur = cv2.GaussianBlur(Ixx, (win_size, win_size), sigma, borderType=cv2.BORDER_REFLECT)
    Iyy_blur = cv2.GaussianBlur(Iyy, (win_size, win_size), sigma, borderType=cv2.BORDER_REFLECT)
    Ixy_blur = cv2.GaussianBlur(Ixy, (win_size, win_size), sigma, borderType=cv2.BORDER_REFLECT)

    det_M = Ixx_blur * Iyy_blur - (Ixy_blur ** 2)
    trace_M = Ixx_blur + Iyy_blur
    R = det_M - alpha * (trace_M ** 2) #计算Harris响应值R
    R = R.astype(np.float32)
    return R

def corner_selection(R, thresh, min_dist):
    # non-maximal suppression for R to get R_selection and transform selected corners to list of tuples
    # hint: 
    #   use ndimage.maximum_filter()  to achieve non-maximum suppression
    #   set those which aren’t **local maximum** to zero.
    # TODO
    H, W = R.shape[:2]
    R_thresh = R.copy()
    R_thresh[R_thresh < thresh] = 0 #将低于阈值的响应值设为0
    size = max(1, 2 * min_dist + 1) #窗口大小

    #使用最大值滤波器找到局部最大值
    local_max = ndimage.maximum_filter(R_thresh, size=size, mode='reflect')
    #创建角点掩码，只有同时满足局部最大值且大于阈值的位置为True
    corner_mask = (R_thresh == local_max) & (R_thresh > 0)

    coords = np.argwhere(corner_mask) #获取角点坐标(y, x)
    responses = R_thresh[coords[:, 0], coords[:, 1]] #获取角点的响应值
    _coords = coords[np.argsort(responses)[::-1]] #按响应值降序排列
    
    pix = [] #初始化角点列表
    occ = np.zeros((H, W), dtype=bool) #初始化占用标记矩阵
    #遍历排序后的角点，进行非极大值抑制，保证min_dist
    for y, x in _coords:
        #计算当前角点周围min_dist距离的区域
        y0 = max(0, y - min_dist)
        y1 = min(H, y + min_dist + 1)
        x0 = max(0, x - min_dist)
        x1 = min(W, x + min_dist + 1)
        #若该区域没有被占用，则选择该角点
        if not occ[y0:y1, x0:x1].any():
            pix.append((x, y))
            occ[y0:y1, x0:x1] = True #标记该区域为已占用
    return pix

def histogram_of_gradients(img, pix):
    # no template for coding, please implement by yourself.
    # You can refer to implementations on Github or other websites
    # Hint: 
    #   1. grad_x & grad_y
    #   2. grad_dir by arctan function
    #   3. for each interest point, choose m*m blocks with each consists of m*m pixels
    #   4. I divide the region into n directions (maybe 8).
    #   5. For each blocks, calculate the number of derivatives in those directions and normalize the Histogram. 
    #   6. After that, select the prominent gradient and take it as principle orientation.
    #   7. Then rotate it’s neighbor to fit principle orientation and calculate the histogram again. 
    # TODO 

    patch_size = 20 #特征块大小
    num_cells = 4 #每个方向上的单元格数
    binnum = 8 #将360度方向划分为8个区间
    clip_val = 0.2 #裁剪阈值,防止某个方向梯度过大主导特征
    ori_bins = 36 #主方向估计的bin数
    cell_size = patch_size // num_cells #单元格大小

    N = len(pix)
    L = num_cells * num_cells * binnum #特征向量长度
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    gray = gray.astype(np.float32)
    #预平滑(REFLECT边界)
    gray_blur = cv2.GaussianBlur(gray, (3, 3), sigmaX=1.0, sigmaY=1.0, borderType=cv2.BORDER_REFLECT)

    H, W = gray.shape[:2]
    #计算图像梯度
    Ix = cv2.Sobel(gray_blur, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT)
    Iy = cv2.Sobel(gray_blur, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT)
    #梯度幅值与方向 (0~360°)
    mag = np.hypot(Ix, Iy)
    ang = (np.degrees(np.arctan2(Iy, Ix)) + 360.0) % 360.0

    features = np.zeros((N, L), dtype=np.float32) #初始化特征矩阵
    half = patch_size // 2 #特征块半径

    #反射填充保证边界keypoint也有完整20x20patch
    pad = half + 1
    mag_pad = cv2.copyMakeBorder(mag, pad, pad, pad, pad, borderType=cv2.BORDER_REFLECT)
    ang_pad = cv2.copyMakeBorder(ang, pad, pad, pad, pad, borderType=cv2.BORDER_REFLECT)

    #创建高斯权重window
    xs = np.linspace(-half + 0.5, half - 0.5, patch_size)
    ys = np.linspace(-half + 0.5, half - 0.5, patch_size)
    xv, yv = np.meshgrid(xs, ys)
    sigma = patch_size / 2.0
    gaussian_window = np.exp(- (xv**2 + yv**2) / (2 * sigma**2))

    bin_width = 360.0 / float(binnum) #细分直方图的bin宽
    ori_width = 360.0 / float(ori_bins) #主方向估计的bin宽

    #保证输出features顺序与输入pix的顺序一致
    for i, (x, y) in enumerate(pix):
        #将浮点坐标转换为整数坐标
        c, r = int(round(x)),int(round(y))
        #在padding坐标系中取完整patch
        r0, r1 = r - half + pad, r + half + pad
        c0, c1 = c - half + pad, c + half + pad 
        patch_mag = mag_pad[r0:r1, c0:c1]
        patch_ang = ang_pad[r0:r1, c0:c1]
        wei_mag = patch_mag * gaussian_window #应用高斯权重

        #估计主方向
        hist36 = np.zeros(ori_bins, dtype=np.float32)
        b_idx = np.floor(patch_ang.ravel() / ori_width).astype(int) % ori_bins
        np.add.at(hist36, b_idx, wei_mag.ravel())
        p_angle = (int(np.argmax(hist36)) + 0.5) * ori_width
        #旋转到主方向
        rel_ang = (patch_ang - p_angle + 360.0) % 360.0
        
        #构建4x4x8的特征描述符
        descriptor = np.zeros((num_cells, num_cells, binnum), dtype=np.float32)
        for ci in range(num_cells):
            for cj in range(num_cells):
                #计算当前单元格在特征块中的位置
                rs, re = ci * cell_size, (ci + 1) * cell_size
                cs, ce = cj * cell_size, (cj + 1) * cell_size
                #当前单元格的梯度信息
                cell_mag = wei_mag[rs:re, cs:ce]
                cell_ang = rel_ang[rs:re, cs:ce]
                #跳过空单元格
                if cell_mag.size == 0:
                    continue
                ##线性插值分配到相邻bin
                b_float = cell_ang / bin_width
                b0 = np.floor(b_float).astype(int) % binnum
                frac = b_float - np.floor(b_float)
                np.add.at(descriptor[ci, cj, :], b0.ravel(), (cell_mag * (1.0 - frac)).ravel())
                np.add.at(descriptor[ci, cj, :], ((b0 + 1) % binnum).ravel(), (cell_mag * frac).ravel())

        desc_vec = descriptor.ravel().astype(np.float32)
        #归一化->clip->再归一化
        norm = np.linalg.norm(desc_vec) + 1e-10
        desc_vec = desc_vec / norm
        desc_vec = np.minimum(desc_vec, clip_val)
        norm2 = np.linalg.norm(desc_vec) + 1e-10
        desc_vec = desc_vec / norm2
        features[i, :] = desc_vec

    return features

def feature_matching(img_1, img_2):
    R1 = harris_response(img_1, 0.04, 9)
    R2 = harris_response(img_2, 0.04, 9)
    cor1 = corner_selection(R1, 0.01*np.max(R1), 5)
    cor2 = corner_selection(R2, 0.01*np.max(R1), 5)
    fea1 = histogram_of_gradients(img_1, cor1)
    fea2 = histogram_of_gradients(img_2, cor2)
    #保留一份原始dis0用于自适应回退
    dis0 = spatial.distance.cdist(fea1, fea2, metric='euclidean')
    dis = dis0.copy()
    #最近邻+次近邻比值检验
    threshold = 0.6
    pixels_1 = []
    pixels_2 = []
    p1, p2 = np.shape(dis)
    if p1 < p2:
        for p in range(p1):
            dis_min = np.min(dis[p])
            pos = np.argmin(dis[p])
            dis[p][pos] = np.max(dis)
            second_min = np.min(dis[p])
            if second_min <= 1e-12:
                ratio = 1.0
            else:
                ratio = dis_min/second_min
            if ratio <= threshold:
                pixels_1.append(cor1[p])
                pixels_2.append(cor2[pos])
                dis[:, pos] = np.max(dis)
    else:
        for p in range(p2):
            dis_min = np.min(dis[:, p])
            pos = np.argmin(dis[:, p])
            dis[pos][p] = np.max(dis)
            second_min = np.min(dis[:, p])
            if second_min <= 1e-12:
                ratio = 1.0
            else:
                ratio = dis_min/second_min
            if ratio <= threshold:
                pixels_2.append(cor2[p])
                pixels_1.append(cor1[pos])
                dis[pos] = np.max(dis)
    #匹配率检查与自适应回退，保证有足够匹配点供RANSAC使用，仅在失败边缘触发
    min_len = min(len(cor1), len(cor2))
    actual_rate = (len(pixels_1) / min_len) if min_len > 0 else 0.0
    required_rate = 0.03

    #若初始匹配率过低,自适应回退（MNN+距离分位数/Top-K）
    if actual_rate < required_rate and p1 > 0 and p2 > 0:
        #统计行/列的最近邻
        row_best_idx = np.argmin(dis0, axis=1) #每行最小
        col_best_idx = np.argmin(dis0, axis=0) #每列最小
        
        #互为最近邻MNN
        mnn_pairs = [(i, row_best_idx[i]) for i in range(p1) if col_best_idx[row_best_idx[i]] == i]
        mnn_dists = np.array([dis0[i, j] for (i, j) in mnn_pairs], dtype=np.float32) if mnn_pairs else np.array([], dtype=np.float32)

        sel_pairs = []
        if len(mnn_pairs) > 0:
            #自适应距离阈值,按分位数选择较好的MNN子集
            p50 = float(np.percentile(mnn_dists, 50))
            p70 = float(np.percentile(mnn_dists, 70))
            cutoff = max(p50, p70)
            for (i, j), d in zip(mnn_pairs, mnn_dists):
                if d <= cutoff:
                    sel_pairs.append((i, j))              
            #若仍然不够，再按距离取MNN的Top-K，保证给RANSAC足够样本
            need_min = max(12, int(0.04 * min_len)) #至少12或4%*min_len
            if len(sel_pairs) < need_min:
                order = np.argsort(mnn_dists)
                topK = min(len(order), max(need_min, int(0.08 * min_len)))
                extra = [(mnn_pairs[k][0], mnn_pairs[k][1]) for k in order[:topK]]
                #合并并去重
                used_i = set(i for i,_ in sel_pairs)
                used_j = set(j for _,j in sel_pairs)
                for (ii, jj) in extra:
                    if ii in used_i or jj in used_j:
                        continue
                    sel_pairs.append((ii, jj))
                    used_i.add(ii)
                    used_j.add(jj)
        #用sel_pairs构造最终像素对，覆盖初始比值检验的结果
        if len(sel_pairs) > 0:
            pixels_1 = [cor1[i] for (i, _) in sel_pairs]
            pixels_2 = [cor2[j] for (_, j) in sel_pairs]
            actual_rate = len(pixels_1) / max(min_len, 1)
    #仍低于阈值，与原先feature_matching逻辑一致，断言错误
    if actual_rate < required_rate:
        if p2 >= 2:
            sorted_row = np.sort(dis0, axis=1)
            row_best = sorted_row[:, 0]
            row_second = sorted_row[:, 1]
            ratios = np.where(row_second > 1e-12, row_best / row_second, 1.0)
            ratios = ratios[np.isfinite(ratios)]
        raise AssertionError(f"Fail to Match! 实际匹配率: {actual_rate:.4f}, 要求: {required_rate:.4f}")

    return pixels_1, pixels_2

def test_matching():
    img_1 = cv2.imread(f'{IMGDIR}/1_1.jpg')
    img_2 = cv2.imread(f'{IMGDIR}/1_2.jpg')

    img_gray_1 = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
    img_gray_2 = cv2.cvtColor(img_2, cv2.COLOR_BGR2GRAY)

    pixels_1, pixels_2 = feature_matching(img_1, img_2)

    H_1, W_1 = img_gray_1.shape
    H_2, W_2 = img_gray_2.shape

    img = np.zeros((max(H_1, H_2), W_1 + W_2, 3))
    img[:H_1, :W_1, (2, 1, 0)] = img_1 / 255
    img[:H_2, W_1:, (2, 1, 0)] = img_2 / 255
    
    plt.figure(figsize=(20, 10), dpi=300)
    plt.imshow(img)

    N = len(pixels_1)
    for i in range(N):
        x1, y1 = pixels_1[i]
        x2, y2 = pixels_2[i]
        plt.plot([x1, x2+W_1], [y1, y2])
    #plt.show()
    plt.savefig('test.jpg')

def compute_homography(pixels_1, pixels_2):
    # compute the best-fit homography using the Singular Value Decomposition (SVD)
    # homography matrix is a (3,3) matrix consisting rotation, translation and projection information.
    # consider how to form matrix A for U, S, V = np.linalg.svd((np.transpose(A)).dot(A))
    # homo_matrix = np.reshape(V[np.argmin(S)], (3, 3))
    # TODO
    pts1 = np.asarray(pixels_1, dtype=np.float64)
    pts2 = np.asarray(pixels_2, dtype=np.float64)
    n = pts1.shape[0]
    #计算源点集的归一化矩阵T1
    centroid1 = np.mean(pts1, axis=0)
    shifted1 = pts1 - centroid1
    dists1 = np.sqrt(np.sum(shifted1**2, axis=1))
    mean_dist1 = np.mean(dists1)
    scale1 = np.sqrt(2.0) / mean_dist1 if mean_dist1 > 1e-12 else 1.0
    T1 = np.array([[scale1, 0.0, -scale1 * centroid1[0]],
                  [0.0, scale1, -scale1 * centroid1[1]],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    #计算目标点集的归一化矩阵T2
    centroid2 = np.mean(pts2, axis=0)
    shifted2 = pts2 - centroid2
    dists2 = np.sqrt(np.sum(shifted2**2, axis=1))
    mean_dist2 = np.mean(dists2)
    scale2 = np.sqrt(2.0) / mean_dist2 if mean_dist2 > 1e-12 else 1.0
    T2 = np.array([[scale2, 0.0, -scale2 * centroid2[0]],
                  [0.0, scale2, -scale2 * centroid2[1]],
                  [0.0, 0.0, 1.0]], dtype=np.float64)

    #将点转换为齐次坐标并应用归一化
    ones = np.ones((n, 1), dtype=np.float64)
    pts1_h = np.hstack([pts1, ones]) #源点齐次坐标(n,3)
    pts2_h = np.hstack([pts2, ones]) #目标点齐次坐标(n,3)

    pts1_norm_h = (T1 @ pts1_h.T).T #归一化后的源点
    pts2_norm_h = (T2 @ pts2_h.T).T #归一化后的目标点
    
    #转换回笛卡尔坐标
    pts1_norm = pts1_norm_h[:, :2] / pts1_norm_h[:, 2:3] #归一化源点
    pts2_norm = pts2_norm_h[:, :2] / pts2_norm_h[:, 2:3] #归一化目标点

    #构建DLT系数矩阵A（使用归一化坐标）
    A = np.zeros((2 * n, 9), dtype=np.float64)
    for i in range(n):
        x, y = pts1_norm[i, 0], pts1_norm[i, 1] #归一化源点坐标
        xp, yp = pts2_norm[i, 0], pts2_norm[i, 1] #归一化目标点坐标  
        A[2 * i] = [-x, -y, -1, 0, 0, 0, x * xp, y * xp, xp]
        A[2 * i + 1] = [0, 0, 0, -x, -y, -1, x * yp, y * yp, yp]

    #使用SVD求解最小二乘问题
    _, _, Vt = np.linalg.svd(A)
    #取最小奇异值对应的右奇异向量
    h = Vt[-1, :]
    H_norm = h.reshape((3, 3)) #归一化坐标系中的单应性矩阵
    #反归一化：H = T2^(-1) * H_norm * T1
    H = np.linalg.inv(T2) @ H_norm @ T1
    #矩阵归一化
    if np.abs(H[2, 2]) > 1e-10:
        H = H / H[2, 2] #标准归一化
    else:
        H = H / (np.linalg.norm(H) + 1e-10)   
    H = H.astype(np.float32)
    return H

def align_pair(pixels_1, pixels_2):
    # utilize \verb|homo_coordinates| for homogeneous pixels
    # and \verb|compute_homography| to calulate homo_matrix
    # implement RANSAC to compute the optimal alignment.
    # you can refer to implementations online.
    max_iter = 1000     #最大迭代次数
    min_samples = 4     #每次迭代使用的最小样本数
    best_H = None       #最佳单应性矩阵
    best_mask = None    #最佳内点掩码
    best_cnt = 0        #最佳内点数

    #转换为numpy数组
    pts1 = np.asarray(pixels_1, dtype=np.float64)
    pts2 = np.asarray(pixels_2, dtype=np.float64)
    N = pts1.shape[0]
    #RANSAC内点阈值按目标点分布尺寸设置，最低3px
    if N >= 4:
        dx = (pts2[:,0].max() - pts2[:,0].min()) if pts2.size else 0.0
        dy = (pts2[:,1].max() - pts2[:,1].min()) if pts2.size else 0.0
        diag = float(np.hypot(dx, dy))
        thresh_in = max(3.0, 0.004 * diag)
    else:
        thresh_in = 5.0

    #预计算源点的齐次坐标
    ones = np.ones((N, 1), dtype=np.float64)
    pts1_h = np.hstack([pts1, ones])
    
    rng = np.random.default_rng()

    for iter in range(max_iter):
        #随机选择最小样本集4个点对
        sample_idx = rng.choice(N, size=min_samples, replace=False)
        sample1 = pts1[sample_idx] #源点
        sample2 = pts2[sample_idx] #目标点
        try:
            #用最小样本集计算单应性矩阵
            H_candidate = compute_homography(sample1, sample2)
        except Exception:
            #当前样本集计算失败（如点共线）则跳过此次迭代
            continue
        #检查候选矩阵的数值有效性
        if not np.isfinite(H_candidate).all():
            continue
        #将源点投影到目标图像坐标系
        proj = (H_candidate @ pts1_h.T).T
        proj_z = proj[:, 2].copy()
        mask_badz = np.abs(proj_z) < 1e-8
        proj_z[mask_badz] = 1e-8
        #转换为笛卡尔坐标
        proj_xy = proj[:, :2] / proj_z[:, None]
        #检查投影坐标的有效性
        mask_nan = ~np.isfinite(proj_xy).all(axis=1)
        #计算投影点与实际目标点的距离
        diffs = proj_xy - pts2
        dists = np.linalg.norm(diffs, axis=1)
        dists[mask_badz | mask_nan] = np.inf #无效点距离设为无穷大
        #确定内点
        mask_in = dists <= thresh_in
        count_in = int(np.sum(mask_in))
        #更新当前最佳模型
        if count_in > best_cnt:
            best_cnt = count_in
            best_mask = mask_in.copy()
            best_H = H_candidate.copy()
            #内点比例足够高时提前结束
            if (best_cnt / max(N,1)) > 0.9 and iter > 50:
                break        

    #检查是否找到了有效的单应性矩阵
    if best_H is None or best_cnt < min_samples:
        raise RuntimeError("RANSAC未能找到有效的单应性矩阵") #内点数不足
    #使用所有内点重新计算单应性矩阵
    idx_in = np.nonzero(best_mask)[0]
    if idx_in.size < min_samples:
        #回退,直接使用RANSAC找到的最佳矩阵
        est_homo = best_H
    else:
        est_homo = compute_homography(pts1[idx_in], pts2[idx_in])
    #矩阵归一化
    if np.abs(est_homo[2, 2]) > 1e-12:
        est_homo = est_homo / est_homo[2, 2]
    else:
        est_homo = est_homo / (np.linalg.norm(est_homo) + 1e-12)
    print(f"RANSAC完成: {best_cnt}/{N} 内点 (比例: {best_cnt / N:.3f})")

    return est_homo

def stitch_blend(img_1, img_2, est_homo):
    # hint: 
    # First, project four corner pixels with estimated homo-matrix
    # and converting them back to Cartesian coordinates after normalization.
    # Together with four corner pixels of the other image, we can get the size of new image plane.
    # Then, remap both image to new image plane and blend two images using Alpha Blending.
    
    #使用warpPerspective+canvas translation实现
    h1, w1 = img_1.shape[:2]
    h2, w2 = img_2.shape[:2]
    #变换img_1的四个角点，得到投影后的边界
    corners1 = np.array([[0,0,1],[w1,0,1],[0,h1,1],[w1,h1,1]], dtype=np.float32).T
    proj1 = est_homo @ corners1
    proj1 = proj1 / proj1[2:3, :]
    proj1_xy = proj1[:2, :].T #(4,2)
    #计算canvas边界，覆盖投影后的img_1和原始img_2
    all_x = np.hstack((proj1_xy[:,0], [0, w2]))
    all_y = np.hstack((proj1_xy[:,1], [0, h2]))
    x_min = np.floor(np.min(all_x)).astype(int)
    x_max = np.ceil(np.max(all_x)).astype(int)
    y_min = np.floor(np.min(all_y)).astype(int)
    y_max = np.ceil(np.max(all_y)).astype(int)
    tx = -x_min
    ty = -y_min
    canvas_w = x_max - x_min
    canvas_h = y_max - y_min

    #translation矩阵
    T = np.array([[1,0,tx],[0,1,ty],[0,0,1]], dtype=np.float32)
    H_t = T @ est_homo

    #1)warp img_1到canvas
    canvas1 = cv2.warpPerspective(img_1, H_t, (canvas_w, canvas_h), 
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))
    #2)把img_2放到canvas的偏移位置
    canvas2 = np.zeros_like(canvas1)

    x0 = max(0, int(tx))
    y0 = max(0, int(ty))
    x1 = min(canvas_w, x0 + w2)
    y1 = min(canvas_h, y0 + h2)
    sx1 = x1 - x0
    sy1 = y1 - y0
    if sx1 > 0 and sy1 > 0:
        canvas2[y0:y1, x0:x1] = img_2[0:sy1, 0:sx1]

    #构造掩码
    mask1 = (np.any(canvas1 != 0, axis=2)).astype(np.uint8) * 255
    mask2 = (np.any(canvas2 != 0, axis=2)).astype(np.uint8) * 255

    #在重叠区域匹配亮度
    overlap = (mask1 > 0) & (mask2 > 0)
    if np.any(overlap):
        for c in range(3):
            a = canvas1[..., c].astype(np.float32)[overlap]
            b = canvas2[..., c].astype(np.float32)[overlap]
            mean_a = float(a.mean()) if a.size else 0.0
            mean_b = float(b.mean()) if b.size else 0.0
            if mean_a > 1e-3:
                gain = np.clip(mean_b / mean_a, 0.7, 1.3)
                #仅对canvas1的有效区域应用
                ch = canvas1[..., c].astype(np.float32)
                ch[mask1 > 0] = np.clip(ch[mask1 > 0] * gain, 0, 255)
                canvas1[..., c] = ch.astype(np.uint8)

    #距离变换权重（内点到边界距离，重叠区柔和过渡）
    dt1 = cv2.distanceTransform((mask1 > 0).astype(np.uint8), cv2.DIST_L2, 3).astype(np.float32)
    dt2 = cv2.distanceTransform((mask2 > 0).astype(np.uint8), cv2.DIST_L2, 3).astype(np.float32)
    #归一化到[0,1]
    if dt1.max() > 0: dt1 /= dt1.max()
    if dt2.max() > 0: dt2 /= dt2.max()
    w1f = dt1
    w2f = dt2
    wsum = w1f + w2f
    wsum[wsum == 0] = 1.0
    w1n = (w1f / wsum)[:,:,None]
    w2n = (w2f / wsum)[:,:,None]

    est_img = canvas1.astype(np.float32) * w1n + canvas2.astype(np.float32) * w2n
    est_img = np.clip(est_img, 0, 255).astype(np.uint8)
    return est_img

def generate_panorama(ordered_img_seq):
    len = np.shape(ordered_img_seq)[0]
    mid = int(len/2)
    i = mid - 1
    j = mid + 1
    principle_img = ordered_img_seq[mid]
    print(f"开始生成全景图，共 {len} 张图像，中间点: {mid}")
    while(j < len):
        print(f"处理右侧图像 {j}...")
        pixels1, pixels2 = feature_matching(ordered_img_seq[j], principle_img)
        homo_matrix = align_pair(pixels1, pixels2)
        principle_img = stitch_blend(
            ordered_img_seq[j], principle_img, homo_matrix)
        principle_img=np.uint8(principle_img)
        j = j+1  
    while(i >= 0):
        print(f"处理左侧图像 {i}...")
        pixels1, pixels2 = feature_matching(ordered_img_seq[i], principle_img)
        homo_matrix = align_pair(pixels1, pixels2)
        principle_img = stitch_blend(
            ordered_img_seq[i], principle_img, homo_matrix)
        principle_img=np.uint8(principle_img)
        i = i-1  
    est_pano = principle_img
    return est_pano

if __name__ == '__main__':
    # make image list
    # call generate panorama and it should work well
    # save the generated image following the requirements
    os.makedirs('outputs', exist_ok=True)
    test_matching()
    pairs = [
        (f'{IMGDIR}/1_1.jpg', f'{IMGDIR}/1_2.jpg', 'outputs/blend_1.png'),
        (f'{IMGDIR}/2_1.jpg', f'{IMGDIR}/2_2.jpg', 'outputs/blend_2.png'),
        (f'{IMGDIR}/3_1.JPG', f'{IMGDIR}/3_2.JPG', 'outputs/blend_3.png'),
    ]
    for pA, pB, outp in pairs:
        imA = cv2.imread(pA)
        imB = cv2.imread(pB)
        if imA is None or imB is None:
            print(f'无法读取{pA}或{pB}，跳过')
            continue
        px1, px2 = feature_matching(imA, imB)
        H = align_pair(px1, px2)
        blend = stitch_blend(imA, imB, H)
        cv2.imwrite(outp, blend)
        print(f'已保存{outp}')
    print("\n")
    #五张图片拼接：Parrington示例
    try:
        img_1 = cv2.imread(f'{IMGDIR}/panoramas/parrington/prtn00.jpg')
        img_2 = cv2.imread(f'{IMGDIR}/panoramas/parrington/prtn01.jpg')
        img_3 = cv2.imread(f'{IMGDIR}/panoramas/parrington/prtn02.jpg')
        img_4 = cv2.imread(f'{IMGDIR}/panoramas/parrington/prtn03.jpg')
        img_5 = cv2.imread(f'{IMGDIR}/panoramas/parrington/prtn04.jpg')
        img_list = [img_1, img_2, img_3, img_4, img_5]
        pano = generate_panorama(img_list)
        cv2.imwrite("outputs/panorama_3-parrington.png", pano)
        print("已保存parrington拼接结果：outputs/panorama_3-parrington.png")
    except Exception as e:
        print(f"Parrington拼接失败：{e}") 
    print("\n")
    #五张Grail: grail00.jpg ... grail04.jpg -> outputs/panorama_1-grail.png
    try:
        base_grail = os.path.join(IMGDIR, 'panoramas', 'grail')
        grail_imgs = []
        for i in range(0,5):
            fname = f'grail{str(i).zfill(2)}.jpg'
            p = os.path.join(base_grail, fname)
            im = cv2.imread(p)
            if im is None:
                raise FileNotFoundError(f"无法读取图片：{p}")
            grail_imgs.append(im)
        pano_grail = generate_panorama(grail_imgs)
        cv2.imwrite(os.path.join('outputs','panorama_1-grail.png'), pano_grail)
        print("已保存grail拼接结果：outputs/panorama_1-grail.png")
    except Exception as e:
        print(f"Grail拼接失败：{e}")    
    print("\n")
    #五张Library: 10.jpg ... 14.jpg -> outputs/panorama_2-library.png
    try:
        base_lib = os.path.join(IMGDIR, 'panoramas', 'library')
        lib_imgs = []
        for fname in ['10.jpg','11.jpg','12.jpg','13.jpg','14.jpg']:
            p = os.path.join(base_lib, fname)
            im = cv2.imread(p)
            if im is None:
                raise FileNotFoundError(f"无法读取图片：{p}")
            lib_imgs.append(im)
        pano_lib = generate_panorama(lib_imgs)
        cv2.imwrite(os.path.join('outputs','panorama_2-library.png'), pano_lib)
        print("已保存library拼接结果：outputs/panorama_2-library.png")
    except Exception as e:
        print(f"Library拼接失败：{e}")
    print("\n")
    #五张Xue-Mountain-Entrance: DSC_0171 ... DSC_0175 -> outputs/panorama_4-Xue-Mountain-Entrance.png
    try:
        base_xue = os.path.join(IMGDIR, 'panoramas', 'Xue-Mountain-Entrance')
        xue_imgs = []
        for i in range(171,176):
            fname = f'DSC_{i:04d}.jpg'
            p = os.path.join(base_xue, fname)
            im = cv2.imread(p)
            if im is None:
                raise FileNotFoundError(f"无法读取图片：{p}")
            xue_imgs.append(im)
        pano_xue = generate_panorama(xue_imgs)
        cv2.imwrite(os.path.join('outputs','panorama_4-Xue-Mountain-Entrance.png'), pano_xue)
        print("已保存Xue-Mountain-Entrance拼接结果：outputs/panorama_4-Xue-Mountain-Entrance.png")
    except Exception as e:
        print(f"Xue-Mountain拼接失败：{e}")
