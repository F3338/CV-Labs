from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import scipy
import os
def visualize_matches(I1, I2, matches):
    # display two images side-by-side with matches
    # this code is to help you visualize the matches, you don't need
    # to use it to produce the results for the assignment

    I3 = np.zeros((I1.size[1],I1.size[0]*2,3) )
    I3[:,:I1.size[0],:] = I1
    I3[:,I1.size[0]:,:] = I2
    fig, ax = plt.subplots()
    ax.set_aspect('equal')
    ax.imshow(np.array(I3).astype(np.uint8))
    ax.plot(matches[:,0],matches[:,1],  '+r')
    ax.plot( matches[:,2] + I1.size[0], matches[:,3], '+r')
    ax.plot([matches[:,0], matches[:,2]+I1.size[0]],[matches[:,1], matches[:,3]], 'r')
    plt.show()

def normalize_points(pts):
    # Normalize points
    # 1. calculate mean and std
    # 2. build a transformation matrix
    # :return normalized_pts: normalized points
    # :return T: transformation matrix from original to normalized points
    pts = np.asarray(pts)
    centroid = np.mean(pts, axis=0) #计算质心
    pts_center = pts - centroid #中心化
    dists = np.sqrt(np.sum(pts_center**2, axis=1)) #计算到质心的距离
    mean_dist = np.mean(dists) #平均距离
    s = np.sqrt(2) / mean_dist if mean_dist != 0 else 1.0 #缩放因子，使平均距离为sqrt(2)
    #构建变换矩阵
    T = np.array([
        [s, 0, -s * centroid[0]],
        [0, s, -s * centroid[1]],
        [0, 0, 1.0]
    ])
    #将点转换为齐次坐标，应用变换
    N = pts.shape[0]
    pts_h = np.hstack((pts, np.ones((N,1))))
    pts_norm_h = (T @ pts_h.T).T
    #转换回笛卡尔坐标
    normalized_pts = pts_norm_h[:, :2] / pts_norm_h[:, 2][:, np.newaxis]
    return normalized_pts, T

def fit_fundamental(matches):
    #归一化八点算法估计基础矩阵
    #1.两侧点分别做Hartley归一化
    #2.用归一化坐标构建A（N x 9），SVD求f；
    #3.将F的最小奇异值设为0，保证rank(F)=2；
    #4.反归一化：F = T2.T @ F_rank2 @ T1

    # Calculate fundamental matrix from ground truth matches
    # 1. (normalize points if necessary)
    # 2. (x2, y2, 1) * F * (x1, y1, 1)^T = 0 -> AX = 0
    # X = (f_11, f_12, ..., f_33) 
    # build A(N x 9) from matches(N x 4) according to Eight-Point Algorithm
    # 3. use SVD (np.linalg.svd) to decomposite the matrix
    # 4. take the smallest eigen vector(9, ) as F(3 x 3)
    # 5. use SVD to decomposite F, set the smallest eigenvalue as 0, and recalculate F
    # 6. Report your fundamental matrix results
    matches = np.asarray(matches)
    pts1, pts2 = matches[:, :2], matches[:, 2:]
    #归一化点坐标
    pts1_norm, T1 = normalize_points(pts1)
    pts2_norm, T2 = normalize_points(pts2)
    N = pts1_norm.shape[0]
    A = np.zeros((N, 9))
    #构建线性方程组
    for i in range(N):
        x1, y1 = pts1_norm[i]
        x2, y2 = pts2_norm[i]
        #根据基础矩阵约束x2^T*F*x1=0构建方程
        A[i] = [x2 * x1, x2 * y1, x2,
                y2 * x1, y2 * y1, y2,
                x1,      y1,      1]
    #SVD求解最小二乘问题
    U, S, Vt = np.linalg.svd(A)
    f = Vt[-1, :] #取最小奇异值对应的右奇异向量
    F_norm = f.reshape(3, 3)
    #施加秩为2约束
    Uf, Sf, Vtf = np.linalg.svd(F_norm)
    Sf[2] = 0 #将最小奇异值设为0
    F_rank2 = Uf @ np.diag(Sf) @ Vtf
    #变换回原始坐标系
    F = T2.T @ F_rank2 @ T1
    F = F / np.linalg.norm(F)
    return F

def fit_fundamental_unnormalized(matches):
    #直接使用原始像素坐标构建线性方程组
    #不进行归一化处理
    #比较归一化与不归一化的结果差异
    matches = np.asarray(matches)
    x1y1 = matches[:, :2]
    x2y2 = matches[:, 2:]
    N = matches.shape[0]
    A = np.zeros((N, 9))
    #使用原始坐标构建线性方程组
    x1, y1 = x1y1[:,0], x1y1[:,1]
    x2, y2 = x2y2[:,0], x2y2[:,1]
    A[:,0] = x2 * x1
    A[:,1] = x2 * y1
    A[:,2] = x2
    A[:,3] = y2 * x1
    A[:,4] = y2 * y1
    A[:,5] = y2
    A[:,6] = x1
    A[:,7] = y1
    A[:,8] = 1.0
    #SVD求解
    U, S, Vt = np.linalg.svd(A)
    f = Vt[-1,:]
    F = f.reshape(3,3)
    #秩为2约束
    Uf, Sf, Vtf = np.linalg.svd(F)
    Sf[2] = 0.0
    F_rank2 = Uf @ np.diag(Sf) @ Vtf
    return F_rank2 / np.linalg.norm(F_rank2)

def visualize_fundamental(matches, F, I1, I2):
    #可视化基础矩阵对应的极线
    #将第一幅图像中的点通过基础矩阵映射到第二幅图像的极线
    #计算点到极线的最短距离和最近点
    #绘制匹配点、极线和最近点连线

    # Visualize the fundamental matrix in image 2
    N = len(matches)
    M = np.c_[matches[:,0:2], np.ones((N,1))].transpose()
    L1 = np.matmul(F, M).transpose() # transform points from 
    # the first image to get epipolar lines in the second image

    # find points on epipolar lines L closest to matches(:,3:4)
    l = np.sqrt(L1[:,0]**2 + L1[:,1]**2)
    L = np.divide(L1, np.kron(np.ones((3,1)), l).transpose())   # rescale the line
    pt_line_dist = np.multiply(L, np.c_[matches[:, 2:4], np.ones((N, 1))]).sum(axis = 1)
    closest_pt = matches[:, 2:4] - np.multiply(L[:, 0:2],np.kron(np.ones((2, 1)), pt_line_dist).transpose())

    # find endpoints of segment on epipolar line (for display purposes)
    pt1 = closest_pt - np.c_[L[:,1], -L[:,0]] * 10    # offset from the closest point is 10 pixels
    pt2 = closest_pt + np.c_[L[:,1], -L[:,0]] * 10

    # display points and segments of corresponding epipolar lines
    fig, ax = plt.subplots()
    ax.set_aspect('equal')
    ax.imshow(np.array(I2).astype(np.uint8))
    ax.plot(matches[:, 2],matches[:, 3],  '+r')
    ax.plot([matches[:, 2], closest_pt[:, 0]],[matches[:, 3], closest_pt[:, 1]], 'r')
    ax.plot([pt1[:, 0], pt2[:, 0]],[pt1[:, 1], pt2[:, 1]], 'g')
    plt.show()

def evaluate_fundamental(matches, F):
    N = len(matches)
    points1, points2 = matches[:, :2], matches[:, 2:]
    points1_homogeneous = np.concatenate([points1, np.ones((N, 1))], axis=1)
    points2_homogeneous = np.concatenate([points2, np.ones((N, 1))], axis=1)
    product = np.dot(np.dot(points2_homogeneous, F), points1_homogeneous.T)
    diag = np.diag(product)
    residual = np.mean(diag ** 2)
    return residual

#加载图像和匹配文件，可视化匹配点
## Task 0: Load data and visualize
## load images and match files for the first example
## matches[:, :2] is a point in the first image
## matches[:, 2:] is a corresponding point in the second image

library_image1 = Image.open('data/library1.jpg')
library_image2 = Image.open('data/library2.jpg')
library_matches = np.loadtxt('data/library_matches.txt')

lab_image1 = Image.open('data/lab1.jpg')
lab_image2 = Image.open('data/lab2.jpg')
lab_matches = np.loadtxt('data/lab_matches.txt')

## Visualize matches
visualize_matches(library_image1, library_image2, library_matches)
visualize_matches(lab_image1, lab_image2, lab_matches)

## Task 1: Fundamental matrix
## display second image with epipolar lines reprojected from the first image

# first, fit fundamental matrix to the matches
# Report your fundamental matrices, visualization and evaluation results
library_F = fit_fundamental(library_matches) # this is a function that you should write
visualize_fundamental(library_matches, library_F, library_image1, library_image2)
assert evaluate_fundamental(library_matches, library_F) < 0.5

lab_F = fit_fundamental(lab_matches) # this is a function that you should write
visualize_fundamental(lab_matches, lab_F, lab_image1, lab_image2) 
assert evaluate_fundamental(lab_matches, lab_F) < 0.5

#比较归一化和非归一化算法
library_F_unnorm = fit_fundamental_unnormalized(library_matches)
print("library normalized residual:", evaluate_fundamental(library_matches, library_F))
print("library unnormalized residual:", evaluate_fundamental(library_matches, library_F_unnorm))
lab_F_unnorm = fit_fundamental_unnormalized(lab_matches)
print("lab normalized residual:", evaluate_fundamental(lab_matches, lab_F))
print("lab unnormalized residual:", evaluate_fundamental(lab_matches, lab_F_unnorm))
out_dir = os.path.join(os.getcwd(), 'output')
os.makedirs(out_dir, exist_ok=True)

#保存基础矩阵结果
np.savetxt(os.path.join(out_dir, 'library_F_normalized.txt'), library_F)
np.savetxt(os.path.join(out_dir, 'library_F_unnormalized.txt'), library_F_unnorm)
np.savetxt(os.path.join(out_dir, 'lab_F_normalized.txt'), lab_F)
np.savetxt(os.path.join(out_dir, 'lab_F_unnormalized.txt'), lab_F_unnorm)

#保存极线可视化图像
for tag, matches, F, I2 in [
    ('library_norm',  library_matches, library_F,       library_image2),
    ('library_unnorm',library_matches, library_F_unnorm,library_image2),
    ('lab_norm',      lab_matches,     lab_F,           lab_image2),
    ('lab_unnorm',    lab_matches,     lab_F_unnorm,    lab_image2),
]:
    N = len(matches)
    M = np.c_[matches[:,0:2], np.ones((N,1))].T          #3xN
    L1 = (F @ M).T                                       #Nx3
    l = np.sqrt(L1[:,0]**2 + L1[:,1]**2) + 1e-12
    L = L1 / l[:,None]                                   #线归一化
    pt_line_dist = (L * np.c_[matches[:,2:4], np.ones((N,1))]).sum(axis=1)
    closest_pt = matches[:,2:4] - L[:,0:2] * pt_line_dist[:,None]
    pt1 = closest_pt - np.c_[L[:,1], -L[:,0]] * 10
    pt2 = closest_pt + np.c_[L[:,1], -L[:,0]] * 10

    fig, ax = plt.subplots(figsize=(8,6))
    ax.set_aspect('equal')
    ax.imshow(np.array(I2).astype(np.uint8))
    ax.plot(matches[:, 2],matches[:, 3],  '+r', ms=4)
    ax.plot([matches[:, 2], closest_pt[:, 0]],[matches[:, 3], closest_pt[:, 1]], 'r', lw=0.6, alpha=0.8)
    ax.plot([pt1[:, 0], pt2[:, 0]],[pt1[:, 1], pt2[:, 1]], 'g', lw=0.8, alpha=0.8)
    
    ax.set_title(f'Epipolar lines: {tag}')
    save_path = os.path.join(out_dir, f'{tag}_epilines.png')
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close(fig)

#Task1的四个残差写入summary.txt
with open(os.path.join(out_dir, 'summary.txt'), 'a', encoding='utf-8') as f:
    f.write(f'library normalized residual:   {evaluate_fundamental(library_matches, library_F):.6e}\n')
    f.write(f'library unnormalized residual: {evaluate_fundamental(library_matches, library_F_unnorm):.6e}\n')
    f.write(f'lab normalized residual:       {evaluate_fundamental(lab_matches, lab_F):.6e}\n')
    f.write(f'lab unnormalized residual:     {evaluate_fundamental(lab_matches, lab_F_unnorm):.6e}\n')


## Task 2: Camera Calibration

def calc_projection(points_2d, points_3d):
    # Calculate camera projection matrices
    # 1. Points_2d = P * Points_3d -> AX = 0
    # X = (p_11, p_12, ..., p_34) is flatten of P
    # build matrix A(2*N, 12) from points_2d
    # 2. SVD decomposite A
    # 3. take the eigen vector(12, ) of smallest eigen value
    # 4. return projection matrix(3, 4)
    # :param points_2d: 2D points N x 2
    # :param points_3d: 3D points N x 3
    # :return P: projection matrix
    points_2d = np.asarray(points_2d)
    points_3d = np.asarray(points_3d)
    N = points_2d.shape[0]
    #2D点归一化
    centroid2 = np.mean(points_2d, axis=0)
    points_2d_center = points_2d - centroid2
    mean_dist2 = np.mean(np.sqrt(np.sum(points_2d_center**2, axis=1)))
    s2 = np.sqrt(2) / mean_dist2
    T2 = np.array([[s2, 0, -s2 * centroid2[0]],
                   [0, s2, -s2 * centroid2[1]],
                   [0, 0, 1]])
    #3D点归一化
    centroid3 = np.mean(points_3d, axis=0)
    points_3d_center = points_3d - centroid3
    mean_dist3 = np.mean(np.sqrt(np.sum(points_3d_center**2, axis=1)))
    s3 = np.sqrt(3) / mean_dist3
    T3 = np.array([[s3, 0, 0, -s3 * centroid3[0]],
                   [0, s3, 0, -s3 * centroid3[1]],
                   [0, 0, s3, -s3 * centroid3[2]],
                   [0, 0, 0, 1.0]])
    #应用归一化变换
    points_2d_h = np.hstack((points_2d, np.ones((N, 1))))
    points_2d_norm_h = (T2 @ points_2d_h.T).T
    x_norm = points_2d_norm_h[:, 0] / points_2d_norm_h[:, 2]
    y_norm = points_2d_norm_h[:, 1] / points_2d_norm_h[:, 2]

    points_3d_h = np.hstack((points_3d, np.ones((N, 1))))
    points_3d_norm_h = (T3 @ points_3d_h.T).T
    X_norm = points_3d_norm_h[:, 0]
    Y_norm = points_3d_norm_h[:, 1]
    Z_norm = points_3d_norm_h[:, 2]
    #构建线性方程组
    A = np.zeros((2 * N, 12))
    for i in range(N):
        X = X_norm[i]
        Y = Y_norm[i]
        Z = Z_norm[i]
        x = x_norm[i]
        y = y_norm[i]
        #根据投影关系构建方程
        A[2 * i] = np.array([X, Y, Z, 1, 0, 0, 0, 0, -x*X, -x*Y, -x*Z, -x])
        A[2 * i + 1] = np.array([0, 0, 0, 0, X, Y, Z, 1, -y*X, -y*Y, -y*Z, -y])
    #SVD求解
    U, S, Vt = np.linalg.svd(A)
    p = Vt[-1, :]
    P_norm = p.reshape(3, 4)
    #变换回原始坐标系
    P = np.linalg.inv(T2) @ P_norm @ T3
    P = P / np.linalg.norm(P)
    return P

def rq_decomposition(P):
    #RQ分解得到相机内参K和外参R, T

    # Use RQ decomposition to calculte K, R, T
    # 1. perform RQ decomposition on left-most 3x3 matrix of P(3 x 4) to get K, R
    # 2. calculate T by P = K[R|T]
    # 3. normalize to set K[2, 2] = 1
    # :param P: projection matrix
    # :return K, R, T: camera matrices
    P = np.asarray(P)
    M = P[:, :3]
    #RQ分解：M=K*R，其中K是上三角，R是旋转矩阵
    K, R = scipy.linalg.rq(M)
    #调整符号确保K的对角线元素为正
    T_sign = np.diag(np.sign(np.diag(K)))
    for i in range(3):
        if T_sign[i, i] == 0:
            T_sign[i, i] = 1.0
    K = K @ T_sign
    R = T_sign @ R
    #归一化内参矩阵
    K = K / K[2, 2]
    #确保R是一个合法的旋转矩阵
    if np.linalg.det(R) < 0:
        R = -R
        K = -K
    #计算平移向量T的第四列
    last_col = P[:, 3]
    T = np.linalg.inv(K) @ last_col
    return K, R, T

def evaluate_points(P, points_2d, points_3d):
    # Visualize the actual 2D points and the projected 2D points calculated from
    # the projection matrix
    # You do not need to modify anything in this function, although you can if you
    # want to
    # :param P: projection matrix 3 x 4
    # :param points_2d: 2D points N x 2
    # :param points_3d: 3D points N x 3
    # :return points_3d_proj: project 3D points to 2D by P
    # :return residual: residual of points_3d_proj and points_2d

    N = len(points_3d)
    points_3d = np.hstack((points_3d, np.ones((N, 1))))
    points_3d_proj = np.dot(P, points_3d.T).T
    u = points_3d_proj[:, 0] / points_3d_proj[:, 2]
    v = points_3d_proj[:, 1] / points_3d_proj[:, 2]
    residual = np.sum(np.hypot(u-points_2d[:, 0], v-points_2d[:, 1]))
    points_3d_proj = np.hstack((u[:, np.newaxis], v[:, np.newaxis]))
    return points_3d_proj, residual

def triangulate_points(P1, P2, point1, point2):
    # Use linear least squares to triangulation 3d points
    # 1. Solve: point1 = P1 * point_3d
    #           point2 = P2 * point_3d
    # 2. use SVD decomposition to solve linear equations
    # :param P1, P2 (3 x 4): projection matrix of two cameras
    # :param point1, point2: points in two images
    # :return point_3d: 3D points calculated by triangulation
    p1 = np.asarray(point1)
    p2 = np.asarray(point2)
    A = np.zeros((4, 4))
    #构建线性方程组：x × (P * X) = 0
    A[0,:] = p1[0] * P1[2,:] - P1[0,:]
    A[1,:] = p1[1] * P1[2,:] - P1[1,:]
    A[2,:] = p2[0] * P2[2,:] - P2[0,:]
    A[3,:] = p2[1] * P2[2,:] - P2[1,:]
    U, S, Vt = np.linalg.svd(A)
    X = Vt[-1, :]
    if np.abs(X[3]) < 1e-8:
        point_3d = X[:3] / (X[3] + 1e-8)
    else:
        point_3d = X[:3] / X[3]

    return point_3d

lab_points_3d = np.loadtxt('data/lab_3d.txt')

projection_matrix = dict()
for key, points_2d in zip(["lab_a", "lab_b"], [lab_matches[:, :2], lab_matches[:, 2:]]):
    P = calc_projection(points_2d, lab_points_3d)
    points_3d_proj, residual = evaluate_points(P, points_2d, lab_points_3d)
    sq_distance = np.mean(np.sum((points_2d - points_3d_proj)**2, axis=1))
    # Check: residual should be < 20 and distance should be < 4 
    assert residual < 20.0 and sq_distance < 4.0
    projection_matrix[key] = P

#保存lab的两台相机投影矩阵
np.savetxt(os.path.join(out_dir, 'lab_a_P.txt'), projection_matrix['lab_a'])
np.savetxt(os.path.join(out_dir, 'lab_b_P.txt'), projection_matrix['lab_b'])

#计算并保存K、R、T；并记录residual与平均距离（<20 与 <4）
for cam_name, pts2d in [('lab_a', lab_matches[:, :2]), ('lab_b', lab_matches[:, 2:])]:
    P = projection_matrix[cam_name]
    K, R, T = rq_decomposition(P)
    np.savetxt(os.path.join(out_dir, f'{cam_name}_K.txt'), K)
    np.savetxt(os.path.join(out_dir, f'{cam_name}_R.txt'), R)
    np.savetxt(os.path.join(out_dir, f'{cam_name}_T.txt'), T)
    #计算residual与平均距离
    proj2d, residual = evaluate_points(P, pts2d, lab_points_3d)
    mean_dist = float(np.mean(np.linalg.norm(pts2d - proj2d, axis=1)))

    with open(os.path.join(out_dir, 'summary.txt'), 'a', encoding='utf-8') as f:
        f.write(f'{cam_name} residual: {residual:.4f}, mean 2D distance: {mean_dist:.4f}\n')

## Task 3
## Camera Centers
projection_library_a = np.loadtxt('data/library1_camera.txt')
projection_library_b = np.loadtxt('data/library2_camera.txt')
projection_matrix["library_a"] = projection_library_a
projection_matrix["library_b"] = projection_library_b

# for P in projection_matrix.values():
#     # Paste your K, R, T results in your report
#     K, R, T = rq_decomposition(P)

#对library图像进行RQ分解并保存K、R、T
for cam_name in ['library_a', 'library_b']:
    P = projection_matrix[cam_name]
    K, R, T = rq_decomposition(P)
    np.savetxt(os.path.join(out_dir, f'{cam_name}_K.txt'), K)
    np.savetxt(os.path.join(out_dir, f'{cam_name}_R.txt'), R)
    np.savetxt(os.path.join(out_dir, f'{cam_name}_T.txt'), T)


## Task 4: Triangulation
lab_points_3d_estimated = []
for point_2d_a, point_2d_b, point_3d_gt in zip(lab_matches[:, :2], lab_matches[:, 2:], lab_points_3d):
    point_3d_estimated = triangulate_points(projection_matrix['lab_a'], projection_matrix['lab_b'], point_2d_a, point_2d_b)

    # Residual between ground truth and estimated 3D points
    residual_3d = np.sum(np.linalg.norm(point_3d_gt - point_3d_estimated))
    assert residual_3d < 0.1
    lab_points_3d_estimated.append(point_3d_estimated)

# Residual between re-projected and observed 2D points
lab_points_3d_estimated = np.stack(lab_points_3d_estimated)
_, residual_a = evaluate_points(projection_matrix['lab_a'], lab_matches[:, :2], lab_points_3d_estimated)
_, residual_b = evaluate_points(projection_matrix['lab_b'], lab_matches[:, 2:], lab_points_3d_estimated)
assert residual_a < 20 and residual_b < 20

library_points_3d_estimated = []
for point_2d_a, point_2d_b in zip(library_matches[:, :2], library_matches[:, 2:]):
    point_3d_estimated = triangulate_points(projection_matrix['library_a'], projection_matrix['library_b'], point_2d_a, point_2d_b)
    library_points_3d_estimated.append(point_3d_estimated)

# Residual between re-projected and observed 2D points
library_points_3d_estimated = np.stack(library_points_3d_estimated)
_, residual_a = evaluate_points(projection_matrix['library_a'], library_matches[:, :2], library_points_3d_estimated)
_, residual_b = evaluate_points(projection_matrix['library_b'], library_matches[:, 2:], library_points_3d_estimated)
assert residual_a < 30 and residual_b < 30

np.savetxt(os.path.join(out_dir, 'lab_points_3d_estimated.txt'), lab_points_3d_estimated)
np.savetxt(os.path.join(out_dir, 'library_points_3d_estimated.txt'), library_points_3d_estimated)

#记录lab与library的重投影residual
_, lab_res_a = evaluate_points(projection_matrix['lab_a'], lab_matches[:, :2], lab_points_3d_estimated)
_, lab_res_b = evaluate_points(projection_matrix['lab_b'], lab_matches[:, 2:],  lab_points_3d_estimated)
_, lib_res_a = evaluate_points(projection_matrix['library_a'], library_matches[:, :2], library_points_3d_estimated)
_, lib_res_b = evaluate_points(projection_matrix['library_b'], library_matches[:, 2:],  library_points_3d_estimated)

with open(os.path.join(out_dir, 'summary.txt'), 'a', encoding='utf-8') as f:
    f.write(f'lab reprojection residuals:   camA={lab_res_a:.4f}, camB={lab_res_b:.4f}\n')
    f.write(f'library reprojection residuals: camA={lib_res_a:.4f}, camB={lib_res_b:.4f}\n')


## Task 5: Fundamental matrix estimation without ground-truth matches
import cv2

def fit_fundamental_without_gt(image1, image2):
    #无真实匹配的基础矩阵估计
    #实现步骤：
    #1.图像灰度化
    #2.SIFT特征检测和描述子计算
    #3.暴力匹配器进行特征匹配
    #4.比值测试筛选好的匹配
    #5.RANSAC估计基础矩阵
    #6.在内点上使用归一化八点法重新估计

    # Calculate fundamental matrix without groundtruth matches
    # 1. convert the images to gray
    # 2. compute SIFT keypoints and descriptors
    # 3. match descriptors with Brute Force Matcher
    # 4. select good matches
    # 5. extract matched keypoints
    # 6. compute fundamental matrix with RANSAC
    # :param image1, image2: two-view images
    # :return fundamental_matrix
    # :return matches: selected matched keypoints 
    #1.灰度化
    gray1 = cv2.cvtColor(image1, cv2.COLOR_RGB2GRAY) if image1.ndim==3 else image1.copy()
    gray2 = cv2.cvtColor(image2, cv2.COLOR_RGB2GRAY) if image2.ndim==3 else image2.copy()
    #2.SIFT特征与描述子
    sift = cv2.SIFT_create()
    k1, d1 = sift.detectAndCompute(gray1, None)
    k2, d2 = sift.detectAndCompute(gray2, None)
    #3.暴力匹配器进行特征匹配
    bf = cv2.BFMatcher(cv2.NORM_L2)
    raw = bf.knnMatch(d1, d2, k=2)
    #4.比值测试筛选好的匹配
    good = [m for m,n in raw if m.distance < 0.75*n.distance]
    pts1 = np.float32([k1[m.queryIdx].pt for m in good])
    pts2 = np.float32([k2[m.trainIdx].pt for m in good])
    #5.RANSAC估计F得到内点
    F_cv, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, ransacReprojThreshold=1.0, confidence=0.99)
    mask = mask.ravel().astype(bool)
    in1 = pts1[mask]
    in2 = pts2[mask]
    matches = np.hstack((in1, in2))
    #6.在内点上使用归一化八点法重新估计
    if matches.shape[0] >= 8:
        fundamental_matrix = fit_fundamental(matches)
    else:
        fundamental_matrix = F_cv
    #统计内点数量和平均残差
    avg_residual = evaluate_fundamental(matches, fundamental_matrix) if matches.shape[0] > 0 else np.inf
    print(f"Inliers: {matches.shape[0]}, average residual (inliers): {avg_residual:.4f}")
    return fundamental_matrix, matches

#house图像对的基础矩阵估计与可视化
house_image1 = Image.open('data/house1.jpg')
house_image2 = Image.open('data/house2.jpg')
house_F, house_inliers = fit_fundamental_without_gt(np.array(house_image1), np.array(house_image2))
visualize_fundamental(house_inliers, house_F, house_image1, house_image2)
#gaudi图像对的基础矩阵估计与可视化
gaudi_image1 = Image.open('data/gaudi1.jpg')
gaudi_image2 = Image.open('data/gaudi2.jpg')
gaudi_F, gaudi_inliers = fit_fundamental_without_gt(np.array(gaudi_image1), np.array(gaudi_image2))
visualize_fundamental(gaudi_inliers, gaudi_F, gaudi_image1, gaudi_image2)

#保存基础矩阵与内点
np.savetxt(os.path.join(out_dir, 'house_F.txt'), house_F)
np.savetxt(os.path.join(out_dir, 'house_inliers.txt'), house_inliers)
np.savetxt(os.path.join(out_dir, 'gaudi_F.txt'), gaudi_F)
np.savetxt(os.path.join(out_dir, 'gaudi_inliers.txt'), gaudi_inliers)

#内点匹配可视化
for tag, img1, img2, inliers in [
    ('house', house_image1, house_image2, house_inliers),
    ('gaudi', gaudi_image1, gaudi_image2, gaudi_inliers),
]:
    I1 = np.array(img1); I2 = np.array(img2)
    H1, W1 = I1.shape[:2]; H2, W2 = I2.shape[:2]
    H = max(H1, H2); W = W1 + W2
    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    canvas[:H1, :W1] = I1; canvas[:H2, W1:W1+W2] = I2

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(canvas); ax.axis('off')
    if inliers is not None and len(inliers) > 0:
        ax.plot(inliers[:,0], inliers[:,1], '+g', ms=4)
        ax.plot(inliers[:,2] + W1, inliers[:,3], '+g', ms=4)
        for m in inliers:
            ax.plot([m[0], m[2] + W1],[m[1], m[3]], color='yellow', lw=0.5, alpha=0.6)
    ax.set_title(f'{tag} inliers: {len(inliers)}')
    plt.savefig(os.path.join(out_dir, f'{tag}_inliers.png'), bbox_inches='tight', dpi=150)
    plt.close(fig)

#内点极线可视化
for tag, inliers, F, I2 in [
    ('house', house_inliers, house_F, house_image2),
    ('gaudi', gaudi_inliers, gaudi_F, gaudi_image2),
]:
    N = len(inliers)
    M = np.c_[inliers[:,0:2], np.ones((N,1))].T
    L1 = (F @ M).T
    l = np.sqrt(L1[:,0]**2 + L1[:,1]**2) + 1e-12
    L = L1 / l[:,None]
    pt_line_dist = (L * np.c_[inliers[:, 2:4], np.ones((N, 1))]).sum(axis=1)
    closest_pt = inliers[:, 2:4] - L[:, 0:2] * pt_line_dist[:, None]
    pt1 = closest_pt - np.c_[L[:,1], -L[:,0]] * 10
    pt2 = closest_pt + np.c_[L[:,1], -L[:,0]] * 10

    fig, ax = plt.subplots(figsize=(8,6))
    ax.set_aspect('equal')
    ax.imshow(np.array(I2).astype(np.uint8))
    ax.plot(inliers[:, 2], inliers[:, 3], '+r', ms=4)
    ax.plot([inliers[:, 2], closest_pt[:, 0]],[inliers[:, 3], closest_pt[:, 1]], 'r', lw=0.6, alpha=0.8)
    ax.plot([pt1[:, 0], pt2[:, 0]],[pt1[:, 1], pt2[:, 1]], 'g', lw=0.8, alpha=0.8)
    ax.set_title(f'Epipolar lines (inliers): {tag}')
    plt.savefig(os.path.join(out_dir, f'{tag}_epilines.png'), bbox_inches='tight', dpi=150)
    plt.close(fig)

#记录内点统计信息
with open(os.path.join(out_dir, 'summary.txt'), 'a', encoding='utf-8') as f:
    f.write(f'house inliers: {len(house_inliers)}, avg residual: {evaluate_fundamental(house_inliers, house_F):.6f}\n')
    f.write(f'gaudi inliers: {len(gaudi_inliers)}, avg residual: {evaluate_fundamental(gaudi_inliers, gaudi_F):.6f}\n')
print('实验结果已保存到:', out_dir)
