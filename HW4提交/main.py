import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import argparse
import trimesh
import multiprocessing as mp
from tqdm import tqdm
from typing import Tuple
import time


def normalize_disparity_map(disparity_map):
    '''Normalize disparity map for visualization 
    disparity should be larger than zero
    '''
    return np.maximum(disparity_map, 0.0) / (disparity_map.max() + 1e-10)


def visualize_disparity_map(disparity_map, gt_map, save_path=None):
    '''Visualize or save disparity map and compare with ground truth
    '''
    # Normalize disparity maps
    disparity_map = normalize_disparity_map(disparity_map)
    gt_map = normalize_disparity_map(gt_map)
    # Visualize or save to file
    if save_path is None:
        concat_map = np.concatenate([disparity_map, gt_map], axis=1)
        plt.imshow(concat_map, 'gray')
        plt.show()
    else:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        concat_map = np.concatenate([disparity_map, gt_map], axis=1)
        plt.imsave(save_path, concat_map, cmap='gray')

def task1_compute_disparity_map_simple(
    ref_img: np.ndarray,        # shape (H, W)
    sec_img: np.ndarray,        # shape (H, W)
    window_size: int, 
    disparity_range: Tuple[int, int],   # (min_disparity, max_disparity)
    matching_function: str      # can be 'SSD', 'SAD', 'normalized_correlation'
):
    '''Assume image planes are parallel to each other
    Compute disparity map using simple stereo system following the steps:
    1. For each row, scan all pixels in that row
    2. Generate a window for each pixel in ref_img
    3. Search for a disparity (d) within (min_disparity, max_disparity) in sec_img 
    4. Select the best disparity that minimize window difference between ref_img[row, col] and sec_img[row, col - d]
    '''
    t0 = time.perf_counter()

    H, W = ref_img.shape
    dmin, dmax = disparity_range
    half = window_size // 2
    disparity_map = np.zeros((H, W), dtype=np.float32)

    for r in range(H):
        r0, r1 = r - half, r + half + 1
        if r0 < 0 or r1 > H:
            continue
        for c in range(W):
            c0, c1 = c - half, c + half + 1
            if c0 < 0 or c1 > W:
                continue
            win_ref = ref_img[r0:r1, c0:c1]

            best_cost = float('inf')
            best_d = 0
            # Disparity search
            for d in range(dmin, dmax + 1):
                c_sec = c - d
                cs0, cs1 = c_sec - half, c_sec + half + 1
                if cs0 < 0 or cs1 > W:
                    continue
                win_sec = sec_img[r0:r1, cs0:cs1]
    
                if matching_function == 'SSD':
                    diff = win_ref.astype(np.float32) - win_sec.astype(np.float32)
                    cost = float(np.sum(diff * diff))
                elif matching_function == 'SAD':
                    diff = win_ref.astype(np.float32) - win_sec.astype(np.float32)
                    cost = float(np.sum(np.abs(diff)))
                elif matching_function == 'normalized_correlation':
                    wr = win_ref.astype(np.float32)
                    ws = win_sec.astype(np.float32)
                    wr_mean = wr.mean()
                    ws_mean = ws.mean()
                    wr_zm = wr - wr_mean
                    ws_zm = ws - ws_mean
                    num = np.sum(wr_zm * ws_zm)
                    denom = np.sqrt(np.sum(wr_zm ** 2) * np.sum(ws_zm ** 2)) + 1e-8
                    cost = 1.0 - num / denom
                else:
                    raise ValueError

                if cost < best_cost:
                    best_cost = cost
                    best_d = d

            disparity_map[r, c] = best_d

    t1 = time.perf_counter()
    print(f"window_size={window_size}, disparity_range=({dmin},{dmax}), "
          f"matching={matching_function}, time={t1 - t0:.3f}s")

    return disparity_map

def task1_simple_disparity(ref_img, sec_img, gt_map, img_name='tsukuba'):
    '''Compute disparity maps for different settings
    '''
    window_sizes = [11, 13, 15, 17]  # different window sizes
    disparity_ranges = [(0, 12), (0, 16), (0, 20), (0, 24)]  # different disparity ranges
    matching_functions = ['SSD', 'SAD', 'normalized_correlation']
    
    disparity_maps = []
    metrics_records = []
    
    # Generate disparity maps for different settings
    for window_size in window_sizes:
        for disparity_range in disparity_ranges:
            for matching_function in matching_functions:
                print(f"Computing disparity map for window_size={window_size}, disparity_range={disparity_range}, matching_function={matching_function}")
                disp = task1_compute_disparity_map_simple(
                    ref_img, sec_img, 
                    window_size, disparity_range, matching_function
                )
                valid = (gt_map > 0) & (disp > 0)
                diff = np.abs(disp[valid] - gt_map[valid])
                mae = diff.mean()
                rmse = float(np.sqrt((diff**2).mean()))
                bad3 = float(np.mean(diff > 3.0))
                print(f"w={window_size} dr={disparity_range} mf={matching_function} "
                      f"| MAE={mae:.3f} RMSE={rmse:.3f} Bad-3px={bad3:.3f}")

                metrics_records.append({
                    'window_size': window_size, 'disparity_range': disparity_range,
                    'matching_function': matching_function, 'MAE': mae, 'RMSE': rmse, 'Bad3px': bad3
                })

                disparity_maps.append((disp, window_size, matching_function, disparity_range))
                dmin, dmax = disparity_range
                visualize_disparity_map(
                    disp, gt_map, 
                    save_path=f"output/task1_{img_name}_{window_size}_{dmin}_{dmax}_{matching_function}.png")

    return disparity_maps


def task2_compute_depth_map(disparity_map, baseline, focal_length):
    '''Compute depth map by z = fB / (x - x')
    Note that a disparity less or equal to zero should be ignored (set to zero) 
    '''
    depth_map = np.zeros_like(disparity_map, dtype=np.float32)
    valid = disparity_map > 0.0
    depth_map[valid] = (focal_length * baseline) / (disparity_map[valid] + 1e-8)
    return depth_map


def task2_visualize_pointcloud(
    ref_img: np.ndarray,        # shape (H, W, 3) 
    disparity_map: np.ndarray,  # shape (H, W)
    save_path: str = 'output/task2_tsukuba.ply'
):
    '''Visualize 3D pointcloud from disparity map following the steps:
    1. Calculate depth map from disparity
    2. Set pointcloud's XY as image's XY and and pointcloud's Z as depth
    3. Set pointcloud's color as ref_img's color
    4. Save pointcloud to ply files for visualizationh. We recommend to open ply file with MeshLab
    5. Adjust the baseline and focal_length for better performance
    6. You may need to cut some outliers for better performance
    '''
    H, W = ref_img.shape[:2]
    baseline = 10.0
    focal_length = 10.0
    depth_map = task2_compute_depth_map(disparity_map, baseline, focal_length)
    fx = float(focal_length)
    fy = float(focal_length)
    cx = float(W) / 2.0
    cy = float(H) / 2.0
    valid = disparity_map >= 1.0

    depth_map = np.zeros_like(disparity_map, dtype=np.float32)
    depth_map[valid] = (focal_length * baseline) / (disparity_map[valid] + 1e-8)

    # Points: filter valid depth and optionally remove far outliers
    valid = depth_map > 0.0
    if np.any(valid):
        max_depth = np.percentile(depth_map[valid], 95.0)
        valid &= (depth_map <= max_depth)

    ys, xs = np.where(valid)
    Z = depth_map[ys, xs]

    # Back-project to 3D (camera coordinates)
    X = ((xs.astype(np.float32) - cx) * (Z / fx))
    Y = ((ys.astype(np.float32) - cy) * (Z / fy))
    
    points = np.stack([X, Y, Z], axis=1)

    # Colors (convert BGR -> RGB)
    colors_bgr = ref_img[ys, xs]
    colors = colors_bgr[:, ::-1]

    # Save pointcloud to ply file
    pointcloud = trimesh.PointCloud(points, colors)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    pointcloud.export(save_path, file_type='ply')


def task3_compute_disparity_map_dp(ref_img, sec_img):
    ''' Conduct stereo matching with dynamic programming
    '''
    t0 = time.perf_counter()

    left = ref_img.astype(np.float32)
    right = sec_img.astype(np.float32)
    H, W = left.shape
    disparity_map_dp = np.zeros((H, W), dtype=np.float32)

    window_size = 3
    half = window_size // 2
    dmin, dmax = 0, 16
    occlusion_penalty = 40.0
    win_area = window_size * window_size

    for r in range(half, H - half):
        # DP tables
        C = np.zeros((W + 1, W + 1), dtype=np.float32)
        B = np.zeros((W + 1, W + 1), dtype=np.uint8)  # 0=match,1=occ_left,2=occ_right

        for i in range(1, W + 1):
            C[i, 0] = C[i - 1, 0] + occlusion_penalty
            B[i, 0] = 1
        for j in range(1, W + 1):
            C[0, j] = C[0, j - 1] + occlusion_penalty
            B[0, j] = 2

        for i in range(1, W + 1):
            for j in range(1, W + 1):
                d = (i - 1) - (j - 1)
                if dmin <= d <= dmax:
                    i0 = i - 1 - half; i1 = i - 1 + half + 1
                    j0 = j - 1 - half; j1 = j - 1 + half + 1
                    if i0 < 0 or i1 > W or j0 < 0 or j1 > W:
                        e_ij = float('inf')
                    else:
                        wl = left[r - half:r + half + 1, i0:i1]
                        wr = right[r - half:r + half + 1, j0:j1]
                        e_ij = float(np.sum(np.abs(wl - wr))) / win_area
                else:
                    e_ij = float('inf')

                cost_match = C[i - 1, j - 1] + e_ij
                cost_left = C[i - 1, j] + occlusion_penalty
                cost_right = C[i, j - 1] + occlusion_penalty

                if cost_match <= cost_left and cost_match <= cost_right:
                    C[i, j] = cost_match
                    B[i, j] = 0
                elif cost_left <= cost_right:
                    C[i, j] = cost_left
                    B[i, j] = 1
                else:
                    C[i, j] = cost_right
                    B[i, j] = 2

        # Backtracking
        i, j = W, W
        last_d = 0
        while i > 0 or j > 0:
            if i > 0 and j > 0 and B[i, j] == 0:
                d = (i - 1) - (j - 1)
                if d >= 0:
                    disparity_map_dp[r, i - 1] = d
                    last_d = d
                i -= 1
                j -= 1
            elif i > 0 and B[i, j] == 1:
                disparity_map_dp[r, i - 1] = last_d
                i -= 1
            elif j > 0 and B[i, j] == 2:
                j -= 1
            else:
                if i > 0:
                    disparity_map_dp[r, i - 1] = last_d
                    i -= 1
                elif j > 0:
                    j -= 1

    disparity_map_dp = cv2.medianBlur(disparity_map_dp.astype(np.float32), 3)

    t1 = time.perf_counter()
    print(f"time={t1 - t0:.3f}s (window={window_size}, disp_range=({dmin},{dmax}), occ={occlusion_penalty})")

    return disparity_map_dp


def main(tasks): 
    # 将GT与StereoBM输出统一到像素单位
    # Read images and ground truth disparity maps
    moebius_img1 = cv2.imread("data/moebius1.png")
    moebius_img1_gray = cv2.cvtColor(moebius_img1, cv2.COLOR_BGR2GRAY)
    moebius_img2 = cv2.imread("data/moebius2.png")
    moebius_img2_gray = cv2.cvtColor(moebius_img2, cv2.COLOR_BGR2GRAY)
    moebius_gt = cv2.imread("data/moebius_gt.png", cv2.IMREAD_GRAYSCALE).astype(np.float32) / 4.0

    tsukuba_img1 = cv2.imread("data/tsukuba1.jpg")
    tsukuba_img1_gray = cv2.cvtColor(tsukuba_img1, cv2.COLOR_BGR2GRAY)
    tsukuba_img2 = cv2.imread("data/tsukuba2.jpg")
    tsukuba_img2_gray = cv2.cvtColor(tsukuba_img2, cv2.COLOR_BGR2GRAY)
    tsukuba_gt = cv2.imread("data/tsukuba_gt.jpg", cv2.IMREAD_GRAYSCALE).astype(np.float32) / 16.0   

    # Task 0: Visualize cv2 Results
    if '0' in tasks:
        # Compute disparity maps using cv2
        stereo = cv2.StereoBM.create(numDisparities=64, blockSize=15)
        moebius_disparity_cv2 = stereo.compute(moebius_img1_gray, moebius_img2_gray).astype(np.float32) / 16.0
        moebius_disparity_cv2[moebius_disparity_cv2 < 0] = 0
        visualize_disparity_map(moebius_disparity_cv2, moebius_gt)
        tsukuba_disparity_cv2 = stereo.compute(tsukuba_img1_gray, tsukuba_img2_gray).astype(np.float32) / 16.0
        tsukuba_disparity_cv2[tsukuba_disparity_cv2 < 0] = 0
        visualize_disparity_map(tsukuba_disparity_cv2, tsukuba_gt)

        if '2' in tasks:
            print('Running task2 with cv2 results ...')
            task2_visualize_pointcloud(tsukuba_img1, tsukuba_disparity_cv2, save_path='output/task2_tsukuba_cv2.ply')

    ######################################################################
    # Note. Running on moebius may take a long time with your own code   #
    # In this homework, you are allowed only to deal with tsukuba images #
    ######################################################################

    # Task 1: Simple Disparity Algorithm
    if '1' in tasks:
        print('Running task1 ...')
        disparity_maps = task1_simple_disparity(tsukuba_img1_gray, tsukuba_img2_gray, tsukuba_gt, img_name='tsukuba')
        
        #####################################################
        # If you want to run on moebius images,             #
        # parallelizing with multiprocessing is recommended #
        #####################################################
        # task1_simple_disparity(moebius_img1_gray, moebius_img2_gray, moebius_gt, img_name='moebius')
        
        if '2' in tasks:
            print('Running task2 with disparity maps from task1 ...')
            for (disparity_map, window_size, matching_function, disparity_range) in disparity_maps:
                dmin, dmax = disparity_range
                task2_visualize_pointcloud(
                    tsukuba_img1, disparity_map, 
                    save_path=f'output/task2_tsukuba_{window_size}_{dmin}_{dmax}_{matching_function}.ply')      
        
    # Task 3: Non-local constraints
    if '3' in tasks:
        print('----------------- Task 3 -----------------')
        tsukuba_disparity_dp = task3_compute_disparity_map_dp(tsukuba_img1_gray, tsukuba_img2_gray)
        visualize_disparity_map(tsukuba_disparity_dp, tsukuba_gt, save_path='output/task3_tsukuba.png')
        valid = (tsukuba_gt > 0) & (tsukuba_disparity_dp > 0)
        diff = np.abs(tsukuba_disparity_dp[valid] - tsukuba_gt[valid])
        mae = diff.mean()
        rmse = np.sqrt((diff**2).mean())
        bad3 = float(np.mean(diff > 3.0))
        print(f"DP Tsukuba: MAE={mae:.3f} RMSE={rmse:.3f} Bad-3px={bad3:.3f}")

        if '2' in tasks:
            print('Running task2 with disparity maps from task3 ...')
            task2_visualize_pointcloud(tsukuba_img1, tsukuba_disparity_dp, save_path='output/task2_tsukuba_dp.ply')

if __name__ == '__main__':
    # Set tasks to run
    parser = argparse.ArgumentParser(description='Homework 4')
    parser.add_argument('--tasks', type=str, default='0123')
    args = parser.parse_args()

    main(args.tasks)
