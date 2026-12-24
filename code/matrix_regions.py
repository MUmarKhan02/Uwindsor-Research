from math import *
import numpy as np
import matplotlib.pyplot as plt
#The question is:
# We have a matrix with n*m dimensions. We wanna split logically this matrix into K regular separate  regions with O overlapping pixels in their 
# boundaries.
# Just for your knowledge, we can name it super-pixels.

def euclid_distance_rgb_pixels(r,g,b):
    r = r**2
    g = g**2
    b = b**2
    dist = np.sqrt(r+g+b)
    return dist

def split_regions(matrix,k,o):
  
    #calculate the size of the region based on the dimensions of n and m, and how many regions there should be by dividing it by k
    n,m = matrix.shape
    region_size = int((n*m)/k)
    overlap = int(o*region_size)
    
    n_regions = int(np.ceil(n/region_size))
    m_regions = int(np.ceil(m/region_size))
    
    num_m = int(np.ceil(m/m_regions))
    num_n = int(np.ceil(n/n_regions))
    
    #define the matrix as 0s in a n by m dimension
    
    
    
    regions= []
    for i in range(num_n):
        for j in range(num_m):
            region_start_n = i * n_regions - o // 2
            region_end_n = (i+1)* n_regions+ o // 2
            region_start_m = j * m_regions - o // 2
            region_end_m = (j+1)* m_regions+ o // 2
            if region_start_n > 0:
                region_start_n = 0
            if region_end_n > n:
                region_end_n = n
            if region_start_m > 0:
                region_start_m = 0
            if region_end_m > m:
                region_end_m = m
            region = matrix[region_start_n:region_end_n,region_start_m:region_end_m]
            regions.append(region)
    return matrix
    # #find how many pixels are being overlapped by the size of the region
    # pixels_overlap = region_size*o
    # #size of region with the overlap
    # region_size_overlap= region_size + pixels_overlap
    # #to determine the centroid of every region within the image 
    
    # # x_centroid = np.linspace(region_size/2,n-region_size/2,int(np.sqrt(k)))#n is x axis
    # # y_centroid = np.linspace(region_size/2,m-region_size/2,int(np.sqrt(k)))#m is y axis
    
    # reg_n = int(n/k)
    # reg_m = int(m/k)
    # o_n = o*reg_n
    # o_m = o*reg_m
    
    #   #empty array to hold the regions of the matrix
    # matrix_regions = np.zeros((k,k,reg_n,reg_m,3))
    
    # for i in range(len(k)):
    #     for j in range(len(k)):
    #         r = np.abs(np.arange(n)[:,None]-x_centroid[i])
    #         g = np.abs(np.arange(m)-y_centroid[j])
    #         b = np.zeros((n,m))
    #         dist = euclid_distance_rgb_pixels(r,g,b)
    #         mask = dist < region_size/2
    #         matrix_regions.append(matrix*mask)
    # return matrix_regions

n = 800
m = 600
K = 9
O = 2
matrix = np.random.rand(n,m)
print(matrix)
regions = split_regions(matrix,K, O)
print(len(regions))
# # Plot the regions
# fig, axs = plt.subplots(int(np.sqrt(K)), int(np.sqrt(K)), figsize=(10,10))
# for i in range(len(regions)):
#     row, col = i // int(np.sqrt(K)), i % int(np.sqrt(K))
#     axs[row, col].imshow(regions[i])
#     axs[row, col].axis('off')
    
# plt.show()
