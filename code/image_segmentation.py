from math import *
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import random
from scipy.spatial import distance
from PIL import Image

#getting the image, splitting into regions, and then determining the centroids
def split_image_into_regions(image, num_centroids):
    height, width, _ = image.shape
    #choosing the random centroids with every centroid given a y and an x value, and determining that x,y value for the centroid on the image
    centroids_y = np.random.randint(0, height, num_centroids)
    centroids_x = np.random.randint(0, width, num_centroids)
    centroids = np.column_stack((centroids_y, centroids_x))

    #based on the nearest centroid, we assign the pixels (determining the pixels in the region)
    pixel_indices = np.indices((height, width)).reshape(2, -1).T
    distances = distance.cdist(pixel_indices, centroids)
    regions = np.argmin(distances, axis=1)

    # Reshape the regions back to the original image shape
    regions = regions.reshape((height, width))

    return regions, centroids
#same thing as previous definition but instead of randomly selecting the centroids, we apply a KMeans clustering algorithm to determine the centroids
#via related clustered pixels
def split_image_into_regions_with_kmean(image,num_centroids):
    height,width, chans = image.shape
    pixels = image.reshape((height * width, chans))

    # Apply KMeans to cluster pixels into regions
    kmeans = KMeans(n_clusters=num_centroids, random_state=0, n_init=20)
    regions = kmeans.fit_predict(pixels)

    # Reshape the regions back to the original image shape
    regions = regions.reshape((height, width))

    # Get the centroids from the KMeans model
    centroids = kmeans.cluster_centers_

    return regions, centroids
#find the euclidean distance between every 2 neighbouring pixels within the image in regards and proximity to the centroid
def euclid_distance(image,centroid):
    height, width, _ = image.shape
    indic = np.indices((height,width)).reshape(2,-1).T
    dist= distance.cdist(indic,centroid)
    return dist.reshape((height,width,-1))
def visualize_image_segmentation(image, regions, centroids, distances_matrix):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))
    
    ax1.set_title("Original Image")
    ax1.imshow(image)
    
    ax2.set_title("Segmented Regions")
    ax2.imshow(regions, cmap='tab20c')
    
    ax3.set_title("Centroids")
    ax3.imshow(image)
    ax3.scatter(centroids[:, 1], centroids[:, 0], c='red', marker='x', s=100)
    
    plt.show()
#example run that loads the image, and then shows the regions and centroids, and all the distances calculated by random centroids
num_centroid_pixels = random.randint(0,100)
img_seg = Image.open('car1.jpg')
img = np.array(img_seg)
regions, centroids = split_image_into_regions(img, num_centroid_pixels)
distances_matrix = euclid_distance(img, centroids)
print("IMAGE SIZE: ",img_seg.size)
print("HOW MANY CENTROIDS SELECTED: ", num_centroid_pixels)
print("REGIONS",regions,"\nCENTROIDS\n",centroids,"\nDIST_MATRIX\n",distances_matrix)

visualize_image_segmentation(img, regions, centroids, distances_matrix)

#visualize_image_segmentation(img, regions, centroids, distances_matrix)


#example run that loads the image, and then shows the regions and centroids, and all the distances calculated by chosen centroids based on a 
#cluster via KMeans Clustering Algorithm
# print("WITH KMEANS****************************************")
# num_centroid_pixels = random.randint(0,100)
# img_seg = Image.open('car1.jpg')
# img = np.array(img_seg)
# regions, centroids = split_image_into_regions_with_kmean(img, num_centroid_pixels)
# distances_matrix = euclid_distance(img, centroids)
# print("IMAGE SIZE: ",img_seg.size)
# print("HOW MANY CENTROIDS SELECTED: ", num_centroid_pixels)
# print("REGIONS",regions,"\nCENTROIDS\n",centroids,"\nDIST_MATRIX\n",distances_matrix)