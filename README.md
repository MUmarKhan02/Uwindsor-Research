# Graph Neural Networks and Superpixels: Research Assistant Work

Work from my time as a research assistant at the University of Windsor, supporting a PhD student’s research. It covers background study, small experiments and presentations.

This is exploratory work, not a finished study. I left before the project concluded to focus on my master’s.

## Focus

The background reading centres on using **superpixels** (groups of similar, neighbouring pixels) as nodes in a graph, so that a graph neural network (GNN) can learn how regions of an image relate to each other.

The main paper studied was [Superpixel-based Knowledge Infusion in Deep Neural Networks for Image Classification](https://arxiv.org/abs/2105.09448) by Chhablani, Sharma, Pandey and Dash (ACM SE ’22). Its approach:

1. Segment each image into superpixels with SLIC.
2. Connect superpixel centroids that are close together into a radius graph.
3. Train a CNN on the image and a GNN on the graph together, with a combined loss.

The authors report large gains on some datasets (SOCOFing fingerprints: 65.68% to 93.58%) and slightly lower accuracy on others (CIFAR-10: 77.80% to 76.81%). These are their results, not mine. Their code is at [abheesht17/super-pixels](https://github.com/abheesht17/super-pixels).

## Code

| File                                                | What it does                                                                                                                       | Notes                                                                      |
| --------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| [gcn_cora.py](code/gcn_cora.py)                     | Trains a two-layer graph convolutional network on Cora for 100 epochs, prints test accuracy and plots t-SNE views before and after | Cora is a citation network, not image data                                 |
| [mlp_cnn_digits.py](code/mlp_cnn_digits.py)         | Trains a scikit-learn MLP on 8×8 digits, then a TensorFlow CNN on MNIST                                                            | The two use different datasets, so their scores aren’t directly comparable |
| [image_segmentation.py](code/image_segmentation.py) | Splits an image into regions around random centroids and plots them                                                                | A k-means version is included, with its example run commented out          |
| [matrix_regions.py](code/matrix_regions.py)         | Early attempt at splitting a matrix into overlapping regions                                                                       | Unfinished: it returns the original matrix, not the regions                |

## Notes

- [Graph neural networks](notes/graph-neural-networks.docx): graphs, moving from CNNs to GNNs, adjacency matrices and neighbour aggregation
- [Warm-up sketches](notes/superpixel-warmup-sketches.pdf): handwritten diagrams on image regions, convolution and Euclidean distance between pixels

## Slides

- [CNN and GCN](slides/cnn-and-gcn.pptx): the layers of a CNN, the GCN propagation formula and both implementations
- [Superpixels paper summary](slides/superpixels-paper-summary.pptx): summary of the paper above, reusing its text, figures and tables
- [Docker](slides/docker.pptx): core concepts and the first setup steps for an ML project
- [Snowflake](slides/snowflake.pptm): connecting from Python, running SQL and signing up as a student

## Running the code

```bash
pip install -r requirements.txt
cd code
python gcn_cora.py
```

Cora and MNIST download automatically on the first run. For `image_segmentation.py`, add your own RGB image to `code/` as `car1.jpg`.

## Credits

Figures and excerpts from other sources in the slides and notes belong to their original authors.
