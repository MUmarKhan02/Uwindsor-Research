# Graph Neural Networks and Superpixels: Research Assistant Work

Work from my time as a research assistant at the University of Windsor, supporting a PhD student’s research. It covers background study, small experiments and presentations.

This is exploratory work, not a finished study. I left before the project concluded to focus on my master’s.

## Contents

### Code

| File | What it does |
|---|---|
| [mlp_cnn_digits.py](code/mlp_cnn_digits.py) | Digit classification with a scikit-learn MLP and a TensorFlow CNN |
| [gcn_cora.py](code/gcn_cora.py) | Two-layer graph convolutional network on the Cora dataset |
| [matrix_regions.py](code/matrix_regions.py) | Splits a matrix into overlapping regions |
| [image_segmentation.py](code/image_segmentation.py) | Splits an image into regions using random or k-means centroids |

### Notes

- [Graph neural networks](notes/graph-neural-networks.docx)
- [Superpixel warm-up sketches](notes/superpixel-warmup-sketches.pdf)

### Slides

- [CNN and GCN](slides/cnn-and-gcn.pptx)
- [Superpixels paper summary](slides/superpixels-paper-summary.pptx)
- [Docker](slides/docker.pptx)
- [Snowflake](slides/snowflake.pptm)

## Running the code

```bash
pip install -r requirements.txt
cd code
python gcn_cora.py
```

Cora downloads automatically on the first run. For `image_segmentation.py`, add your own image to `code/` as `car1.jpg`.

## References

- Chhablani and Sharma, [Superpixel-based Knowledge Infusion in Deep Neural Networks for Image Classification](https://arxiv.org/abs/2105.09448)
- [Official code for the paper](https://github.com/abheesht17/super-pixels) (by its authors, not me)

Figures and excerpts from other sources in the slides and notes belong to their original authors.
