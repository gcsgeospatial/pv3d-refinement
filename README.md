# pv3d-refinement
Refinement steps to support the detection of potentially visible pixels in 3D.

## Overview

Requires unreleased add-on to GDAL's viewshed algorithm (see [pull request](https://github.com/OSGeo/gdal/pull/13648)). This new algorithm uses an auxiliary raster containing standard deviation of elevation values to add a third output class to the viewshed result indicating points that may still be visible, e.g., marked as occluded due to sparse features like vegetation that are potentially only partially obscuring.

While this output from GDAL is powerful at detecting previously occluded pixels, it can also report many false alarms. The purpose of the methods presented in this repository is to provide refinement approaches to limit the pixels that are marked as potentially visible. We present two methods: morphological dilation and logistic regression.

## Installation

We use Pixi to create reproducible environments! Follow the instructions at pixi.sh to download and install Pixi and then simply execute the following command to setup the environment.

```
pixi shell
```

## Methods

The morphological dilation simply applies a morphological dilation with a wedge shaped structuring element in each of the eight sectors surrounding the observer location (the same wedges that the GDAL algorithms use in the plane propagation step of the viewshed creation). This fixed size dilation allows the possibility of a pixel to be visible to extend by a fixed amount before flipping to not visible. The intuition is that if the standard deviation values that led to the maybe visible label remain high, the sparse features contributing to this standard deviation will be more and more occluding.

```
python main.py dilate --longitude <lon> --latitude <lat> \path\to\viewshed.tif \path\to\output.tif
```

Striving for a more data-driven approach, we also trained a logistic regression model to help inform the extent to which points may remain visible in such conditions. To train the model, we first computed a cumulative standard deviation raster by accumulating standard deviation values along the paths between the observer and each pixel in the raster. This feature is then used in conjunction with labeled data, derived from a terrestrial laser scanner dataset at the observer position, to determine whether or not the same pixels are in fact visible. Unseen datasets similarly produce the cumulative standard deviation raster and use the trained model to create a mask, that in conjunction with the output from GDAL, can more intelligently limit the pixels that are potentially visible.

```
python main.py logreg --longitude <lon> --latitude <lat> \path\to\viewshed.tif \path\to\stdev.tif \path\to\output.tif
```