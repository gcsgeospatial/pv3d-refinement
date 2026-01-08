import os
import pickle
import shutil
import tempfile

import click
import numpy as np
from tqdm import tqdm

from osgeo import ogr, osr, gdal
from scipy.ndimage import binary_dilation
from skimage.draw import line
from skimage.morphology import disk

import rasterio


def generate_cumulative_sd(
    longitude: float,
    latitude: float,
    sd_raster_path: str,
    cumulative_sd_raster_path: str,
) -> None:
    """
    Casts rays from 0-360deg starting at observer position and calculates cumualative standard
    deviation. If a 'maybe' point is found, the cumulative SD is of that point is compared to.

    Parameters:
    - longitude (float): Observer Longitude Position
    - latitude (float): Observer Latitude Position
    - sd_raster_path (str): Path to Standard Deviation Raster
    - cumulative_sd_raster_path (str): Path to output Cumulative Standard Deviation Raster
    """

    ## Read in Standard Dev
    sd_raster = gdal.Open(sd_raster_path)
    projection = sd_raster.GetProjection()
    srs = osr.SpatialReference()
    srs.ImportFromWkt(projection)

    ## other raster properties
    geotransform = sd_raster.GetGeoTransform()
    sd_raster_band = sd_raster.GetRasterBand(1)
    no_data_value = sd_raster_band.GetNoDataValue()
    sd_raster_data = sd_raster_band.ReadAsArray()
    raster_shape = sd_raster_data.shape

    ## Replace noData values with 0 for cumulative sum calculation
    sd_raster_data = np.where(sd_raster_data == no_data_value, 0, sd_raster_data)

    ## Define Observer EPSG and Create Transformer
    obs_epsg = osr.SpatialReference()
    obs_epsg.ImportFromEPSG(4326)
    transform = osr.CoordinateTransformation(obs_epsg, srs)

    ## Coordinate Transformation
    point = ogr.Geometry(ogr.wkbPoint)
    point.AddPoint(latitude, longitude)
    point.Transform(transform)
    transformed_x = point.GetX()
    transformed_y = point.GetY()
    origin_x, pixel_width, _, origin_y, _, pixel_height = geotransform
    observer_col = int((transformed_x - origin_x) / pixel_width)
    observer_row = int((transformed_y - origin_y) / pixel_height)

    sum_sd_raster = np.zeros(raster_shape, dtype=np.float32)
    sum_sd_raster[observer_row, observer_col] = sd_raster_data[
        observer_row, observer_col
    ]

    # Generate rays for all border pixels
    border_pixels = []
    for row in range(raster_shape[0]):
        border_pixels.append((row, 0))
        border_pixels.append((row, raster_shape[1] - 1))
    for col in range(1, raster_shape[1] - 1):
        border_pixels.append((0, col))
        border_pixels.append((raster_shape[0] - 1, col))

    for end_row, end_col in tqdm(border_pixels, desc="Processing rays"):
        rr, cc = line(observer_row, observer_col, end_row, end_col)
        for i in range(1, len(rr)):
            prev_row, prev_col = rr[i - 1], cc[i - 1]
            curr_row, curr_col = rr[i], cc[i]
            if (0 <= curr_row < raster_shape[0]) and (0 <= curr_col < raster_shape[1]):
                sum_sd_raster[curr_row, curr_col] = (
                    sum_sd_raster[prev_row, prev_col]
                    + sd_raster_data[curr_row, curr_col]
                )

    ## Write out Cumulative SD Raster
    driver = gdal.GetDriverByName("GTiff")
    running_total_ds = driver.Create(
        cumulative_sd_raster_path,
        sum_sd_raster.shape[1],
        sum_sd_raster.shape[0],
        1,
        gdal.GDT_Float32,
    )
    running_total_ds.SetGeoTransform(geotransform)
    running_total_ds.SetProjection(projection)

    running_total_band = running_total_ds.GetRasterBand(1)
    running_total_band.SetNoDataValue(0)
    running_total_band.WriteArray(sum_sd_raster)
    running_total_band.FlushCache()

    print(f"Cumulative Standard Deviation Written: {cumulative_sd_raster_path}")

    return


def wedge_mask(shape: tuple, center: tuple, wedge_index: int) -> np.ndarray:
    """
    Generate a mask of the specified wedge in an array.

    Parameters:
    - shape (tuple): (rows, cols) of the output array.
    - center (tuple): (y, x) coordinates of the center pixel.
    - wedge_index (int): Index of the wedge (0 to 7), representing:
        0: 0° - 45° (Right-Up)
        1: 45° - 90° (Up-Right)
        2: 90° - 135° (Up-Left)
        3: 135° - 180° (Left-Up)
        4: 180° - 225° (Left-Down)
        5: 225° - 270° (Down-Left)
        6: 270° - 315° (Down-Right)
        7: 315° - 360° (Right-Down)

    Returns:
    - mask (numpy.ndarray): A binary mask with ones in the selected wedge.
    """
    if not (0 <= wedge_index < 8):
        raise ValueError("wedge_index must be between 0 and 7.")

    rows, cols = shape
    center_y, center_x = center

    # Create coordinate grids
    y, x = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")

    # Compute angles from center (arctan2 gives angle in radians)
    # Negative y for proper orientation
    angles = np.degrees(np.arctan2(-(y - center_y), x - center_x))

    # Normalize to range [0, 360]
    angles = (angles + 360) % 360

    # Compute wedge boundaries
    wedge_start = wedge_index * 45
    wedge_end = wedge_start + 45

    # Create mask
    mask = (angles >= wedge_start) & (angles < wedge_end)

    # Convert to binary array
    return mask.astype(np.uint8)


def dilate_vis(
    longitude: float, latitude: float, in_viewshed: str, out_viewshed: str
) -> None:
    """
    Dilates visible points from viewshed tiff for masking.

    Parameters:
    - longitude (float): Observer Longitude Position
    - latitude (float): Observer Latitude Position
    - in_viewshed (str): Path to input viewshed raster
    - out_viewshed (str): Path to output viewshed raster
    """

    # Clone original file
    shutil.copy2(in_viewshed, out_viewshed)

    # Read in Viewshed Clone
    vs_raster = gdal.Open(out_viewshed, gdal.GA_Update)
    projection = vs_raster.GetProjection()
    srs = osr.SpatialReference()
    srs.ImportFromWkt(projection)

    # other raster properties
    geotransform = vs_raster.GetGeoTransform()
    vs_raster_band = vs_raster.GetRasterBand(1)
    vs_raster_data = vs_raster_band.ReadAsArray()

    # Define Observer EPSG and Create Transformer
    obs_epsg = osr.SpatialReference()
    obs_epsg.ImportFromEPSG(4326)
    transform = osr.CoordinateTransformation(obs_epsg, srs)

    # Coordinate Transformation
    point = ogr.Geometry(ogr.wkbPoint)
    point.AddPoint(latitude, longitude)
    point.Transform(transform)
    transformed_x = point.GetX()
    transformed_y = point.GetY()
    origin_x, pixel_width, _, origin_y, _, pixel_height = geotransform
    observer_col = int((transformed_x - origin_x) / pixel_width)
    observer_row = int((transformed_y - origin_y) / pixel_height)

    # Set up arrays for masking/filtering
    ds = np.copy(vs_raster_data)  # original dataset  "im2"
    ds_filtered = np.where(
        ds == 0, 0, np.where(ds == 2, 0, np.where(ds == 255, 1, ds))
    )  # converts maybe to 0 "im3"
    ds_color = np.where(ds == 255, 1, ds)  # shows yes/no/maybe "im4"

    ds_color2 = ds_color.copy()

    # Loop over angles
    for i in range(8):
        d = disk(41)
        dmask = wedge_mask(d.shape, (41, 41), i)
        d &= dmask

        mask = wedge_mask(ds_filtered.shape, (observer_row, observer_col), i)
        masked_result_disk = binary_dilation(
            ds_filtered, d, iterations=1, mask=mask
        ).astype(ds_filtered.dtype)

        ds_color2 = np.where(
            (ds_color == 2) & ((masked_result_disk - ds_filtered) == 1), 3, ds_color2
        )

    # Filtering Maybe points
    result_array = np.zeros_like(vs_raster_data, dtype=np.uint8)
    result_array[(ds_color2 == 1) & (ds_color == 1)] = 255  # Keep Visibles
    result_array[(ds_color2 == 0) & (ds_color == 0)] = 0  # not visibles
    result_array[(ds_color2 == 3) & (ds_color == 2)] = 2  #  Keeping maybes in region

    # Write updated Raster out
    vs_raster_band.WriteArray(result_array)
    vs_raster_band.FlushCache()
    print("Dilation Corrections Saved: ", out_viewshed)

    return


def logreg_vis(
    longitude: float,
    latitude: float,
    model: str,
    in_viewshed: str,
    sd_raster: str,
    out_viewshed: str,
) -> None:
    """
    Limits 'maybe' visible points based on logistic regression prediction.

    Parameters:
    - longitude (float): Observer Longitude Position
    - latitude (float): Observer Latitude Position
    - model (str): Path to saved model
    - in_viewshed (str): Path to input viewshed raster
    - sd_raster (str): Path to Standard Deviation Raster
    - out_viewshed (str): Path to output viewshed raster
    """

    if model is None:
        cwd = os.path.dirname(os.path.realpath(__file__))
        model_path = os.path.join(cwd, "log_reg_pretrained_S1.pkl")
    else:
        model_path = model

    # open model
    with open(model_path, "rb") as file:
        loaded_model = pickle.load(file)

    with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as cumsd_tmpfile:
        generate_cumulative_sd(longitude, latitude, sd_raster, cumsd_tmpfile.name)

    # Read in Data with Windowed Read
    with (
        rasterio.open(in_viewshed) as vs_test,
        rasterio.open(cumsd_tmpfile.name) as sd_test,
    ):
        if vs_test.crs != sd_test.crs:
            raise ValueError("CRS Mismatch")

        if vs_test.shape != sd_test.shape:
            raise ValueError("Shape Mismatch")

        if vs_test.bounds != sd_test.bounds:
            raise ValueError("Bounds Mismatch")

        sd_test_data = sd_test.read(1)
        vs_test_data = vs_test.read(1)

        # Flatten SD data to 1d array
        og_r, og_c = sd_test_data.shape
        sd_test_data = sd_test_data.flatten()

        # Prediction
        prediction = loaded_model.predict(sd_test_data.reshape(-1, 1))

        # reshape array for masking
        pred_raster = prediction.reshape(og_r, og_c)

        # use output of pred_raster as mask
        result_array = np.zeros_like(vs_test_data, dtype=np.uint8)
        result_array[vs_test_data == 255] = 255  # Keep Visibles
        result_array[vs_test_data == 0] = 0  # not visibles
        result_array[(pred_raster == 1) & (vs_test_data == 2)] = (
            2  #  Keeping maybes in region
        )
        result_array[(pred_raster == 0) & (vs_test_data == 2)] = (
            0  #  remove maybes out of region
        )

        # Write results raster out
        with rasterio.open(out_viewshed, "w", **vs_test.meta) as out_raster:
            out_raster.write(result_array, 1)

        print(f"Refined viewshed written to {out_viewshed}")

        return


@click.group()
def main():
    """Main entry point for the CLI."""
    pass


@main.command()
@click.option("--longitude", type=float, required=True, help="Observer longitude")
@click.option("--latitude", type=float, required=True, help="Observer latitude")
@click.argument("in_viewshed", type=click.Path(exists=True))
@click.argument("out_viewshed", type=click.Path())
def dilate(longitude, latitude, in_viewshed, out_viewshed):
    """Limit 'maybe' visible points based on morphological dilation from visible points."""
    dilate_vis(longitude, latitude, in_viewshed, out_viewshed)


@main.command()
@click.option("--longitude", type=float, required=True, help="Observer longitude")
@click.option("--latitude", type=float, required=True, help="Observer latitude")
@click.option(
    "--model", type=click.Path(exists=True), required=False, help="Path to saved model"
)
@click.argument("in_viewshed", type=click.Path(exists=True))
@click.argument("sd_raster", type=click.Path(exists=True))
@click.argument("out_viewshed", type=click.Path())
def logreg(longitude, latitude, model, in_viewshed, sd_raster, out_viewshed):
    """Limit 'maybe' visible points based on logistic regression prediction."""
    logreg_vis(longitude, latitude, model, in_viewshed, sd_raster, out_viewshed)


if __name__ == "__main__":
    main()
