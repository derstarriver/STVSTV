import argparse
from pathlib import Path

import numpy as np
import xarray as xr


DEFAULT_INPUT = "/home/gmm/zjj/gxy/DATA/SST_cropped.nc"
DEFAULT_OUTPUT = "/home/gmm/zjj/gxy/DATA/SST_cropped_celsius.nc"

#刚下载的ERA5数据集有点经纬度反转，单位不一样问题，使用该代码对齐
def find_name(ds, candidates, name_type):
    for name in candidates:
        if name in ds:
            return name
    raise KeyError(f"Cannot find {name_type} from {candidates}. Available: {list(ds.variables)}")


def finite_stats(da):
    values = da.values
    finite = np.isfinite(values)
    if not finite.any():
        return {"min": np.nan, "max": np.nan, "mean": np.nan, "std": np.nan}
    valid = values[finite].astype(np.float64)
    return {
        "min": float(np.min(valid)),
        "max": float(np.max(valid)),
        "mean": float(np.mean(valid)),
        "std": float(np.std(valid)),
    }


def looks_like_kelvin(stats):
    return stats["mean"] > 100.0 and stats["min"] > 100.0


def convert_file(input_path, output_path, sst_var=None, force=False):
    input_path = Path(input_path)
    output_path = Path(output_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")
    if output_path.exists() and not force:
        raise FileExistsError(f"Output file already exists: {output_path}. Use --force to overwrite.")

    ds = xr.open_dataset(input_path)
    sst_name = sst_var or find_name(ds, ["sst", "SST", "sea_surface_temperature"], "SST variable")
    lat_name = find_name(ds, ["lat", "latitude"], "latitude coordinate")

    before_stats = finite_stats(ds[sst_name])
    was_kelvin = looks_like_kelvin(before_stats)
    was_lat_descending = bool(ds[lat_name].values[0] > ds[lat_name].values[-1])

    ds_out = ds
    if was_lat_descending:
        ds_out = ds_out.sortby(lat_name)

    if was_kelvin:
        ds_out[sst_name] = ds_out[sst_name] - 273.15
        ds_out[sst_name].attrs.update(ds[sst_name].attrs)
        ds_out[sst_name].attrs["units"] = "degC"
        ds_out[sst_name].attrs["conversion"] = "Converted from Kelvin by subtracting 273.15."
    else:
        ds_out[sst_name].attrs["units"] = ds_out[sst_name].attrs.get("units", "degC")

    ds_out.attrs.update(ds.attrs)
    ds_out.attrs["sst_latitude_reordered"] = str(was_lat_descending)
    ds_out.attrs["sst_converted_to_celsius"] = str(was_kelvin)
    ds_out.attrs["source_file"] = str(input_path)

    after_stats = finite_stats(ds_out[sst_name])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ds_out.to_netcdf(output_path)
    ds.close()

    print("\n========== SST 预处理完成 ==========")
    print(f"输入文件: {input_path}")
    print(f"输出文件: {output_path}")
    print(f"SST变量: {sst_name}")
    print(f"纬度是否已反转为升序: {was_lat_descending}")
    print(f"是否执行 Kelvin -> Celsius: {was_kelvin}")
    print(
        "转换前: "
        f"min={before_stats['min']:.4f}, max={before_stats['max']:.4f}, "
        f"mean={before_stats['mean']:.4f}, std={before_stats['std']:.4f}"
    )
    print(
        "转换后: "
        f"min={after_stats['min']:.4f}, max={after_stats['max']:.4f}, "
        f"mean={after_stats['mean']:.4f}, std={after_stats['std']:.4f}"
    )
    print("====================================\n")


def main():
    parser = argparse.ArgumentParser(description="Flip SST latitude to ascending order and convert Kelvin SST to Celsius.")
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--sst-var", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    convert_file(args.input, args.output, args.sst_var, args.force)


if __name__ == "__main__":
    main()
