from pathlib import Path
import xarray as xr


ECS_LAT_MIN = 23.125
ECS_LAT_MAX = 32.875
ECS_LON_MIN = 122.375
ECS_LON_MAX = 129.625
#裁剪出东海区域

FILES = {
    "sst": {
        "input": "/home/lab/zhangxm/gxy/Earthformer/datasets/SST-PREDICT/SST_cropped.nc",
        "output": "/home/lab/zhangxm/gxy/Earthformer/datasets/SST-PREDICT-ECS/SST_ECS.nc",
    },
    "wind": {
        "input": "/home/lab/zhangxm/gxy/Earthformer/datasets/SST-PREDICT/Wind_cropped.nc",
        "output": "/home/lab/zhangxm/gxy/Earthformer/datasets/SST-PREDICT-ECS/Wind_ECS.nc",
    },
    "sla": {
        "input": "/home/lab/zhangxm/gxy/Earthformer/datasets/SST-PREDICT/SLA_cropped.nc",
        "output": "/home/lab/zhangxm/gxy/Earthformer/datasets/SST-PREDICT-ECS/SLA_ECS.nc",
    },
}


def find_coord(ds, candidates):
    for name in candidates:
        if name in ds.coords:
            return name
    raise KeyError(f"Cannot find coordinate from {candidates}. Available coords: {list(ds.coords)}")


def crop_file(input_path, output_path):
    ds = xr.open_dataset(input_path)

    lat_name = find_coord(ds, ["lat", "latitude"])
    lon_name = find_coord(ds, ["lon", "longitude"])

    lat = ds[lat_name]
    lon = ds[lon_name]

    if lat.values[0] <= lat.values[-1]:
        ds_crop = ds.sel({
            lat_name: slice(ECS_LAT_MIN, ECS_LAT_MAX),
            lon_name: slice(ECS_LON_MIN, ECS_LON_MAX),
        })
    else:
        ds_crop = ds.sel({
            lat_name: slice(ECS_LAT_MAX, ECS_LAT_MIN),
            lon_name: slice(ECS_LON_MIN, ECS_LON_MAX),
        })

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(f"Input : {input_path}")
    print(f"Output: {output_path}")
    print(ds_crop)
    print(f"Lat range: {float(ds_crop[lat_name].min())} – {float(ds_crop[lat_name].max())}")
    print(f"Lon range: {float(ds_crop[lon_name].min())} – {float(ds_crop[lon_name].max())}")

    ds_crop.to_netcdf(output_path)


def main():
    for item in FILES.values():
        crop_file(item["input"], item["output"])


if __name__ == "__main__":
    main()