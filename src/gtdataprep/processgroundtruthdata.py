import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import interpolate
try:
    import pytz
except ImportError:  # Duck timestamps only need UTC
    from datetime import timezone

    class _PytzUTC:
        utc = timezone.utc

    pytz = _PytzUTC()
from datetime import datetime


def _netcdf_dataset(path):
    from netCDF4 import Dataset

    return Dataset(path)
import geojson
import geopandas as gpd
from tqdm import tqdm

import shapely
from shapely.geometry import LineString, MultiLineString
from shapely.ops import unary_union, linemerge
import pyproj
from functools import partial


#### Working with sites that have shorelines as data ####
def save_transects_geojson(sitename:str, transects_gdf:gpd.GeoDataFrame, overwrite:bool=False):
    siteinfo_dir = os.path.join('data', 'siteinfo', sitename)
    os.makedirs(siteinfo_dir, exist_ok=True)
    transect_geojson_fn = os.path.join(siteinfo_dir, f"{sitename}_transects.geojson")

    transect_id_column = 'transect_id'
    if not transect_id_column in list(transects_gdf.columns): transect_id_column = 'TransectID'
    if not os.path.exists(transect_geojson_fn) or overwrite == True:
        gdf_out = transects_gdf[[transect_id_column, "geometry"]].copy() # use WGS84 (lat long) projection
        gdf_out = gdf_out.to_crs("EPSG:4326")
        gdf_out = gdf_out.rename(columns={transect_id_column: "name"}) # keep consiten with other sites
        gdf_out.to_file(transect_geojson_fn, driver="GeoJSON")
        print(f'Transect file saved: {transect_geojson_fn}')


def create_polygon_based_on_transects(sitename:str, transects_gdf:gpd.GeoDataFrame, overwrite:bool=False, buffer_m:float=0.0):
    siteinfo_dir = os.path.join('data', 'siteinfo', sitename)
    os.makedirs(siteinfo_dir, exist_ok=True)
    polygon_geojson_fn = os.path.join(siteinfo_dir, f"{sitename}_polygon.geojson")
    if not os.path.exists(polygon_geojson_fn) or overwrite:
        # get bounding box of all transects in WGS84, optionally padded in metres
        gdf_wgs84 = transects_gdf.to_crs("EPSG:4326")
        if buffer_m and buffer_m > 0:
            metric = gdf_wgs84.to_crs(gdf_wgs84.estimate_utm_crs())
            minx, miny, maxx, maxy = metric.total_bounds
            bbox_metric = shapely.geometry.box(
                minx - buffer_m, miny - buffer_m, maxx + buffer_m, maxy + buffer_m
            )
            bbox_polygon = gpd.GeoSeries([bbox_metric], crs=metric.crs).to_crs("EPSG:4326").iloc[0]
        else:
            minx, miny, maxx, maxy = gdf_wgs84.total_bounds  # (west, south, east, north)
            bbox_polygon = shapely.geometry.box(minx, miny, maxx, maxy)

        polygon_gdf = gpd.GeoDataFrame(
            {
                "Name": ["Polygon 1"],
                "description": [None],
                "timestamp": [None],
                "begin": [None],
                "end": [None],
                "altitudeMode": [None],
                "tessellate": [-1],
                "extrude": [0],
                "visibility": [-1],
                "drawOrder": [None],
                "icon": [None],
            },
            geometry=[bbox_polygon],
            crs="EPSG:4326"
        )

        polygon_gdf.to_file(polygon_geojson_fn, driver="GeoJSON")
        # print(f'polygon file generated and save: {polygon_geojson_fn}')



def compute_transect_intersections_gdf(shoreline_gdf:gpd.GeoDataFrame, transects_gdf:gpd.GeoDataFrame, disable_tqdm:bool=False):
    # make sure we are working in meters
    if transects_gdf.crs.is_geographic:
        metre_crs = transects_gdf.estimate_utm_crs()
        transects_gdf = transects_gdf.to_crs(metre_crs)
    
    shoreline_gdf = shoreline_gdf.to_crs(transects_gdf.crs)

    records = []

    # for skipping non-intersecting transects
    tran_sindex = transects_gdf.sindex
    date_col = 'date'
    if not date_col in list(shoreline_gdf.columns): date_col = 'Date_'
    transect_id_column = 'transect_id'
    if not transect_id_column in list(transects_gdf.columns): transect_id_column = 'TransectID'

    for _, shore in tqdm(shoreline_gdf.iterrows(), total=len(shoreline_gdf), disable=disable_tqdm):

        row = {
            "date": pd.to_datetime(shore[date_col])
        }

        # skip transects that dont intersect the shoreline
        possible = transects_gdf.iloc[
            list(tran_sindex.intersection(shore.geometry.bounds))
        ]
        for _, tran in possible.iterrows():
            tran_line = tran.geometry
            inter = tran_line.intersection(shore.geometry)
            if inter.is_empty:
                continue

            # ---- convert intersection to candidate points ----
            pts = []
            if inter.geom_type == "Point":
                pts = [inter] # just one intersection
            elif inter.geom_type == "MultiPoint":
                pts = list(inter.geoms) # multiple intersections (later the closest to start of the transect is used)
            elif inter.geom_type in ["LineString", "MultiLineString"]:
                # shoreline overlaps transect (this should never happen)
                print('TRANSECT OVERLAPS SHORELINE')
                lines = [inter] if inter.geom_type == "LineString" else inter.geoms
                for l in lines:
                    pts.append(l.interpolate(0.5, normalized=True))

            # ---- closest intersection along transect NOTE this should then be followed during evaluation ----
            if pts:
                dists = [tran_line.project(p) for p in pts]
                row[tran[transect_id_column]] = min(dists)

        # dont keep shorelines with no intersections
        if len(row) > 1: 
            records.append(row)
            # # plot example
            # fig, ax = plt.subplots(figsize=(6,6))
            # gpd.GeoSeries([shore.geometry]).plot(ax=ax, color="blue", linewidth=2)
            # possible.plot(ax=ax, color="red", linewidth=1)
            # # reconstruct intersection points from distances
            # pts, labels = [], []
            # for _, tran in possible.iterrows():
            #     tid = tran[transect_id_column]
            #     if tid in row:
            #         dist = row[tid]
            #         pt = tran.geometry.interpolate(dist)
            #         pts.append(pt)
            #         labels.append(str(tid))
            # # plot intersection points
            # if pts:
            #     gpd.GeoSeries(pts).plot(ax=ax, color="yellow", markersize=40)
            #     # # label transect IDs at intersections
            #     # for p, lab in zip(pts, labels):
            #     #     ax.text(p.x, p.y, lab, fontsize=7)
            # ax.set_title(f"Shoreline {row['date']}")
            # ax.set_aspect("equal")
            # plt.show()

    return pd.DataFrame(records)


def plot_shoreline_intersections(shoreline_row, shoreline_gdf, transects_gdf, label_transects=False):
    
    shore_geom = shoreline_row.geometry
    date = shoreline_row["Date_"]

    fig, ax = plt.subplots(figsize=(7,7))

    # plot shoreline in blue
    gpd.GeoSeries([shore_geom]).plot(ax=ax, color="blue", linewidth=2)

    # spatial filter so we only plot nearby transects
    nearby = transects_gdf.iloc[
        list(transects_gdf.sindex.intersection(shore_geom.bounds))
    ]

    pts = []

    for _, tran in nearby.iterrows():
        tran_line = tran.geometry
        
        # plot transect
        gpd.GeoSeries([tran_line]).plot(ax=ax, color="red", linewidth=1)

        if label_transects:
            x, y = tran_line.coords[0]
            ax.text(x, y, str(tran["TransectID"]), fontsize=8)

        inter = tran_line.intersection(shore_geom)

        if inter.is_empty:
            continue

        # collect points from intersection
        if inter.geom_type == "Point":
            pts.append(inter)

        elif inter.geom_type == "MultiPoint":
            pts.extend(list(inter.geoms))

        elif inter.geom_type in ["LineString", "MultiLineString"]:
            lines = [inter] if inter.geom_type == "LineString" else inter.geoms
            for l in lines:
                pts.append(l.interpolate(0.5, normalized=True))

    # plot intersection points
    if pts:
        gpd.GeoSeries(pts).plot(ax=ax, color="yellow", markersize=40)

    ax.set_title(f"Shoreline {date}")
    ax.set_aspect("equal")
    plt.show()


def generate_shore_normal_transects(
    shoreline_geom,
    spacing_m: float = 50.0,
    transect_length_m: float = 200.0,
    smooth_window: int = 5,
    crs_epsg: int = 4326,
    local_utm_epsg: int = None,
) -> gpd.GeoDataFrame:
    """
    Generate shore-normal transects along a shoreline geometry.

    Parameters
    ----------
    shoreline_geom : shapely geometry
        LineString or MultiLineString in the given CRS.
    spacing_m : float
        Along-shore spacing between transects in meters.
    transect_length_m : float
        Total length of each transect in meters (split evenly seaward/landward).
    smooth_window : int
        Number of neighboring points used to estimate the local tangent
        (larger = smoother normals, less sensitive to digitizing noise).
    crs_epsg : int
        EPSG code of the input geometry.
    local_utm_epsg : int or None
        EPSG of a projected CRS to work in. If None, one is auto-detected
        from the centroid of the shoreline.

    Returns
    -------
    GeoDataFrame with columns: transect_id, distance_along_shore, geometry (LineString)
    """
    # --- 1. Project to a metric CRS ----------------------------------------
    if local_utm_epsg is None:
        # Auto-detect UTM zone from centroid
        cx, cy = shoreline_geom.centroid.x, shoreline_geom.centroid.y
        zone = int((cx + 180) / 6) + 1
        hemisphere = 326 if cy >= 0 else 327
        local_utm_epsg = hemisphere * 100 + zone

    transformer_fwd = pyproj.Transformer.from_crs(
        f"EPSG:{crs_epsg}", f"EPSG:{local_utm_epsg}", always_xy=True
    )
    transformer_inv = pyproj.Transformer.from_crs(
        f"EPSG:{local_utm_epsg}", f"EPSG:{crs_epsg}", always_xy=True
    )

    def project_geom(geom):
        """Project a shapely geometry forward."""
        if geom.geom_type == 'LineString':
            xs, ys = transformer_fwd.transform(*np.array(geom.coords).T)
            return LineString(zip(xs, ys))
        elif geom.geom_type in ('MultiLineString', 'GeometryCollection'):
            return MultiLineString([project_geom(g) for g in geom.geoms])
        raise ValueError(f"Unsupported geometry type: {geom.geom_type}")

    shore_proj = project_geom(shoreline_geom)

    # Merge to single LineString if possible
    if shore_proj.geom_type != 'LineString':
        shore_proj = linemerge(shore_proj)
    if shore_proj.geom_type != 'LineString':
        # Still multi — take the longest segment
        shore_proj = max(shore_proj.geoms, key=lambda g: g.length)

    total_length = shore_proj.length

    # --- 2. Sample points every spacing_m along the line --------------------
    distances = np.arange(0, total_length, spacing_m)
    sample_points = [shore_proj.interpolate(d) for d in distances]

    # --- 3. Estimate shore-normal at each sample point ----------------------
    # For each point, gather neighbors within smooth_window * spacing_m
    # and fit a local tangent via the vector between flanking points.
    half_win = smooth_window * spacing_m / 2.0

    transects = []
    for i, (d, pt) in enumerate(zip(distances, sample_points)):
        d_back = max(0.0, d - half_win)
        d_fwd  = min(total_length, d + half_win)

        # If we're near an endpoint use a one-sided difference
        if d_fwd - d_back < 1e-3:
            continue

        pt_back = shore_proj.interpolate(d_back)
        pt_fwd  = shore_proj.interpolate(d_fwd)

        # Tangent vector (along-shore)
        dx = pt_fwd.x - pt_back.x
        dy = pt_fwd.y - pt_back.y
        mag = np.hypot(dx, dy)
        if mag < 1e-9:
            continue
        tx, ty = dx / mag, dy / mag

        # Normal vector (rotate tangent 90° — points "left" of travel direction)
        nx, ny = -ty, tx

        half = transect_length_m / 2.0
        x0, y0 = pt.x - nx * half, pt.y - ny * half
        x1, y1 = pt.x + nx * half, pt.y + ny * half

        # Back-project to geographic CRS
        lon0, lat0 = transformer_inv.transform(x0, y0)
        lon1, lat1 = transformer_inv.transform(x1, y1)

        transects.append({
            'transect_id': i,
            'distance_along_shore': d,
            'geometry': LineString([(lon0, lat0), (lon1, lat1)]),
        })

    return gpd.GeoDataFrame(transects, crs=f"EPSG:{crs_epsg}")


def average_shoreline(
    shorelines_gdf: gpd.GeoDataFrame,
    spacing_m: float = 10.0,
    crs_epsg: int = 4326,
    local_utm_epsg: int = None,
) -> LineString:
    """
    Compute a mean shoreline by resampling all shorelines to a common
    along-shore parameterisation and averaging point positions.

    Parameters
    ----------
    shorelines_gdf : GeoDataFrame
        Each row has a 'geometry' column that is a LineString shoreline.
    spacing_m : float
        Resampling interval in meters used to discretise each shoreline.
    crs_epsg : int
        EPSG of the input geometries.
    local_utm_epsg : int or None
        Projected CRS for metric operations (auto-detected if None).

    Returns
    -------
    LineString in the original CRS representing the mean shoreline.

    Notes
    -----
    All shorelines must run in a consistent direction (same start/end sense).
    If some are flipped, call geom.reverse() on them beforehand.
    """
    # --- 1. Auto-detect UTM if needed ----------------------------------------
    if local_utm_epsg is None:
        rep = shorelines_gdf.geometry.iloc[0]
        cx, cy = rep.centroid.x, rep.centroid.y
        zone = int((cx + 180) / 6) + 1
        hemisphere = 326 if cy >= 0 else 327
        local_utm_epsg = hemisphere * 100 + zone

    transformer_fwd = pyproj.Transformer.from_crs(
        f"EPSG:{crs_epsg}", f"EPSG:{local_utm_epsg}", always_xy=True
    )
    transformer_inv = pyproj.Transformer.from_crs(
        f"EPSG:{local_utm_epsg}", f"EPSG:{crs_epsg}", always_xy=True
    )

    def to_metric(geom):
        xs, ys = transformer_fwd.transform(*np.array(geom.coords).T)
        return LineString(zip(xs, ys))

    # --- 2. Project and resample each shoreline ------------------------------
    # Find the shortest shoreline to set the common domain length
    projected = [to_metric(g) for g in shorelines_gdf.geometry]
    min_length = min(g.length for g in projected)

    n_pts = int(np.floor(min_length / spacing_m)) + 1
    # Normalised arc-length fractions
    fractions = np.linspace(0, 1, n_pts)

    resampled = []
    for line in projected:
        pts = np.array([
            (line.interpolate(f, normalized=True).x,
             line.interpolate(f, normalized=True).y)
            for f in fractions
        ])
        resampled.append(pts)

    # --- 3. Stack and average ------------------------------------------------
    stack = np.stack(resampled, axis=0)   # (n_shorelines, n_pts, 2)
    mean_pts = stack.mean(axis=0)          # (n_pts, 2)

    # --- 4. Back-project to geographic CRS ----------------------------------
    lons, lats = transformer_inv.transform(mean_pts[:, 0], mean_pts[:, 1])
    return LineString(zip(lons, lats))


#### NARRABEEN #### -----------------------------------------------------------------------------------------------------------------
def calculate_transect_intersection_position(df_date, contour_level=0.0):
    """
    takes in a subset of the df for just one given date and transect (profile)
    """
    chainages = np.array(df_date['Chainage'])
    elevations = np.array(df_date['Elevation'])
    
    # There is not always a measurement for elevation contour_level so if there is not we will interpolate from 
    if contour_level in elevations:
        # return the chainage where elevation is contour_level
        return chainages[elevations == contour_level][0]
    else:
        # no measurement at contour_level so interpolate it from other measurements
        idx_sorted = np.argsort(chainages)
        chainages = chainages[idx_sorted]
        elevations = elevations[idx_sorted]
        
        # interpolate based on other measurements
        chainages_interp = np.arange(np.min(chainages)-1, np.max(chainages)+1, 1)
        elevations_interp = np.interp(chainages_interp, chainages, elevations)
        
        f = interpolate.interp1d(elevations_interp, chainages_interp, bounds_error=False)
        
        return f(contour_level) # use interpolation to get measurement at contour level

# also used for duck ->
def compute_df_transect_intersections_narrabeen(df, contour_level=0.0):
    result = []
    for (profile_id, date), df_subset in df.groupby(['Profile ID', 'Date']):
        chainage = calculate_transect_intersection_position(df_subset, contour_level)
        result.append({'Date': date, 'Profile ID': profile_id, 'Chainage': chainage})
    
    df_result = pd.DataFrame(result)
    df_pivot = df_result.pivot(index='Date', columns='Profile ID', values='Chainage') # change to desired format


    df_pivot.reset_index(inplace=True)
    df_pivot = df_pivot.reset_index(drop=True)
    df_pivot = df_pivot.rename(columns={'Date': 'date'})
    return df_pivot


#### Stockton Beach Australia ##### ---------------------------------------
def compute_df_transect_intersections_stockton(df, contour_level=0.0):
    # Create a combined profile ID from Block + Profile number
    df = df.copy()
    df['Profile ID'] = df['Block'].astype(str) + df['Profile'].astype(str)
    
    # Normalise the date column
    df['Date'] = pd.to_datetime(df['Year/Date'], format='mixed', dayfirst=False, errors='coerce')
    df = df.dropna(subset=['Date']) # drop rows that only have year
    
    result = []
    for (profile_id, date), df_subset in df.groupby(['Profile ID', 'Date']):
        chainage = calculate_transect_intersection_position(df_subset, contour_level)
        result.append({'Date': date, 'Profile ID': profile_id, 'Chainage': chainage})
    
    df_result = pd.DataFrame(result)
    df_pivot = df_result.pivot(index='Date', columns='Profile ID', values='Chainage')
    
    # Sort columns naturally (A1, A2, ... B1, B2, ...)
    df_pivot = df_pivot.reindex(sorted(df_pivot.columns, key=lambda x: (x[0], int(x[1:]))), axis=1)
    
    df_pivot.reset_index(inplace=True)
    df_pivot = df_pivot.rename(columns={'Date': 'date'})
    df_pivot['date'] = df_pivot['date'].dt.strftime('%-m/%-d/%Y')  # match your output format
    
    return df_pivot


def load_stockton_csv(filepath):
    """
    Handles the multi-line header in the Stockton CSV format.
    Skips the metadata rows at the top and reads from the actual column header row.
    """
    # Find the row where the real header starts
    with open(filepath, 'r') as f:
        for i, line in enumerate(f):
            if line.strip().startswith('Beach,Block') or line.strip().startswith('Beach\tBlock'):
                header_row = i
                break
    
    df = pd.read_csv(filepath, skiprows=header_row)
    return df


#### DUCK ####
def calculate_transect_intersection_position_duck(nc_fns:list[str], contour_dict:dict) -> np.array:
    sitename = 'northcarolinaduck'
    contour = 'MSL' # other option is 'MHWS'
    contour_level = contour_dict[sitename][contour]
           
    profiles = [-91,-46, 1,46, 91, 137, 183, 229, 274, 320, 366, 411, 457, 558, 594, 640, 686, 731, 
            777, 823, 869, 914, 960, 1006, 1052, 1097, 1157, 1217, 1277, 1337]
    pf_names = [str(_) for _ in profiles]

    survey_data = dict([])
    for fn in nc_fns:
        if '19890523' in os.path.basename(fn): continue  # skip bad survey
        date_str = fn[-11:].split('.nc')[0]
        data = _netcdf_dataset(fn)
        # print(data)
        date = pytz.utc.localize(datetime.strptime(date_str,'%Y%m%d'))
        survey_number = np.array(data.variables['surveyNumber'][:])[0]
        survey_data[str(survey_number)] = dict([])
        survey_data[str(survey_number)]['date'] = date
        survey_data[str(survey_number)]['latitude'] = np.array(data.variables['lat'][:])
        survey_data[str(survey_number)]['longitude'] = np.array(data.variables['lon'][:])
        survey_data[str(survey_number)]['x'] = np.array(data.variables['xFRF'][:])
        survey_data[str(survey_number)]['y'] = np.array(data.variables['yFRF'][:])
        survey_data[str(survey_number)]['elevation'] = np.array(data.variables['elevation'][:])
        survey_data[str(survey_number)]['profile'] = np.array(data.variables['profileNumber'][:])


    # format the data by profile and not by date
    # fp_figs = os.path.join(data_folder,'figs_profiles')
    # if not os.path.exists(fp_figs): os.makedirs(fp_figs)
    topo_profiles = dict([])
    n_surveys = np.zeros(len(pf_names))
    for i in range(len(pf_names)):
        topo_profiles[pf_names[i]] = {'dates':[],'chainages':[],'slopes':[]}
        slopes = []
        for n in list(survey_data.keys()):
            survey = survey_data[n]
            idx = np.where(survey['profile'] == profiles[i])[0]
            if len(idx) < 3: 
                continue
            date = survey_data[n]['date']
            chainages = survey['x'][idx]
            elevations = survey['elevation'][idx]
            # sort by chainages
            idx_sorted = np.argsort(chainages)
            chainages = chainages[idx_sorted]
            elevations = elevations[idx_sorted]
            chainages_interp = np.arange(np.min(chainages)-1,np.max(chainages)+1,1)
            elevations_interp = np.interp(chainages_interp,chainages,elevations)
            # use interpolation to extract the chainage at the contour level
            f = interpolate.interp1d(elevations_interp, chainages_interp, bounds_error=False)
            chainage_contour_level = float(f(contour_level))
            topo_profiles[pf_names[i]]['chainages'].append(chainage_contour_level)
            topo_profiles[pf_names[i]]['dates'].append(date)        
            # calculate beach slope between MSL and MHWS
            idx = np.where(np.logical_and(elevations_interp >= contour_dict[sitename]['MSL'],
                                        elevations_interp <= contour_dict[sitename]['MHWS']))[0]
            if len(chainages_interp[idx])<2:
                slope = np.nan
            elif np.max(np.diff(chainages_interp[idx])) > 1:
                slope = np.nan
            else:
                slope = -np.polyfit(chainages_interp[idx], elevations_interp[idx], 1)[0]
            slopes.append(slope)
        topo_profiles[pf_names[i]]['slopes'] = slopes
        print('%s - av. slope %.3f std %.3f'%(pf_names[i],np.nanmean(slopes),np.nanstd(slopes)))

        # convert to np.array
        topo_profiles[pf_names[i]]['chainages'] = np.array(topo_profiles[pf_names[i]]['chainages'])
        n_surveys[i] = len(topo_profiles[pf_names[i]]['dates'])

    return topo_profiles


#### TRUC VERT ####
def compute_df_transect_intersections_trucvert(grids_nc_fn:str, monitoring_nc_fns:list, plot:bool=False):
    sealevel_dict = {'MSL':  0     , 'MHWS': 1.5  }
    survey_data = dict([])
    grid = _netcdf_dataset(grids_nc_fn)
    grid_data = dict([])
    grid_data['lat'] = np.array(grid.variables['latg'][:])
    grid_data['lon'] = np.array(grid.variables['long'][:])
    grid_data['x'] = np.array(grid.variables['xlg'][:])
    grid_data['y'] = np.array(grid.variables['ylg'][:])

    for i, fp in enumerate(monitoring_nc_fns):
        data = _netcdf_dataset(fp)
        fn = os.path.basename(fp)
        date_str = fn[-13:].split('.nc')[0]
        date = pytz.utc.localize(datetime.strptime(date_str,'%Y-%m-%d'))
        survey_data[date_str] = dict([])
        survey_data[date_str]['date'] = date
        elevation = np.array(data.variables['zg'][:])
        elevation[elevation < -100] = np.nan
        survey_data[date_str]['elevation'] = elevation

        if plot:
            # plot the last DEM for illustration
            if i == len(monitoring_nc_fns) - 1:
                fig, ax = plt.subplots(1,1,figsize=(12,8),tight_layout=True)
                ax.grid(which='major',ls=':',c='0.5')
                ax.axis('equal')
                sc = ax.scatter(grid_data['x'],grid_data['y'],c=survey_data[date_str]['elevation'])
                ax.set(title='Survey on %s'%date_str,xlabel='cross-shore',ylabel='alongshore')
                plt.colorbar(sc,label='m AMSL')
      

        if plot:
            plt.show()

    # get topo profiles and chainage
    topo_profiles = dict([])
    pf_names = [str(int(grid_data['y'][0,i])) for i in range(len(grid_data['y']))]
    n_surveys = np.zeros(len(pf_names))

    # select contour level
    contour = 'MSL' # other option 'MHWS'
    contour_level = sealevel_dict[contour]
    print('Extracting time-series for %d transects using the %.1f m contour...'%(len(pf_names),
                                                                                contour_level))
    # select transect to plot for illustration
    transects_to_plot = ['-300']
    # uncomment to plot all transects
    # transects_to_plot = pf_names
    for i in range(len(pf_names)):
        topo_profiles[pf_names[i]] = {'dates':[],'chainages':[], 'slopes':[]}
        # plot one of the profiles for illustration
        if pf_names[i] in transects_to_plot and plot:
            fig, ax = plt.subplots(1,1,figsize=(12,8),tight_layout=True)
            ax.grid(which='major', linestyle=':', color='0.5')
        slopes = []
        # loop through each survey and extract the contour
        for n in list(survey_data.keys()):
            survey = survey_data[n]
            date = survey_data[n]['date']
            chainages = grid_data['x'][:,i]
            elevations = survey['elevation'][:,i]
            # remove nans
            idx_nan = np.isnan(elevations)
            # if less than 5 survey points along the transect, skip it
            if len(elevations) - sum(idx_nan) <= 5: continue
            chainages = chainages[~idx_nan]
            elevations = elevations[~idx_nan]
            # use interpolation to extract the chainage at the contour level
            f = interpolate.interp1d(elevations, chainages, bounds_error=False)
            chainage_contour_level = float(f(contour_level))            
            topo_profiles[pf_names[i]]['chainages'].append(chainage_contour_level)
            topo_profiles[pf_names[i]]['dates'].append(date)  
            if pf_names[i] in transects_to_plot and plot:
                ax.plot(chainages,elevations,'-',c='0.6',lw=1)
                ax.plot(chainage_contour_level,contour_level,'r.')
            # calculate beach slope between MSL and MHWS
            idx = np.where(np.logical_and(elevations >= sealevel_dict['MSL'],
                                        elevations <= sealevel_dict['MHWS']))[0]
            if len(chainages[idx])<2:
                slope = np.nan
            elif np.max(np.diff(chainages[idx])) > 2:
                slope = np.nan
            else:
                slope = -np.polyfit(chainages[idx], elevations[idx], 1)[0]
            slopes.append(slope)
        topo_profiles[pf_names[i]]['slopes'] = slopes
        # print('%s - av. slope %.3f - std %.3f'%(pf_names[i],np.nanmean(slopes),np.nanstd(slopes)))

        # convert to np.array
        topo_profiles[pf_names[i]]['chainages'] = np.array(topo_profiles[pf_names[i]]['chainages'])
        n_surveys[i] = len(topo_profiles[pf_names[i]]['dates'])
        if len(topo_profiles[pf_names[i]]['dates']) == 0:
            topo_profiles.pop(pf_names[i])
            continue
        if pf_names[i] in transects_to_plot and plot:
            ax.set(title = 'Transect %s  - %d surveys'%(pf_names[i],len(topo_profiles[pf_names[i]]['dates'])),
                xlabel='chainage [m]', ylabel='elevation [m]', ylim=[-3,8],
                xlim=[np.nanmin(topo_profiles[pf_names[i]]['chainages'])-50,
                        np.nanmax(topo_profiles[pf_names[i]]['chainages'])+50])    
            
    

    return convert_topo_profiles_to_df(topo_profiles)


def convert_topo_profiles_to_df(topo_profiles:dict):
    data = topo_profiles
    all_dates = sorted({dt for d in data.values() for dt in d['dates']}) # get unique dates

    # Step 2: Initialize a DataFrame with the date column
    df = pd.DataFrame({'date': all_dates})
    df.set_index('date', inplace=True)

    # Step 3: Add each transect’s chainages
    for transect, values in data.items():
        transect_series = pd.Series(values['chainages'], index=values['dates'])
        df[transect] = transect_series


    # Optional: Reset index if you want date as a column
    df = df.reset_index()
    # print(df)
    df['date'] = pd.to_datetime(df['date']).dt.date
    return df

#### CALIFORNIA SITES (Torrey pines, Cardiff and solana, Impearial) #####
def compute_df_transect_intersections_californiasites(nc_fns:list, plot:bool=False):
    """
    :param nc_fns: list, the nc files in torrey_mapped_sand_elevations folder for example
    """
    if len(nc_fns) == 0: raise('There are no .nc files in nc_fns list')
    sealevel_dict = {'MSL':  0.774 , 'MHWS': 1.566}
    survey_data = dict([])
    # read the .nc files and store the date and elevation for each file
    for i,fn in enumerate(nc_fns):
        
        # print(f'file exists {os.path.exists(fn)}')
        # print(os.path.basename(fn))
        if not os.path.exists(fn): continue # NOTE just for cardiff solana there is an issue with some fo the files not having access
            # print(os.path.basename(fn))
        with _netcdf_dataset(fn) as data:
            date_str = os.path.basename(fn).split('_')[0].split('map')[1]
            date = pytz.utc.localize(datetime.strptime(date_str,'%Y%m%d'))
            survey_data[date_str] = dict([])
            survey_data[date_str]['date'] = date
            elevation = np.array(data.variables['mapz'][:])
            elevation[elevation < -100] = np.nan
            # store in dictionary
            survey_data[date_str]['elevation'] = elevation
            survey_data[date_str]['x'] = np.array(data.variables['xc'][:])
            survey_data[date_str]['y'] = np.array(data.variables['yc'][:])
            survey_data[date_str]['pf'] = np.array(data.variables['alg'][:])
            survey_data[date_str]['lat'] = np.array(data.variables['latc'][:])
            survey_data[date_str]['lon'] = np.array(data.variables['lonc'][:])  

            # dataset should now close

        # plot the last DEM for illustration
        if plot:
            if i == len(nc_fns) - 1:
                fig, ax = plt.subplots(1,1,figsize=(12,8),tight_layout=True)
                ax.grid(which='major',ls=':',c='0.5')
                ax.axis('equal')
                sc = ax.scatter(survey_data[date_str]['lon'],survey_data[date_str]['lat'],c=survey_data[date_str]['elevation'])
                ax.set(title='Survey on %s'%date_str,xlabel='longitude',ylabel='latitude')
                plt.colorbar(sc,label='m NAVD88')

    if plot: plt.show()
    print('Processed %d surveys'%len(nc_fns))

    # format the data by profile and not by date
    slopes = []
    topo_profiles = dict([])
    pf_names = ['PF%s'%(str(int(survey_data[date_str]['pf'][0,i]))) for i in range(survey_data[date_str]['pf'].shape[1])]
    n_surveys = np.zeros(len(pf_names))

    # select contour level
    contour = 'MSL' # other option is 'MHWS'
    contour_level = sealevel_dict[contour]
    # print('Extracting time-series for %d transects using the %.1f m contour...'%(len(pf_names),
                                                                                # contour_level))
    # select transect to plot for illustration
    transects_to_plot = ['PF592']
    # uncomment to plot all transects
    # transects_to_plot = pf_names
    for i in range(len(pf_names)):
        topo_profiles[pf_names[i]] = {'dates':[],'chainages':[],'slopes':[]}
        # plot one of the profiles for illustration
        if pf_names[i] in transects_to_plot and plot:
            fig, ax = plt.subplots(1,1,figsize=(12,8),tight_layout=True)
            ax.grid(which='major', linestyle=':', color='0.5')
        # loop through each survey and extract the contour
        for n in list(survey_data.keys()):
            survey = survey_data[n]
            date = survey_data[n]['date']
            elevations = survey['elevation'][:,i]
            # remove nans
            idx_nan = np.isnan(elevations)
            # if less than 5 survey points along the transect, skip it
            if len(elevations) - sum(idx_nan) <= 5: continue
            # create transect with its eastings northings coordinates
            transect = np.zeros([survey['x'].shape[0],2])
            transect[:,0] = survey['x'][:,i]
            transect[:,1] = survey['y'][:,i]
            # flip it so that origin is on land pointing seawards
            transect = np.flipud(transect)
            # calculate chainage
            x = np.sqrt((transect[:,0]-transect[0,0])**2 + (transect[:,1]-transect[0,1])**2)
            # also flip elevations to match chainages
            z = np.flipud(elevations) 
            # remove nans
            idx_nan = np.isnan(z)
            x = x[~idx_nan]
            z = z[~idx_nan]
            # use interpolation to extract the chainage at the contour level
            f = interpolate.interp1d(z, x, bounds_error=False)
            chainage_contour_level = float(f(contour_level))            
            topo_profiles[pf_names[i]]['chainages'].append(chainage_contour_level)
            topo_profiles[pf_names[i]]['dates'].append(date)  
            if pf_names[i] in transects_to_plot and plot:
                ax.plot(x,z,'-',c='0.6',lw=1)
                ax.plot(chainage_contour_level,contour_level,'r.')
            # calculate beach slope (MSL to MHWS)
            idx = np.where(np.logical_and(z >= sealevel_dict['MSL'],
                                        z <= sealevel_dict['MHWS']))[0]
            if len(x[idx])<2:
                slope = np.nan
            elif np.max(np.diff(x[idx])) > 5:
                slope = np.nan
            else:
                slope = -np.polyfit(x[idx], z[idx], 1)[0]
            slopes.append(slope)
        topo_profiles[pf_names[i]]['slopes'] = slopes
        # print('%s - av. slope %.3f - std %.3f'%(pf_names[i],np.nanmean(slopes),np.nanstd(slopes)))

        # convert to np.array
        topo_profiles[pf_names[i]]['chainages'] = np.array(topo_profiles[pf_names[i]]['chainages'])
        n_surveys[i] = len(topo_profiles[pf_names[i]]['dates'])
        if len(topo_profiles[pf_names[i]]['dates']) == 0:
            topo_profiles.pop(pf_names[i])
            continue
        if pf_names[i] in transects_to_plot and plot:
            ax.set(title = 'Transect %s  - %d surveys'%(pf_names[i],len(topo_profiles[pf_names[i]]['dates'])),
                xlabel='chainage [m]', ylabel='elevation [m]', ylim=[-1,5],
                xlim=[np.nanmin(topo_profiles[pf_names[i]]['chainages'])-5,
                        np.nanmax(topo_profiles[pf_names[i]]['chainages'])+5])  

    return convert_topo_profiles_to_df(topo_profiles)


def extract_transects_geojson(nc_fns, data_dir, sitename="usa_CA_siteX"):
    """
    Extracts transect lines from .nc files and saves them as a GeoJSON FeatureCollection.

    :param nc_fns: list of .nc files
    :param data_dir: dir where data is held
    :param sitename: identifier for the site (e.g., "usa_CA_Cardiff")
    """
    features = []
    if not nc_fns:
        raise ValueError("No netCDF files provided.")

    # Use the first file to extract transects (assuming static geometry across surveys)
    with _netcdf_dataset(nc_fns[0]) as data:
        pf_ids = np.array(data.variables['alg'][:])
        lon = np.array(data.variables['lonc'][:])
        lat = np.array(data.variables['latc'][:])

    for i in range(pf_ids.shape[1]):
        transect_coords = [(float(lon[j, i]), float(lat[j, i])) for j in range(lon.shape[0])]
        # Flip so it starts from land
        transect_coords = list(reversed(transect_coords))

        pf_index = int(pf_ids[0, i])
        tid = f"{sitename}{str(pf_index).zfill(4)}"

        feature = geojson.Feature(
            geometry=geojson.LineString(transect_coords),
            properties={
                "name": f"PF{pf_index}"
            }
        )
        features.append(feature)

    feature_collection = geojson.FeatureCollection(
        features,
        crs={
            "type": "name",
            "properties": {
                "name": "urn:ogc:def:crs:OGC:1.3:CRS84"
            }
        }
    )

    save_dir = os.path.join(data_dir, 'siteinfo', sitename)
    if not os.path.exists(save_dir): os.makedirs(save_dir)
    with open(os.path.join(save_dir, f'{sitename}_transects.geojson'), 'w') as f:
        geojson.dump(feature_collection, f, indent=2)


#### GT shoreline definitions (contour / datum used when building intersections) ####

# Canonical spec for how each site's ground-truth transect intersections were derived.
# ``contour_m`` is the elevation (in ``datum``) where cross-shore chainage is read off a profile,
# or ``None`` when intersections come from mapped shoreline geometry instead of elevation profiles.
GT_SHORELINE_SPECS: dict[str, dict] = {
    "australianarrabeen": {
        "input": "elevation profiles",
        "contour": "MSL",
        "contour_m": 0.0,
        "datum": "MSL (AHD ≈ MSL)",
        "how": "Interpolate chainage at the MSL elevation along each profile (Narrabeen CSV).",
        "fn": "compute_df_transect_intersections_narrabeen",
    },
    "australiabyronbay": {
        "input": "elevation profiles",
        "contour": "MSL",
        "contour_m": 0.0,
        "datum": "AHD (0 m ≈ MSL)",
        "how": "Interpolate chainage at 0 m elevation along each NSW photogrammetry profile.",
        "fn": "compute_df_transect_intersections_stockton",
    },
    "australiamonavale": {
        "input": "elevation profiles",
        "contour": "MSL",
        "contour_m": 0.0,
        "datum": "AHD (0 m ≈ MSL)",
        "how": "Interpolate chainage at 0 m elevation along each NSW photogrammetry profile.",
        "fn": "compute_df_transect_intersections_stockton",
    },
    "australiastocktonbeach": {
        "input": "elevation profiles",
        "contour": "MSL",
        "contour_m": 0.0,
        "datum": "AHD (0 m ≈ MSL)",
        "how": "Interpolate chainage at 0 m elevation along each NSW photogrammetry profile.",
        "fn": "compute_df_transect_intersections_stockton",
    },
    "northcarolinaduck": {
        "input": "elevation profiles",
        "contour": "MSL",
        "contour_m": -0.128,
        "datum": "NAVD88",
        "how": "Interpolate chainage at MSL elevation along each FRF survey transect (NetCDF).",
        "fn": "calculate_transect_intersection_position_duck",
    },
    "californiatorreypines": {
        "input": "elevation profiles",
        "contour": "MSL",
        "contour_m": 0.774,
        "datum": "NAVD88",
        "how": "Interpolate chainage at MSL elevation along mapped sand-elevation transects (NetCDF).",
        "fn": "compute_df_transect_intersections_californiasites",
    },
    "californiaimperial": {
        "input": "elevation profiles",
        "contour": "MSL",
        "contour_m": 0.774,
        "datum": "NAVD88",
        "how": "Interpolate chainage at MSL elevation along mapped sand-elevation transects (NetCDF).",
        "fn": "compute_df_transect_intersections_californiasites",
    },
    "californiacardifsolana": {
        "input": "elevation profiles",
        "contour": "MSL",
        "contour_m": 0.774,
        "datum": "NAVD88",
        "how": "Interpolate chainage at MSL elevation along mapped sand-elevation transects (NetCDF).",
        "fn": "compute_df_transect_intersections_californiasites",
    },
    "francetrucvert": {
        "input": "elevation profiles",
        "contour": "MSL",
        "contour_m": 0.0,
        "datum": "MSL (AMSL)",
        "how": "Interpolate chainage at 0 m elevation along grid-based monitoring profiles (NetCDF).",
        "fn": "compute_df_transect_intersections_trucvert",
    },
    "englandperranporth": {
        "input": "elevation profiles",
        "contour": "MSL",
        "contour_m": 0.0,
        "datum": "ODN",
        "how": "Seaward-most chainage where the profile crosses 0 m ODN (CCO/CPRG CSV).",
        "fn": "compute_df_transect_intersections_cco",
    },
    "englandslaptonsands": {
        "input": "elevation profiles",
        "contour": "MSL",
        "contour_m": 0.0,
        "datum": "ODN",
        "how": "Seaward-most chainage where the profile crosses 0 m ODN (CCO/CPRG CSV).",
        "fn": "compute_df_transect_intersections_cco",
    },
    "japanhasaki": {
        "input": "elevation profiles",
        "contour": "MSL (Hasaki Port Datum)",
        "contour_m": 0.65,
        "datum": "Hasaki Port Datum",
        "how": "Seaward-most chainage where the profile crosses 0.65 m (Banno et al. 2020 MSL proxy).",
        "fn": "compute_df_transect_intersections_cco",
    },
    "hawaiiwaikiki": {
        "input": "shoreline vectors",
        "contour": "MSL",
        "contour_m": 0.0,
        "datum": "local MSL (UHM / figshare)",
        "how": "Geometric intersection of full_figshare CONTOURS_MSL geojsons with siteinfo transects (ignore preliminary release).",
        "fn": "compute_df_transect_intersections_waikiki",
    },
    "alaskabarterisland": {
        "input": "shoreline vectors",
        "contour": None,
        "contour_m": None,
        "datum": "n/a (horizontal shoreline position)",
        "how": "Geometric intersection of USGS shoreline polylines with transect lines (no elevation contour).",
        "fn": "compute_transect_intersections_gdf",
    },
    "massachusettscapecod": {
        "input": "shoreline vectors",
        "contour": None,
        "contour_m": None,
        "datum": "n/a (horizontal shoreline position)",
        "how": "Geometric intersection of SWASH mapped shorelines (NetCDF → GeoDataFrame) with transect lines.",
        "fn": "compute_transect_intersections_gdf",
    },
}


def gt_shoreline_spec(sitename: str) -> dict:
    """Return the shoreline-definition spec for ``sitename`` (raises KeyError if unknown)."""
    if sitename not in GT_SHORELINE_SPECS:
        raise KeyError(
            f"No GT shoreline spec for {sitename!r}. "
            f"Known sites: {sorted(GT_SHORELINE_SPECS)}"
        )
    return GT_SHORELINE_SPECS[sitename]


def gt_shoreline_spec_table(sitenames: list[str]) -> pd.DataFrame:
    """Tabular shoreline definitions for a list of site folder names."""
    rows = []
    for sitename in sitenames:
        if sitename not in GT_SHORELINE_SPECS:
            rows.append(
                {
                    "sitename": sitename,
                    "input": "?",
                    "contour": "?",
                    "contour_m": np.nan,
                    "datum": "?",
                    "how": "No spec defined yet.",
                    "fn": "",
                }
            )
            continue
        spec = GT_SHORELINE_SPECS[sitename]
        rows.append({"sitename": sitename, **spec})
    df = pd.DataFrame(rows)
    if df.empty:
        return df

    def _fmt_contour_m(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "—"
        return f"{float(v):.3f} m"

    df["contour"] = df["contour"].where(df["contour"].notna(), "—")
    df["contour height"] = df["contour_m"].map(_fmt_contour_m)
    return df[
        ["sitename", "input", "contour", "contour height", "datum", "how", "fn"]
    ]


def print_gt_shoreline_specs(sitenames: list[str], *, site_labels: dict[str, str] | None = None) -> None:
    """Human-readable printout of shoreline definitions (for notebooks / logs)."""
    for sitename in sitenames:
        label = (site_labels or {}).get(sitename, sitename)
        if sitename not in GT_SHORELINE_SPECS:
            print(f"{label}\n  (no shoreline spec defined)\n")
            continue
        spec = GT_SHORELINE_SPECS[sitename]
        cm = spec["contour_m"]
        height = "—" if cm is None else f"{float(cm):.3f} m"
        contour = spec["contour"] or "—"
        print(f"{label}")
        print(f"  Input:          {spec['input']}")
        print(f"  Shoreline:      {contour} @ {height} ({spec['datum']})")
        print(f"  Method:         {spec['how']}")
        print(f"  Code:           {spec['fn']}")
        print()


#### Waikīkī (UHM / figshare MSL shoreline vectors) ####
def compute_df_transect_intersections_waikiki(
    sitename: str = "hawaiiwaikiki",
    data_dir: str = "data",
    *,
    disable_tqdm: bool = False,
) -> pd.DataFrame:
    """
    Intersect full_figshare CONTOURS_MSL geojsons with siteinfo transects.

    Uses only ``raw/full_figshare`` (ignores ``preliminary data release``).
    """
    from pathlib import Path

    raw = (
        Path(data_dir)
        / "transect_intersections"
        / "groundtruth_intersections"
        / sitename
        / "raw"
        / "full_figshare"
        / "SHORELINE_CONTOURS"
        / "CONTOURS_MSL"
    )
    geojsons = sorted(raw.glob("*_msl.geojson"))
    if not geojsons:
        raise FileNotFoundError(f"No *_msl.geojson under {raw}")

    frames = []
    for fp in geojsons:
        gdf = gpd.read_file(fp)
        gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
        if gdf.empty:
            continue
        if "date" not in gdf.columns:
            gdf["date"] = pd.to_datetime(fp.name.split("_")[0], format="%Y%m%d")
        frames.append(gdf)
    if not frames:
        raise FileNotFoundError(f"No valid MSL geometries under {raw}")

    shoreline_gdf = gpd.GeoDataFrame(
        pd.concat(frames, ignore_index=True), crs=frames[0].crs
    )
    shoreline_gdf["date"] = pd.to_datetime(shoreline_gdf["date"]).dt.normalize()
    # One shoreline per survey date (some geojsons contain multiple segments).
    merged = []
    for date, sub in shoreline_gdf.groupby("date", sort=True):
        geom = unary_union(list(sub.geometry))
        if geom.is_empty:
            continue
        merged.append({"date": date, "geometry": geom})
    shoreline_gdf = gpd.GeoDataFrame(merged, crs=shoreline_gdf.crs)

    transects_path = Path(data_dir) / "siteinfo" / sitename / f"{sitename}_transects.geojson"
    transects_gdf = gpd.read_file(transects_path)
    if "transect_id" not in transects_gdf.columns:
        name_col = next(
            (c for c in ("name", "TransectID", "id") if c in transects_gdf.columns),
            None,
        )
        if name_col is None:
            raise ValueError(f"No transect id column in {transects_path}")
        transects_gdf = transects_gdf.copy()
        transects_gdf["transect_id"] = transects_gdf[name_col].astype(str)

    df = compute_transect_intersections_gdf(
        shoreline_gdf=shoreline_gdf,
        transects_gdf=transects_gdf,
        disable_tqdm=disable_tqdm,
    )
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    return df.sort_values("date").reset_index(drop=True)


#### UK CCO / CPRG beach profiles (Perranporth, Slapton Sands) ####
# McCarroll et al. (2023) Scientific Data: OSGB36 BNG (EPSG:27700), elevations ODN.
CCO_BNG_EPSG = 27700


def load_cco_profile_csv(filepath):
    """Load a Plymouth CCO/CPRG profile CSV (DS02_PPT / DS08_STB style)."""
    df = pd.read_csv(filepath)
    if 'PCO_name' in df.columns:
        df = df.rename(columns={'PCO_name': 'profile_id'})
    elif 'Name' in df.columns:
        df = df.rename(columns={'Name': 'profile_id'})
    else:
        raise KeyError(f'No profile-name column in {filepath}; columns={list(df.columns)}')

    df['profile_id'] = df['profile_id'].astype(str)
    df['Date'] = pd.to_datetime(df['date_str'], dayfirst=True, errors='coerce')
    df = df.rename(columns={'chainage': 'Chainage', 'z': 'Elevation'})
    df = df.dropna(subset=['Date', 'Chainage', 'Elevation', 'E', 'N'])
    return df


def is_slapton_sands_profile(name: str) -> bool:
    """DS08 covers all of Start Bay; keep Slapton Sands lines only (CPRG p00–p20 and PCO SLP*)."""
    n = str(name)
    if n.startswith('SLP'):
        return True
    return n.startswith('p') and n[1:].isdigit()


def chainage_at_contour(chainage, elevation, contour_level: float = 0.0):
    """Seaward-most chainage where the profile crosses ``contour_level``."""
    x = np.asarray(chainage, dtype='float64')
    z = np.asarray(elevation, dtype='float64')
    keep = np.isfinite(x) & np.isfinite(z)
    x, z = x[keep], z[keep]
    if x.size < 2:
        return np.nan
    order = np.argsort(x)
    x, z = x[order], z[order]
    _, uniq = np.unique(x, return_index=True)
    x, z = x[uniq], z[uniq]
    if z.min() > contour_level or z.max() < contour_level:
        return np.nan
    crossings = []
    for i in range(len(z) - 1):
        z0, z1 = z[i], z[i + 1]
        if (z0 - contour_level) * (z1 - contour_level) > 0 or z1 == z0:
            continue
        c = x[i] + (contour_level - z0) * (x[i + 1] - x[i]) / (z1 - z0)
        crossings.append(c)
    if not crossings:
        return np.nan
    return float(max(crossings))


def compute_df_transect_intersections_cco(df, contour_level: float = 0.0):
    result = []
    for (profile_id, date), subset in df.groupby(['profile_id', 'Date']):
        chainage = chainage_at_contour(subset['Chainage'], subset['Elevation'], contour_level)
        if np.isnan(chainage):
            continue
        result.append({'Date': date, 'Profile ID': profile_id, 'Chainage': chainage})

    df_result = pd.DataFrame(result)
    if df_result.empty:
        return pd.DataFrame(columns=['date'])
    df_pivot = df_result.pivot(index='Date', columns='Profile ID', values='Chainage')
    df_pivot = df_pivot.reset_index().rename(columns={'Date': 'date'})
    df_pivot['date'] = pd.to_datetime(df_pivot['date']).dt.strftime('%Y-%m-%d')
    return df_pivot


def reconstruct_cco_transects_gdf(df, seaward_pad_m: float = 50.0, crs_epsg: int = CCO_BNG_EPSG):
    """
    Fit a 2-point LineString per profile in BNG.

    Origin is the published chainage = 0 point (CCO/CPRG convention, landward),
    so stored chainages can be interpolated along the line.
    """
    records = []
    for profile_id, subset in df.groupby('profile_id'):
        ch = subset['Chainage'].to_numpy(dtype='float64')
        e = subset['E'].to_numpy(dtype='float64')
        n = subset['N'].to_numpy(dtype='float64')
        keep = np.isfinite(ch) & np.isfinite(e) & np.isfinite(n)
        ch, e, n = ch[keep], e[keep], n[keep]
        if ch.size < 2:
            continue
        # linear E(chainage), N(chainage); increasing chainage is seaward
        e_coef = np.polyfit(ch, e, 1)
        n_coef = np.polyfit(ch, n, 1)
        ch_end = float(np.nanmax(ch) + seaward_pad_m)
        e0, n0 = np.polyval(e_coef, 0.0), np.polyval(n_coef, 0.0)
        e1, n1 = np.polyval(e_coef, ch_end), np.polyval(n_coef, ch_end)
        records.append({
            'transect_id': str(profile_id),
            'geometry': LineString([(e0, n0), (e1, n1)]),
        })
    return gpd.GeoDataFrame(records, crs=f'EPSG:{crs_epsg}')


#### Hasaki / HORS (Japan) ####
# Banno et al. (2020) JMSE; UMI-POCHI Data.csv. Elevations in cm, 9999 = missing.
# Datum is the Hasaki Port Datum Line: MSL = 0.65 m, MHWS = 1.25 m, MLWS = −0.20 m.
HASAKI_CSV_URL = 'https://pari.mpat.go.jp/bdhome/Hasaki/Data.csv'
HASAKI_MISSING = 9999
HASAKI_P = np.arange(-115, 386, 5)  # P−115 to P385, 5 m
# Published P0 (pier base): 35°50′27″ N, 140°45′41″ E (Banno et al. 2020).
HASAKI_P0_PUBLISHED_LONLAT = (140.7613889, 35.8408333)
# OSM way 734215094 "HORS pier" (retrieved 2026-08-17): landward → seaward deck.
# Width 3.3 m, mapped length ~400 m. Used only to get the pier bearing / centerline.
HASAKI_OSM_PIER_LANDWARD_LONLAT = (140.7615982, 35.8410175)
HASAKI_OSM_PIER_SEAWARD_LONLAT = (140.7654203, 35.8428482)
# Local scour near piles — skip these P stations when extracting a shoreline
# (Banno et al. 2020 interpolate them for full-profile stats).
HASAKI_PILE_SCOUR_P = {
    100, 105, 165, 175, 200, 205, 220, 235, 250, 265, 280, 295, 310, 325, 340, 355, 370,
}


def download_hasaki_csv(dest_path: str, overwrite: bool = False) -> str:
    """Fetch the full HORS profile CSV from UMI-POCHI if it is not already on disk."""
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    if os.path.exists(dest_path) and not overwrite:
        print(f'Hasaki CSV already present: {dest_path}')
        return dest_path
    import urllib.request
    print(f'Downloading {HASAKI_CSV_URL}')
    req = urllib.request.Request(
        HASAKI_CSV_URL,
        headers={'User-Agent': 'SDSBench (research; Hasaki ground-truth download)'},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        open(dest_path, 'wb').write(resp.read())
    print(f'Saved {dest_path}')
    return dest_path


def load_hasaki_profile_csv(filepath, drop_pile_scour: bool = True):
    """
    Load UMI-POCHI ``Data.csv`` to long-form profiles.

    Chainage is metres from the landward end (P−115), so interpolate() along
    the reconstructed transect matches the stored values. Native P is kept.
    Elevations are converted from cm to metres. Pile-adjacent stations are
    dropped by default (local scour).
    """
    raw = pd.read_csv(filepath, header=None)
    date = pd.to_datetime(raw.iloc[:, 0], format='mixed', dayfirst=False, errors='coerce')
    z_cm = raw.iloc[:, 1:1 + len(HASAKI_P)].to_numpy(dtype='float64')
    z_cm[z_cm == HASAKI_MISSING] = np.nan
    skip_p = HASAKI_PILE_SCOUR_P if drop_pile_scour else set()
    records = []
    for i in range(len(raw)):
        if not pd.notna(date.iloc[i]):
            continue
        if np.all(np.isnan(z_cm[i])):
            continue
        for p, z in zip(HASAKI_P, z_cm[i]):
            if np.isnan(z) or int(p) in skip_p:
                continue
            records.append({
                'profile_id': 'HORS',
                'Date': date.iloc[i],
                'P': float(p),
                'Chainage': float(p + 115.0),
                'Elevation': float(z) / 100.0,  # cm → m
            })
    return pd.DataFrame.from_records(records)


def hasaki_pier_axis():
    """
    Pier centerline from OSM, with P0 snapped onto that line.

    Published P0 is ~8 m off the 3.3 m-wide deck if used raw (parallel offset).
    Projecting it onto OSM way 734215094 puts P0 on the pier; seaward azimuth
    is the OSM landward→seaward bearing (~59.4°).
    """
    geod = pyproj.Geod(ellps='WGS84')
    lon_a, lat_a = HASAKI_OSM_PIER_LANDWARD_LONLAT
    lon_b, lat_b = HASAKI_OSM_PIER_SEAWARD_LONLAT
    lon_p, lat_p = HASAKI_P0_PUBLISHED_LONLAT
    az_pier, _, _ = geod.inv(lon_a, lat_a, lon_b, lat_b)
    az_to_p0, _, dist_to_p0 = geod.inv(lon_a, lat_a, lon_p, lat_p)
    along_m = dist_to_p0 * np.cos(np.deg2rad(az_to_p0 - az_pier))
    lon0, lat0, _ = geod.fwd(lon_a, lat_a, az_pier, along_m)
    return (lon0, lat0), float(az_pier)


def reconstruct_hasaki_transect_gdf(seaward_pad_m: float = 50.0):
    """LineString from P−115 (chainage 0) through P385 along the HORS pier."""
    geod = pyproj.Geod(ellps='WGS84')
    (lon0, lat0), az = hasaki_pier_axis()
    lon_land, lat_land, _ = geod.fwd(lon0, lat0, az + 180.0, 115.0)
    lon_sea, lat_sea, _ = geod.fwd(lon0, lat0, az, 385.0 + seaward_pad_m)
    return gpd.GeoDataFrame(
        [{'transect_id': 'HORS', 'geometry': LineString([(lon_land, lat_land), (lon_sea, lat_sea)])}],
        crs='EPSG:4326',
    )

