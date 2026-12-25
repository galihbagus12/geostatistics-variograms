import numpy as np
import matplotlib.pyplot as plt
import geopandas as gpd
from scipy import interpolate
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from shapely.geometry import Point
import pandas as pd
from pykrige.ok import OrdinaryKriging
from pykrige.uk import UniversalKriging
from pykrige import kriging_tools

def downsample_xy(x, y, distance, mask=None):
    """
    from https://github.com/MiraGeoscience/geoapps/blob/main/geoapps/shared_utils/utils.py#L223-L257
    Downsample locations to approximate a grid with defined spacing.

    :param x: Easting coordinates, as a 1-dimensional vector.
    :param y: Northing coordinates, as a 1-dimensional vector.
    :param distance: Desired coordinate spacing.
    :param mask: Optionally provide an existing mask and return the union
        of the two masks and it's effect on x and y.

    :return: mask: Boolean mask that was applied to x, and y.
    :return: x[mask]: Masked input array x.
    :return: y[mask]: Masked input array y.

    """

    downsample_mask = np.ones_like(x, dtype=bool)
    xy = np.c_[x.ravel(), y.ravel()]
    tree = cKDTree(xy)

    mask_ind = np.where(downsample_mask)[0]
    nstn = xy.shape[0]
    for i in range(nstn):
        if downsample_mask[mask_ind[i]]:
            ind = tree.query_ball_point(xy[i, :2], distance)
            downsample_mask[mask_ind[ind]] = False
            downsample_mask[mask_ind[i]] = True

    if mask is not None:
        downsample_mask &= mask

    xy = xy[downsample_mask]
    return downsample_mask, xy[:, 0], xy[:, 1]

def kriging_interpolation(x_obs, y_obs, z_obs, grid_x, grid_y, method='ordinary'):
    """
    Perform kriging interpolation using PyKrige
    """
    print(f"\n🔍 Performing {method.title()} Kriging")
    print("-" * 40)
    
    try:
        if method == 'ordinary':
            # Ordinary Kriging
            OK = OrdinaryKriging(
                x_obs, y_obs, z_obs,
                variogram_model='spherical',
                verbose=False,
                enable_plotting=False
            )
            z_pred, ss = OK.execute('grid', grid_x[0, :], grid_y[:, 0])
            
        elif method == 'universal':
            # Universal Kriging with drift
            UK = UniversalKriging(
                x_obs, y_obs, z_obs,
                variogram_model='spherical',
                drift_terms=['regional_linear'],
                verbose=False,
                enable_plotting=False
            )
            z_pred, ss = UK.execute('grid', grid_x[0, :], grid_y[:, 0])
        
        print(f"✅ Kriging completed successfully")
        print(f"   Predicted values range: {z_pred.min():.1f} to {z_pred.max():.1f} nT")
        print(f"   Kriging variance range: {ss.min():.1f} to {ss.max():.1f}")
        
        return z_pred, ss
        
    except Exception as e:
        print(f"❌ Error in kriging: {e}")
        return None, None

# ============================================================================
# SECTION 3: MINIMUM CURVATURE INTERPOLATION
# ============================================================================

def minimum_curvature_interpolation(x_obs, y_obs, z_obs, grid_x, grid_y, tension=0.25):
    """
    Minimum curvature interpolation using scipy.interpolate.Rbf
    This method minimizes the curvature of the interpolated surface
    """
    print(f"\n📐 Performing Minimum Curvature Interpolation")
    print("-" * 40)
    
    try:
        # Using Radial Basis Function with thin plate spline
        # This approximates minimum curvature behavior
        from scipy.interpolate import Rbf
        
        # Thin plate spline minimizes bending energy (similar to curvature)
        rbf = Rbf(x_obs, y_obs, z_obs, function='thin_plate', smooth=tension)
        
        # Interpolate on grid
        z_pred = rbf(grid_x, grid_y)
        
        print(f"✅ Minimum curvature interpolation completed")
        print(f"   Tension parameter: {tension}")
        print(f"   Predicted values range: {z_pred.min():.1f} to {z_pred.max():.1f} nT")
        
        return z_pred
        
    except Exception as e:
        print(f"❌ Error in minimum curvature: {e}")
        return None

# ============================================================================
# SECTION 4: MOVING AVERAGE INTERPOLATION
# ============================================================================

def moving_average_interpolation(x_obs, y_obs, z_obs, grid_x, grid_y, radius=10, min_points=3, weight='idw'):
    """
    Moving average interpolation using inverse distance weighting
    """
    print(f"\n📊 Performing Moving Average Interpolation")
    print("-" * 40)
    
    try:
        # Initialize output grid
        z_pred = np.full(grid_x.shape, np.nan)
        
        # Flatten grid for easier processing
        grid_points = np.column_stack((grid_x.ravel(), grid_y.ravel()))
        z_flat = np.full(grid_points.shape[0], np.nan)
        
        # For each grid point
        for i, (gx, gy) in enumerate(grid_points):
            # Calculate distances to all observation points
            distances = np.sqrt((x_obs - gx)**2 + (y_obs - gy)**2)
            
            # Find points within radius
            within_radius = distances <= radius
            
            if (np.sum(within_radius) >= min_points)&(weight=='idw'):
                # Use inverse distance weighting
                weights = 1 / (distances[within_radius] + 1e-10)  # Avoid division by zero
                weighted_values = z_obs[within_radius] * weights
                z_flat[i] = np.sum(weighted_values) / np.sum(weights)
            elif (np.sum(within_radius) >= min_points)&(weight=='None'):
                z_flat[i] = np.mean(z_obs[within_radius])
            else:
                # Use nearest neighbor if not enough points in radius
                nearest_idx = np.argmin(distances)
                z_flat[i] = z_obs[nearest_idx]
        
        # Reshape back to grid
        z_pred = z_flat.reshape(grid_x.shape)
        
        print(f"✅ Moving average interpolation completed")
        print(f"   Search radius: {radius:.1f} units")
        print(f"   Minimum points: {min_points}")
        print(f"   Predicted values range: {np.nanmin(z_pred):.1f} to {np.nanmax(z_pred):.1f} nT")
        
        return z_pred
        
    except Exception as e:
        print(f"❌ Error in moving average: {e}")
        return None

# ============================================================================
# SECTION 5: POLYNOMIAL REGRESSION INTERPOLATION
# ============================================================================

def polyreg_interp_with_excluder(x_obs, y_obs, z_obs, grid_x, grid_y, degree=1, excluder=None):
    """
    Polynomial regression interpolation using sklearn with optional shapefile exclusion
    
    Parameters:
    -----------
    x_obs, y_obs, z_obs : array-like
        Observed x, y coordinates and z values
    grid_x, grid_y : array-like
        Grid coordinates for interpolation
    degree : int, default=2
        Polynomial degree
    excluder : str or None, default=None
        Path to shapefile. Points within or touching the shapefile will be excluded
        from the regression fit.
    """
    print(f"\n📈 Performing Polynomial Regression Interpolation")
    print("-" * 40)
        
    try:        
        # Apply exclusion filter if shapefile is provided
        if excluder is not None:
            print(f"🔍 Applying exclusion filter using: {excluder}")
            
            # Load the shapefile
            try:
                exclusion_gdf = gpd.read_file(excluder)
                print(f"   Loaded shapefile with {len(exclusion_gdf)} features")
                
                # Create points from observations
                obs_points = [Point(x, y) for x, y in zip(x_obs, y_obs)]
                obs_gdf = gpd.GeoDataFrame(geometry=obs_points, crs=exclusion_gdf.crs)
                
                # Find points that are NOT within or touching the exclusion areas
                # Using spatial join to find intersections
                intersections = gpd.sjoin(obs_gdf, exclusion_gdf, how='left', predicate='intersects')
                
                # Keep only points that don't intersect (NaN in index_right)
                keep_mask = intersections['index_right'].isna()
                
                # Filter the observations
                x_obs_filtered = x_obs[keep_mask]
                y_obs_filtered = y_obs[keep_mask]
                z_obs_filtered = z_obs[keep_mask]
                
                excluded_count = len(x_obs) - len(x_obs_filtered)
                print(f"   Excluded {excluded_count} points out of {len(x_obs)} total points")
                print(f"   Using {len(x_obs_filtered)} points for regression")
                
                # Use filtered data
                x_obs, y_obs, z_obs = x_obs_filtered, y_obs_filtered, z_obs_filtered
                
            except Exception as e:
                print(f"⚠️  Warning: Could not apply exclusion filter: {e}")
                print("   Proceeding with all original points")
        
        # Check if we have enough points after exclusion
        if len(x_obs) == 0:
            raise ValueError("No points remaining after exclusion filter")
        
        # Prepare input features
        features = np.column_stack((x_obs, y_obs))
        
        # Create polynomial features
        poly_features = PolynomialFeatures(degree=degree, include_bias=True)
        X_poly = poly_features.fit_transform(features)
        
        # Fit linear regression to polynomial features
        model = LinearRegression()
        model.fit(X_poly, z_obs)
        
        # Predict on grid
        grid_features = np.column_stack((grid_x.ravel(), grid_y.ravel()))
        grid_poly = poly_features.transform(grid_features)
        z_pred = model.predict(grid_poly)
        z_pred = z_pred.reshape(grid_x.shape)
        
        # Calculate R² score
        y_pred_obs = model.predict(X_poly)
        r2 = 1 - np.sum((z_obs - y_pred_obs)**2) / np.sum((z_obs - np.mean(z_obs))**2)
        
        print(f"✅ Polynomial regression completed")
        print(f"   Polynomial degree: {degree}")
        print(f"   R² score: {r2:.3f}")
        print(f"   Number of features: {X_poly.shape[1]}")
        print(f"   Training points used: {len(x_obs)}")
        print(f"   Predicted values range: {z_pred.min():.1f} to {z_pred.max():.1f} nT")
        
        return z_pred, model, poly_features, r2
        
    except Exception as e:
        print(f"❌ Error in polynomial regression: {e}")
        return None, None, None, None

def polynomial_regression_interpolation(x_obs, y_obs, z_obs, grid_x, grid_y, degree=1):
    """
    Polynomial regression interpolation using sklearn
    """
    print(f"\n📈 Performing Polynomial Regression Interpolation")
    print("-" * 40)
    
    try:
        # Prepare input features
        features = np.column_stack((x_obs, y_obs))
        
        # Create polynomial features
        poly_features = PolynomialFeatures(degree=degree, include_bias=True)
        X_poly = poly_features.fit_transform(features)
        
        # Fit linear regression to polynomial features
        model = LinearRegression()
        model.fit(X_poly, z_obs)
        
        # Predict on grid
        grid_features = np.column_stack((grid_x.ravel(), grid_y.ravel()))
        grid_poly = poly_features.transform(grid_features)
        z_pred = model.predict(grid_poly)
        z_pred = z_pred.reshape(grid_x.shape)
        
        # Calculate R² score
        y_pred_obs = model.predict(X_poly)
        r2 = 1 - np.sum((z_obs - y_pred_obs)**2) / np.sum((z_obs - np.mean(z_obs))**2)
        
        print(f"✅ Polynomial regression completed")
        print(f"   Polynomial degree: {degree}")
        print(f"   R² score: {r2:.3f}")
        print(f"   Number of features: {X_poly.shape[1]}")
        print(f"   Predicted values range: {z_pred.min():.1f} to {z_pred.max():.1f} nT")
        
        return z_pred, model, poly_features, r2
        
    except Exception as e:
        print(f"❌ Error in polynomial regression: {e}")
        return None, None, None, None

# ============================================================================
# SECTION 6: COMPARISON AND VISUALIZATION
# ============================================================================

def calculate_interpolation_errors(obs_x, obs_y, obs_values, predicted_field, X_grid, Y_grid, method_name):
    """
    Calculate interpolation errors by comparing predictions at observation points
    """
    if predicted_field is None:
        return None, None, None
    
    # Interpolate predicted field to observation points
    from scipy.interpolate import griddata
    
    grid_points = np.column_stack((X_grid.ravel(), Y_grid.ravel()))
    obs_points = np.column_stack((obs_x, obs_y))
    
    predicted_at_obs = griddata(
        grid_points, 
        predicted_field.ravel(),
        obs_points,
        method='linear'
    )
    
    # Remove NaN values for error calculation
    valid_mask = ~np.isnan(predicted_at_obs)
    if np.sum(valid_mask) == 0:
        print(f"{method_name}: No valid predictions for error calculation")
        return None, None, None
    
    # Calculate errors
    errors = predicted_at_obs[valid_mask] - obs_values[valid_mask]
    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors**2))
    
    print(f"{method_name}:")
    print(f"  MAE: {mae:.2f} nT")
    print(f"  RMSE: {rmse:.2f} nT")
    print(f"  Valid predictions: {np.sum(valid_mask)}/{len(obs_values)}")
    
    return predicted_at_obs, errors, mae, rmse