import numpy as np
from .sampling import sample_superquadric_point_cloud_with_normals

class SuperquadricFactory:
    """Factory class to generate standard superquadric primitive point clouds."""
    
    # The centralized library of known shapes
    SHAPE_LIBRARY = {
        "Sphere": {"a1": 1.0, "a2": 1.0, "a3": 1.0, "eps1": 1.0, "eps2": 1.0},
        "Sharp_Cube": {"a1": 1.0, "a2": 1.0, "a3": 1.0, "eps1": 0.1, "eps2": 0.1},
        "Elongated_Cylinder": {"a1": 0.5, "a2": 0.5, "a3": 1.5, "eps1": 0.1, "eps2": 1.0},
        "Rugby_Oval": {"a1": 1.5, "a2": 0.8, "a3": 0.8, "eps1": 1.0, "eps2": 1.0},
        "Smooth_Cushion": {"a1": 1.2, "a2": 0.8, "a3": 0.5, "eps1": 0.5, "eps2": 0.5},
        "Double_Cone": {"a1": 1.0, "a2": 1.0, "a3": 1.5, "eps1": 2.0, "eps2": 1.0},
        "Octahedron": {"a1": 1.0, "a2": 1.0, "a3": 1.0, "eps1": 2.0, "eps2": 2.0},
        "Square_Bipyramid": {"a1": 1.0, "a2": 1.0, "a3": 1.5, "eps1": 2.0, "eps2": 0.1},
        "Standard_Brick": {"a1": 2.0, "a2": 1.0, "a3": 0.5, "eps1": 0.1, "eps2": 0.1},
        "Flat_Coin": {"a1": 1.0, "a2": 1.0, "a3": 0.1, "eps1": 0.1, "eps2": 1.0},
        "Rounded_Dice": {"a1": 1.0, "a2": 1.0, "a3": 1.0, "eps1": 0.3, "eps2": 0.3},
        "Spindle": {"a1": 1.0, "a2": 1.0, "a3": 2.0, "eps1": 1.5, "eps2": 1.0},
        "Pinched_Star_Prism": {"a1": 1.0, "a2": 1.0, "a3": 1.0, "eps1": 0.1, "eps2": 3.0}
    }

    @classmethod
    def get_shape_names(cls):
        """Returns a list of all available shapes."""
        return list(cls.SHAPE_LIBRARY.keys())

    @classmethod
    def get_params(cls, shape_name):
        """Returns the base parameters for a shape."""
        if shape_name not in cls.SHAPE_LIBRARY:
            raise ValueError(f"Unknown shape: '{shape_name}'. Available: {cls.get_shape_names()}")
        
        # Return a copy so the original library doesn't get mutated accidentally
        params = cls.SHAPE_LIBRARY[shape_name].copy()
        params["name"] = shape_name
        return params

    @classmethod
    def create_point_cloud(cls, shape_name, n_points=2000, scale=1.0, tol=0.015):
        """Generates a scaled point cloud and normals for a named shape."""
        params = cls.get_params(shape_name)
        
        # Apply scale to the size parameters (a1, a2, a3)
        a1 = params["a1"] * scale
        a2 = params["a2"] * scale
        a3 = params["a3"] * scale
        
        pts, norms = sample_superquadric_point_cloud_with_normals(
            a1, a2, a3, 
            params["eps1"], params["eps2"], 
            n_points=n_points,
            tol=tol
        )
        
        return pts, norms, params