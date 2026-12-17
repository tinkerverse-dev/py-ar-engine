"""
3D Virtual Geometry Models and Perspective Projections.
"""

from typing import List, Tuple
import numpy as np


def build_coordinate_axes(length: float = 0.05) -> np.ndarray:
    """
    Returns 4 3D points representing Origin, X-axis (Red), Y-axis (Green), Z-axis (Blue).
    Z-axis extends outwards from marker surface (negative Z in camera coordinate conventions).
    """
    return np.array([
        [0.0, 0.0, 0.0],
        [length, 0.0, 0.0],
        [0.0, length, 0.0],
        [0.0, 0.0, -length]
    ], dtype=np.float64)


def build_cube(size: float = 0.05) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """
    Generates 8 vertices and 12 wireframe edges for a 3D cube resting on the marker.
    Vertices 0..3: Bottom face at Z=0.
    Vertices 4..7: Top face at Z=-size.
    """
    half = size / 2.0
    vertices = np.array([
        [-half,  half,  0.0],  # 0: bottom TL
        [ half,  half,  0.0],  # 1: bottom TR
        [ half, -half,  0.0],  # 2: bottom BR
        [-half, -half,  0.0],  # 3: bottom BL
        [-half,  half, -size], # 4: top TL
        [ half,  half, -size], # 5: top TR
        [ half, -half, -size], # 6: top BR
        [-half, -half, -size]  # 7: top BL
    ], dtype=np.float64)

    edges = [
        # Bottom face
        (0, 1), (1, 2), (2, 3), (3, 0),
        # Top face
        (4, 5), (5, 6), (6, 7), (7, 4),
        # Pillars
        (0, 4), (1, 5), (2, 6), (3, 7)
    ]

    return vertices, edges


def build_cube_faces(size: float = 0.05) -> Tuple[np.ndarray, List[Tuple[int, int]], List[List[int]]]:
    """
    Generates vertices, wireframe edges, and 6 polygon faces for a 3D cube.
    """
    vertices, edges = build_cube(size)
    faces = [
        [0, 1, 2, 3],  # Bottom face
        [4, 5, 6, 7],  # Top face
        [3, 2, 6, 7],  # Front face
        [1, 0, 4, 5],  # Back face
        [0, 3, 7, 4],  # Left face
        [2, 1, 5, 6]   # Right face
    ]
    return vertices, edges, faces


def build_pyramid(base_size: float = 0.05, height: float = 0.06) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """
    Generates 5 vertices and 8 wireframe edges for a 3D pyramid.
    Vertices 0..3: Base at Z=0.
    Vertex 4: Apex at Z=-height.
    """
    half = base_size / 2.0
    vertices = np.array([
        [-half,  half, 0.0],     # 0: TL
        [ half,  half, 0.0],     # 1: TR
        [ half, -half, 0.0],     # 2: BR
        [-half, -half, 0.0],     # 3: BL
        [  0.0,   0.0, -height]  # 4: Apex
    ], dtype=np.float64)

    edges = [
        # Base perimeter
        (0, 1), (1, 2), (2, 3), (3, 0),
        # Slanted sides to apex
        (0, 4), (1, 4), (2, 4), (3, 4)
    ]

    return vertices, edges


def build_pyramid_faces(base_size: float = 0.05, height: float = 0.06) -> Tuple[np.ndarray, List[Tuple[int, int]], List[List[int]]]:
    """
    Generates vertices, wireframe edges, and polygon faces for a 3D pyramid.
    """
    vertices, edges = build_pyramid(base_size, height)
    faces = [
        [0, 1, 2, 3],  # Base
        [0, 1, 4],     # North face
        [1, 2, 4],     # East face
        [2, 3, 4],     # South face
        [3, 0, 4]      # West face
    ]
    return vertices, edges, faces


def build_cylinder(
    radius: float = 0.025,
    height: float = 0.05,
    segments: int = 16
) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """
    Generates vertices and wireframe edges for a 3D cylinder.
    Base vertices 0..segments-1 at Z=0.
    Top vertices segments..2*segments-1 at Z=-height.
    """
    vertices_list = []
    # Bottom ring (Z=0)
    for i in range(segments):
        angle = 2.0 * np.pi * i / segments
        vertices_list.append([radius * np.cos(angle), radius * np.sin(angle), 0.0])

    # Top ring (Z=-height)
    for i in range(segments):
        angle = 2.0 * np.pi * i / segments
        vertices_list.append([radius * np.cos(angle), radius * np.sin(angle), -height])

    vertices = np.array(vertices_list, dtype=np.float64)

    edges = []
    for i in range(segments):
        next_i = (i + 1) % segments
        # Bottom ring edge
        edges.append((i, next_i))
        # Top ring edge
        edges.append((segments + i, segments + next_i))
        # Vertical strut
        edges.append((i, segments + i))

    return vertices, edges
