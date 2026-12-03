"""
Six deformable Armadillos (1917 DoFs each) falling into a static salad bowl.
Each Armadillo has its own CUDASparseCholeskySolverCUDSS: see armadillos_in_salad_bowl.py.
"""
from armadillos_in_salad_bowl import create_salad_bowl_scene, add_armadillo, DoFsReport, main, units
from Sofa.Units.Definitions import cm

# Resolution of the sparse grid built in the bounding box of each Armadillo: 1917 DoFs per Armadillo
GRID_RESOLUTION = [11, 12, 11]

# Two layers of three Armadillos above the bowl: position, rotation around the vertical axis (degrees), color
ARMADILLOS = [
    ([9.0, 35.0, 0.0], 0, [1.0, 0.45, 0.1, 1]),
    ([-4.5, 35.0, 7.8], 90, [0.25, 0.55, 1.0, 1]),
    ([-4.5, 35.0, -7.8], 180, [0.3, 0.8, 0.3, 1]),
    ([-9.0, 55.0, 0.0], 270, [0.9, 0.2, 0.3, 1]),
    ([4.5, 55.0, -7.8], 90, [0.95, 0.85, 0.2, 1]),
    ([4.5, 55.0, 7.8], 180, [0.6, 0.35, 0.85, 1]),
]


def createScene(root):
    create_salad_bowl_scene(root)

    armadillos = [add_armadillo(root, f"Armadillo{i + 1}", units(position, cm), yaw, GRID_RESOLUTION, color)
                  for i, (position, yaw, color) in enumerate(ARMADILLOS)]

    root.addObject(DoFsReport(armadillos, name="dofsReport"))
    return root


if __name__ == "__main__":
    main(createScene, __file__)
