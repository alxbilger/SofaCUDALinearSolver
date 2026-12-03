"""
A single deformable Armadillo falling into a static salad bowl, with a finer discretization:
counterpart of ArmadillosInSaladBowl_CUDASparseCholeskySolverCUDSS.py with one object instead of six.
"""
from armadillos_in_salad_bowl import create_salad_bowl_scene, add_armadillo, DoFsReport, main, units
from Sofa.Units.Definitions import cm

# Resolution of the sparse grid built in the bounding box of the Armadillo: 11499 DoFs
GRID_RESOLUTION = [24, 29, 24]


def createScene(root):
    create_salad_bowl_scene(root)

    armadillo = add_armadillo(root, "Armadillo", units([0.0, 35.0, 0.0], cm), 0, GRID_RESOLUTION, [1.0, 0.45, 0.1, 1])

    root.addObject(DoFsReport([armadillo], name="dofsReport"))
    return root


if __name__ == "__main__":
    main(createScene, __file__)
