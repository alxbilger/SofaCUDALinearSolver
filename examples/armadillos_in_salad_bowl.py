"""
Shared code of the "Armadillo(s) in a salad bowl" examples.

Deformable Armadillos fall into a static salad bowl:
- Contacts are solved with Lagrange multipliers (FreeMotionAnimationLoop + BlockGaussSeidelConstraintSolver).
- Continuous collision detection (CCDTightInclusionIntersection) prevents tunneling through the thin bowl.
- Each Armadillo is a hexahedral FEM model (SparseGridTopology built from the Armadillo surface) with a
  Saint Venant-Kirchhoff hyperelastic material, whose linear system is solved on the GPU with
  CUDASparseCholeskySolverCUDSS (one solver per object).
- The SaladBowl is not simulated: it only provides collision geometry.

All the physical parameters are defined with Sofa.Units and converted in the scene unit system
(s, cm, g): the Armadillo meshes are interpreted in centimeters, the SaladBowl mesh is in meters.
"""
import Sofa
import Sofa.Core
from Sofa.Units.Definitions import s, ms, m, cm, mm, g, kg, N, kPa, Hz
from Sofa.Units.UnitSystem import MechanicalUnitSystem

# Scene unit system
units = MechanicalUnitSystem(s, cm, g)

TIME_STEP = units(5, ms)
GRAVITY = units([0, -9.81, 0], N / kg)  # the Armadillo meshes are Y-up

# Material: the ratio youngModulus / massDensity defines the deformation dynamics
YOUNG_MODULUS = units(300, kPa)
POISSON_RATIO = 0.3
MASS_DENSITY = units(1000, kg / m**3)
RAYLEIGH_STIFFNESS = units(0.1, s)
RAYLEIGH_MASS = units(0.1, Hz)

# Contacts
FRICTION_COEFFICIENT = 0.3
CONTACT_DISTANCE = units(0.1, mm)

# Meshes
BOWL_MESH_SCALE = units(1, m)  # the SaladBowl mesh is in meters
ARMADILLO_MECHANICAL_MESH = "mesh/Armadillo_verysimplified.obj"  # voxelized into the FEM grid, and used for collision
ARMADILLO_VISUAL_MESH = "mesh/Armadillo_simplified.obj"

PLUGINS = [
    "SofaCUDALinearSolver",  # CUDASparseCholeskySolverCUDSS
    "Sofa.Component.AnimationLoop",  # FreeMotionAnimationLoop
    "Sofa.Component.Collision.Detection.Algorithm",  # BVHNarrowPhase, BruteForceBroadPhase, CollisionPipeline
    "Sofa.Component.Collision.Detection.Intersection",  # CCDTightInclusionIntersection
    "Sofa.Component.Collision.Geometry",  # PointCollisionModel, TriangleCollisionModel
    "Sofa.Component.Collision.Response.Contact",  # CollisionResponse
    "Sofa.Component.Constraint.Lagrangian.Correction",  # LinearSolverConstraintCorrection
    "Sofa.Component.Constraint.Lagrangian.Solver",  # BlockGaussSeidelConstraintSolver
    "Sofa.Component.IntegrationScheme.Backward",  # EulerImplicitIntegrationScheme
    "Sofa.Component.IO.Mesh",  # MeshOBJLoader
    "Sofa.Component.Mapping.Linear",  # BarycentricMapping
    "Sofa.Component.Mass",  # FEMMass, NodalMassDensity
    "Sofa.Component.SolidMechanics.FEM.HyperElastic",  # HyperelasticityFEMForceField, StVenantKirchhoffMaterial
    "Sofa.Component.StateContainer",  # MechanicalObject
    "Sofa.Component.Topology.Container.Constant",  # MeshTopology
    "Sofa.Component.Topology.Container.Grid",  # SparseGridTopology
    "Sofa.Component.Visual",  # VisualStyle
    "Sofa.GL.Component.Rendering3D",  # OglModel
]


def create_salad_bowl_scene(root):
    """Settings of the root node, simulation loops, contact handling and the static SaladBowl"""
    root.dt = TIME_STEP
    root.gravity = GRAVITY

    root.addObject("RequiredPlugin", pluginName=PLUGINS)

    root.addObject("VisualStyle", displayFlags="showVisual")
    root.addObject("DefaultVisualManagerLoop", name="visualLoop")

    # parallelODESolving: the objects are solved concurrently (their factorizations run concurrently on the GPU).
    # parallelCollisionDetectionAndFreeMotion must not be enabled: the continuous collision detection
    # (continuousCollisionType="FreeMotion") needs the free positions of the current time step.
    root.addObject("FreeMotionAnimationLoop", name="animationLoop", parallelODESolving=True)
    # With tolerance=1e-4, the solver reaches maxIterations and dominates the time step
    root.addObject("BlockGaussSeidelConstraintSolver", name="constraintSolver", maxIterations=1000, tolerance=1e-3)

    root.addObject("CollisionPipeline", name="collisionPipeline")
    root.addObject("BruteForceBroadPhase", name="broadPhase")
    root.addObject("BVHNarrowPhase", name="narrowPhase")
    root.addObject("CCDTightInclusionIntersection", name="intersection", continuousCollisionType="FreeMotion",
                   maxIterations=100, alarmDistance=0.0, contactDistance=CONTACT_DISTANCE)
    root.addObject("CollisionResponse", name="response", response="FrictionContactConstraint",
                   responseParams=f"mu={FRICTION_COEFFICIENT}")

    # The SaladBowl mesh is Z-up: it is rotated to be Y-up, like the Armadillos
    bowl = root.addChild("SaladBowl")
    bowl.addObject("MeshOBJLoader", name="loader", filename="mesh/SaladBowl.obj",
                   scale3d=[BOWL_MESH_SCALE] * 3, rotation=[-90, 0, 0])
    bowl.addObject("MeshTopology", name="topology", src="@loader")
    bowl.addObject("MechanicalObject", name="dofs", src="@loader")
    bowl.addObject("TriangleCollisionModel", name="triangles", simulated=False, moving=False)
    bowl_visual = bowl.addChild("Visual")
    bowl_visual.addObject("MeshOBJLoader", name="loader", filename="mesh/SaladBowl.obj",
                          scale3d=[BOWL_MESH_SCALE] * 3, rotation=[-90, 0, 0], handleSeams=True)
    bowl_visual.addObject("OglModel", name="visual", src="@loader", color=[0.85, 0.85, 0.8, 1])

    return root


def add_armadillo(parent, name, position, yaw, grid_resolution, color):
    """
    Add a deformable Armadillo with its own linear solver.

    position: translation of the Armadillo mesh, in the scene length unit
    yaw: rotation around the vertical axis, in degrees
    grid_resolution: resolution [nx, ny, nz] of the sparse grid built in the bounding box of the Armadillo.
        Only the cells intersecting the Armadillo are kept: it controls the number of DoFs.
    """
    armadillo = parent.addChild(name)
    armadillo.addObject("EulerImplicitIntegrationScheme", name="odeSolver",
                        rayleighStiffness=RAYLEIGH_STIFFNESS, rayleighMass=RAYLEIGH_MASS)
    armadillo.addObject("CUDASparseCholeskySolverCUDSS", name="linearSolver",
                        template="CompressedRowSparseMatrixMat3x3d")

    # The surface mesh is placed in the world before being voxelized: the sparse grid, the collision
    # and the visual models are all defined in world coordinates, and the mappings are consistent.
    armadillo.addObject("MeshOBJLoader", name="loader", filename=ARMADILLO_MECHANICAL_MESH,
                        rotation=[0, yaw, 0], translation=position)
    armadillo.addObject("SparseGridTopology", name="topology", n=grid_resolution,
                        position="@loader.position", triangles="@loader.triangles")
    armadillo.addObject("MechanicalObject", name="dofs")

    armadillo.addObject("NodalMassDensity", name="massDensity", property=MASS_DENSITY)
    armadillo.addObject("FEMMass", name="mass", template="Vec3,Hexahedron", topology="@topology",
                        nodalMassDensity="@massDensity")

    armadillo.addObject("StVenantKirchhoffMaterial", name="material", template="Vec3",
                        youngModulus=YOUNG_MODULUS, poissonRatio=POISSON_RATIO)
    # The Saint Venant-Kirchhoff material loses positive definiteness under compression (e.g. when the
    # Armadillos pile up): without filtering, the system matrix is no longer SPD for the Cholesky
    # factorization, the constraint solver diverges and the simulation blows up.
    armadillo.addObject("HyperelasticityFEMForceField", name="FEM", template="Vec3,Hexahedron",
                        topology="@topology", material="@material", materialEigenvaluesFilter="ClampNegative",
                        computeForceStrategy="parallel", computeForceDerivStrategy="parallel")

    armadillo.addObject("LinearSolverConstraintCorrection", name="constraintCorrection", linearSolver="@linearSolver")

    collision = armadillo.addChild("Collision")
    collision.addObject("MeshTopology", name="topology", src="@../loader")
    collision.addObject("MechanicalObject", name="dofs", src="@../loader")
    collision.addObject("TriangleCollisionModel", name="triangles")
    collision.addObject("PointCollisionModel", name="points")
    collision.addObject("BarycentricMapping", name="mapping")

    visual = armadillo.addChild("Visual")
    visual.addObject("MeshOBJLoader", name="loader", filename=ARMADILLO_VISUAL_MESH,
                     rotation=[0, yaw, 0], translation=position, handleSeams=True)
    visual.addObject("OglModel", name="visual", src="@loader", color=color)
    visual.addObject("BarycentricMapping", name="mapping")

    return armadillo


class DoFsReport(Sofa.Core.Controller):
    """Print the number of DoFs of each Armadillo once the scene is initialized"""

    def __init__(self, armadillos, *args, **kwargs):
        Sofa.Core.Controller.__init__(self, *args, **kwargs)
        self.armadillos = armadillos
        self.reported = False

    def onAnimateBeginEvent(self, event):
        if self.reported:
            return
        self.reported = True
        for armadillo in self.armadillos:
            nb_nodes = len(armadillo.dofs.position.value)
            print(f"{armadillo.name.value}: {nb_nodes} nodes, {3 * nb_nodes} DoFs, "
                  f"{len(armadillo.topology.hexahedra.value)} hexahedra")


def main(create_scene, scene_file):
    """Run a scene from a Python interpreter, with the ImGui GUI"""
    import Sofa.Simulation
    import Sofa.Gui
    import SofaImGui

    root = Sofa.Core.Node("root")
    create_scene(root)
    Sofa.Simulation.initRoot(root)

    Sofa.Gui.GUIManager.Init(scene_file, "imgui")
    Sofa.Gui.GUIManager.createGUI(root, scene_file)
    Sofa.Gui.GUIManager.SetDimension(1080, 1080)
    Sofa.Gui.GUIManager.MainLoop(root)
    Sofa.Gui.GUIManager.closeGUI()
