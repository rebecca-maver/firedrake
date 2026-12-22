"""
This module implements the user-visible API for constructing
:class:`.FunctionSpace` and :class:`.MixedFunctionSpace` objects.  The
API is functional, rather than object-based, to allow for simple
backwards-compatibility, argument checking, and dispatch.
"""
import itertools
import ufl
import finat.ufl

from pyop3.pyop2_utils import flatten

from firedrake import functionspaceimpl as impl
from firedrake.petsc import PETSc

import numbers

# Controls which names are exported when doing `from firedrake import *`.
__all__ = ("MixedFunctionSpace", "FunctionSpace",
           "VectorFunctionSpace", "TensorFunctionSpace", "RestrictedFunctionSpace", "ReducedFunctionSpace")


@PETSc.Log.EventDecorator()
def make_scalar_element(mesh, family, degree, vfamily, vdegree, variant, quad_scheme):
    """Build a scalar :class:`finat.ufl.finiteelement.FiniteElement`.

    Parameters
    ----------
    mesh :
        The mesh to determine the cell from.
    family :
        The finite element family.
    degree :
        The degree of the finite element. If unspecified this will default
        to the lowest degree available for the given family.
    vfamily :
        The finite element in the vertical dimension (extruded meshes
        only).
    vdegree :
        The degree of the element in the vertical dimension (extruded
        meshes only).
    variant :
        The variant of the finite element.
    quad_scheme :
        The quadrature scheme used to evaluate integral-type degrees of freedom.

    Notes
    -----
    The ``family`` argument may be an existing
    :class:`finat.ufl.finiteelementbase.FiniteElementBase`, in which case all
    other arguments are ignored and the element is returned immediately.

    """
    topology = mesh.topology
    cell = topology.ufl_cell()
    if isinstance(family, finat.ufl.FiniteElementBase):
        return family.reconstruct(cell=cell)

    if family in {"Real", "R"} and degree is None:
        degree = 0

    if isinstance(cell, ufl.TensorProductCell) \
       and vfamily is not None and vdegree is not None:
        la = finat.ufl.FiniteElement(family,
                                     cell=cell.sub_cells[0],
                                     degree=degree,
                                     variant=variant,
                                     quad_scheme=quad_scheme)
        # If second element was passed in, use it
        lb = finat.ufl.FiniteElement(vfamily,
                                     cell=ufl.interval,
                                     degree=vdegree,
                                     variant=variant,
                                     quad_scheme=quad_scheme)
        # Now make the TensorProductElement
        return finat.ufl.TensorProductElement(la, lb)
    else:
        return finat.ufl.FiniteElement(family, cell=cell, degree=degree, variant=variant, quad_scheme=quad_scheme)


@PETSc.Log.EventDecorator("CreateFunctionSpace")
def FunctionSpace(mesh, family, degree=None, name=None,
                  vfamily=None, vdegree=None, variant=None, quad_scheme=None, _labels=None):
    """Create a :class:`.FunctionSpace`.

    Parameters
    ----------
    mesh :
        The mesh to determine the cell from.
    family :
        The finite element family.
    degree :
        The degree of the finite element. If unspecified this will default
        to the lowest degree available for the given family.
    name:
        An optional name for the function space.
    vfamily :
        The finite element in the vertical dimension (extruded meshes
        only).
    vdegree :
        The degree of the element in the vertical dimension (extruded
        meshes only).
    variant :
        The variant of the finite element.
        For more details see the :ref:`manual section on element variants <element_variants>`.
    quad_scheme :
        The quadrature scheme used to evaluate integral-type degrees of freedom.
        For more details see the :ref:`manual section on quadrature schemes <element_quad_scheme>`.

    Notes
    -----
    The ``family`` argument may be an existing
    :class:`finat.ufl.finiteelementbase.FiniteElementBase`, in which case all other arguments
    are ignored and the appropriate :class:`.FunctionSpace` is returned.

    """
    element = make_scalar_element(mesh, family, degree, vfamily, vdegree, variant, quad_scheme)
    return impl.WithGeometry.make_function_space(mesh, element, name=name, _labels=_labels)


@PETSc.Log.EventDecorator()
def DualSpace(mesh, family, degree=None, name=None,
              vfamily=None, vdegree=None, variant=None, quad_scheme=None):
    """Create a :class:`.FunctionSpace`.

    Parameters
    ----------
    mesh :
        The mesh to determine the cell from.
    family :
        The finite element family.
    degree :
        The degree of the finite element. If unspecified this will default
        to the lowest degree available for the given family.
    name :
        An optional name for the function space.
    vfamily:
        The finite element in the vertical dimension (extruded meshes
        only).
    vdegree :
        The degree of the element in the vertical dimension (extruded
        meshes only).
    variant :
        The variant of the finite element.
        For more details see the :ref:`manual section on element variants <element_variants>`.
    quad_scheme :
        The quadrature scheme used to evaluate integral-type degrees of freedom.
        For more details see the :ref:`manual section on quadrature schemes <element_quad_scheme>`.

    Notes
    -----
    The ``family`` argument may be an existing
    :class:`finat.ufl.finiteelementbase.FiniteElementBase`, in which case all
    other arguments are ignored and the appropriate :class:`.FunctionSpace` is
    returned.
    """
    element = make_scalar_element(mesh, family, degree, vfamily, vdegree, variant, quad_scheme)
    return impl.FiredrakeDualSpace.make_function_space(mesh, element, name=name)


@PETSc.Log.EventDecorator()
def VectorFunctionSpace(mesh, family, degree=None, dim=None, name=None,
                        vfamily=None, vdegree=None, variant=None, quad_scheme=None):
    """Create a rank-1 :class:`.FunctionSpace`.

    Parameters
    ----------
    mesh :
        The mesh to determine the cell from.
    family :
        The finite element family.
    degree :
        The degree of the finite element. If unspecified this will default
        to the lowest degree available for the given family.
    dim :
        An optional number of degrees of freedom per function space
        node (defaults to the geometric dimension of the mesh).
    name :
        An optional name for the function space.
    vfamily :
        The finite element in the vertical dimension (extruded meshes
        only).
    vdegree :
        The degree of the element in the vertical dimension (extruded
        meshes only).
    variant :
        The variant of the finite element.
        For more details see the :ref:`manual section on element variants <element_variants>`.
    quad_scheme :
        The quadrature scheme used to evaluate integral-type degrees of freedom.
        For more details see the :ref:`manual section on quadrature schemes <element_quad_scheme>`.

    Notes
    -----
    The ``family`` argument may be an existing
    :class:`finat.ufl.finiteelementbase.FiniteElementBase`, in which case all other arguments
    are ignored and the appropriate :class:`.FunctionSpace` is returned.
    The element that you provide need be a scalar element, however, it should not be an existing
    :class:`finat.ufl.mixedelement.VectorElement`.  If you already have an
    existing :class:`finat.ufl.mixedelement.VectorElement`, you should
    pass it to :class:`.FunctionSpace` directly instead.

    """
    sub_element = make_scalar_element(mesh, family, degree, vfamily, vdegree, variant, quad_scheme)
    if dim is None:
        dim = mesh.geometric_dimension
    if not isinstance(dim, numbers.Integral) and dim > 0:
        raise ValueError(f"Can't make VectorFunctionSpace with dim={dim}")
    element = finat.ufl.VectorElement(sub_element, dim=dim)
    return FunctionSpace(mesh, element, name=name)


@PETSc.Log.EventDecorator()
def TensorFunctionSpace(mesh, family, degree=None, shape=None,
                        symmetry=None, name=None, vfamily=None,
                        vdegree=None, variant=None, quad_scheme=None):
    """Create a rank-2 FunctionSpace.

    Parameters
    ----------
    mesh :
        The mesh to determine the cell from.
    family :
        The finite element family.
    degree :
        The degree of the finite element. If unspecified this will default
        to the lowest degree available for the given family.
    shape :
        An optional shape for the tensor-valued degrees of freedom at
        each function space node (defaults to a square tensor using the
        geometric dimension of the mesh).
    symmetry :
        Optional symmetries in the tensor value.
    name :
        An optional name for the function space.
    vfamily :
        The finite element in the vertical dimension (extruded meshes
        only).
    vdegree :
        The degree of the element in the vertical dimension (extruded
        meshes only).
    variant :
        The variant of the finite element.
        For more details see the :ref:`manual section on element variants <element_variants>`.
    quad_scheme :
        The quadrature scheme used to evaluate integral-type degrees of freedom.
        For more details see the :ref:`manual section on quadrature schemes <element_quad_scheme>`.

    Notes
    -----
    The ``family`` argument may be an existing
    :class:`finat.ufl.finiteelementbase.FiniteElementBase`, in which case all other arguments
    are ignored and the appropriate `FunctionSpace` is
    returned.

    The element that you provide must be a scalar element.  If you already have an existing
    :class:`finat.ufl.mixedelement.TensorElement`, you should pass it to
    `FunctionSpace` directly instead.

    """
    sub_element = make_scalar_element(mesh, family, degree, vfamily, vdegree, variant, quad_scheme)
    if shape is None:
        shape = (mesh.geometric_dimension,) * 2
    element = finat.ufl.TensorElement(sub_element, shape=shape, symmetry=symmetry)
    return FunctionSpace(mesh, element, name=name)


@PETSc.Log.EventDecorator()
def MixedFunctionSpace(spaces, name=None, mesh=None, _labels=None):
    """Create a MixedFunctionSpace.

    Parameters
    ----------
    spaces :
        An iterable of constituent spaces, or a
        :class:`finat.ufl.mixedelement.MixedElement`.
    name :
        An optional name for the mixed function space.
    mesh :
        An optional mesh.  Must be provided if spaces is a
        :class:`finat.ufl.mixedelement.MixedElement`, ignored otherwise.

    """
    from firedrake.mesh import MeshSequenceGeometry

    if isinstance(spaces, finat.ufl.FiniteElementBase):
        # Build the spaces if we got a mixed element
        assert type(spaces) is finat.ufl.MixedElement and mesh is not None
        sub_elements = []

        def rec(eles):
            for ele in eles:
                # Only want to recurse into MixedElements
                if type(ele) is finat.ufl.MixedElement:
                    rec(ele.sub_elements)
                else:
                    sub_elements.append(ele)
        rec(spaces.sub_elements)
        spaces = [FunctionSpace(mesh, element) for element in sub_elements]
    # Flatten MeshSequences.
    meshes = list(itertools.chain(*[space.mesh() for space in spaces]))
    try:
        cls, = set(type(s) for s in spaces)
    except ValueError:
        # Neither primal nor dual
        # We had not implemented something in between, so let's make it primal
        cls = impl.WithGeometry

    # Get topological spaces and identify the supported reduced-product case.
    spaces = tuple(s.topological for s in flatten(spaces))
    reduced_spaces = tuple(
        space.reduced_space
        if isinstance(space, impl.ProxyReducedFunctionSpace)
        else space
        for space in spaces
        if isinstance(space, (impl.ReducedFunctionSpace, impl.ProxyReducedFunctionSpace))
    )
    if reduced_spaces:
        if len(reduced_spaces) != len(spaces):
            raise NotImplementedError(
                "Mixed spaces containing reduced spaces must initially "
                "contain only reduced-space factors."
            )
        if any(space is not reduced_spaces[0] for space in reduced_spaces):
            raise NotImplementedError(
                "Mixed reduced spaces must initially use the same "
                "ReducedFunctionSpace in every factor."
            )
        if _labels is None:
            # Repeated factors may all inherit the same user-supplied reduced
            # space name. Mixed field labels are identifiers and must still be
            # unique, so include the factor index without duplicating the basis.
            base_name = reduced_spaces[0].name or "reduced"
            _labels = tuple(
                f"{base_name}_{i}" for i in range(len(reduced_spaces))
            )

    # Error checking
    for space in spaces:
        if isinstance(space, (impl.ReducedFunctionSpace, impl.ProxyReducedFunctionSpace)):
            continue
        elif type(space) in (impl.FunctionSpace, impl.RealFunctionSpace, impl.RestrictedFunctionSpace):
            continue
        elif type(space) in (impl.ProxyFunctionSpace, impl.ProxyRestrictedFunctionSpace):
            if space.component is not None:
                raise ValueError("Can't make mixed space with %s" % space)
            continue
        else:
            raise ValueError("Can't make mixed space with %s" % type(space))

    mixed_mesh_geometry = MeshSequenceGeometry(meshes)
    new = impl.MixedFunctionSpace(spaces, mixed_mesh_geometry.topology, name=name, _labels=_labels)
    return cls(new, mixed_mesh_geometry)


@PETSc.Log.EventDecorator("CreateFunctionSpace")
def RestrictedFunctionSpace(function_space, boundary_set=frozenset(), name=None):
    """Create a :class:`.RestrictedFunctionSpace`.

    Parameters
    ----------
    function_space :
        FunctionSpace object to restrict
    boundary_set :
        A set of subdomains of the mesh in which Dirichlet boundary conditions
        will be applied.
    name :
        An optional name for the function space.

    """
    if not isinstance(function_space, (impl.WithGeometry, impl.FiredrakeDualSpace)):
        raise TypeError(f"Can't make restricted space with {type(function_space).__name__}")

    make_space = type(function_space)
    mesh = function_space.mesh()

    if function_space.boundary_set:
        boundary_set = frozenset(boundary_set) | function_space.boundary_set
        function_space = function_space.function_space

    return make_space(impl.RestrictedFunctionSpace(function_space.topological,
                                                   boundary_set=boundary_set,
                                                   name=name),
                      mesh)



@PETSc.Log.EventDecorator("CreateFunctionSpace")
def ReducedFunctionSpace(function_space, W, name=None,*, bcs=None):
    """Create a basis-defined subspace of a finite element space.

    Parameters
    ----------
    function_space :
        The original finite element function space.
    W : PETSc.Mat or numpy.ndarray
        Matrix whose columns define the reduced basis in the original finite
        element coordinates. PETSc matrices must match the ambient row layout
        and place all reduced columns on rank zero. NumPy arrays are converted
        to PETSc matrices with that layout.
    name :
        An optional name for the reduced space.
    """

    if not isinstance(function_space, impl.WithGeometry):
        raise TypeError(
            "Expected a Firedrake function space."
        )

    if type(function_space.topological) is not impl.FunctionSpace:
        raise NotImplementedError(
            "Only ordinary, unmixed function spaces "
            "are currently supported."
        )

    if function_space.value_size != 1:
        raise NotImplementedError(
            "Only scalar reduced spaces are supported."
        )

    if function_space.parent is not None:
        raise NotImplementedError(
            "Indexed and component spaces are not supported."
        )

    if function_space.value_shape != ():
        raise NotImplementedError(
            "ReducedFunctionSpace currently supports only scalar-valued "
            "ambient function spaces."
        )

    mesh = function_space.mesh()

    # Creates the internal reduced function space, which is a subclass of :class:`.FunctionSpace`.
    reduced_topological_space = impl.ReducedFunctionSpace(
        function_space.topological,
        W,
        name=name
    )

    # Attaches the geometry to the internal reduced function space, which is a subclass of :class:`.WithGeometry`.
    # return impl.WithGeometry(
    #     reduced_topological_space,
    #     mesh
    # )

    reduced_space = impl.WithGeometry(
        reduced_topological_space,
        mesh
    )

    if bcs is not None:
        from firedrake.bcs import DirichletBC
        from firedrake.functionspaceimpl import check_homogeneous_basis

        if isinstance(bcs, DirichletBC):
            bcs = (bcs,)

        for bc in bcs:
            check_homogeneous_basis(
                function_space,
                reduced_topological_space.W,
                bc
            )

    return reduced_space
