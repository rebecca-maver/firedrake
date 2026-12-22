import abc
import functools
import itertools
import numbers
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property

import firedrake
import numpy
from pyadjoint.tape import annotate_tape
from pyop3.cache import with_heavy_caches
from tsfc import kernel_args
from tsfc.ufl_utils import extract_firedrake_constants
import ufl
from ufl.algorithms.restructure_base_form import restructure_base_form
import pyop3 as op3
from firedrake import parameters, solving, tsfc_interface, utils
from firedrake.adjoint_utils import annotate_assemble
from firedrake.ufl_expr import extract_domains
from firedrake.bcs import DirichletBC, EquationBC, EquationBCSplit
from firedrake.exceptions import MismatchingFunctionSpaceError
from firedrake.matrix import MatrixBase, Matrix, ImplicitMatrix
from firedrake.functionspaceimpl import is_mixed, ReducedFunctionSpace
from firedrake.interpolation import get_interpolator, get_runtime_tabulation_coordinates, SameMeshInterpolator
from firedrake.pack import pack, modified_lgmaps
from firedrake.petsc import PETSc, local_submat
from firedrake.mesh import get_mesh_topologies, MeshGeometry, MeshLoopIndex
from firedrake.slate import slac, slate
from firedrake.slate.slac.kernel_builder import CellFacetKernelArg, LayerCountKernelArg, LayerKernelArg
from firedrake.utils import ScalarType, tuplify


__all__ = "assemble",

_FORM_CACHE_KEY = "firedrake.assemble.FormAssembler"
"""Entry used in form cache to try and reuse assemblers where possible."""


@PETSc.Log.EventDecorator()
@annotate_assemble
def assemble(expr, *args, **kwargs):
    """Assemble.

    Parameters
    ----------
    expr : ufl.classes.Expr or ufl.classes.BaseForm or slate.TensorBase
        Object to assemble.
    tensor : firedrake.function.Function or firedrake.cofunction.Cofunction or matrix.MatrixBase or None
        Existing tensor object to place the result in.
    bcs : Sequence
        Iterable of boundary conditions to apply.
    form_compiler_parameters : dict
        Dictionary of parameters to pass to
        the form compiler. Ignored if not assembling a `ufl.classes.Form`.
        Any parameters provided here will be overridden by parameters set on the
        `ufl.classes.Measure` in the form. For example, if a
        ``quadrature_degree`` of 4 is specified in this argument, but a degree of
        3 is requested in the measure, the latter will be used.
    mat_type : str | None
        String indicating how a 2-form (matrix) should be
        assembled -- either as a monolithic matrix (``"aij"`` or ``"baij"``),
        a block matrix (``"nest"``), or left as a :class:`firedrake.matrix.ImplicitMatrix` giving
        matrix-free actions (``'matfree'``). If not supplied, the default value in
        ``parameters["default_matrix_type"]`` is used.  ``"baij"``` differs
        from ``"aij"`` in that only the block sparsity rather than the DoF
        sparsity is constructed.  This can result in some memory
        savings, but does not work with all PETSc preconditioners.
        ``"baij"`` matrices only make sense for non-mixed matrices with arguments
        on a :func:`firedrake.functionspace.VectorFunctionSpace`.

        NOTE
        ----
        For the assembly of a 0-form or 1-form arising from the action of a 2-form,
        the default matrix type is ``"matfree"``.
    sub_mat_type : str | None
        String indicating the matrix type to
        use *inside* a nested block matrix.  Only makes sense if
        ``mat_type`` is ``nest``.  May be one of ``"aij"`` or ``"baij"``.  If
        not supplied, defaults to ``parameters["default_sub_matrix_type"]``.
    options_prefix : str
        PETSc options prefix to apply to matrices.
    appctx : dict
        Additional information to hang on the assembled
        matrix if an implicit matrix is requested (mat_type ``"matfree"``).
    zero_bc_nodes : bool
        If `True`, set the boundary condition nodes in the
        output tensor to zero rather than to the values prescribed by the
        boundary condition. Default is `True`.
    diagonal : bool
        If assembling a matrix is it diagonal?
    access : pyop3.constants.Intent
        Access descriptor for combining updates to the output tensor.
    weight : float
        Weight of the boundary condition, i.e. the scalar in front of the
        identity matrix corresponding to the boundary nodes.
        To discretise eigenvalue problems set the weight equal to 0.0.
    allocation_integral_types : Sequence
        `Sequence` of integral types to be used when allocating the output
        `matrix.Matrix`.
    is_base_form_preprocessed : bool
        If `True`, skip preprocessing of the form.
    current_state : firedrake.function.Function or None
        If provided and ``zero_bc_nodes == False``, the boundary condition
        nodes of the output are set to the residual of the boundary conditions
        computed as ``current_state`` minus the boundary condition value.

    Returns
    -------
    float or firedrake.function.Function or firedrake.cofunction.Cofunction or matrix.MatrixBase
        Result of assembly.

    Notes
    -----
    Input arguments are all optional, except ``expr``.

    If expr is a `ufl.classes.Form` or `slate.TensorBase` then this evaluates
    the corresponding integral(s) and returns a `float` for 0-forms,
    a `firedrake.function.Function` or a `firedrake.cofunction.Cofunction`
    for 1-forms and a `matrix.Matrix` or a `matrix.ImplicitMatrix` for 2-forms.
    In the case of 2-forms the rows correspond to the test functions and the
    columns to the trial functions.

    If expr is an expression other than a form, it will be evaluated
    pointwise on the `firedrake.function.Function`s in the expression. This will
    only succeed if all the Functions are on the same
    `firedrake.functionspace.FunctionSpace`.

    If ``tensor`` is supplied, the assembled result will be placed
    there, otherwise a new object of the appropriate type will be
    returned.

    If ``bcs`` is supplied and ``expr`` is a 2-form, the rows and columns
    of the resulting `matrix.Matrix` corresponding to boundary nodes
    will be set to 0 and the diagonal entries to 1. If ``expr`` is a
    1-form, the vector entries at boundary nodes are set to the
    boundary condition values.

    """
    if args:
        raise RuntimeError(f"Got unexpected args: {args}")

    assemble_kwargs = {}
    for key in ("tensor", "current_state"):
        if key in kwargs:
            assemble_kwargs[key] = kwargs.pop(key, None)

    # This determines how the form should be assembled, and is used to cache the assembler for future calls.
    # .assemble() performs the actual assembly, and may be called multiple times with different output tensors.
    return get_assembler(expr, *args, **kwargs).assemble(**assemble_kwargs)

def _is_reduced_space(obj):
    """Return whether an object belongs to a reduced function space."""

    V = obj.function_space()

    # Both ordinary and reduced function spaces share the same geometry, so
    # inspect the topological space to identify reduced spaces.
    return isinstance(V.topological, ReducedFunctionSpace)


def _is_mixed_reduced_space(obj):
    """Return whether an object belongs to a mixed product of reduced spaces."""

    V = obj.function_space()
    return (
        isinstance(V.topological, firedrake.functionspaceimpl.MixedFunctionSpace)
        and V.topological._is_product_of_reduced_spaces()
    )


@dataclass(frozen=True)
class _MixedReducedTransformation:
    """Symbolic lowering metadata for a mixed reduced argument."""

    reduced_space: object
    num_fields: int

    @property
    def W(self):
        return self.reduced_space.W


def _ambient_space(V):
    """Recover the ambient geometric space of a ReducedFunctionSpace."""

    return firedrake.functionspaceimpl.WithGeometry(
        V.topological.function_space,
        V.mesh()
    )


def _ambient_mixed_space(V):
    """Recover the ambient mixed space corresponding to a reduced product."""

    mixed = V.topological
    if not mixed._is_product_of_reduced_spaces():
        raise NotImplementedError(
            "Mixed ReducedFunctionSpace arguments must be products of reduced spaces."
        )

    ambient_spaces = []
    for space, mesh in zip(mixed._orig_spaces, V.mesh(), strict=True):
        reduced = (
            space.reduced_space
            if isinstance(space, firedrake.functionspaceimpl.ProxyReducedFunctionSpace)
            else space
        )
        ambient_spaces.append(
            firedrake.functionspaceimpl.WithGeometry(reduced.function_space, mesh)
        )
    return firedrake.MixedFunctionSpace(tuple(ambient_spaces))


def _lower_reduced_arguments(form):
    """
    Replace ReducedFunctionSpace arguments with ambient-space arguments.

    V: reduced function space V_r
    reduced: internal topological representation of the reduced function space
    reduced.function_space: ambient topological function space
    ambient_space: ambient geometric function space V_h
    reduced.W: projection matrix W

    After the for loop, we have a dictionary recording how ReducedFunctionSpace arguments should be mapped to their ambient counterparts
    e.g. replacements - {vr = vh, ur = uh}
    ReducedFunctionSpace arguments are now in the original FE space. We store the relationship between spaces in transformations = []
    e.g. transformations = [W_test, W_trial]
    """
    # Dictionary stores pairs of symbolic UFL objects, mapping the original ReducedFunctionSpace argument (test/trial function) to
    #  reconstructed ambient argument.
    replacements = {}
    transformations = []

    for argument in form.arguments():

        # Retrieves the geometric function space associated with the argument
        V = argument.function_space()

        if _is_reduced_space(argument):

            # Internal reduced-space object
            reduced = V.topological

            # This reattaches the original mesh geometry to the ambient topological space
            # V.mesh() provides the original mesh geometry.
            # WithGeometru combines thes to reconstruct the ordinary FE space
            ambient_space = _ambient_space(V)

            ambient_argument = argument.reconstruct(
                function_space=ambient_space
            )

            # Constructs a dictionary mapping the ReducedFunctionSpace argument to its ambient-space counterpart
            replacements[argument] = ambient_argument

            # This records the projection associated with each argument
            # The information determines when to left/right project
            transformations.append(reduced.W)

        elif _is_mixed_reduced_space(argument):
            mixed = V.topological
            reduced = mixed._orig_spaces[0]
            if isinstance(
                reduced,
                firedrake.functionspaceimpl.ProxyReducedFunctionSpace,
            ):
                reduced = reduced.reduced_space

            replacements[argument] = argument.reconstruct(
                function_space=_ambient_mixed_space(V)
            )
            transformations.append(
                _MixedReducedTransformation(reduced, len(mixed._orig_spaces))
            )

        else:
            # This describes when an test/trial argument does not need to be transformed
            transformations.append(None)

    # UFL replaces the specified arguments
    # The test and trial aguments now belong to the ambient finite element space.
    # We have not embedding coefficients etc, just described to the code that elements in a subspace also
    # belong to the ambient space, and assigned labels to them.
    ambient_form = ufl.replace(form, replacements)

    return ambient_form, tuple(transformations)


def _lower_reduced_coefficients(form):
    """
    Replace ReducedFunctionSpace coefficients with ambient Functions.
    Coordinate transformation so that the reduced function is expressed in N coordinates
    For nonlinear residuals and Jacobians, we need the ability to embed the solution in the ambient space
    so that the residuals can be evaluated using updated solution values. With linear problems just projection
    at the assembly level suffices.
    """

    replacements = {}
    coefficient_pairs = []

    for coefficient in form.coefficients():

        if not isinstance(coefficient, firedrake.Function):
            continue

        V = coefficient.function_space()

        if _is_mixed_reduced_space(coefficient):
            mixed = V.topological
            reduced = mixed._orig_spaces[0]
            if isinstance(
                reduced,
                firedrake.functionspaceimpl.ProxyReducedFunctionSpace,
            ):
                reduced = reduced.reduced_space

            ambient_coefficient = firedrake.Function(_ambient_mixed_space(V))
            replacements[coefficient] = ambient_coefficient
            coefficient_pairs.append(
                (
                    coefficient,
                    ambient_coefficient,
                    _MixedReducedTransformation(reduced, len(mixed._orig_spaces)),
                )
            )
            continue

        if _is_reduced_space(coefficient):

            reduced = V.topological

            # Recover the ambient geometric space.
            ambient_space = _ambient_space(V)

            # Allocate an ordinary ambient Function.
            ambient_coefficient = firedrake.Function(
                ambient_space
            )

            # Record the symbolic replacement.
            replacements[coefficient] = ambient_coefficient

            # Retain the original and ambient Functions.
            coefficient_pairs.append(
                (
                    coefficient, # dimension r
                    ambient_coefficient, # dimension N
                    reduced.W # N x r
                )
            )

    ambient_form = ufl.replace(form, replacements)

    return ambient_form, tuple(coefficient_pairs)


def _restrict_reduced_vector(ambient_coefficient, reduced_coefficient, W):
    """Apply one transpose basis matrix to an ambient residual field."""

    with ambient_coefficient.dat.vec_ro as ambient_vec:
        with reduced_coefficient.dat.vec_wo as reduced_vec:
            expected_shape = (ambient_vec.getSize(), reduced_vec.getSize())
            if W.getSize() != expected_shape:
                raise ValueError("Incorrect reduced residual field size.")
            W.multTranspose(ambient_vec, reduced_vec)


def _update_reduced_coefficients(coefficient_pairs):
    """Embed coefficients and return the number of PETSc basis multiplies."""

    embeddings = 0
    for coefficient, ambient_coefficient, transformation in coefficient_pairs:
        if isinstance(transformation, _MixedReducedTransformation):
            if (
                len(coefficient.subfunctions) != transformation.num_fields
                or len(ambient_coefficient.subfunctions) != transformation.num_fields
            ):
                raise ValueError("Incorrect mixed reduced coefficient field count.")
            for reduced_field, ambient_field in zip(
                coefficient.subfunctions,
                ambient_coefficient.subfunctions,
                strict=True,
            ):
                _embed_reduced_vector(reduced_field, ambient_field, transformation.W)
                embeddings += 1
        else:
            _embed_reduced_vector(coefficient, ambient_coefficient, transformation)
            embeddings += 1
    return embeddings


def _embed_reduced_vector(coefficient, ambient_coefficient, W):
    """Apply one PETSc basis matrix to a reduced field coefficient."""

    with coefficient.dat.vec_ro as reduced_vec:
        with ambient_coefficient.dat.vec_wo as ambient_vec:
            expected_shape = (ambient_vec.getSize(), reduced_vec.getSize())
            if W.getSize() != expected_shape:
                raise ValueError("Incorrect reduced coefficient size.")
            W.mult(reduced_vec, ambient_vec)


def _mixed_field_count(argument, transformation):
    """Number of field blocks represented by an argument transformation."""

    if isinstance(transformation, _MixedReducedTransformation):
        return transformation.num_fields
    V = argument.function_space()
    return len(V.topological) if is_mixed(V) else 1


def _field_basis(transformation, field):
    """Basis matrix for a field, or None when that field is untransformed."""

    if isinstance(transformation, _MixedReducedTransformation):
        return transformation.W
    if field:
        if transformation is not None:
            raise ValueError("A scalar reduced transformation has one field.")
        return None
    return transformation


def _field_output_dimension(argument, transformation, field):
    W = _field_basis(transformation, field)
    if W is not None:
        return W.getSize()[1]
    V = argument.function_space()
    return V[field].dim() if is_mixed(V) else V.dim()


def _project_matrix_block(ambient_block, W_test, W_trial):
    """Compute W_test.T A W_trial using sparse-preserving PETSc products."""

    first = None
    projected = None
    try:
        if W_trial is not None:
            first = ambient_block.matMult(W_trial)
            if W_test is not None:
                projected = W_test.transposeMatMult(first)
            else:
                projected = first
                first = None
        elif W_test is not None:
            first = ambient_block.transposeMatMult(W_test)
            projected = first.transpose()
        else:
            projected = ambient_block.copy()

        dense = projected.copy()
        try:
            dense.convert("dense")
            if dense.getType() not in ("seqdense", "mpidense"):
                raise TypeError("Projected intermediate blocks must use PETSc DENSE storage.")
            return dense
        except Exception:
            dense.destroy()
            raise
    finally:
        if first is not None:
            first.destroy()
        if projected is not None:
            projected.destroy()


def _write_projected_block(output, block, row_offset, col_offset,
                           row_size, col_size):
    """Copy a projected PETSc block into its field position in a dense matrix."""

    local_rows = block.getDenseArray().copy()
    block_start, block_end = block.getOwnershipRange()
    output_start, output_end = output.getOwnershipRange()
    start = max(output_start, row_offset)
    end = min(output_end, row_offset + row_size)
    if start >= end:
        rows = numpy.empty(0, dtype=PETSc.IntType)
        values = numpy.empty((0, col_size), dtype=ScalarType)
    else:
        local_start = start - row_offset - block_start
        local_end = end - row_offset - block_start
        if local_start < 0 or local_end > local_rows.shape[0]:
            raise ValueError(
                "Projected block row ownership does not match the reduced layout."
            )
        rows = numpy.arange(start, end, dtype=PETSc.IntType)
        values = local_rows[local_start:local_end, :col_size]
    cols = numpy.arange(col_offset, col_offset + col_size, dtype=PETSc.IntType)
    if len(rows):
        output.setValues(rows, cols, values)


def get_form_assembler(form: ufl.form.Form | ufl.ZeroBaseForm | ufl.Interpolate | slate.TensorBase,
                       *args, **kwargs) -> "FormAssembler":
    """Construct the assembler for the rank of ``form``, forwarding the options it takes."""


    has_reduced_arguments = any(
        _is_reduced_space(argument) or _is_mixed_reduced_space(argument)
        for argument in form.arguments()
    )

    has_reduced_coefficients = (
        isinstance(form, ufl.Form)
        and any(
            _is_reduced_space(coefficient) or _is_mixed_reduced_space(coefficient)
            for coefficient in form.coefficients()
            if isinstance(coefficient, firedrake.Function)
        )
    )

    if has_reduced_arguments or has_reduced_coefficients:

        if not isinstance(form, ufl.Form):
            raise NotImplementedError(
                "Only ordinary UFL forms on ReducedFunctionSpace are supported."
            )

        if args:
            raise NotImplementedError(
                "Positional ReducedFunctionSpace assembly options are not supported."
            )

        return ReducedAssembler(form, **kwargs)


    diagonal = kwargs.pop("diagonal", False)
    nargs = len(form.arguments())
    if nargs == 0:
        return ZeroFormAssembler(form, form_compiler_parameters=kwargs.get("form_compiler_parameters"),
                                 pyop3_compiler_parameters=kwargs.get("pyop3_compiler_parameters"))
    elif nargs == 1 or diagonal:
        return OneFormAssembler(form, *args,
                                bcs=kwargs.get("bcs", None),
                                form_compiler_parameters=kwargs.get("form_compiler_parameters"),
                                pyop3_compiler_parameters=kwargs.get("pyop3_compiler_parameters"),
                                needs_zeroing=kwargs.get("needs_zeroing", True),
                                zero_bc_nodes=kwargs.get("zero_bc_nodes", True),
                                access=kwargs.get("access", op3.INC),
                                diagonal=diagonal,
                                weight=kwargs.get("weight", 1.0))
    elif nargs == 2:
        return TwoFormAssembler(form, *args, **kwargs)
    else:
        raise ValueError(f'Expecting a 0-, 1-, or 2-form: got {form}')

# Examines the form and returns the appropriate assembler. This is used to cache the assembler for future calls.
def get_assembler(form, *args, **kwargs):
    """Create an assembler.

    Notes
    -----
    See `assemble` for descriptions of the parameters. ``tensor`` and
    ``current_state`` should not be passed to this function.

    """
    is_base_form_preprocessed = kwargs.pop('is_base_form_preprocessed', False)
    if (isinstance(form, ufl.form.BaseForm) and not is_base_form_preprocessed
            and not BaseFormAssembler.needs_matfree_assembler(form, kwargs.get('mat_type'), kwargs.get('diagonal', False))):
        # Preprocessing can change the root BaseForm before assembler dispatch.
        # Only pre-process `form` once beforehand to avoid pre-processing for each assembly call
        form = BaseFormAssembler.preprocess_base_form(form)
    if isinstance(form, (ufl.Form, ufl.Interpolate)):
        numbers = {argument.number() for argument in form.arguments()}
        if numbers != set(range(len(numbers))):
            raise ValueError(
                f"Arguments in {type(form).__name__} must be numbered contiguously from zero; "
                f"got {sorted(numbers)}."
            )
    if isinstance(form, (ufl.form.Form, ufl.ZeroBaseForm, slate.TensorBase)) and not BaseFormAssembler.base_form_operands(form):
        return get_form_assembler(form, *args, **kwargs)
    elif isinstance(form, ufl.core.expr.Expr) and not isinstance(form, ufl.form.BaseForm):
        # Preprocessing can turn a BaseForm into a pointwise expression.
        return ExprAssembler(form)
    elif isinstance(form, ufl.form.BaseForm):
        return BaseFormAssembler(form, *args, **kwargs)
    else:
        raise ValueError(f'Expecting a BaseForm, slate.TensorBase, or Expr object: got {form}')


class ExprAssembler:
    """Expression assembler.

    Parameters
    ----------
    expr : ufl.core.expr.Expr
        Expression.

    """

    def __init__(self, expr):
        self._expr = expr

    @with_heavy_caches(lambda self, *a, **kw: get_mesh_topologies(self._expr))
    def assemble(self, tensor=None, current_state=None):
        """Assemble the pointwise expression.

        Parameters
        ----------
        tensor : firedrake.function.Function or firedrake.cofunction.Cofunction or matrix.MatrixBase
            Output tensor.
        current_state : None
            Ignored by this class.

        Returns
        -------
        float or firedrake.cofunction.Cofunction or firedrake.function.Function or matrix.MatrixBase
            Result of evaluation: `float` for 0-forms, `firedrake.cofunction.Cofunction` or `firedrake.function.Function` for 1-forms, and `matrix.MatrixBase` for 2-forms.

        """
        from ufl.algorithms.analysis import extract_base_form_operators
        from ufl.checks import is_scalar_constant_expression

        assert tensor is None
        assert current_state is None
        expr = self._expr
        # Get BaseFormOperators (e.g. `Interpolate` or `ExternalOperator`)
        base_form_operators = extract_base_form_operators(expr)

        # -- Linear combination involving 2-form BaseFormOperators -- #
        # Example: a * dNdu1(u1, u2; v1, v*) + b * dNdu2(u1, u2; v2, v*)
        # with u1, u2 Functions, v1, v2, v* BaseArguments, dNdu1, dNdu2 BaseFormOperators, and a, b scalars.
        if len(base_form_operators) and any(len(e.arguments()) > 1 for e in base_form_operators):
            if isinstance(expr, ufl.algebra.Sum):
                a, b = [assemble(e) for e in expr.ufl_operands]
                # Only Expr resulting in a Matrix if assembled are BaseFormOperator
                if not all(isinstance(op, MatrixBase) for op in (a, b)):
                    raise TypeError('Mismatching Sum shapes')
                return assemble(ufl.FormSum((a, 1), (b, 1)), tensor=tensor)
            elif isinstance(expr, ufl.algebra.Product):
                a, b = expr.ufl_operands
                scalar = [e for e in expr.ufl_operands if is_scalar_constant_expression(e)]
                if scalar:
                    base_form = a if a is scalar else b
                    assembled_mat = assemble(base_form)
                    return assemble(ufl.FormSum((assembled_mat, scalar[0])), tensor=tensor)
                a, b = [assemble(e) for e in (a, b)]
                return assemble(ufl.action(a, b), tensor=tensor)
        # -- Linear combination of Functions and 1-form BaseFormOperators -- #
        # Example: a * u1 + b * u2 + c * N(u1; v*) + d * N(u2; v*)
        # with u1, u2 Functions, N a BaseFormOperator, and a, b, c, d scalars or 0-form BaseFormOperators.
        else:
            base_form_operators = extract_base_form_operators(expr)
            # Substitute base form operators with their output before examining the expression
            # which avoids conflict when determining function space, for example:
            # extract_coefficients(Interpolate(u, V2)) with u \in V1 will result in an output function space V1
            # instead of V2.
            if base_form_operators:
                assembled_bfops = {e: firedrake.assemble(e) for e in base_form_operators}
                expr = ufl.replace(expr, assembled_bfops)
            if tensor is None:
                try:
                    coefficients = ufl.algorithms.extract_coefficients(expr)
                    V, = set(c.function_space() for c in coefficients) - {None}
                except ValueError:
                    raise ValueError("Cannot deduce correct target space from pointwise expression")
                tensor = firedrake.Function(V)
            return tensor.assign(expr)


class AbstractFormAssembler(abc.ABC):
    """Abstract assembler class for forms.

    Parameters
    ----------
    form : ufl.form.BaseForm or slate.TensorBase
        ``form`` to assemble.
    bcs : DirichletBC or EquationBCSplit or Sequence
        Boundary conditions.
    form_compiler_parameters : dict
        ``form_compiler_parameters`` to use.

    """
    def __init__(self, form, bcs=None, form_compiler_parameters=None, pyop3_compiler_parameters=None):
        self._form = form
        self._bcs = solving._extract_bcs(bcs)
        if any(isinstance(bc, EquationBC) for bc in self._bcs):
            raise TypeError("EquationBC objects not expected here. "
                            "Preprocess by extracting the appropriate form with bc.extract_form('Jp') or bc.extract_form('J')")
        self._form_compiler_params = form_compiler_parameters or {}
        self._pyop3_compiler_parameters = pyop3_compiler_parameters

    @abc.abstractmethod
    def allocate(self):
        """Allocate memory for the output tensor."""

    @abc.abstractmethod
    def assemble(self, tensor=None, current_state=None):
        """Assemble the form.

        Parameters
        ----------
        tensor : firedrake.cofunction.Cofunction or firedrake.function.Function or matrix.MatrixBase
            Output tensor to contain the result of assembly; if `None`, a tensor of appropriate type is created.
        current_state : firedrake.function.Function or None
            If provided, the boundary condition nodes are set to the boundary condition residual
            computed as ``current_state`` minus the boundary condition value.

        Returns
        -------
        float or firedrake.cofunction.Cofunction or firedrake.function.Function or matrix.MatrixBase
            Result of assembly: `float` for 0-forms, `firedrake.cofunction.Cofunction` or `firedrake.function.Function` for 1-forms, and `matrix.MatrixBase` for 2-forms.

        """

###################################################################################################################################################
###### ADDITION ###################################################################################################################################
###############################################################################################################################################################################################################


class ReducedAssembler(AbstractFormAssembler):
    """Assemble variational forms on basis-defined subspaces.

    Assembly is performed on the ambient finite element
    spaces, followed by the appropriate basis transformations.

    Supports scalar and mixed linear/bilinear forms on basis-defined
    subspaces with rank-zero coefficient ownership. Mixed ambient bilinear
    forms use PETSc NEST storage with AIJ blocks; projected reduced matrices
    use PETSc DENSE storage. A shared basis is applied independently to each
    mixed field and block.
    """

    def __init__(self, form, **kwargs):

        # This executes the constructor belonging to AbstractFormAssembler
        # Consists of existing Firedrake attributes
        super().__init__(
            form, # Original reduced variational form
            bcs=kwargs.get("bcs"),
            form_compiler_parameters=kwargs.get(
                "form_compiler_parameters"
            ),
            pyop3_compiler_parameters=kwargs.get(
                "pyop3_compiler_parameters"
            )
        )

        # Check for unsupported assembly options.
        if self._bcs:
            raise NotImplementedError(
                "Boundary conditions on ReducedFunctionSpace are not supported."
            )

        if kwargs.get("diagonal", False):
            raise NotImplementedError(
                "Diagonal ReducedFunctionSpace assembly is not supported."
            )

        has_mixed_reduced_arguments = any(
            _is_mixed_reduced_space(argument) for argument in form.arguments()
        )
        # Firedrake's nonlinear solver supplies its default "aij" value even
        # when the reduced assembler must choose its own ambient NEST layout.
        allowed_mat_types = (
            (None, "aij", "nest")
            if has_mixed_reduced_arguments
            else (None, "aij")
        )
        if (
            has_mixed_reduced_arguments
            and kwargs.get("sub_mat_type") not in (None, "aij")
        ):
            raise NotImplementedError(
                "Mixed reduced ambient matrix blocks currently require AIJ storage."
            )
        if kwargs.get("mat_type") not in allowed_mat_types:
            raise NotImplementedError(
                "Mixed reduced bilinear assembly uses an ambient NEST matrix "
                "with AIJ blocks and returns a dense reduced matrix."
                if has_mixed_reduced_arguments
                else "Only explicit ReducedFunctionSpace assembly is supported."
            )

        # These options affect numerical assembly, so retain them for the
        # assemble call instead of rejecting them while constructing the assembler.
        self._needs_zeroing = kwargs.get("needs_zeroing", True)
        self._weight = kwargs.get("weight", 1.0)
        self._access = kwargs.get("access", op3.INC)

        # Construct the corresponding ambient form.

        # Lower symbolic arguments.
        (
            ambient_form,
            self._transformations
        ) = _lower_reduced_arguments(form)
        self._has_mixed_reduced_arguments = any(
            isinstance(transformation, _MixedReducedTransformation)
            for transformation in self._transformations
        )

        # Lower numerical coefficient functions.
        (
            self._ambient_form,
            self._coefficient_pairs
        ) = _lower_reduced_coefficients(ambient_form)

        self._rank = len(form.arguments())

        # Construct the ordinary Firedrake assembler.
        ambient_kwargs = {
            "form_compiler_parameters":
                self._form_compiler_params,
            "pyop3_compiler_parameters":
                self._pyop3_compiler_parameters
        }

        if self._rank == 2:
            if self._has_mixed_reduced_arguments:
                ambient_kwargs["mat_type"] = "nest"
                ambient_kwargs["sub_mat_type"] = "aij"
            else:
                ambient_kwargs["mat_type"] = "aij"

        # Constructs the ordinary assembler for the ambient form
        # This is used to perform the ordinary finite element assembly, which is then projected onto the subspace.
        self._ambient_assembler = get_assembler(
            self._ambient_form,
            **ambient_kwargs
        )

        # Lightweight counters expose where offline/online work is spent.
        # They count actual Firedrake/PETSc operations performed by this
        # assembler instance, not symbolic assembler construction.
        self._assembly_stats = {
            "ambient_assembly_calls": 0,
            "coefficient_embedding_calls": 0,
            "vector_projection_calls": 0,
            "matrix_projection_calls": 0,
        }

    @property
    def assembly_stats(self):
        """Return a copy of operation counts for this assembler instance."""
        return dict(self._assembly_stats)

    def reset_assembly_stats(self):
        """Reset operation counts without changing assembler or tensor state."""
        for name in self._assembly_stats:
            self._assembly_stats[name] = 0

    def allocate(self):
        """Allocate storage for the assembled ReducedFunctionSpace tensor."""

        if self._rank == 0:
                    return self._ambient_assembler.allocate()

        shape = tuple(
            argument.function_space().dim()
            for argument in self._form.arguments()
        )

        if self._rank == 1:

            test, = self._form.arguments()

            # Constructs the output using the dual of the original test space
            return firedrake.Cofunction(
                test.function_space().dual()
            )


        elif self._rank == 2:

            # Match the matrix layout to its argument coefficient layouts.
            row_vec = self._form.arguments()[0].function_space().template_vec
            col_vec = self._form.arguments()[1].function_space().template_vec
            petscmat = PETSc.Mat().createDense(
                size=((row_vec.getLocalSize(), shape[0]),
                      (col_vec.getLocalSize(), shape[1])),
                comm=self._form.arguments()[0].function_space().comm,
            )

            petscmat.setUp()
            petscmat.zeroEntries()
            petscmat.assemble()

            # Wrap it in a native Firedrake matrix.
            return Matrix(
                self._form,
                petscmat,
                bcs=self._bcs,
                fc_params=self._form_compiler_params
            )

        else:

            raise NotImplementedError(
                "Unsupported ReducedFunctionSpace form rank."
            )



    def _assemble_mixed_bilinear(self, ambient_tensor, tensor,
                                 test_transformation, trial_transformation):
        """Project an ambient NEST matrix blockwise into one dense reduced matrix."""

        if not isinstance(tensor, Matrix):
            raise TypeError("Expected a Firedrake Matrix.")
        output = tensor.petscmat
        expected_shape = tuple(
            argument.function_space().dim()
            for argument in self._form.arguments()
        )
        if output.getType() not in ("seqdense", "mpidense"):
            raise TypeError("Mixed reduced output matrices must use PETSc DENSE storage.")
        if output.getSize() != expected_shape:
            raise ValueError("Incorrect mixed ReducedFunctionSpace matrix shape.")
        if tensor.arguments() != self._form.arguments():
            raise ValueError("Incorrect mixed ReducedFunctionSpace matrix arguments.")

        ambient = ambient_tensor.petscmat
        row_argument, col_argument = self._form.arguments()
        nrows = _mixed_field_count(row_argument, test_transformation)
        ncols = _mixed_field_count(col_argument, trial_transformation)
        if ambient.getType() != "nest":
            raise TypeError(
                "Mixed reduced ambient bilinear assembly requires PETSc NEST storage."
            )

        output.zeroEntries()
        row_offsets = [0]
        col_offsets = [0]
        row_sizes = [
            _field_output_dimension(row_argument, test_transformation, i)
            for i in range(nrows)
        ]
        col_sizes = [
            _field_output_dimension(col_argument, trial_transformation, j)
            for j in range(ncols)
        ]
        for size in row_sizes:
            row_offsets.append(row_offsets[-1] + size)
        for size in col_sizes:
            col_offsets.append(col_offsets[-1] + size)
        if (row_offsets[-1], col_offsets[-1]) != expected_shape:
            raise ValueError("Reduced field dimensions do not match the mixed matrix layout.")

        for i in range(nrows):
            for j in range(ncols):
                block = ambient.getNestSubMatrix(i, j)
                if block is None:
                    raise ValueError(f"Missing ambient NEST matrix block ({i}, {j}).")
                if block.getType() not in ("seqaij", "mpiaij"):
                    raise TypeError(
                        f"Ambient matrix block ({i}, {j}) must use PETSc AIJ storage."
                    )
                W_test = _field_basis(test_transformation, i)
                W_trial = _field_basis(trial_transformation, j)
                if W_test is not None or W_trial is not None:
                    self._assembly_stats["matrix_projection_calls"] += 1
                projected = _project_matrix_block(block, W_test, W_trial)
                try:
                    _write_projected_block(
                        output,
                        projected,
                        row_offsets[i],
                        col_offsets[j],
                        row_sizes[i],
                        col_sizes[j],
                    )
                finally:
                    projected.destroy()
        output.assemble()


    def assemble(self, tensor=None, current_state=None, *,
                 needs_zeroing: bool | None = None,
                 weight: float | None = None,
                 access: op3.constants.Intent | None = None):
        """Assemble and transform the ambient tensor."""
        # The nonlinear solver updates the solution Function before invoking this assembler.
        #
        # current_state is accepted for compatibility with the nonlinear solver.
        # Boundary conditions are not currently supported.

        needs_zeroing = (
            self._needs_zeroing if needs_zeroing is None else needs_zeroing
        )
        weight = self._weight if weight is None else weight
        access = self._access if access is None else access

        if not needs_zeroing:
            raise NotImplementedError(
                "Accumulating ReducedFunctionSpace assembly is not supported."
            )

        if weight != 1.0:
            raise NotImplementedError(
                "Weighted ReducedFunctionSpace assembly is not supported."
            )

        if access != op3.INC:
            raise NotImplementedError(
                "Non-default ReducedFunctionSpace assembly access is not supported."
            )

        # Update the physical representations of all
        # ReducedFunctionSpace coefficient functions.
        self._assembly_stats["coefficient_embedding_calls"] += (
            _update_reduced_coefficients(self._coefficient_pairs)
        )

        # Scalar functionals require no output transformation.
        if self._rank == 0:
            result = self._ambient_assembler.assemble(tensor=tensor)
            self._assembly_stats["ambient_assembly_calls"] += 1
            return result

        # Allocate the output tensor if necessary.
        if tensor is None:
            tensor = self.allocate()

        # Assemble the ambient linear or bilinear form.
        ambient_tensor = self._ambient_assembler.assemble()
        self._assembly_stats["ambient_assembly_calls"] += 1

        # Linear form assembly
        if self._rank == 1:

            W_test, = self._transformations

            # Check the output tensor.
            if not isinstance(tensor, firedrake.Cofunction):
                raise TypeError("Expected a Firedrake Cofunction.")

            test, = self._form.arguments()
            expected_space = test.function_space().dual()
            if tensor.function_space() != expected_space:
                raise ValueError(
                    "Incorrect ReducedFunctionSpace cofunction space."
                )

            if isinstance(W_test, _MixedReducedTransformation):
                ambient_fields = ambient_tensor.subfunctions
                reduced_fields = tensor.subfunctions
                if (
                    len(ambient_fields) != W_test.num_fields
                    or len(reduced_fields) != W_test.num_fields
                ):
                    raise ValueError("Incorrect mixed reduced residual field count.")
                for ambient_field, reduced_field in zip(
                    ambient_fields, reduced_fields, strict=True
                ):
                    self._assembly_stats["vector_projection_calls"] += 1
                    _restrict_reduced_vector(
                        ambient_field, reduced_field, W_test.W
                    )
                return tensor

            # Restrict the ambient residual using the transpose basis action.
            with ambient_tensor.dat.vec_ro as ambient_vec:
                with tensor.dat.vec_wo as reduced_vec:
                    expected_size = (
                        W_test.getSize()[1] if W_test is not None
                        else ambient_vec.getSize()
                    )
                    if reduced_vec.getSize() != expected_size:
                        raise ValueError(
                            "Incorrect ReducedFunctionSpace vector size."
                        )
                    if W_test is not None:
                        self._assembly_stats["vector_projection_calls"] += 1
                        W_test.multTranspose(ambient_vec, reduced_vec)
                    else:
                        ambient_vec.copy(result=reduced_vec)


        #Bilinear form assembly

        elif self._rank == 2:

            W_test, W_trial = self._transformations

            if self._has_mixed_reduced_arguments:
                self._assemble_mixed_bilinear(
                    ambient_tensor, tensor, W_test, W_trial
                )
                return tensor

            # Check the output tensor before constructing the projected matrix.
            if not isinstance(tensor, Matrix):
                raise TypeError("Expected a Firedrake Matrix.")

            petscmat = tensor.petscmat
            expected_shape = tuple(
                argument.function_space().dim()
                for argument in self._form.arguments()
            )
            if petscmat.getSize() != expected_shape:
                raise ValueError(
                    "Incorrect ReducedFunctionSpace matrix shape."
                )
            if tensor.arguments() != self._form.arguments():
                raise ValueError(
                    "Incorrect ReducedFunctionSpace matrix argument spaces."
                )

            ambient_mat = ambient_tensor.petscmat
            if W_test is not None or W_trial is not None:
                self._assembly_stats["matrix_projection_calls"] += 1
            first_product = None
            projected = None
            try:
                if W_trial is not None:
                    # Apply the trial basis first. This keeps the ambient
                    # operator sparse for the PETSc MatMult operation.
                    first_product = ambient_mat.matMult(W_trial)
                    if W_test is not None:
                        projected = W_test.transposeMatMult(first_product)
                    else:
                        projected = first_product
                        first_product = None
                elif W_test is not None:
                    # Compute (A^T W_test)^T = W_test^T A. This ordering also
                    # avoids a dense-by-sparse MatTransposeMatMult.
                    first_product = ambient_mat.transposeMatMult(W_test)
                    projected = first_product.transpose()
                else:
                    projected = ambient_mat.copy()

                # Reduced output tensors are currently dense Firedrake matrices.
                # PETSc performs the transformations; copy the final entries
                # into the tensor allocated by the Firedrake assembler.
                dense = projected.copy()
                try:
                    dense.convert("dense")
                    result = dense.getDenseArray().copy()
                finally:
                    dense.destroy()

                row_start, row_end = petscmat.getOwnershipRange()
                rows = numpy.arange(row_start, row_end, dtype=PETSc.IntType)
                cols = numpy.arange(result.shape[1], dtype=PETSc.IntType)
                if result.shape != (row_end - row_start, len(cols)):
                    raise ValueError(
                        "Projected matrix values do not match the output layout."
                    )
                petscmat.setValues(rows, cols, result)
                petscmat.assemble()
            finally:
                if projected is not None:
                    projected.destroy()
                if first_product is not None:
                    first_product.destroy()

        else:

            raise NotImplementedError(
                "Unsupported ReducedFunctionSpace form rank."
            )

        return tensor




def _can_fuse_operator(operator: ufl.core.base_form_operator.BaseFormOperator,
                       covering_domains: set) -> bool:
    """Can TSFC assemble ``operator`` in the kernel of the expression that holds it?

    ``covering_domains`` are the domains that the enclosing integral's measure covers,
    or the domains that the enclosing interpolation targets.
    """
    if not isinstance(operator, ufl.Interpolate):
        return False
    # A fused interpolation must have a terminal dual argument. Otherwise,
    # that argument needs to be assembled before the enclosing expression.
    dual_arg, expression = operator.argument_slots()
    if not isinstance(dual_arg, (ufl.Coargument, ufl.Cofunction)):
        return False
    if not all(any(domain is covering_domain
                   or (isinstance(domain, MeshGeometry) and isinstance(covering_domain, MeshGeometry)
                       and domain.submesh_ancestors[-1] is covering_domain.submesh_ancestors[-1]
                       and domain.topological_dimension == covering_domain.topological_dimension)
                   for covering_domain in covering_domains)
               for domain in extract_domains(operator)):
        return False
    # The enclosing expression iterates over its own cells. It can therefore
    # absorb only an interpolation that maps cells to cells and reaches every
    # target cell; every other interpolation keeps its own interpolator.
    interpolator = get_interpolator(operator)
    # An interpolation that misses some target cells is not fused with a kernel
    # that iterates over the target cells, even if the kernel only visits cells
    # that the interpolation reaches.
    if not isinstance(interpolator, SameMeshInterpolator) or not interpolator.covers_target:
        return False
    # Nested interpolations can be fused only when all of them meet the same
    # conditions.
    for op in ufl.algorithms.extract_base_form_operators(expression):
        if not _can_fuse_operator(op, covering_domains):
            return False
    return True


class BaseFormAssembler(AbstractFormAssembler):
    """Base form assembler.

    Parameters
    ----------
    form : ufl.form.BaseForm
        `ufl.form.BaseForm` to assemble.

    Notes
    -----
    See `AbstractFormAssembler` and `assemble` for descriptions of the other parameters.

    """

    def __init__(self,
                 form,
                 bcs=None,
                 form_compiler_parameters=None,
                 pyop3_compiler_parameters=None,
                 mat_type=None,
                 sub_mat_type=None,
                 options_prefix=None,
                 appctx=None,
                 zero_bc_nodes=True,
                 diagonal=False,
                 weight=1.0,
                 allocation_integral_types=None):
        super().__init__(form, bcs=bcs, form_compiler_parameters=form_compiler_parameters, pyop3_compiler_parameters=pyop3_compiler_parameters)
        self._mat_type = mat_type
        self._sub_mat_type = sub_mat_type
        self._options_prefix = options_prefix
        self._appctx = appctx
        self._zero_bc_nodes = zero_bc_nodes
        self._diagonal = diagonal
        self._weight = weight
        self._allocation_integral_types = allocation_integral_types

    @staticmethod
    def needs_matfree_assembler(form, mat_type, diagonal=False):
        """Return whether ``form`` needs a matrix-free assembler."""
        return (mat_type == "matfree" and not diagonal
                and len(form.arguments()) == 2
                and not isinstance(form, (MatrixBase, ufl.core.base_form_operator.BaseFormOperator)))

    @cached_property
    def _matrix_free_assembler(self):
        return MatrixFreeAssembler(self._form, bcs=self._bcs,
                                   form_compiler_parameters=self._form_compiler_params,
                                   options_prefix=self._options_prefix,
                                   appctx=self._appctx)

    def allocate(self):
        rank = len(self._form.arguments())
        if rank == 2 and not self._diagonal:
            if isinstance(self._form, MatrixBase):
                return self._form
            elif self._mat_type == "matfree":
                return self._matrix_free_assembler.allocate()
            else:
                test, trial = self._form.arguments()
                sparsity = ExplicitMatrixAssembler._make_sparsity(test, trial, self._mat_spec, self.maps_and_regions)
                mat = op3.Mat.from_sparsity(sparsity)
                return Matrix(self._form, mat, bcs=self._bcs, options_prefix=self._options_prefix, fc_params=self._form_compiler_params)
        else:
            raise NotImplementedError("Only implemented for rank = 2 and diagonal = False")

    @property
    def _mat_spec(self):
        return make_mat_spec(self._mat_type, self._sub_mat_type, self._form.arguments())

    @cached_property
    def maps_and_regions(self):
        # The sparsity could be made tighter by inspecting the form DAG.
        test, trial = self._form.arguments()
        return ExplicitMatrixAssembler._make_maps_and_regions_default(test, trial, self.allocation_integral_types)

    @cached_property
    def allocation_integral_types(self):
        if self._allocation_integral_types is None:
            # Use the most conservative integration types.
            test, _ = self._form.arguments()
            if test.function_space().mesh().extruded:
                return ("interior_facet_vert", "interior_facet_horiz")
            else:
                return ("interior_facet", )
        else:
            return self._allocation_integral_types

    @staticmethod
    def _as_pyop2_type(tensor, indices=None):
        if isinstance(tensor, (firedrake.Cofunction, firedrake.Function)):
            return OneFormAssembler._as_pyop3_type(tensor, indices=indices)
        elif isinstance(tensor, ufl.Matrix):
            return ExplicitMatrixAssembler._as_pyop3_type(tensor, indices=indices)
        else:
            assert indices is None
            return tensor

    @staticmethod
    def contract(a, lhs, rhs, tensor=None, bcs=(), options_prefix=None):
        """Contract the last argument of ``lhs`` with the first argument of ``rhs``.

        Parameters
        ----------
        a : ufl.BaseForm or tuple[BaseArgument, BaseArgument]
            Underlying form or its arguments, used to construct a new output matrix.
        lhs, rhs : firedrake.Function or firedrake.Cofunction or MatrixBase
            Assembled left and right operands.
        tensor : firedrake.Function or firedrake.Cofunction or MatrixBase or None
            Existing tensor in which to store the result. If None, allocate a
            new tensor. This parameter is ignored for scalar results.
        bcs : Sequence[DirichletBC or EquationBC or EquationBCSplit]
            Boundary conditions associated with a newly allocated output matrix.
        options_prefix : str or None
            PETSc options prefix for a newly allocated output matrix.

        Returns
        -------
        float or complex or firedrake.Function or firedrake.Cofunction or MatrixBase
            Result of the contraction.
        """
        if isinstance(lhs, MatrixBase):
            if isinstance(rhs, (firedrake.Cofunction, firedrake.Function)):
                petsc_mat = lhs.petscmat
                (row, col) = lhs.arguments()
                # The matrix-vector product lives in the dual of the test space.
                res = tensor if tensor else firedrake.Function(row.function_space().dual())
                with rhs.dat.vec_ro as v_vec, res.dat.vec_wo as res_vec:
                    petsc_mat.mult(v_vec, res_vec)
                return res
            elif isinstance(rhs, MatrixBase):
                result = tensor.petscmat if tensor else PETSc.Mat()
                lhs.petscmat.matMult(rhs.petscmat, result=result)
                if tensor is None:
                    tensor = Matrix(a, result, bcs=bcs, options_prefix=options_prefix)
                return tensor
            else:
                raise TypeError("Incompatible RHS for contraction.")
        elif isinstance(lhs, (firedrake.Cofunction, firedrake.Function)):
            if isinstance(rhs, (firedrake.Cofunction, firedrake.Function)):
                # Return scalar value
                with lhs.dat.vec_ro as x, rhs.dat.vec_ro as y:
                    res = x.dot(y)
                return res
            elif isinstance(rhs, MatrixBase):
                # Compute action(Cofunc, Mat) => Mat^* @ Cofunc
                petsc_mat = rhs.petscmat
                (_, col) = rhs.arguments()
                res = tensor if tensor else firedrake.Function(col.function_space().dual())
                with lhs.dat.vec_ro as v_vec, res.dat.vec as res_vec:
                    petsc_mat.multHermitian(v_vec, res_vec)
                return res
            else:
                raise TypeError("Incompatible RHS for contraction.")
        else:
            raise TypeError("Incompatible LHS for contraction.")

    @with_heavy_caches(lambda self, *a, **kw: get_mesh_topologies(self._form))
    def assemble(self, tensor=None, current_state=None):
        """Assemble the form.

        Parameters
        ----------
        tensor : firedrake.cofunction.Cofunction or firedrake.function.Function or matrix.MatrixBase
            Output tensor to contain the result of assembly.
        current_state : firedrake.function.Function or None
            If provided, the boundary condition nodes are set to the boundary condition residual
            computed as ``current_state`` minus the boundary condition value.

        Returns
        -------
        float or firedrake.cofunction.Cofunction or firedrake.function.Function or matrix.MatrixBase
            Result of assembly: `float` for 0-forms, `firedrake.cofunction.Cofunction` or `firedrake.function.Function` for 1-forms, and `matrix.MatrixBase` for 2-forms.

        Notes
        -----
        This function assembles a `ufl.form.BaseForm` object by traversing the corresponding DAG
        in a post-order fashion and evaluating the nodes on the fly.

        """
        if self.needs_matfree_assembler(self._form, self._mat_type, self._diagonal):
            # Keep the full 2-form tree intact so one implicit matrix can assemble its action.
            return self._matrix_free_assembler.assemble(tensor=tensor)

        # DAG assembly: traverse the DAG in a post-order fashion and evaluate the node on the fly.
        result = self._assemble_base_form(self._form, tensor)

        # Deal with 1-form bcs outside the visitor
        rank = len(self._form.arguments())
        if rank == 1:
            for bc in self._bcs:
                OneFormAssembler._apply_bc(self, result, bc, u=current_state)
        return result

    def _assemble_base_form(self, expr, tensor=None):
        """Assemble a BaseForm tree in post-order."""
        def visitor(e, *operands):
            t = tensor if e is expr else None
            # Deal with 2-form bcs inside the visitor
            bcs = self._bcs if isinstance(e, ufl.BaseForm) and len(e.arguments()) == 2 else ()
            return self.base_form_assembly_visitor(e, t, bcs, *operands)

        return BaseFormAssembler.base_form_postorder_traversal(expr, visitor, {})

    def base_form_assembly_visitor(self, expr, tensor, bcs, *args):
        r"""Assemble a :class:`~ufl.classes.BaseForm` object given its assembled operands.

            This functions contains the assembly handlers corresponding to the different nodes that
            can arise in a `~ufl.classes.BaseForm` object. It is called by :func:`assemble_base_form`
            in a post-order fashion.
        """
        if isinstance(expr, (ufl.form.Form, ufl.ZeroBaseForm, slate.TensorBase)):
            # Only the output matrix uses the requested allocation integral types.
            # An inner matrix may live on a mesh without them (e.g. a vertex-only mesh).
            allocation_integral_types = self._allocation_integral_types if expr is self._form else None
            if args:
                # Retrieve the Form's children
                base_form_operators = BaseFormAssembler.base_form_operands(expr)
                # Substitute the base form operators by their output
                expr = ufl.replace(expr, dict(zip(base_form_operators, args)))
            form = expr
            is_matrix = len(form.arguments()) == 2 and not self._diagonal
            assembler = get_form_assembler(
                form,
                bcs=bcs if is_matrix else (),
                form_compiler_parameters=self._form_compiler_params,
                pyop3_compiler_parameters=self._pyop3_compiler_parameters,
                mat_type=self._mat_type,
                sub_mat_type=self._sub_mat_type,
                options_prefix=self._options_prefix,
                appctx=self._appctx,
                diagonal=self._diagonal,
                weight=self._weight,
                allocation_integral_types=allocation_integral_types,
            )
            return assembler.assemble(tensor=tensor)
        elif isinstance(expr, ufl.Adjoint):
            if len(args) != 1:
                raise TypeError("Not enough operands for Adjoint")
            mat, = args
            if isinstance(mat, (firedrake.Cofunction, firedrake.Function)):
                # The operand is the row Action(x, A), which contract assembles as the column A^H x.
                return tensor.assign(mat) if tensor else mat
            # Out-of-place Hermitian transpose
            result = mat.petscmat.hermitianTranspose(out=PETSc.Mat())
            if tensor is None:
                tensor = Matrix(expr, result, bcs=bcs,
                                options_prefix=self._options_prefix, fc_params=self._form_compiler_params)
            else:
                result.copy(tensor.petscmat)
            return tensor
        elif isinstance(expr, ufl.Action):
            if len(args) != 2:
                raise TypeError("Not enough operands for Action")
            lhs, rhs = args
            return self.contract(expr, lhs, rhs, tensor=tensor, bcs=bcs, options_prefix=self._options_prefix)
        elif isinstance(expr, ufl.FormSum):
            if len(args) != len(expr.weights()):
                raise TypeError("Mismatching weights and operands in FormSum")
            if len(args) == 0:
                raise TypeError("Empty FormSum")
            # Assemble weights
            weights = []
            for w in expr.weights():
                if isinstance(w, ufl.constantvalue.Zero):
                    w = 0.0
                elif isinstance(w, ufl.constantvalue.ScalarValue):
                    w = w.value()
                elif isinstance(w, (firedrake.Constant, firedrake.Function)):
                    w = w.dat.data_ro

                if isinstance(w, numpy.ndarray):
                    # Assert singleton ndarray
                    w = w.item()
                if not isinstance(w, numbers.Complex):
                    raise ValueError("Expecting a scalar weight expression")
                weights.append(w)

            # Scalar FormSum
            if all(isinstance(op, numbers.Complex) for op in args):
                result = numpy.dot(weights, args)
                return tensor.assign(result) if tensor else result.item()

            vector_types = (firedrake.Function, firedrake.Cofunction)
            vector_sum = all(isinstance(op, vector_types) for op in args)
            if vector_sum:
                V = args[0].function_space()
                if any(op.function_space() != V for op in args[1:]):
                    raise ValueError("Vector FormSum operands must have the same function space.")
                if tensor is not None and (not isinstance(tensor, vector_types) or tensor.function_space() != V):
                    raise ValueError("Vector FormSum output must have the same function space as its operands.")

            # Accumulate coefficients in a dictionary for each unique Dat/Mat
            terms = defaultdict(PETSc.ScalarType)
            for arg, weight in zip(args, weights):
                t = self._as_pyop2_type(arg)
                terms[t] += weight

            # Zero the output tensor, or rescale it if it appears in the sum
            tensor_scale = terms.pop(self._as_pyop2_type(tensor), 0)
            if tensor is None or tensor_scale == 1:
                pass
            elif tensor_scale == 0:
                tensor.zero()
            elif isinstance(tensor, (firedrake.Cofunction, firedrake.Function)):
                with tensor.dat.vec as v:
                    v.scale(tensor_scale)
            elif isinstance(tensor, ufl.Matrix):
                tensor.petscmat.scale(tensor_scale)
            else:
                raise ValueError("Expecting tensor to be None, Function, Cofunction, or Matrix")

            # Compute the linear combination
            if vector_sum:
                # Vector FormSum
                result = tensor if tensor else firedrake.Function(V)
                weights = terms.values()
                dats = terms.keys()
                result.dat.maxpy(weights, dats)
                return result
            elif all(isinstance(op, ufl.Matrix) for op in args):
                # Matrix FormSum
                result = tensor.petscmat if tensor else PETSc.Mat()
                for (op, w) in terms.items():
                    if result:
                        # If result is not void, then accumulate on it
                        result.axpy(w, op.handle)
                    else:
                        # If result is void, then allocate it with first term
                        op.handle.copy(result=result)
                        result.scale(w)
                if tensor is None:
                    tensor = Matrix(expr.arguments(), result, bcs=bcs,
                                    options_prefix=self._options_prefix, fc_params=self._form_compiler_params)
                return tensor
            else:
                raise TypeError("Mismatching FormSum shapes")
        elif isinstance(expr, ufl.ExternalOperator):
            opts = {'form_compiler_parameters': self._form_compiler_params,
                    'pyop3_compiler_parameters': self._pyop3_compiler_parameters,
                    'mat_type': self._mat_type, 'sub_mat_type': self._sub_mat_type,
                    'appctx': self._appctx, 'options_prefix': self._options_prefix,
                    'diagonal': self._diagonal}
            dual = None
            # External operators might not have any children that needs to be assembled
            # -> e.g. N(u; v0, w) with v0 a ufl.Argument and w a ufl.Coefficient
            if args:
                # Replace base forms in the operands and argument slots of the external operator by their result
                v, *assembled_children = args
                if assembled_children:
                    _, *children = BaseFormAssembler.base_form_operands(expr)
                    # Replace assembled children by their results
                    expr = ufl.replace(expr, dict(zip(children, assembled_children)))
                if expr.assembly_method() is None and isinstance(v, firedrake.Cofunction):
                    # Without an assembly method for its assembled dual slot, assemble the
                    # operator with a coargument numbered last, and contract it with the dual slot.
                    number = max((a.number() for a in expr.arguments()), default=-1) + 1
                    dual, v = v, firedrake.Coargument(v.function_space(), number)
                # Always reconstruct the dual argument (0-slot argument) since it is a BaseForm
                # It is also convenient when we have a Form in that slot since Forms don't play well with `ufl.replace`
                expr = expr._ufl_expr_reconstruct_(*expr.ufl_operands, argument_slots=(v,) + expr.argument_slots()[1:])
            # Call the external operator assembly
            result = expr.assemble(assembly_opts=opts)
            if dual is not None:
                return self.contract(expr, result, dual, tensor=tensor)
            return tensor.assign(result) if tensor else result
        elif isinstance(expr, ufl.Interpolate):
            # Replace assembled children
            _, operand = expr.argument_slots()
            v, *assembled_operand = args
            if assembled_operand:
                # Occur in situations such as Interpolate composition
                operand = assembled_operand[0]

            if (v, operand) != expr.argument_slots():
                expr = expr._ufl_expr_reconstruct_(operand, v=v)

            rank = len(expr.arguments())
            if rank > 2:
                raise ValueError("Cannot assemble an Interpolate with more than two arguments")
            interpolator = get_interpolator(expr)
            return interpolator.assemble(
                tensor=tensor, bcs=bcs, mat_type=self._mat_type, sub_mat_type=self._sub_mat_type,
                pyop3_compiler_parameters=self._pyop3_compiler_parameters,
            )
        elif tensor and isinstance(expr, (firedrake.Function, firedrake.Cofunction, firedrake.MatrixBase)):
            return tensor.assign(expr)
        elif isinstance(expr, (ufl.Coefficient, ufl.Cofunction, ufl.Matrix, ufl.Argument, ufl.Coargument)):
            return expr
        else:
            raise TypeError(f"Unrecognised BaseForm instance: {expr}")

    @staticmethod
    def base_form_postorder_traversal(expr, visitor, visited=None):
        if visited is None:
            visited = {}
        if expr in visited:
            return visited[expr]

        stack = [expr]
        while stack:
            e = stack.pop()
            unvisited_children = []
            operands = BaseFormAssembler.base_form_operands(e)
            for arg in operands:
                if arg not in visited:
                    unvisited_children.append(arg)

            if unvisited_children:
                stack.append(e)
                stack.extend(unvisited_children)
            else:
                visited[e] = visitor(e, *(visited[arg] for arg in operands))

        return visited[expr]

    @staticmethod
    def base_form_operands(expr):
        if isinstance(expr, (ufl.FormSum, ufl.Adjoint, ufl.Action)):
            return expr.ufl_operands
        if isinstance(expr, slate.TensorBase):
            # A zero tensor wraps no integrals for TSFC to compile.
            operands = [BaseFormAssembler.base_form_operands(child)
                        for child in expr.operands or (expr.form,)
                        if not isinstance(child, ufl.ZeroBaseForm)]
            return list(dict.fromkeys(itertools.chain.from_iterable(operands)))
        if isinstance(expr, ufl.Form):
            # Filter the base-form operands because a fusible interpolation is
            # compiled with the enclosing integral instead of as a child.
            children = set()
            for integral in expr.integrals():
                domains = {integral.ufl_domain(), *integral.extra_domain_integral_type_map()}
                children.update(op for op in ufl.algorithms.extract_base_form_operators(integral.integrand())
                                if not _can_fuse_operator(op, domains))
            # Use reversed to treat base form operators
            # in the order in which they have been made.
            return [op for op in reversed(expr.base_form_operators()) if op in children]
        if isinstance(expr, ufl.core.base_form_operator.BaseFormOperator):
            # Filter the base-form operands because a fusible interpolation is
            # compiled with the enclosing operator instead of as a child.
            domains = set(extract_domains(expr.argument_slots()[0])) if isinstance(expr, ufl.Interpolate) else set()
            # Preserve the order in which the operands were created.
            children = dict.fromkeys(e for e in (expr.argument_slots() + expr.ufl_operands)
                                     if isinstance(e, ufl.form.BaseForm) and not _can_fuse_operator(e, domains))
            return list(children)
        return []

    @staticmethod
    def preprocess_base_form(expr):
        """Restructure an expression before BaseForm assembly.

        Parameters
        ----------
        expr : ufl.BaseForm or slate.TensorBase
            Expression to preprocess.

        Returns
        -------
        ufl.BaseForm or ufl.core.expr.Expr or slate.TensorBase
            Expression that can be dispatched to an assembler.
        """
        original_expr = expr
        if not isinstance(expr, slate.TensorBase):
            # Keep the operators of rank 2 in a Form whose operators can all be fused into its kernel.
            max_composed_rank = 1 if BaseFormAssembler.base_form_operands(expr) else 2
            expr = restructure_base_form(expr, max_composed_rank=max_composed_rank)
        # Preprocessing the form makes a new object -> current form caching mechanism
        # will populate `expr`'s cache which is now different than `original_expr`'s cache so we need
        # to transmit the cache. Both objects must support the assembler cache.
        if isinstance(original_expr, (ufl.form.Form, ufl.Interpolate)) and isinstance(expr, (ufl.form.Form, ufl.Interpolate)):
            expr._cache = original_expr._cache
        return expr


class FormAssembler(AbstractFormAssembler):
    """Form assembler.

    Parameters
    ----------
    form : ufl.Form or slate.TensorBase
        Variational form to be assembled.
    bcs : Sequence
        Iterable of boundary conditions to apply.
    form_compiler_parameters : dict
        Optional parameters to pass to the TSFC and/or Slate compilers.

    """

    _cache_assemblers = False
    """Whether assemblers of this class are stored on the form and reused."""

    def __new__(cls, *args, **kwargs):
        form = args[0]
        if not isinstance(form, (ufl.Form, ufl.ZeroBaseForm, ufl.Interpolate, slate.TensorBase)):
            raise TypeError(f"The first positional argument must be of ufl.Form, ufl.ZeroBaseForm, ufl.Interpolate, or slate.TensorBase: got {type(form)} ({form})")
        # It is expensive to construct new assemblers because extracting the data
        # from the form is slow. Since all of the data structures in the assembler
        # are persistent apart from the output tensor, we stash the assembler on the
        # form and swap out the tensor if needed.
        # The cache key only needs to contain the boundary conditions, diagonal and
        # form compiler parameters since all other assemble kwargs are only used for
        # creating the tensor which is handled above and has no bearing on the assembler.
        # Note: This technically creates a memory leak since bcs are 'heavy' and so
        # repeated assembly of the same form but with different boundary conditions
        # will lead to old bcs getting stored along with old tensors.
        # FIXME This only works for 1-forms at the moment
        if cls._cache_assemblers:
            key = cls._cache_key(*args, **kwargs)
            try:
                return form._cache[_FORM_CACHE_KEY][key]
            except KeyError:
                pass
        self = super().__new__(cls)
        self._initialised = False
        self.__init__(*args, **kwargs)
        if cls._cache_assemblers:
            if _FORM_CACHE_KEY not in form._cache:
                form._cache[_FORM_CACHE_KEY] = {}
            form._cache[_FORM_CACHE_KEY][key] = self
        return self

    @classmethod
    def _cache_key(cls, *args, **kwargs):
        """Return the key that stores this assembler on the form.

        Subclasses that set ``_cache_assemblers`` must override this method.
        """
        raise NotImplementedError(f"{cls.__name__} does not cache assemblers")

    @staticmethod
    def _skip_if_initialised(init):
        @functools.wraps(init)
        def wrapper(self, *args, **kwargs):
            if not self._initialised:
                init(self, *args, **kwargs)
                self._initialised = True
        return wrapper

    def __init__(self, form, bcs=None, form_compiler_parameters=None, pyop3_compiler_parameters=None):
        super().__init__(form, bcs=bcs, form_compiler_parameters=form_compiler_parameters, pyop3_compiler_parameters=pyop3_compiler_parameters)
        if any(c.dat.dtype != ScalarType for c in form.coefficients()):
            raise ValueError("Cannot assemble a form containing coefficients where the "
                             "dtype is not the PETSc scalar type.")


class ParloopFormAssembler(FormAssembler):
    """FormAssembler that uses Parloops.

    Parameters
    ----------
    form : ufl.Form or slate.TensorBase
        Variational form to be assembled.
    bcs : Sequence
        Iterable of boundary conditions to apply.
    form_compiler_parameters : dict
        Optional parameters to pass to the TSFC and/or Slate compilers.
    needs_zeroing : bool
        Whether a caller-provided ``tensor`` should be zeroed before
        assembly. Newly allocated tensors are initialized by ``allocate``.
    access : pyop3.constants.Intent
        Access descriptor for combining updates to the output tensor.

    """
    # NOTE: I think it would be nice to pass the tensor in here as we need it for codegen. But
    # that is difficult to achieve.
    def __init__(self, form, bcs=None, form_compiler_parameters=None, needs_zeroing=True, pyop3_compiler_parameters=None,
                 access=op3.INC):
        super().__init__(form, bcs=bcs, form_compiler_parameters=form_compiler_parameters)
        self._needs_zeroing = needs_zeroing
        self._pyop3_compiler_parameters = pyop3_compiler_parameters or {}
        self._access = access
        self._parloops = {}

    @with_heavy_caches(lambda self, *a, **kw: get_mesh_topologies(self._form))
    def assemble(self, tensor=None, current_state=None):
        """Assemble the form.

        Parameters
        ----------
        tensor : firedrake.cofunction.Cofunction or matrix.MatrixBase
            Output tensor to contain the result of assembly; if `None`, a tensor of appropriate type is created.
        current_state : firedrake.function.Function or None
            If provided, the boundary condition nodes are set to the boundary condition residual
            computed as ``current_state`` minus the boundary condition value.

        Returns
        -------
        float or firedrake.cofunction.Cofunction or firedrake.function.Function or matrix.MatrixBase
            Result of assembly: `float` for 0-forms, `firedrake.cofunction.Cofunction` or `firedrake.function.Function` for 1-forms, and `matrix.MatrixBase` for 2-forms.

        """
        if annotate_tape():
            raise NotImplementedError(
                "Taping with explicit FormAssembler objects is not supported yet. "
                "Use assemble instead."
            )

        pyop3_compiler_parameters = {"optimize": True}
        pyop3_compiler_parameters.update(self._pyop3_compiler_parameters)

        if tensor is None:
            # The allocator owns initialization of a new tensor. Zeroing is
            # only relevant when the caller supplies an existing tensor.
            tensor = self.allocate()
        else:
            self._check_tensor(tensor)
            if self._needs_zeroing:
                # This is a big ol' hack to get subfunctions working
                op3_tensor = self._as_pyop3_type(tensor)
                # Use >= instead of == so we also work for Real
                if all(t.local_size >= t.unindexed.local_size for t in op3_tensor.axis_trees):
                    # this doesn't work for subfunctions
                    op3_tensor.buffer.zero()
                else:
                    # FIXME: this doesn't work for matrices (yet)
                    op3_tensor.zero(eager=True, eager_strategy="array")

        for (local_kernel, _), parloop_info in zip(self.local_kernels, self.parloops(tensor)):
            parloop, lgmaps, setup_callables, tensor_name = parloop_info
            for setup in setup_callables:
                setup(tensor)

            subtensor = self._as_pyop3_type(tensor, local_kernel.indices)
            with modified_lgmaps(subtensor, lgmaps):
                arg_replace_map = {tensor_name: subtensor}
                parloop(**arg_replace_map, compiler_parameters=pyop3_compiler_parameters)

        for bc in self._bcs:
            self._apply_bc(tensor, bc, u=current_state)

        return self.result(tensor)

    @abc.abstractmethod
    def _apply_bc(self, tensor, bc, u=None):
        """Apply boundary condition."""

    @abc.abstractmethod
    def _check_tensor(self, tensor):
        """Check input tensor."""

    @staticmethod
    @abc.abstractmethod
    def _as_pyop3_type(tensor, indices=None):
        """Cast a Firedrake tensor to a PyOP3 data structure, optionally indexing it.

        Parameters
        ----------
        tensor : firedrake.Function or firedrake.Cofunction or firedrake.matrix.MatrixBase
            The Firedrake tensor to convert.
        indices : tuple of int or None, optional
            Component indices with which to select a sub-tensor.

        Returns
        -------
        pyop3.Scalar or pyop3.Dat or pyop3.Mat
            The PyOP3 object that represents ``tensor``.
        """

    def parloops(self, tensor):
        """Return the loops that assemble the form into ``tensor``.

        Parameters
        ----------
        tensor : firedrake.cofunction.Cofunction or firedrake.function.Function or matrix.MatrixBase or pyop3.Scalar
            The output tensor.

        Returns
        -------
        list
            For each local kernel, a tuple of the loop, the local-to-global maps to
            use during the loop, the callables to execute before the loop, and the
            name of the output argument of the loop.

        """
        # A call of a loop replaces only the buffers of its arguments. Therefore,
        # we store the loops for each data layout of the output tensor. For
        # example, a subfunction of a mixed function needs different loops from
        # a standalone function on the same space.
        key = self._as_pyop3_type(tensor).axis_trees
        parloops_ = self._parloops.get(key)
        if parloops_ is None:
            parloops_ = []
            for local_kernel, subdomain_id in self.local_kernels:
                # TODO: Move this about
                subtensor = self._as_pyop3_type(tensor, local_kernel.indices)

                parloop_builder = ParloopBuilder(
                    self._form,
                    tensor,
                    self._bcs,
                    local_kernel,
                    subdomain_id,
                    self.all_integer_subdomain_ids[local_kernel.indices][local_kernel.kinfo.domain_number],
                    diagonal=self.diagonal,
                )
                parloops_.append((
                    parloop_builder.build(),
                    parloop_builder.collect_lgmaps(tensor, local_kernel.indices),
                    parloop_builder.setup_callables,
                    subtensor.name,
                ))
            self._parloops[key] = parloops_

        return parloops_

    @cached_property
    def local_kernels(self):
        """Return local kernels and their subdomain IDs.

        Returns
        -------
        tuple
            Collection of ``(local_kernel, subdomain_id)`` 2-tuples, one for
            each possible combination.

        """
        if isinstance(self._form, (ufl.Form, ufl.ZeroBaseForm, ufl.Interpolate)):
            kernels = tsfc_interface.compile_form(
                self._form, "form", diagonal=self.diagonal,
                parameters=self._form_compiler_params, access=self._access
            )
        elif isinstance(self._form, slate.TensorBase):
            kernels = slac.compile_expression(
                self._form,
                compiler_parameters=self._form_compiler_params
            )
        else:
            raise AssertionError
        return tuple(
            (k, subdomain_id) for k in kernels for subdomain_id in k.kinfo.subdomain_id
        )

    @property
    @abc.abstractmethod
    def diagonal(self):
        """Are we assembling the diagonal of a 2-form?"""

    @cached_property
    def all_integer_subdomain_ids(self):
        """Return a dict mapping local_kernel.indices to all integer subdomain ids."""
        all_indices = {k.indices for k, _ in self.local_kernels}
        return {
            i: tsfc_interface.gather_integer_subdomain_ids(
                {k for k, _ in self.local_kernels if k.indices == i}
            )
            for i in all_indices
        }

    @abc.abstractmethod
    def result(self, tensor):
        """The result of the assembly operation."""


class ZeroFormAssembler(ParloopFormAssembler):
    """Class for assembling a 0-form.

    Parameters
    ----------
    form : ufl.Form or slate.TensorBase
        0-form.

    Notes
    -----
    See `FormAssembler` and `assemble` for descriptions of the other parameters.

    """

    diagonal = False
    """Diagonal assembly not possible for zero forms."""

    @FormAssembler._skip_if_initialised
    def __init__(self, form, form_compiler_parameters=None, pyop3_compiler_parameters=None):
        super().__init__(form, bcs=None, form_compiler_parameters=form_compiler_parameters, pyop3_compiler_parameters=None)

    def allocate(self):
        return op3.Scalar(PETSc.ScalarType(0.0), comm=tsfc_interface._compile_form_comm(self._form))

    def _apply_bc(self, tensor, bc, u=None):
        pass

    def _check_tensor(self, tensor):
        pass

    @staticmethod
    def _as_pyop3_type(tensor, indices=None):
        assert not indices
        return tensor

    def result(self, tensor):
        # NOTE: If we could return the tensor here then that would avoid a
        # reduction. That would be a very significant API change though (but more consistent?).
        # It would be even nicer to return a firedrake.Constant.
        return tensor.value


class OneFormAssembler(ParloopFormAssembler):
    """Class for assembling a 1-form.

    Parameters
    ----------
    form : ufl.Form or slate.TensorBase
        1-form.

    Notes
    -----
    See `FormAssembler` and `assemble` for descriptions of the other parameters.

    """

    _cache_assemblers = True

    @classmethod
    def _cache_key(cls, form, bcs=None, form_compiler_parameters=None, pyop3_compiler_parameters=None, needs_zeroing=True,
                   zero_bc_nodes=True, diagonal=False, weight=1.0, access=op3.INC):
        bcs = solving._extract_bcs(bcs)
        return tuple(bcs), tuplify(form_compiler_parameters), tuplify(pyop3_compiler_parameters), needs_zeroing, zero_bc_nodes, diagonal, weight, access

    @FormAssembler._skip_if_initialised
    def __init__(self, form, bcs=None, form_compiler_parameters=None, pyop3_compiler_parameters=None, needs_zeroing=True,
                 zero_bc_nodes=True, diagonal=False, weight=1.0, access=op3.INC):
        super().__init__(form, bcs=bcs, form_compiler_parameters=form_compiler_parameters, pyop3_compiler_parameters=pyop3_compiler_parameters, needs_zeroing=needs_zeroing,
                         access=access)
        self._weight = weight
        self._diagonal = diagonal
        self._zero_bc_nodes = zero_bc_nodes
        if self._diagonal and any(isinstance(bc, EquationBCSplit) for bc in self._bcs):
            raise NotImplementedError("Diagonal assembly and EquationBC not supported")
        rank = len(self._form.arguments())
        if rank == 2 and self._diagonal:
            test, trial = self._form.arguments()
            if test.function_space() != trial.function_space():
                raise ValueError("Can only assemble the diagonal of 2-form if the function spaces match")

    def allocate(self):
        rank = len(self._form.arguments())
        if rank == 1:
            test, = self._form.arguments()
            return firedrake.Function(test.function_space().dual())
        elif rank == 2 and self._diagonal:
            test, _ = self._form.arguments()
            return firedrake.Function(test.function_space().dual())
        else:
            raise RuntimeError(f"Not expected: found rank = {rank} and diagonal = {self._diagonal}")

    def _apply_bc(self, tensor, bc, u=None):
        # TODO Maybe this could be a singledispatchmethod?
        if isinstance(bc, DirichletBC):
            if self._diagonal:
                bc.set(tensor, self._weight)
            elif self._zero_bc_nodes:
                bc.zero(tensor)
            else:
                # The residual belongs to a mixed space that is dual on the boundary nodes
                # and primal on the interior nodes. Therefore, this is a type-safe operation.
                r = firedrake.Function(tensor.function_space().dual(), val=tensor.dat)
                bc.apply(r, u=u)
        elif isinstance(bc, EquationBCSplit):
            bc.zero(tensor)
            if isinstance(bc.f, ufl.ZeroBaseForm) or bc.f.empty():
                # form is empty, do nothing
                return
            OneFormAssembler(bc.f, bcs=bc.bcs,
                             form_compiler_parameters=self._form_compiler_params,
                             needs_zeroing=False,
                             zero_bc_nodes=self._zero_bc_nodes,
                             diagonal=self._diagonal,
                             weight=self._weight).assemble(tensor=tensor, current_state=u)
        else:
            raise AssertionError

    def _check_tensor(self, tensor):
        if tensor.function_space() != self._form.arguments()[0].function_space().dual():
            raise ValueError("Form's argument does not match provided result tensor")

    @staticmethod
    def _as_pyop3_type(tensor, indices=None):
        if indices is not None and any(index is not None for index in indices):
            i, = indices
            label = tensor.function_space().field_axis.component_labels[i]
            return tensor.dat[label]
        else:
            return tensor.dat

    @property
    def diagonal(self):
        return self._diagonal

    def result(self, tensor):
        return tensor


def TwoFormAssembler(form, *args, **kwargs):
    assert isinstance(form, (ufl.form.Form, ufl.ZeroBaseForm, ufl.Interpolate, slate.TensorBase))
    mat_type = kwargs.pop('mat_type', None)
    sub_mat_type = kwargs.pop('sub_mat_type', None)
    mat_spec = make_mat_spec(mat_type, sub_mat_type, form.arguments())
    if isinstance(mat_spec, op3.MonolithicPetscMatInitBufferSpec) and mat_spec.mat_type == "matfree":
        # Arguably we should crash here, as we would be passing ignored arguments through
        kwargs.pop('needs_zeroing', None)
        kwargs.pop('weight', None)
        kwargs.pop('allocation_integral_types', None)
        return MatrixFreeAssembler(form, *args, **kwargs)
    else:
        return ExplicitMatrixAssembler(form, *args, mat_spec=mat_spec, **kwargs)


def make_mat_spec(mat_type, sub_mat_type, arguments):
    """Validate the matrix types provided by the user and set any that are
    undefined to default values.

    Parameters
    ----------
    mat_type : str
        PETSc matrix type for the assembled matrix.
    sub_mat_type : str
        PETSc matrix type for blocks if ``mat_type`` is ``"nest"``.
    arguments : Sequence
        The test and trial functions of the expression being assembled.

    Returns
    -------
    tuple
        Tuple of validated/default ``mat_type`` and ``sub_mat_type``.

    """
    test_arg, trial_arg = arguments
    test_space = test_arg.function_space()
    trial_space = trial_arg.function_space()

    has_real_subspace = any(
        _is_real_space(V) for arg in arguments for V in arg.function_space()
    )

    if has_real_subspace and mat_type != "matfree":
        if is_mixed(test_space) or is_mixed(trial_space):
            mat_type = "nest"
        else:
            if _is_real_space(test_space) and _is_real_space(trial_space):
                mat_type = "denseblock"
            elif _is_real_space(test_space):
                mat_type = "denserow"
            else:
                mat_type = "densecol"
    elif mat_type is None:
        mat_type = parameters.parameters["default_matrix_type"]

    if sub_mat_type is None:
        sub_mat_type = parameters.parameters["default_sub_matrix_type"]

    if has_real_subspace and mat_type not in ["nest", "denseblock", "denserow", "densecol", "matfree"]:
        raise ValueError("Matrices containing real space arguments must have type 'nest', 'denserow', 'densecol', 'denseblock', or 'matfree'")
    if sub_mat_type not in {"aij", "baij", "is"}:
        raise ValueError(
            f"Invalid submatrix type, '{sub_mat_type}' (not 'aij', 'baij' or 'is')"
        )

    if mat_type == "nest":
        ntest = len(test_space)
        ntrial = len(trial_space)
        submat_specs = numpy.empty((ntest, ntrial), dtype=object)
        for i, test_subspace in enumerate(test_space):
            for j, trial_subspace in enumerate(trial_space):
                # NOTE: It appears as though having block shapes for nested submatrices is not currently supported
                # block_shape = (test_subspace.block_shape, trial_subspace.block_shape)
                block_shape = (), ()

                if _is_real_space(test_subspace) and _is_real_space(trial_subspace):
                    sub_mat_type_ = "denseblock"
                elif _is_real_space(test_subspace):
                    # The test space is the row space, so a Real test space means we have a single row
                    sub_mat_type_ = "denserow"
                elif sub_mat_type == "is" and i != j:
                    # Don't put MATIS on the off diagonal blocks (I don't know why)
                    sub_mat_type_ = "baij"
                else:
                    if _is_real_space(trial_subspace):
                        # The trial space is the column space, so a Real trial space means we have a single column
                        sub_mat_type_ = "densecol"
                    else:
                        sub_mat_type_ = sub_mat_type

                subspace_key = []
                if is_mixed(test_space):
                    subspace_key.append(test_space.field_axis.component_labels[i])
                else:
                    subspace_key.append(Ellipsis)
                if is_mixed(trial_space):
                    subspace_key.append(trial_space.field_axis.component_labels[j])
                else:
                    subspace_key.append(Ellipsis)
                subspace_key = tuple(subspace_key)
                submat_specs[i, j] = (subspace_key, op3.MonolithicPetscMatInitBufferSpec(sub_mat_type_, block_shape))
        mat_spec = op3.NestedPetscMatInitBufferSpec(submat_specs)
    else:
        block_shape = (test_space.block_shape, trial_space.block_shape)
        mat_spec = op3.MonolithicPetscMatInitBufferSpec(mat_type, block_shape)
    return mat_spec


def _sparsity_cache_key(test, trial, mat_spec, maps_and_regions):
    # Key on the spaces and on the values that describe each loop (mesh,
    # integral type, subdomain and field indices) so that matrices of
    # different forms with the same pattern share one sparsity.
    if isinstance(mat_spec, op3.NestedPetscMatInitBufferSpec):
        # The blocks of a nested spec are stored in an array that cannot be hashed
        mat_spec = tuple(map(tuple, mat_spec.submat_specs))
    return (test.function_space(), trial.function_space(), mat_spec, maps_and_regions)


class ExplicitMatrixAssembler(ParloopFormAssembler):
    """Class for assembling a matrix.

    Parameters
    ----------
    form : ufl.Form or slate.TensorBasehe
        2-form.

    Notes
    -----
    See `FormAssembler` and `assemble` for descriptions of the other parameters.

    """

    diagonal = False
    """Diagonal assembly not possible for two forms."""

    @FormAssembler._skip_if_initialised
    def __init__(self, form, bcs=None, form_compiler_parameters=None, needs_zeroing=True,
                 mat_spec=None, options_prefix=None, appctx=None, weight=1.0,
                 allocation_integral_types=None, pyop3_compiler_parameters=None, access=op3.INC):
        super().__init__(form, bcs=bcs, form_compiler_parameters=form_compiler_parameters, pyop3_compiler_parameters=pyop3_compiler_parameters, needs_zeroing=needs_zeroing,
                         access=access)
        self._mat_spec = mat_spec
        self._options_prefix = options_prefix
        self._appctx = appctx
        self.weight = weight
        self._allocation_integral_types = allocation_integral_types

    @with_heavy_caches(lambda self: get_mesh_topologies(self._form))
    def allocate(self):
        test, trial = self._form.arguments()
        sparsity = self._make_sparsity(
            test,
            trial,
            self._mat_spec,
            self._make_maps_and_regions(),
        )
        mat = op3.Mat.from_sparsity(sparsity)
        return Matrix(
            self._form,
            mat,
            self._bcs,
            options_prefix=self._options_prefix,
            fc_params=self._form_compiler_params,
        )

    @property
    def _mat_type(self) -> str:
        if isinstance(self._mat_spec, Mapping):
            return "nest"
        else:
            return self._mat_spec.mat_type

    @property
    def _sub_mat_type(self) -> str | None:
        if isinstance(self._mat_spec, Mapping):
            raise NotImplementedError
            # TODO
        else:
            return None

    # Reuse the sparsity of an earlier matrix with the same pattern. The cache
    # lives on the topology of the test space mesh, so it is freed with the mesh.
    @staticmethod
    @op3.cache.cached_on(
        lambda test, *args: test.function_space().mesh().topology,
        get_key=_sparsity_cache_key,
        make_cache=lambda: op3.cache.LRUCache(10),
    )
    def _make_sparsity(test, trial, mat_spec, maps_and_regions):
        # Is this overly restrictive?
        if any(is_mixed(a) for a in [test, trial]) and mat_spec.mat_type == "baij":
            raise ValueError("BAIJ matrix type makes no sense for mixed spaces, use 'aij'")

        sparsity = op3.Mat.sparsity(
            test.function_space().axes,
            trial.function_space().axes,
            buffer_spec=mat_spec,
        )

        # not really sure about this
        if sparsity.row_axes == sparsity.column_axes:
            sparsity.buffer.set_diagonal(666)

        # Pretend that we are doing assembly by looping over the right
        # iteration sets and using the right maps.
        for (mesh, integral_type, subdomain_id), (test_index, trial_index) in maps_and_regions:
            loop_index = mesh.iter(integral_type, subdomain_id)
            # If indices are 'None' then this means all to allocate for all spaces
            if test_index is None:
                if is_mixed(test):
                    test_spaces = tuple(test.function_space())
                    test_indices = test.function_space().field_axis.component_labels
                else:
                    test_spaces = (test.function_space(),)
                    test_indices = (Ellipsis,)
            else:
                test_spaces = (test.function_space()[test_index],)
                test_index = test.function_space().field_axis.component_labels[test_index]
                test_indices = (test_index,)
            if trial_index is None:
                if is_mixed(trial):
                    trial_spaces = tuple(trial.function_space())
                    trial_indices = trial.function_space().field_axis.component_labels
                else:
                    trial_spaces = trial.function_space()
                    trial_indices = (Ellipsis,)
            else:
                trial_spaces = (trial.function_space()[trial_index],)
                trial_index = trial.function_space().field_axis.component_labels[trial_index]
                trial_indices = (trial_index,)

            for (test_index_, test_space), (trial_index_, trial_space) in itertools.product(
                zip(test_indices, test_spaces), zip(trial_indices, trial_spaces)
            ):
                op3.loop(
                    loop_index,
                    pack(sparsity[test_index_, trial_index_], loop_index, test_space, trial_space).assign(666, _weakref=False),
                    eager=True,
                )

        sparsity.assemble()  # TODO: with proper state tracking this can go
        return sparsity

    def _make_maps_and_regions(self):
        # Used to build the sparsity
        test, trial = self._form.arguments()

        if self._allocation_integral_types is not None:
            return ExplicitMatrixAssembler._make_maps_and_regions_default(
                test, trial, self._allocation_integral_types
            )
        else:
            loops = []
            for assembler in self._all_assemblers:
                all_meshes = extract_domains(assembler._form)
                for local_kernel, subdomain_id in assembler.local_kernels:
                    mesh = all_meshes[local_kernel.kinfo.domain_number]  # integration domain
                    integral_type = local_kernel.kinfo.integral_type
                    loops.append(((mesh, integral_type, subdomain_id), local_kernel.indices))
            return tuple(loops)

    @staticmethod
    def _make_maps_and_regions_default(test, trial, allocation_integral_types):
        assert allocation_integral_types is not None

        # NOTE: We do not inspect subdomains here so the "full" sparsity is
        # allocated even when we might not use all of it. This increases
        # reusability.
        loops = []
        for integral_type in allocation_integral_types:
            for i, Vrow in enumerate(test.function_space()):
                if len(test.function_space()) == 1:
                    i = None
                mesh = Vrow.mesh()

                for j, Vcol in enumerate(trial.function_space()):
                    if len(trial.function_space()) == 1:
                        j = None

                    loops.append(((mesh, integral_type, "everywhere"), (i, j)))
        return tuple(loops)

    @cached_property
    def _all_assemblers(self):
        """Tuple of all assemblers used for sparsity construction.

        When constructing sparsity, we use all assemblers
        that are to be used in the actual assembly.
        """
        all_assemblers = [self]
        for bc in self._bcs:
            if isinstance(bc, EquationBCSplit):
                _assembler = type(self)(bc.f, bcs=bc.bcs, form_compiler_parameters=self._form_compiler_params, needs_zeroing=False)
                all_assemblers.extend(_assembler._all_assemblers)
        return tuple(all_assemblers)

    def _apply_bc(self, tensor, bc, u=None):
        assert u is None
        mat = tensor.M

        spaces = tuple(a.function_space() for a in tensor.a.arguments())
        V = bc.function_space()
        component = V.component
        if component is not None:
            V = V.parent
        space = V if V.parent is None else V.parent
        if V.index is None:
            index = Ellipsis
        else:
            # The label comes from the space of the boundary condition, because
            # the other argument of a rectangular form can have different labels.
            index = space.field_axis.component_labels[V.index]
        if isinstance(bc, DirichletBC):
            if not any(bc.parent_function_space.topological == fs.topological for fs in spaces):
                raise MismatchingFunctionSpaceError(
                    "bc space does not match the test or trial function space")
            if spaces[0].topological != spaces[1].topological:
                # Not on a diagonal block, we cannot set diagonal entries
                return

            # NOTE: This is only OK in parallel with mixed spaces because we
            # apply the BC to local submat, where DoF interleaving is not
            # applicable.
            rows = bc.nodes
            rows = numpy.asarray(rows, dtype=utils.IntType)
            rbs = V.block_size
            if rbs > 1:
                if component is not None:
                    rows = rbs * rows + component
                else:
                    rows = numpy.dstack([rbs*rows + i for i in range(rbs)]).flatten()
            rows = numpy.asarray(rows, dtype=utils.IntType)

            # unpack MATNESTs
            petscmat = mat.buffer.mat
            row_index = V.index
            if petscmat.type == PETSc.Mat.Type.NEST:
                petscmat = petscmat.getNestSubMatrix(row_index or 0, row_index or 0)
                row_index = None
            myspace = space if row_index is None else space[row_index]

            if petscmat.type == PETSc.Mat.Type.IS:
                # We have to fully assemble (MAT_FINAL_ASSEMBLY not MAT_FLUSH_ASSEMBLY)
                # a MATIS in order for the following routine to work.
                mat.buffer.assemble()
                with local_submat(petscmat, myspace, myspace) as submat:
                    # For MATIS we handle boundary conditions by masking out
                    # rows and columns after the fact because we can't change
                    # lgmaps on the fly.
                    submat.zeroRowsColumnsLocal(rows, self.weight)

            else:
                # reshape needed for some reason
                rows = rows.reshape(-1, 1)
                values = numpy.full(rows.shape, self.weight, dtype=utils.ScalarType)
                mat.buffer.maybe_flush_assemble(PETSc.InsertMode.INSERT_VALUES)
                with local_submat(petscmat, myspace, myspace) as submat:
                    submat.setValuesLocalRCV(
                        rows, rows, values, addv=PETSc.InsertMode.INSERT_VALUES
                    )

            # Handle off-diagonal block involving real function space.
            # "lgmaps" is correctly constructed in _matrix_arg, but
            # is ignored by PyOP2 in this case.
            # Walk through row blocks associated with index.
            for j, s in enumerate(space):
                if j != V.index and _is_real_space(s):
                    j = spaces[0]._labels[j]
                    self._apply_bcs_mat_real_block(
                        mat,
                        index,
                        j,
                        component,
                        bc.node_set,
                        "row",
                    )
            # Walk through col blocks associated with index.
            for i, s in enumerate(space):
                if i != V.index and _is_real_space(s):
                    i = spaces[1]._labels[i]
                    self._apply_bcs_mat_real_block(
                        mat, i, index, component, bc.node_set, "column")

        elif isinstance(bc, EquationBCSplit):
            for j, s in enumerate(spaces[1]):
                if _is_real_space(s):
                    j = spaces[1]._labels[j]
                    self._apply_bcs_mat_real_block(mat, index, j, component, bc.node_set, "row")
            type(self)(bc.f, bcs=bc.bcs, form_compiler_parameters=self._form_compiler_params, needs_zeroing=False).assemble(tensor=tensor)
        else:
            raise AssertionError

    @staticmethod
    def _apply_bcs_mat_real_block(mat, i, j, component, node_set, mode):
        real_idx = (node_set,)
        if component is not None:
            real_idx += component

        match mode:
            case "row":
                mat[(i, *real_idx), j].zero(eager=True)
            case "column":
                mat[i, (j, *real_idx)].zero(eager=True)

    def _check_tensor(self, tensor):
        if tensor.a.arguments() != self._form.arguments():
            raise ValueError("Form's arguments do not match provided result tensor")

    @staticmethod
    def _as_pyop3_type(tensor, indices=None):
        if indices is not None:
            row_index, column_index = indices
            if row_index is None:
                row_index = Ellipsis
            else:
                row_index = tensor.arguments()[0].function_space().field_axis.component_labels[row_index]
            if column_index is None:
                column_index = Ellipsis
            else:
                column_index = tensor.arguments()[1].function_space().field_axis.component_labels[column_index]
            return tensor.M[row_index, column_index]
        else:
            return tensor.M

    def result(self, tensor):
        # Make sure any changes are finalised and not dropped
        tensor.M.assemble()
        return tensor


class MatrixFreeAssembler(AbstractFormAssembler):
    """Stub class wrapping matrix-free assembly.

    Parameters
    ----------
    form : ufl.form.BaseForm or slate.TensorBase
        2-form. The form is never compiled here, so it can be any `ufl.form.BaseForm`
        whose action a surrounding `ImplicitMatrixContext` can assemble.

    Notes
    -----
    See `AbstractFormAssembler` and `assemble` for descriptions of the other parameters.

    """

    def __init__(self, form, bcs=None, form_compiler_parameters=None,
                 pyop3_compiler_parameters=None,
                 options_prefix=None, appctx=None):
        super().__init__(form, bcs=bcs, form_compiler_parameters=form_compiler_parameters)
        self._options_prefix = options_prefix
        self._appctx = appctx

    def allocate(self):
        from firedrake.matrix_free.operators import ImplicitMatrixContext
        ctx = ImplicitMatrixContext(
            self._form, row_bcs=self._bcs, col_bcs=self._bcs,
            fc_params=self._form_compiler_params,
            appctx=self._appctx
        )
        return ImplicitMatrix(
            self._form, ctx, self._bcs,
            fc_params=self._form_compiler_params,
            options_prefix=self._options_prefix
        )

    @with_heavy_caches(lambda self, *a, **kw: get_mesh_topologies(self._form))
    def assemble(self, tensor=None, current_state=None):
        if tensor is None:
            tensor = self.allocate()
        else:
            self._check_tensor(tensor)
        tensor.assemble()
        return tensor

    def _check_tensor(self, tensor):
        if tensor.a.arguments() != self._form.arguments():
            raise ValueError("Form's arguments do not match provided result tensor")


class ParloopBuilder:
    """Class that builds a :class:`op2.Parloop`.

    Parameters
    ----------
    form : ufl.Form or slate.TensorBase
        Variational form.
    bcs : Sequence
        Boundary conditions.
    local_knl : tsfc_interface.SplitKernel
        Kernel compiled by either TSFC or Slate.
    subdomain_id : int
        Subdomain of the mesh to iterate over.
    all_integer_subdomain_ids : Sequence
        See `tsfc_interface.gather_integer_subdomain_ids`.
    diagonal : bool
        Are we assembling the diagonal of a 2-form?

    """
    def __init__(self, form, tensor, bcs, local_knl, subdomain_id,
                 all_integer_subdomain_ids, diagonal):
        self._form = form
        self._tensor = tensor
        self._local_knl = local_knl
        self._subdomain_id = subdomain_id
        self._all_integer_subdomain_ids = all_integer_subdomain_ids
        self._diagonal = diagonal
        self._bcs = bcs

        self.setup_callables = []
        """List of callables to execute before the parloop."""

        self._active_coordinates = _FormHandler.iter_active_coordinates(form, local_knl.kinfo)
        self._active_cell_orientations = _FormHandler.iter_active_cell_orientations(form, local_knl.kinfo)
        self._active_cell_sizes = _FormHandler.iter_active_cell_sizes(form, local_knl.kinfo)
        self._active_coefficients = _FormHandler.iter_active_coefficients(form, local_knl.kinfo)
        self._constants = _FormHandler.iter_constants(form, local_knl.kinfo)
        self._active_exterior_facets = _FormHandler.iter_active_exterior_facets(form, local_knl.kinfo)
        self._active_interior_facets = _FormHandler.iter_active_interior_facets(form, local_knl.kinfo)
        self._active_orientations_cell = _FormHandler.iter_active_orientations_cell(form, local_knl.kinfo)
        self._active_orientations_exterior_facet = _FormHandler.iter_active_orientations_exterior_facet(form, local_knl.kinfo)
        self._active_orientations_interior_facet = _FormHandler.iter_active_orientations_interior_facet(form, local_knl.kinfo)

    def build(self) -> op3.Loop:
        """Construct the parloop."""
        p = self._iterset
        packed_args = []
        for tsfc_arg in self._kinfo.arguments:
            packed_arg = self._as_parloop_arg(tsfc_arg, p)
            packed_args.append(packed_arg)
        return op3.loop(p, self._kinfo.kernel(*packed_args))

    def _filter_bcs(self, function_space, bcs, index: int | None):
        if index is not None:
            return tuple(bc for bc in bcs if bc.function_space_index() == index)
        else:
            return bcs

    def collect_lgmaps(self, matrix, indices):
        """Return any local-to-global maps that need to be swapped out.

        This is only needed when applying boundary conditions to 2-forms.

        """
        if len(self._form.arguments()) != 2 or self._diagonal:
            return None

        # Matrix types for which lgmap setting does not make sense.
        # One cannot set the lgmaps for a MATIS as the mat is defined by the
        # lgmaps and hence changing them will destroy the matrix. Boundary
        # conditions are instead applied as a post-processing step.
        skip_mat_types = {"is", "python"}

        row_arg, column_arg = matrix.arguments()
        row_space = row_arg.function_space()
        column_space = column_arg.function_space()
        i, j = indices

        # A boundary condition only constrains the argument that shares its space.
        row_bcs = [bc for bc in self._bcs
                   if bc.parent_function_space.topological == row_space.topological]
        col_bcs = [bc for bc in self._bcs
                   if isinstance(bc, DirichletBC)
                   and bc.parent_function_space.topological == column_space.topological]

        if matrix.petscmat.type == PETSc.Mat.Type.NEST:
            ii = list(range(len(row_space))) if i is None else [i]
            jj = list(range(len(column_space))) if j is None else [j]

            # For MATNESTS return an lgmap pair for each block in the form,
            # keyed by nest indices.
            lgmaps = {}
            for i, j in itertools.product(ii, jj):
                if matrix.petscmat.getNestSubMatrix(i, j).type in skip_mat_types:
                    continue
                else:
                    # MATNESTS require lgmaps that only address the current block
                    row_subspace = row_space[i]
                    col_subspace = column_space[j]
                    row_bcs_ = self._filter_bcs(row_subspace, row_bcs, i)
                    col_bcs_ = self._filter_bcs(col_subspace, col_bcs, j)
                    row_lgmap = row_subspace.lgmap(row_bcs_)
                    col_lgmap = col_subspace.lgmap(col_bcs_)
                    lgmaps[i, j] = (row_lgmap, col_lgmap)
            return lgmaps

        elif matrix.petscmat.type in skip_mat_types:
            return None

        else:
            # Not a MATNEST, only a single lgmap pair to consider
            row_bcs = self._filter_bcs(row_space, row_bcs, i)
            col_bcs = self._filter_bcs(column_space, col_bcs, j)
            return (row_space.lgmap(row_bcs), column_space.lgmap(col_bcs))

    @property
    def _indices(self):
        return self._local_knl.indices

    @property
    def _kinfo(self):
        return self._local_knl.kinfo

    @property
    def _integral_type(self):
        return self._kinfo.integral_type

    @property
    def _indexed_function_spaces(self):
        return _FormHandler.index_function_spaces(self._form, self._indices)

    @cached_property
    def _mesh(self):
        all_meshes = extract_domains(self._form)
        return all_meshes[self._kinfo.domain_number]

    @property
    def _topology(self):
        return self._mesh.topology

    @cached_property
    def _iterset(self):
        try:
            subdomain_data = self._form.subdomain_data()[self._mesh][self._integral_type]
        except KeyError:
            subdomain_data = [None]

        subdomain_data = [sd for sd in subdomain_data if sd is not None]
        if subdomain_data:
            try:
                subdomain_data, = subdomain_data
            except ValueError:
                raise NotImplementedError("Assembly with multiple subdomain data values is not supported")
            if self._integral_type != "cell":
                raise NotImplementedError("subdomain_data only supported with cell integrals")
            if self._subdomain_id not in ["everywhere", "otherwise"]:
                raise ValueError("Cannot use subdomain data and subdomain_id")
            if isinstance(subdomain_data, MeshLoopIndex):
                return subdomain_data
            return MeshLoopIndex(
                subdomain_data,
                self._mesh,
                self._integral_type,
                None,
                False,
            )
        else:
            return self._topology.iter(
                self._integral_type,
                self._subdomain_id,
                all_integer_subdomain_ids=self._all_integer_subdomain_ids,
            )

    @functools.singledispatchmethod
    def _as_parloop_arg(self, tsfc_arg, index):
        """Return a :class:`op2.ParloopArg` corresponding to the provided
        :class:`tsfc.KernelArg`.
        """
        raise TypeError(f"No handler provided for {type(tsfc_arg).__name__}")

    @_as_parloop_arg.register(kernel_args.OutputKernelArg)
    def _as_parloop_arg_output(self, _, index):
        rank = len(self._form.arguments())
        tensor = self._tensor
        Vs = self._indexed_function_spaces

        if rank == 0:
            return tensor
        elif rank == 1 or rank == 2 and self._diagonal:
            V, = Vs
            dat = OneFormAssembler._as_pyop3_type(tensor, self._indices)

            return pack(dat, index, V)
        elif rank == 2:
            mat = ExplicitMatrixAssembler._as_pyop3_type(tensor, self._indices)
            return pack(mat, index, *Vs)
        else:
            raise AssertionError

    @_as_parloop_arg.register(kernel_args.CoordinatesKernelArg)
    def _as_parloop_arg_coordinates(self, _, index):
        coords = next(self._active_coordinates)
        return pack(coords, index)

    @_as_parloop_arg.register(kernel_args.CoefficientKernelArg)
    def _as_parloop_arg_coefficient(self, arg, index):
        coeff = next(self._active_coefficients)
        # Some SLATE code (see 'local_solvers' in scpc.py) assembles forms into
        # tensors where the tensor is a one subfunction of a mixed function and
        # another subfunction is passed in as a coefficient. This breaks pyop3's
        # assumptions about access descriptors and so we replace the read-only
        # coefficient with a copy.
        if (
            isinstance(self._tensor, firedrake.Cofunction | firedrake.Function)
            and coeff.dat.buffer == self._tensor.dat.buffer
        ):
            assert coeff != self._tensor, "coeff and self._tensor must be distinct subfunctions"
            coeff = coeff.copy(deepcopy=True)

            def copy_into_coeff(tensor):
                coeff.dat.buffer.data_wo[...] = tensor.dat.buffer.data_ro

            # We have to perform the copy every time the parloop is invoked
            self.setup_callables.append(copy_into_coeff)
        return pack(coeff, index)

    @_as_parloop_arg.register(kernel_args.ConstantKernelArg)
    def _as_parloop_arg_constant(self, arg, index):
        const = next(self._constants)
        return const.dat

    @_as_parloop_arg.register(kernel_args.TabulationKernelArg)
    def _as_parloop_arg_tabulation(self, arg, index):
        reference_coordinates = get_runtime_tabulation_coordinates(arg, self._mesh)
        return pack(reference_coordinates, index)

    @_as_parloop_arg.register(kernel_args.CellOrientationsKernelArg)
    def _as_parloop_arg_cell_orientations(self, _, index):
        func = next(self._active_cell_orientations)
        return pack(func, index)

    @_as_parloop_arg.register(kernel_args.CellSizesKernelArg)
    def _as_parloop_arg_cell_sizes(self, _, index):
        func = next(self._active_cell_sizes)
        return pack(func, index)

    @_as_parloop_arg.register(kernel_args.ExteriorFacetKernelArg)
    def _as_parloop_arg_exterior_facet(self, _, index):
        mesh = next(self._active_exterior_facets)
        if mesh is not self._mesh:
            index, integral_type = mesh.trans_mesh_entity_map(self._iterset)
            assert integral_type == "exterior_facet"
        return mesh.exterior_facet_local_facet_indices[index]

    @_as_parloop_arg.register(kernel_args.InteriorFacetKernelArg)
    def _as_parloop_arg_interior_facet(self, _, index):
        mesh = next(self._active_interior_facets)
        if mesh is not self._mesh:
            index, integral_type = mesh.trans_mesh_entity_map(self._iterset)
            assert integral_type == "interior_facet"
        return mesh.interior_facet_local_facet_indices[index]

    @_as_parloop_arg.register(kernel_args.ExteriorFacetVertKernelArg)
    def _(self, _, index):
        mesh = next(self._active_exterior_facets)
        if mesh is not self._mesh:
            raise NotImplementedError
        return mesh.exterior_facet_vert_local_facet_indices[index]

    @_as_parloop_arg.register(kernel_args.InteriorFacetVertKernelArg)
    def _(self, _, index):
        mesh = next(self._active_interior_facets)
        if mesh is not self._mesh:
            raise NotImplementedError
        return mesh.interior_facet_vert_local_facet_indices[index]

    @_as_parloop_arg.register(kernel_args.OrientationsCellKernelArg)
    def _(self, _, index):
        mesh = next(self._active_orientations_cell)
        if mesh is not self._mesh:
            index, integral_type = mesh.trans_mesh_entity_map(self._iterset)
            assert integral_type == "cell"
        return mesh.local_cell_orientation_dat[index]

    @_as_parloop_arg.register(kernel_args.OrientationsExteriorFacetKernelArg)
    def _(self, _, index):
        mesh = next(self._active_orientations_exterior_facet)
        if mesh is not self._mesh:
            index, integral_type = mesh.topology.trans_mesh_entity_map(self._iterset)
            assert integral_type == "exterior_facet"
        return mesh._exterior_facet_local_orientation_dat[index]

    @_as_parloop_arg.register(kernel_args.OrientationsInteriorFacetKernelArg)
    def _(self, _, index):
        mesh = next(self._active_orientations_interior_facet)
        if mesh is not self._mesh:
            index, integral_type = mesh.topology.trans_mesh_entity_map(self._iterset)
            assert integral_type == "interior_facet"
        return mesh._interior_facet_local_orientation_dat[index]

    @_as_parloop_arg.register(CellFacetKernelArg)
    def _as_parloop_arg_cell_facet(self, _, index):
        if self._mesh.extruded:
            return self._mesh._base_mesh.cell_to_facets[self._mesh.extr_cell_to_base_cell_map(index, label="extr_cell_base_cell")]
        else:
            return self._mesh.cell_to_facets[index]

    @_as_parloop_arg.register(LayerCountKernelArg)
    def _(self, _, index):
        return self._mesh.num_cells_per_column

    @_as_parloop_arg.register(LayerKernelArg)
    def _(self, _, index):
        return self._mesh.cell_column_nums[index]


class _FormHandler:
    """Utility class for inspecting forms and local kernels."""

    @staticmethod
    def iter_active_coordinates(form, kinfo):
        """Yield the form coordinates referenced in ``kinfo``."""
        all_meshes = extract_domains(form)
        for i in kinfo.active_domain_numbers.coordinates:
            yield all_meshes[i].coordinates

    @staticmethod
    def iter_active_cell_orientations(form, kinfo):
        """Yield the form cell orientations referenced in ``kinfo``."""
        all_meshes = extract_domains(form)
        for i in kinfo.active_domain_numbers.cell_orientations:
            yield all_meshes[i].cell_orientations()

    @staticmethod
    def iter_active_cell_sizes(form, kinfo):
        """Yield the form cell sizes referenced in ``kinfo``."""
        all_meshes = extract_domains(form)
        for i in kinfo.active_domain_numbers.cell_sizes:
            yield all_meshes[i].cell_sizes

    @staticmethod
    def iter_active_coefficients(form, kinfo):
        """Yield the form coefficients referenced in ``kinfo``."""
        all_coefficients = form.coefficients()
        for idx, subidxs in kinfo.coefficient_numbers:
            for subidx in subidxs:
                yield all_coefficients[idx].subfunctions[subidx]

    @staticmethod
    def iter_constants(form, kinfo):
        """Yield the form constants referenced in ``kinfo``."""
        if isinstance(form, slate.TensorBase):
            all_constants = form.constants()
        else:
            all_constants = extract_firedrake_constants(form)
        for constant_index in kinfo.constant_numbers:
            yield all_constants[constant_index]

    @staticmethod
    def iter_active_exterior_facets(form, kinfo):
        """Yield the form exterior facets referenced in ``kinfo``."""
        all_meshes = extract_domains(form)
        for i in kinfo.active_domain_numbers.exterior_facets:
            mesh = all_meshes[i]
            yield mesh

    @staticmethod
    def iter_active_interior_facets(form, kinfo):
        """Yield the form interior facets referenced in ``kinfo``."""
        all_meshes = extract_domains(form)
        for i in kinfo.active_domain_numbers.interior_facets:
            mesh = all_meshes[i]
            yield mesh

    @staticmethod
    def iter_active_orientations_cell(form, kinfo):
        """Yield the form cell orientations referenced in ``kinfo``."""
        all_meshes = extract_domains(form)
        for i in kinfo.active_domain_numbers.orientations_cell:
            mesh = all_meshes[i]
            yield mesh

    @staticmethod
    def iter_active_orientations_exterior_facet(form, kinfo):
        """Yield the form exterior facet orientations referenced in ``kinfo``."""
        all_meshes = extract_domains(form)
        for i in kinfo.active_domain_numbers.orientations_exterior_facet:
            mesh = all_meshes[i]
            yield mesh

    @staticmethod
    def iter_active_orientations_interior_facet(form, kinfo):
        """Yield the form interior facet orientations referenced in ``kinfo``."""
        all_meshes = extract_domains(form)
        for i in kinfo.active_domain_numbers.orientations_interior_facet:
            mesh = all_meshes[i]
            yield mesh

    @staticmethod
    def index_function_spaces(form, indices):
        """Return the function spaces of the form's arguments, indexed
        if necessary.
        """
        spaces = []
        for index, arg in zip(indices, form.arguments()):
            space = arg.function_space()
            if index is not None:
                space = space[index]
            spaces.append(space)
        return tuple(spaces)


def _is_real_space(space):
    return space.ufl_element().family() == "Real"
