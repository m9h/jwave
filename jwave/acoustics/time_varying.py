# This file is part of j-Wave.
#
# j-Wave is free software: you can redistribute it and/or
# modify it under the terms of the GNU Lesser General Public
# License as published by the Free Software Foundation, either
# version 3 of the License, or (at your option) any later version.
#
# j-Wave is distributed in the hope that it will be useful, but
# WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
# Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public
# License along with j-Wave. If not, see <https://www.gnu.org/licenses/>.

from typing import Callable, Dict, Tuple, TypeVar, Union

import equinox as eqx
import numpy as np
from jax import checkpoint as jax_checkpoint
from jax import numpy as jnp
from jax.lax import scan
from jaxdf import Field, operator
from jaxdf.discretization import FourierSeries, Linear, OnGrid
from jaxdf.mods import Module
from jaxdf.operators import diag_jacobian, shift_operator, sum_over_dims

from jwave.acoustics.spectral import kspace_op
from jwave.geometry import Medium, Sources, TimeAxis
from jwave.logger import logger
from jwave.signal_processing import smooth

from .pml import td_pml_on_grid

Any = TypeVar("Any")


class TimeWavePropagationSettings(Module):
    """
    TimeWavePropagationSettings configures the settings for
    time domain wave solvers. This class serves as a container
    for settings that influence how wave propagation is
    simulated.

    !!! example
    ```python
    >>> settings = TimeWavePropagationSettings(
    ...    c_ref = lambda m: m.min_sound_speed)
    >>> print(settings.checkpoint)
    True

    ```
    """

    c_ref: Callable = eqx.field(static=True)
    checkpoint: bool = eqx.field(static=True)
    smooth_initial: bool = eqx.field(static=True)

    def __init__(
        self,
        c_ref: Callable = lambda m: m.max_sound_speed,
        checkpoint: bool = True,
        smooth_initial: bool = True,
    ):
        """
        Initializes a new instance of the TimeWavePropagationSettings class.

        Args:
            c_ref (Callable, static): A callable that determines
                the reference speed of the wave solver. This is a
                expected to be a function that takes the `medium`
                variable and returns the reference sound speed
            checkpoint (bool, static): Flag indicating whether to
                use checkpointing to save memory during backpropagation.
                Defaults to True.
            smooth_initial (bool, static): Flag to determine
                whether to smooth initial pressure and velocity
                fields. Defaults to True.
        """
        self.c_ref = c_ref
        self.checkpoint = checkpoint
        self.smooth_initial = smooth_initial



def _shift_rho(rho0, direction, dx):
    if isinstance(rho0, OnGrid):
        rho0_params = rho0.params[..., 0]

        def linear_interp(u, axis):
            return 0.5 * (jnp.roll(u, -direction, axis) + u)

        rho0 = jnp.stack(
            [linear_interp(rho0_params, n) for n in range(rho0.domain.ndim)],
            axis=-1)
    elif isinstance(rho0, Field):
        rho0 = shift_operator(rho0, direction * dx)
    else:
        pass
    return rho0


@operator
def momentum_conservation_rhs(p: OnGrid,
                              u: OnGrid,
                              medium: Medium,
                              *,
                              c_ref=1.0,
                              dt=1.0,
                              params=None) -> OnGrid:
    r"""Staggered implementation of the momentum conservation equation.

    Args:
      p (OnGrid): The pressure field.
      u (OnGrid): The velocity field.
      medium (Medium): The medium.
      c_ref (float): The reference sound speed. **Unused**
      dt (float): The time step. **Unused**
      params: The operator parameters. **Unused**

    Returns:
      OnGrid: The right hand side of the momentum conservation equation.
    """
    # Staggered implementation
    dx = np.asarray(u.domain.dx)
    rho0 = _shift_rho(medium.density, 1, dx)
    dp = diag_jacobian(p, stagger=[0.5])
    return -dp / rho0


@operator
def momentum_conservation_rhs(
    p: FourierSeries,
    u: FourierSeries,
    medium: Medium,
    *,
    c_ref=1.0,
    dt=1.0,
    params=None,
) -> FourierSeries:
    r"""Staggered implementation of the momentum conservation equation.

    Args:
      p (FourierSeries): The pressure field.
      u (FourierSeries): The velocity field.
      medium (Medium): The medium.
      c_ref (float): The reference sound speed. Used to calculate the k-space operator.
      dt (float): The time step. Used to calculate the k-space operator.
      params: The operator parameters.

    Returns:
      FourierSeries: The right hand side of the momentum conservation equation.
    """
    if params == None:
        params = kspace_op(p.domain, c_ref, dt)

    dx = np.asarray(u.domain.dx)
    direction = 1

    # Shift rho
    rho0 = _shift_rho(medium.density, direction, dx)

    # Take a shifted gradient of the pressure
    k_vec = params["k_vec"]
    k_space_op = params["k_space_op"]

    shift_and_k_op = [
        1j * k * jnp.exp(1j * k * direction * delta / 2)
        for k, delta in zip(k_vec, dx)
    ]

    p_params = p.params[..., 0]
    Fu = jnp.fft.fftn(p_params)

    def single_grad(axis):
        Fx = jnp.moveaxis(Fu, axis, -1)
        k_op = jnp.moveaxis(k_space_op, axis, -1)
        iku = jnp.moveaxis(Fx * shift_and_k_op[axis] * k_op, -1, axis)
        return jnp.fft.ifftn(iku).real

    dp = jnp.stack([single_grad(i) for i in range(p.domain.ndim)], axis=-1)
    update = -p.replace_params(dp) / rho0

    return update


@operator
def mass_conservation_rhs(p: OnGrid,
                          u: OnGrid,
                          mass_source: object,
                          medium: Medium,
                          *,
                          c_ref,
                          dt,
                          params=None) -> OnGrid:
    r"""Implementation of the mass conservation equation. The pressure field
    is assumed to be staggered forward for each component, and will be staggered
    backward before being multiplied by the ambient density.

    Args:
      p (OnGrid): The pressure field.
      u (OnGrid): The velocity field.
      mass_source (object): The mass source.
      medium (Medium): The medium.
      c_ref (float): The reference sound speed. **Unused**
      dt (float): The time step. **Unused**
      params: The operator parameters. **Unused**

    Returns:
      OnGrid: The right hand side of the mass conservation equation.
    """

    rho0 = medium.density
    c0 = medium.sound_speed
    dx = np.asarray(p.domain.dx)

    # Staggered implementation
    du = diag_jacobian(u, stagger=[-0.5])
    update = -du * rho0 + 2 * mass_source / (c0 * p.domain.ndim * dx)
    return update, params


@operator
def mass_conservation_rhs(
    p: FourierSeries,
    u: FourierSeries,
    mass_source: object,
    medium: Medium,
    *,
    c_ref,
    dt,
    params=None,
) -> FourierSeries:
    r"""Implementation of the mass conservation equation. The pressure field
    is assumed to be staggered forward for each component, and will be staggered
    backward before being multiplied by the ambient density.

    Args:
      p (FourierSeries): The pressure field.
      u (FourierSeries): The velocity field.
      mass_source (object): The mass source.
      medium (Medium): The medium.
      c_ref (float): The reference sound speed. Used to calculate the k-space operator.
      dt (float): The time step. Used to calculate the k-space operator.
      params: The operator parameters.

    Returns:
      FourierSeries: The right hand side of the mass conservation equation.
    """

    if params == None:
        params = kspace_op(p.domain, c_ref, dt)

    dx = np.asarray(p.domain.dx)
    direction = -1

    k_vec = params["k_vec"]
    k_space_op = params["k_space_op"]
    rho0 = medium.density
    c0 = medium.sound_speed

    # Add shift to k vector
    shift_and_k_op = [
        1j * k * jnp.exp(1j * k * direction * delta / 2)
        for k, delta in zip(k_vec, dx)
    ]

    def single_grad(axis, u):
        Fu = jnp.fft.fftn(u)
        Fx = jnp.moveaxis(Fu, axis, -1)
        k_op = jnp.moveaxis(k_space_op, axis, -1)
        iku = jnp.moveaxis(Fx * shift_and_k_op[axis] * k_op, -1, axis)
        return jnp.fft.ifftn(iku).real

    du = jnp.stack(
        [single_grad(i, u.params[..., i]) for i in range(p.domain.ndim)],
        axis=-1)
    update = -p.replace_params(du) * rho0 + 2 * mass_source / (
        c0 * p.domain.ndim * dx)

    return update


def _has_attenuation(medium: Medium) -> bool:
    """Return True if medium specifies a non-zero attenuation field."""
    alpha = medium.attenuation
    # Field-typed attenuation always considered active (the user passed
    # something non-trivial); scalar attenuation must be strictly > 0.
    if isinstance(alpha, Field):
        return True
    try:
        return float(alpha) != 0.0
    except (TypeError, ValueError):
        return True  # tracer / weird type — assume active


def _anisotropic_absorption(medium, rho0_div_u, c_arr, domain, y):
    r"""Directional power-law loss from ``medium.attenuation_tensor``.

    Reuses the *stable* isotropic Treeby-Cox operator ``|k|^{y-2}`` (which
    **decays** with k for tissue ``y~1.1``) and modulates it by the direction-
    dependent attenuation ``alpha(theta_k) = k^T D k / |k|^2`` (the tensor
    contracted with the propagation direction) — so a wave along the fibre
    (low-eigenvalue axis) attenuates less than one across it, exactly the
    ``a_par cos^2(theta-phi) + a_perp sin^2(theta-phi)`` model.

    The tensor is packed ``(*N, n_comp)`` [diagonals then upper off-diagonals]
    with eigenvalues in the SAME dB/cm/MHz^y units as ``medium.attenuation``.
    **Spatially-varying** anisotropy (per-voxel fibre orientation) is supported:
    the tensor is contracted locally after the transform, and stability is kept by
    pairing each directional ``k_i k_j`` with the fractional ``|k|^{y-4}`` (net
    ``~|k|^{y-2}``, which decays for tissue y~1.1) — the raw ``d_i d_j`` (``|k|^2``)
    operator is unstable and is NOT used. Returns ``0.0`` when no tensor is set.
    """
    D = medium.attenuation_tensor
    if D is None:
        return 0.0
    D = jnp.asarray(D)
    ndim = len(domain.N)
    k_vec = [jnp.fft.fftfreq(n, dx) * 2.0 * jnp.pi for n, dx in zip(domain.N, domain.dx)]
    K = jnp.meshgrid(*k_vec, indexing="ij")
    k_mag = jnp.sqrt(sum(k ** 2 for k in K))
    # k^T D k * |k|^{y-2} = sum_ij D_ij * (k_i k_j |k|^{y-4}). Each k-space operator
    # k_i k_j |k|^{y-4} has magnitude ~|k|^{y-2}, which DECAYS with k for tissue
    # y~1.1 (stable, unlike the raw d_i d_j = |k|^2). D_ij is contracted LOCALLY
    # (per voxel) after the transform, so the attenuation tensor may vary in space
    # (per-voxel fibre orientation) while staying stable. Reduces exactly to the
    # homogeneous k^T D k / |k|^2 * |k|^{y-2} form for a uniform tensor.
    frac = jnp.where(k_mag > 0, k_mag ** (y - 4.0), 0.0)
    F = jnp.fft.fftn(rho0_div_u)

    def deriv(kfac):                                        # ifft(k_i k_j |k|^{y-4} F)
        return jnp.real(jnp.fft.ifftn(kfac * frac * F))

    acc = sum(D[..., i] * deriv(K[i] ** 2) for i in range(ndim))    # diagonal
    off = ndim
    for i in range(ndim):
        for j in range(i + 1, ndim):
            acc = acc + 2.0 * D[..., off] * deriv(K[i] * K[j])      # off-diagonal
            off += 1
    NP_PER_DB_PER_M = 100.0 / 8.685889638
    omega_ref = 2.0 * jnp.pi * 1.0e6
    tau = -2.0 * c_arr ** (y - 1.0)
    return tau * (NP_PER_DB_PER_M / (omega_ref ** y)) * acc


def absorbing_pressure_from_density(
    rho: FourierSeries,
    u: FourierSeries,
    medium: Medium,
    *,
    c_ref,
    dt,
    params=None,
) -> FourierSeries:
    r"""Treeby & Cox (2010) power-law-absorbing equation of state.

    Replaces the lossless ``p = c0**2 * sum(rho)`` constitutive relation with
    the fractional-Laplacian power-law-loss form (JASA 127(5):2741, eq. 11),
    discretised exactly as k-Wave's ``kspaceFirstOrder`` pressure update:

    .. math::
        p = c_0^2\Big(\rho
            + \tau\,(-\nabla^2)^{(y-2)/2}\,[\rho_0\,\nabla\!\cdot\!\mathbf u]
            - \eta\,(-\nabla^2)^{(y-1)/2}\,\rho\Big)

    with absorption / dispersion coefficients

    .. math::
        \tau = -2\,\alpha_0\,c_0^{\,y-1},\qquad
        \eta =  2\,\alpha_0\,c_0^{\,y}\,\tan(\pi y/2),

    where :math:`\alpha(\omega)=\alpha_0\,\omega^y` is the Np/m spatial
    attenuation and :math:`y=` ``medium.alpha_power``.

    **Why this and not a per-step decay of p.** This is a *constitutive*
    relation evaluated fresh from the persistent ``(rho, u)`` state every
    step — NOT a forward-Euler decay applied to the diagnostic pressure.
    Decaying ``p`` in place does not accumulate: the next step's
    ``pressure_from_density`` recomputes ``p`` from ``rho``, so the increment
    survives only one step (an O(dt^2) effect → ~zero bulk decay). The
    absorption term here is driven by the velocity divergence
    :math:`\rho_0\nabla\!\cdot\!\mathbf u = -\partial_t\rho`, which supplies
    the :math:`\partial/\partial t` of the Treeby-Cox loss operator and feeds
    the loss back into the persistent state; the dispersion term acts on
    :math:`\rho`. The factor of 2 in :math:`\tau,\eta` is the standard
    "loss in the equation of state only" convention, making a homogeneous
    plane wave decay at exactly :math:`\alpha(\omega)=\alpha_0\omega^y` per
    unit length.

    The :math:`(-\nabla^2)^{(y-2)/2}` operator (``|k|^{y-2}``) is singular at
    ``k=0`` for ``y<2``; that DC component is zeroed, matching k-Wave.

    Reduces exactly to the lossless ``c0**2 * sum(rho)`` EoS when
    ``medium.attenuation`` is zero or unset.

    Args:
      rho: acoustic density state (multi-component FourierSeries).
      u: particle-velocity state (used for the divergence rate term).
      medium: medium with ``sound_speed``, ``density``, ``attenuation``,
        ``alpha_power``.
      c_ref, dt, params: k-space operator parameters, forwarded to
        ``mass_conservation_rhs`` to obtain the velocity divergence.

    Returns:
      Pressure field (single-component FourierSeries).
    """
    rho_sum = sum_over_dims(rho)
    c0 = medium.sound_speed
    if not _has_attenuation(medium) and medium.attenuation_tensor is None:
        return (c0 ** 2) * rho_sum

    domain = rho.domain
    y = float(medium.alpha_power)

    c_arr = (
        c0.params[..., 0] if isinstance(c0, Field) else jnp.full(domain.N, float(c0))
    )

    alpha = medium.attenuation
    a_db = (
        alpha.params[..., 0]
        if isinstance(alpha, Field)
        else jnp.full(domain.N, float(alpha))
    )
    # dB/cm/MHz^y → Np·m⁻¹·(rad/s)⁻ʸ  (k-Wave db2neper convention).
    NP_PER_DB_PER_M = 100.0 / 8.685889638
    omega_ref = 2.0 * jnp.pi * 1.0e6  # rad/s at 1 MHz
    alpha_0 = a_db * NP_PER_DB_PER_M / (omega_ref ** y)

    tau = -2.0 * alpha_0 * (c_arr ** (y - 1.0))
    eta = 2.0 * alpha_0 * (c_arr ** y) * jnp.tan(jnp.pi * y / 2.0)

    # rho0 * div(u) = -(mass-conservation RHS with no source), summed over dims.
    # This is -∂ρ/∂t, the rate that supplies the ∂/∂t of the loss operator.
    mr = mass_conservation_rhs(rho, u, 0.0, medium, c_ref=c_ref, dt=dt, params=params)
    rho0_div_u = -sum_over_dims(mr).params[..., 0]
    rho_sum_arr = rho_sum.params[..., 0]

    # Fractional Laplacians (-∇²)^(p/2) → |k|^p, with the k=0 singularity zeroed.
    k_vec = [
        jnp.fft.fftfreq(n, dx) * 2.0 * jnp.pi for n, dx in zip(domain.N, domain.dx)
    ]
    K = jnp.stack(jnp.meshgrid(*k_vec, indexing="ij"))
    k_mag = jnp.sqrt(jnp.sum(K ** 2, axis=0))
    nabla1 = jnp.where(k_mag == 0, 0.0, k_mag ** (y - 2.0))  # absorption operator
    nabla2 = jnp.where(k_mag == 0, 0.0, k_mag ** (y - 1.0))  # dispersion operator

    absorb = tau * jnp.real(jnp.fft.ifftn(jnp.fft.fftn(rho0_div_u) * nabla1))
    disp = eta * jnp.real(jnp.fft.ifftn(jnp.fft.fftn(rho_sum_arr) * nabla2))

    # Absorption-only mode (mirrors k-Wave's alpha_mode="no_dispersion"): drop the
    # Kramers-Kronig phase-velocity correction, keep the power-law amplitude loss.
    import os as _os
    if _os.environ.get("JWAVE_ABSORPTION_ONLY"):
        disp = 0.0

    # Anisotropic (directional) attenuation from the optional attenuation tensor.
    absorb_aniso = _anisotropic_absorption(medium, rho0_div_u, c_arr, domain, y)
    p_arr = (c_arr ** 2) * (rho_sum_arr + absorb + absorb_aniso - disp)
    return rho_sum.replace_params(p_arr[..., jnp.newaxis])


@operator
def pressure_from_density(rho: Field, medium: Medium, *, params=None) -> Field:
    r"""Calculate pressure from acoustic density given by the raw output of the
    timestepping scheme.

    Args:
      rho (Field): The density field.
      medium (Medium): The medium.
      params: The operator parameters. **Unused**

    Returns:
      Field: The pressure field.
    """
    rho_sum = sum_over_dims(rho)
    c0 = medium.sound_speed
    return (c0**2) * rho_sum


@operator
def wave_propagation_symplectic_step(
    p: Linear,
    u: Linear,
    rho: Linear,
    medium: Medium,
    sources: Union[None, Sources],
    pmls: Dict,
    *,
    step: Union[int, object],
    c_ref=Union[None, object],
    dt=Union[None, object],
    params=None,
) -> Tuple[Linear, Linear, Linear]:

    # Evaluate mass source
    if sources is None:
        mass_src_field = 0.0
    else:
        mass_src_field = sources.on_grid(step)

    # Calculate momentum conservation equation
    du = momentum_conservation_rhs(p, u, medium, c_ref, dt)
    pml_u = pmls["pml_u"]
    u = pml_u * (pml_u * u + dt * du)

    # Calculate mass conservation equation
    drho = mass_conservation_rhs(p, u, mass_src_field, medium, c_ref, dt)
    pml_rho = pmls["pml_rho"]
    rho = pml_rho * (pml_rho * rho + dt * drho)

    # Update pressure
    p = pressure_from_density(rho, medium)

    # Return updated fields
    return [p, u, rho]


def ongrid_wave_prop_params(
    medium: OnGrid,
    time_axis: TimeAxis,
    *,
    settings: TimeWavePropagationSettings,
    **kwargs,
):
    # Check which elements of medium are a field
    x = [
        x for x in [medium.sound_speed, medium.density, medium.attenuation]
        if isinstance(x, Field)
    ][0]

    dt = time_axis.dt

    # Use settings to determine reference sound speed
    c_ref = settings.c_ref(medium)

    # Making PML on grid for rho and u
    def make_pml(staggering=0.0):
        pml_grid = td_pml_on_grid(medium,
                                  dt,
                                  c0=c_ref,
                                  dx=medium.domain.dx[0],
                                  coord_shift=staggering)
        pml = x.replace_params(pml_grid)
        return pml

    pml_rho = make_pml()
    pml_u = make_pml(staggering=0.5)

    return {
        "pml_rho": pml_rho,
        "pml_u": pml_u,
        "c_ref": c_ref,
    }


@operator(init_params=ongrid_wave_prop_params)
def simulate_wave_propagation(
    medium: Medium[OnGrid],
    time_axis: TimeAxis,
    *,
    settings: TimeWavePropagationSettings = TimeWavePropagationSettings(),
    sources=None,
    sensors=None,
    u0=None,
    p0=None,
    params=None,
):
    r"""Simulate the wave propagation operator.

    Args:
      medium (OnGridOrScalars): The medium.
      time_axis (TimeAxis): The time axis.
      sources (Any): The source terms. It can be any jax traceable object that
        implements the method `sources.on_grid(n)`, which returns the source
        field at the nth time step.
      sensors (Any): The sensor terms. It can be any jax traceable object that
        can be called as `sensors(p,u,rho)`, where `p` is the pressure field,
        `u` is the velocity field, and `rho` is the density field. The return
        value of this function is the recorded field. If `sensors` is not
        specified, the recorded field is the entire pressure field.
      u0 (Field): The initial velocity field. If `None`, the initial velocity
        field is set depending on the `p0` value, such that `u(t=0)=0`. Note that
        the velocity field is staggered forward by half time step relative to the
        pressure field.
      p0 (Field): The initial pressure field. If `None`, the initial pressure
        field is set to zero.
      checkpoint (bool): Whether to checkpoint the simulation at each time step.
        See [jax.checkpoint](https://jax.readthedocs.io/en/latest/_autosummary/jax.checkpoint.html)
      smooth_initial (bool): Whether to smooth the initial conditions.
      params: The operator parameters.

    Returns:
      Any: The recording of the sensors at each time step.
    """

    # Default sensors simply return the presure field
    if sensors is None:
        sensors = lambda p, u, rho: p

    # Setup parameters
    output_steps = jnp.arange(0, time_axis.Nt, 1)
    dt = time_axis.dt

    # Get parameters
    c_ref = params["c_ref"]
    pml_rho = params["pml_rho"]
    pml_u = params["pml_u"]

    # Initialize variables
    shape = tuple(list(medium.domain.N) + [
        len(medium.domain.N),
    ])
    shape_one = tuple(list(medium.domain.N) + [
        1,
    ])
    if u0 is None:
        u0 = pml_u.replace_params(jnp.zeros(shape))
    else:
        assert u0.dim == len(medium.domain.N)
    if p0 is None:
        p0 = pml_rho.replace_params(jnp.zeros(shape_one))
    else:
        if settings.smooth_initial:
            p0_params = p0.params[..., 0]
            p0_params = jnp.expand_dims(smooth(p0_params), -1)
            p0 = p0.replace_params(p0_params)

        # Force u(t=0) to be zero accounting for time staggered grid
        u0 = -dt * momentum_conservation_rhs(
            p0, u0, medium, c_ref=c_ref, dt=dt) / 2

    # Initialize acoustic density
    rho = (p0.replace_params(
        jnp.stack([p0.params[..., i]
                   for i in range(p0.domain.ndim)], axis=-1)) / p0.domain.ndim)
    rho = rho / (medium.sound_speed**2)

    # define functions to integrate
    fields = [p0, u0, rho]

    def scan_fun(fields, n):
        p, u, rho = fields
        if sources is None:
            mass_src_field = 0.0
        else:
            mass_src_field = sources.on_grid(n)

        du = momentum_conservation_rhs(p, u, medium, c_ref=c_ref, dt=dt)
        u = pml_u * (pml_u * u + dt * du)

        drho = mass_conservation_rhs(p,
                                     u,
                                     mass_src_field,
                                     medium,
                                     c_ref=c_ref,
                                     dt=dt)
        rho = pml_rho * (pml_rho * rho + dt * drho)

        p = pressure_from_density(rho, medium)
        return [p, u, rho], sensors(p, u, rho)

    if settings.checkpoint:
        scan_fun = jax_checkpoint(scan_fun)

    logger.debug("Starting simulation using generic OnGrid code")
    _, ys = scan(scan_fun, fields, output_steps)

    return ys


def fourier_wave_prop_params(
    medium: Medium[FourierSeries],
    time_axis: TimeAxis,
    *,
    settings: TimeWavePropagationSettings,
    **kwargs,
):
    dt = time_axis.dt

    # Use settings to determine reference sound speed
    c_ref = settings.c_ref(medium)

    # Making PML on grid for rho and u
    def make_pml(staggering=0.0):
        pml_grid = td_pml_on_grid(medium,
                                  dt,
                                  c0=c_ref,
                                  dx=medium.domain.dx[0],
                                  coord_shift=staggering)
        pml = FourierSeries(pml_grid, medium.domain)
        return pml

    pml_rho = make_pml()
    pml_u = make_pml(staggering=0.5)

    # Get k-space operator
    fourier = kspace_op(medium.domain, c_ref, dt)

    return {
        "pml_rho": pml_rho,
        "pml_u": pml_u,
        "fourier": fourier,
        "c_ref": c_ref
    }


@operator(init_params=fourier_wave_prop_params)
def simulate_wave_propagation(
    medium: Medium[FourierSeries],
    time_axis: TimeAxis,
    *,
    settings: TimeWavePropagationSettings = TimeWavePropagationSettings(),
    sources=None,
    sensors=None,
    u0=None,
    p0=None,
    params=None,
):
    r"""Simulates the wave propagation operator using the PSTD method. This
    implementation is equivalent to the `kspaceFirstOrderND` function in the
    k-Wave Toolbox.

    Args:
      medium (FourierOrScalars): The medium.
      time_axis (TimeAxis): The time axis.
      sources (Any): The source terms. It can be any jax traceable object that
        implements the method `sources.on_grid(n)`, which returns the source
        field at the nth time step.
      sensors (Any): The sensor terms. It can be any jax traceable object that
        can be called as `sensors(p,u,rho)`, where `p` is the pressure field,
        `u` is the velocity field, and `rho` is the density field. The return
        value of this function is the recorded field. If `sensors` is not
        specified, the recorded field is the entire pressure field.
      u0 (Field): The initial velocity field. If `None`, the initial velocity
        field is set depending on the `p0` value, such that `u(t=0)=0`. Note that
        the velocity field is staggered forward by half time step relative to the
        pressure field.
      p0 (Field): The initial pressure field. If `None`, the initial pressure
        field is set to zero.
      checkpoint (CheckpointType): The kind of checkpointing to use for the
        simulation. See `CheckpointType` and `ScanCheckpoint` for more details.
      smooth_initial (bool): Whether to smooth the initial conditions.
      params: The operator parameters.

    Returns:
      Any: The recording of the sensors at each time step.
    """
    # Default sensors simply return the presure field
    if sensors is None:
        sensors = lambda p, u, rho: p

    # Setup parameters
    output_steps = jnp.arange(0, time_axis.Nt, 1)
    dt = time_axis.dt

    # Get parameters
    c_ref = params["c_ref"]
    pml_rho = params["pml_rho"]
    pml_u = params["pml_u"]

    # Initialize variables
    shape = tuple(list(medium.domain.N) + [
        len(medium.domain.N),
    ])
    shape_one = tuple(list(medium.domain.N) + [
        1,
    ])
    if u0 is None:
        u0 = pml_u.replace_params(jnp.zeros(shape))
    else:
        assert u0.dim == len(medium.domain.N)
    if p0 is None:
        p0 = pml_rho.replace_params(jnp.zeros(shape_one))
    else:
        if settings.smooth_initial:
            p0_params = p0.params[..., 0]
            p0_params = jnp.expand_dims(smooth(p0_params), -1)
            p0 = p0.replace_params(p0_params)

        # Force u(t=0) to be zero accounting for time staggered grid
        u0 = (-dt * momentum_conservation_rhs(
            p0, u0, medium, c_ref=c_ref, dt=dt, params=params["fourier"]) / 2)

    # Initialize acoustic density
    rho = (p0.replace_params(
        jnp.stack([p0.params[..., i]
                   for i in range(p0.domain.ndim)], axis=-1)) / p0.domain.ndim)
    rho = rho / (medium.sound_speed**2)

    # define functions to integrate
    fields = [p0, u0, rho]

    def scan_fun(fields, n):
        p, u, rho = fields
        if sources is None:
            mass_src_field = 0.0
        else:
            mass_src_field = sources.on_grid(n)

        du = momentum_conservation_rhs(p,
                                       u,
                                       medium,
                                       c_ref=c_ref,
                                       dt=dt,
                                       params=params["fourier"])
        u = pml_u * (pml_u * u + dt * du)

        drho = mass_conservation_rhs(p,
                                     u,
                                     mass_src_field,
                                     medium,
                                     c_ref=c_ref,
                                     dt=dt,
                                     params=params["fourier"])
        rho = pml_rho * (pml_rho * rho + dt * drho)

        # Treeby-Cox power-law absorbing equation of state (reduces to the
        # lossless c0**2*sum(rho) when attenuation==0). The loss is folded into
        # the constitutive p(rho,u) relation each step rather than decaying the
        # diagnostic pressure in place — the latter never accumulates because
        # pressure_from_density recomputes p from rho on the following step.
        p = absorbing_pressure_from_density(
            rho, u, medium, c_ref=c_ref, dt=dt, params=params["fourier"])
        return [p, u, rho], sensors(p, u, rho)

    # Define the scanning function according to the checkpoint type
    if settings.checkpoint:
        scan_fun = jax_checkpoint(scan_fun)

    logger.debug("Starting simulation using FourierSeries code")
    _, ys = scan(scan_fun, fields, output_steps)

    return ys


if __name__ == "__main__":
    pass
