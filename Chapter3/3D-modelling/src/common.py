"""
common.py -- Shared utilities for 3D acoustic FWI.

Contains:
  - FD coefficient functions  (from wave_common.py)
  - PML tapering helper       (from signal_func.py)
  - Array / grid utilities    (from wave_common.py)
  - 3D FD operator builder    (from wave_common.py)
  - CuPy ElementwiseKernels   (from wave_numba.py)
  - CUDA kernel loaders       (from wave_libary1.py)
"""

import sys, os, math
import numpy as np
import cupy  as cp
from math import comb
from fractions import Fraction
from itertools import product




def candidate_block_func(target: 'int | list[int]' = 512):
    
    targets = set(target if isinstance(target, list) else [target])
    
    candidate_block_list = [blk for blk in product([2, 4, 8, 16, 32], repeat=3)
            if blk[0] * blk[1] * blk[2] in targets]
    
    return candidate_block_list

# -----------------------------------------------------------------------------
# FD coefficient functions
# -----------------------------------------------------------------------------
def FD_second_derivative_coeff(method=0, order=10, dtype=np.float32):
    '''
    method=0:   tayler expansion for coefficent, references: Determination of finite-difference weights using scaled binomial windows, Chunlei Chu 1 and Paul L. Stoffa 2

    method=1:   zhang and Yao (2009), geophysics

    method=2:   Reducing error accumulation of optimized finite-difference scheme using the minimum norm, Zhongzheng Miao 1 and Jinhai Zhang 2, GEOPHYSICS, VOL. 85, NO. 5 (SEPTEMBER-OCTOBER 2020); P  T275–T291
    '''
    if order % 2 !=0:
        print("Error: The order is not even.")
        sys.exit(1)

    coeff_arr = np.zeros(order//2+1, dtype=np.float32);

    if method == 0:

        for n in range(1, order//2+1):
            coe1         = comb(order, order//2+n);
            coe2         = comb(order, order//2);
            W_n_N        = coe1/coe2;
            coeff_arr[n] = -2/n/n * np.cos(n*np.pi) * W_n_N;

        coeff_arr[0] = 0 - 2*np.sum(coeff_arr);

    if method == 1:
        if order== 2:
            coeff_arr[1] = +1

        elif order== 4:
            coeff_arr[1] = +1.37106192
            coeff_arr[2] = -0.09322459


        elif order==6:
            coeff_arr[1] = +1.57500756
            coeff_arr[2] = -0.18267338
            coeff_arr[3] = +0.01742643

        elif order==8:
            coeff_arr[1] = +1.70507669
            coeff_arr[2] = -0.25861812
            coeff_arr[3] = +0.04577745
            coeff_arr[4] = -0.00523630

        elif order==10:
            coeff_arr[1] = +1.77642739
            coeff_arr[2] = -0.30779013
            coeff_arr[3] = +0.07115999
            coeff_arr[4] = -0.01422784
            coeff_arr[5] = +0.00168305

        elif order==12:
            coeff_arr[1] = +1.83730507
            coeff_arr[2] = -0.35408741
            coeff_arr[3] = +0.09988277
            coeff_arr[4] = -0.02817135
            coeff_arr[5] = +0.00653900
            coeff_arr[6] = -0.00092547

        elif order==14:
            coeff_arr[1] = +1.87636137
            coeff_arr[2] = -0.38612121
            coeff_arr[3] = +0.12263042
            coeff_arr[4] = -0.04190565
            coeff_arr[5] = +0.01330243
            coeff_arr[6] = -0.00344731
            coeff_arr[7] = +0.00055985

        elif order==16:
            coeff_arr[1] = +1.89789462
            coeff_arr[2] = -0.40456799
            coeff_arr[3] = +0.13676734
            coeff_arr[4] = -0.05150324
            coeff_arr[5] = +0.01893502
            coeff_arr[6] = -0.00619345
            coeff_arr[7] = +0.00159455
            coeff_arr[8] = -0.00020980

        else:
            print("order must be less 16")
            sys.exit(1)

        coeff_arr[0] = 0 - 2*np.sum(coeff_arr)


    if method == 2:

        if order== 2:
            coeff_arr[1] = +1

        elif order== 4:
            coeff_arr[1] = +1.36849466
            coeff_arr[2] = -0.09250358


        elif order==6:
            coeff_arr[1] = +1.57002351
            coeff_arr[2] = -0.18029126
            coeff_arr[3] = +0.01689178

        elif order==8:
            coeff_arr[1] = +1.69500160
            coeff_arr[2] = -0.25237286
            coeff_arr[3] = +0.04318410
            coeff_arr[4] = -0.00467736

        elif order==10:
            coeff_arr[1] = +1.77605293
            coeff_arr[2] = -0.30760563
            coeff_arr[3] = +0.07113517
            coeff_arr[4] = -0.01428477
            coeff_arr[5] = +0.00173138

        elif order==12:
            coeff_arr[1] = +1.83028226
            coeff_arr[2] = -0.34862082
            coeff_arr[3] = +0.09635125
            coeff_arr[4] = -0.02636447
            coeff_arr[5] = +0.00586305
            coeff_arr[6] = -0.00078397

        elif order==14:
            coeff_arr[1] = +1.86784273
            coeff_arr[2] = -0.37905046
            coeff_arr[3] = +0.11750996
            coeff_arr[4] = -0.03872739
            coeff_arr[5] = +0.01167996
            coeff_arr[6] = -0.00281204
            coeff_arr[7] = +0.00041066

        elif order==16:
            coeff_arr[1] = +1.89465931
            coeff_arr[2] = -0.40181229
            coeff_arr[3] = +0.13471016
            coeff_arr[4] = -0.05014533
            coeff_arr[5] = +0.01819832
            coeff_arr[6] = -0.00588168
            coeff_arr[7] = +0.00151336
            coeff_arr[8] = -0.00023904

        else:
            print("order must be less 16")
            sys.exit(1)


        coeff_arr[0] = 0 - 2*np.sum(coeff_arr)

    return coeff_arr





def FD_first_derivative_coeff_stagger(method=0, order=10, dtype=np.float32):
    '''
    method=0:   tayler expansion for coefficent, references: Determination of finite-difference weights using scaled binomial windows, Chunlei Chu 1 and Paul L. Stoffa 2
    method=1:
    method=2:
    '''
    if order % 2 !=0:
        print("Error: The order is not even.")
        sys.exit(1)  # 1 是一个非零的退出状态码，表示异常退出

    coeff_arr = np.zeros(order//2+1, dtype=np.float32);

    if method == 0:
        if   order == 2:
            coeff_arr[1] = 1;
        elif order == 4:
            coeff_arr[1] = +1.0*9/8;
            coeff_arr[2] = -1.0 /24;
        else:
            for n in range(1, order//2 +1 ):
                coe1         = (order - 1) / np.power(2, 2*order-3);
                coe2         = comb(order-3, (order-2)//2);
                coe3         = comb(order-1, order//2-1+n);
                W_n_N        = coe1*coe2*coe3;
                s1           = -1.0 * np.sin((1/2 - n) * np.pi);
                s2           = np.power(0.5-n, 2);

                coeff_arr[n] = s1/s2*W_n_N;

    return coeff_arr



def FD_first_derivative_coeff_standard(method=0, order=10, dtype=np.float32):
    '''
    method=0:   tayler expansion for coefficent, references: Determination of finite-difference weights using scaled binomial windows, Chunlei Chu 1 and Paul L. Stoffa 2
    method=1:
    method=2:
    '''
    if order % 2 !=0:
        print("Error: The order is not even.")
        sys.exit(1)  # 1 是一个非零的退出状态码，表示异常退出

    coeff_arr = np.zeros(order//2+1, dtype=np.float32);

    if method == 0:

        for n in range(1, order//2 +1 ):
            coe1         = comb(order, order//2+n);
            coe2         = comb(order, order//2);
            W_n_N        = coe1/coe2;
            coeff_arr[n] = -1/n * np.cos(n*np.pi) * W_n_N;

    return coeff_arr




def Tn_derivative_at_1_way1(n: int, j: int) -> Fraction:
    r"""
    Compute T_n^{(j)}(1) using the product form:

        T_n^{(j)}(1) = Π_{k=0}^{j-1} (n^2 - k^2) / (2k + 1)

    Parameters
    ----------
    n : int
        Polynomial degree n ≥ 0
    j : int
        Derivative order j ≥ 0

    Returns
    -------
    Fraction
        Exact rational value of T_n^{(j)}(1)
    """
    if j <= 0:
        output = Fraction(1, 1)
    else:
        output = Fraction(   math.prod(  Fraction(n**2 - k**2, 2*k + 1) for k in range(0, j)  )  )
    return output


def Tn_derivative_at_1_way2(n, j):
    """Return T_n^{(j)}(1) as an exact Fraction"""
    if j == 0:
        return Fraction(1, 1)
    num = n * n
    for m in range(1, j):
        num *= (n * n - m * m)
    double_fact = 1
    for k in range(1, 2 * j, 2):  # (2j-1)!!
        double_fact *= k
    return Fraction(num, double_fact)



def _phi_poly(M: int):
    """
    Phi_M(z) = sum_{m=1..M} z^m / (2m)!
    返回长度 M+1 的多项式系数列表（0..M次），系数为 Fraction
    """
    coeff = [Fraction(0, 1)] * (M + 1)
    for m in range(1, M + 1):
        coeff[m] = Fraction(1, math.factorial(2 * m))
    return coeff

def _poly_mul_trunc(a, b, max_deg: int):
    """
    多项式相乘并截断到 max_deg，系数为 Fraction
    输入 a,b 为系数列表（index = 幂次）
    """
    out = [Fraction(0, 1)] * (max_deg + 1)
    da, db = len(a) - 1, len(b) - 1
    imax = min(da, max_deg)
    for i in range(imax + 1):
        ai = a[i]
        if ai == 0:
            continue
        jmax = min(db, max_deg - i)
        for j in range(jmax + 1):
            out[i + j] += ai * b[j]
    return out

def _poly_pow_trunc(base, power: int, max_deg: int):
    """
    计算 base(z)^power 并截断到 max_deg（幂二分法），系数为 Fraction
    base 为系数列表
    """
    # 单位多项式 1
    res = [Fraction(0, 1)] * (max_deg + 1)
    res[0] = Fraction(1, 1)
    if power == 0:
        return res
    b = base[:]  # copy
    p = power
    while p > 0:
        if p & 1:
            res = _poly_mul_trunc(res, b, max_deg)
        p >>= 1
        if p:
            b = _poly_mul_trunc(b, b, max_deg)
    return res

def FD_multiple_angle_formula_2cos_with_even_order_taylor_coeff(
        n: int,
        order_even: int,
        abs_bool: bool = True,
        scale: float = 2.0,
        np_array_bool: bool = False,
    ):
    r"""
    计算在偶数截断阶 order_even（=2,4,6,8,...）下的多倍角系数 c_n(i)（精确分数）：
        cos x ≈ Σ_{i=0}^{(order_even/2)*n} c_n(i) x^{2i}

    统一公式：
        c_n(i) =
            (-1)^i / n^{2i} * Σ_{j=ceil(i/M)}^{min(i, n)}
                T_n^{(j)}(1) * [z^i] (Φ_M(z))^j / j!,
        其中 M = order_even/2,  Φ_M(z) = Σ_{m=1}^{M} z^m / (2m)!.
    """
    if n <= 0 or int(n) != n:
        raise ValueError("n must be a positive integer.")
    if order_even <= 0 or int(order_even) != order_even or (order_even % 2 != 0):
        raise ValueError("order_even must be a positive even integer (2,4,6,8,...)")

    M     = order_even // 2
    max_i = M * n  # 最高 i
    Phi   = _phi_poly(M)  # 需要已定义的 _phi_poly(M)
    coeffs = [Fraction(0, 1)] * (max_i + 1)

    # 预计算 (Φ_M)^j，j 到 min(max_i, n)
    j_max = min(max_i, n)
    phi_powers = {0: [Fraction(1, 1)] + [Fraction(0, 1)] * max_i}
    for j in range(1, j_max + 1):
        phi_powers[j] = _poly_pow_trunc(Phi, j, max_i)  # 需要已定义的 _poly_pow_trunc

    for i in range(0, max_i + 1):
        s = Fraction(0, 1)
        j_min = (i + M - 1) // M if i > 0 else 0  # ceil(i/M)
        j_lim = min(i, n)
        for j in range(j_min, j_lim + 1):
            Tdj = Tn_derivative_at_1_way1(n, j)     # 需要已定义
            if Tdj == 0:
                continue
            coeff_z_i = phi_powers[j][i] if i < len(phi_powers[j]) else Fraction(0, 1)
            if coeff_z_i == 0:
                continue
            s += Tdj * coeff_z_i / math.factorial(j)

        ci = (Fraction(-1, 1) if (i % 2) else Fraction(1, 1)) * s * Fraction(1, n ** (2 * i))
        coeffs[i] = abs(ci) if abs_bool else ci

    if scale:
        scale_frac = Fraction(scale).limit_denominator()
        coeffs = [scale_frac * c for c in coeffs]

    if np_array_bool:
        coeffs = np.asarray(coeffs, dtype=np.float32)

    return coeffs


def com_stability_condition_acoustic(c_max, coe_2_d, FD_order, TIME_order,
                                      dx, dy, dz, dt,
                                      SP_bool=False, dims=3,
                                      log_file="") -> float:
    """
    Maximum stable time step for the acoustic wave equation.

    References
    ----------
    Araujo & Pestana 2019 (multiple-angle formula + Taylor expansion)
    Liu 2014, eq. 17      (sum-of-coefficients criterion)
    Pestana & Araujo 2019 (eq. 33, recommend_time_order)

    Parameters
    ----------
    c_max      : float  maximum velocity [m/s]
    coe_2_d    : array  FD 2nd-derivative coefficients (length radius+1),
                        numpy or cupy
    FD_order   : int    spatial FD order
    TIME_order : int    temporal accuracy order
                        (1 for standard 2nd-order leapfrog)
    dx, dy, dz : float  grid spacings [m]
    dt         : float  current time step [s]
                        (used only to compute recommend_time_order)
    SP_bool    : bool   True = pseudospectral (sum_coe = pi^2)
    dims       : int    2 or 3
    log_file   : str    optional log file path (append mode)

    Returns
    -------
    interval_t_max : float  maximum stable dt [s]
    """
    xp = cp.get_array_module(coe_2_d)

    kx_max = xp.pi / dx
    kz_max = xp.pi / dz

    if dims == 3:
        ky_max        = xp.pi / dy
        k_max         = xp.sqrt(kx_max**2 + ky_max**2 + kz_max**2)
        d_d_d_d_recip = 1.0/dx/dx + 1.0/dy/dy + 1.0/dz/dz
    else:
        k_max         = xp.sqrt(kx_max**2 + kz_max**2)
        d_d_d_d_recip = 1.0/dx/dx + 1.0/dz/dz

    recommend_time_order = int(0.5 * c_max * float(k_max) * dt) + 1

    if not SP_bool:
        # Liu 2014 eq. 17: weighted sum of absolute FD coefficients
        sum_coe_2_d = (2.0 * xp.sum(xp.abs(coe_2_d[1:FD_order]))
                       + xp.abs(coe_2_d[0]))
    else:
        # pseudospectral limit (A recipe for stability of FD wave computations)
        sum_coe_2_d = xp.pi * xp.pi

    interval_t_max = (2.0 * TIME_order / c_max
                      * xp.sqrt(1.0 / d_d_d_d_recip / sum_coe_2_d))

    if log_file:
        msg = (f"recommend TIME_order={recommend_time_order}\n"
               f"sum_coe_2_d={float(sum_coe_2_d):.6f}  c_max={c_max:.1f}  "
               f"kx_max={float(kx_max):.4f}  kz_max={float(kz_max):.4f}  "
               f"k_max={float(k_max):.4f}\n"
               f"interval_t_max={float(interval_t_max):.6e} s\n")
        with open(log_file, 'a') as fh:
            fh.write(msg)

    return float(interval_t_max)


def dt_CFL_acoustic(c_max: float,
                    FD_order: int,
                    d_list: list,
                    SP_bool: bool = False,
                    coe_2_d = None,
                    FD_coemethod: int = 0) -> float:
    """
    CFL stable time step for 2nd-order-in-time acoustic FD / pseudospectral.

    Uses Liu 2014 (eq. 17) sum-of-coefficients criterion with fixed
    TIME_order=1 (standard 2nd-order leapfrog).

    Parameters
    ----------
    c_max        : float  maximum velocity [m/s]
    FD_order     : int    spatial FD order (even, e.g. 4/8/10/12);
                          ignored when SP_bool=True
    d_list       : list   grid spacings [m]
                          [dx]         -> 1-D
                          [dx, dz]     -> 2-D
                          [dx, dy, dz] -> 3-D
    SP_bool      : bool   True = pseudospectral (sum_coe = pi^2)
    FD_coemethod : int    coefficient method for FD_second_derivative_coeff
                          (0=Taylor, 1=Zhang&Yao, 2=Miao&Zhang)

    Returns
    -------
    dt_max : float  maximum stable time step [s]
    """
    d_sum_recip = sum(1.0 / d / d for d in d_list)

    if SP_bool:
        sum_coe = np.pi * np.pi
    else:
        coe     = coe_2_d if coe_2_d is not None else FD_second_derivative_coeff(FD_coemethod, FD_order)
        sum_coe = float(2.0 * np.sum(np.abs(coe[1:])) + np.abs(coe[0]))

    return 2.0 / c_max * np.sqrt(1.0 / d_sum_recip / sum_coe)


# -----------------------------------------------------------------------------
# PML tapering helper
# -----------------------------------------------------------------------------

def generate_1D_array_with_tapering(center_value, flat_width, left_length, right_length, decay_power=1, decay_type="cos", tapering_or_not=False, module=cp):
    '''
    Usage:
    att_x1 = generate_1D_array_with_tapering(center_value=0, flat_width=200, left_length=100, right_length=100, decay_power=1, decay_type="cos", tapering_or_not=False, module=cp);
    PF.plot_graph([att_x1, ], output_name="att_x1.eps")  ###for abc1

    att_x2 = generate_1D_array_with_tapering(center_value=1, flat_width=200, left_length=100, right_length=100, decay_power=1, decay_type="cos", tapering_or_not=True, module=cp);
    PF.plot_graph([att_x2, ], output_name="att_x2.eps")   ###for abc2
    
    '''
    length      = flat_width + left_length + right_length; ##
    
    
    middle_arr    = module.zeros(flat_width, dtype=module.float32);
    middle_arr[:] = center_value;
    
    indices1     = module.arange(left_length);
    indices2     = module.arange(right_length);
    
    if    decay_type=="cos":
        left_arr     = module.power(module.cos(indices1/left_length * module.pi/2), decay_power)
        left_arr     = module.flip(left_arr)

        right_arr    = module.power(module.cos(indices2/right_length * module.pi/2), decay_power)
    elif  decay_type=="linear":
        left_arr     = module.power(indices1/left_length, decay_power)
        right_arr    = module.power(indices2/right_length, decay_power)
        
        right_arr    = module.flip(right_arr)  
        
    if tapering_or_not:
        output_arr  =   module.concatenate((left_arr, middle_arr, right_arr), axis=0)
        
    else:
        output_arr  =   module.concatenate((module.flip(left_arr), middle_arr, module.flip(right_arr)), axis=0)
        
    return output_arr.astype(module.float32)  

    
def generate_1D_array_with_tapering_with_constant(center_value, flat_width, left_length, right_length, constant_left_length=0, constant_left_value=0, constant_right_length=0, constant_right_value=0, decay_power=1, decay_type="cos", tapering_or_not=False, module=cp):
    '''
    Generate a 1D array with a central flat region, optional tapering on both sides, 
    and optional constant regions on the left and right.
    
    Parameters:
    center_value: float
        Value for the central flat region.
    flat_width: int
        Number of elements in the central flat region.
    left_length: int
        Number of elements for the left tapering region.
    right_length: int
        Number of elements for the right tapering region.
    constant_left_length: int, optional
        Number of constant elements to add on the left.
    constant_left_value: float, optional
        Value of the constant elements added on the left.
    constant_right_length: int, optional
        Number of constant elements to add on the right.
    constant_right_value: float, optional
        Value of the constant elements added on the right.
    decay_power: float, optional
        Power to which the tapering function is raised.
    decay_type: str, optional
        Type of tapering: "cos" (cosine) or "linear".
    tapering_or_not: bool, optional
        If True, apply tapering directly; otherwise, flip the tapering values.
    module: cp or np, optional
        The numerical module to use, either CuPy (cp) or NumPy (np).

    Returns:
    A 1D array with the specified tapering, constant regions, and center value.
    '''
    # Calculate total length
    length = flat_width + left_length + right_length + constant_left_length + constant_right_length

    # Create the middle flat region
    middle_arr = module.zeros(flat_width, dtype=module.float32)
    middle_arr[:] = center_value

    # Create indices for tapering
    indices1 = module.arange(left_length)
    indices2 = module.arange(right_length)

    # Calculate tapering for left and right
    if decay_type == "cos":
        left_arr = module.power(module.cos(indices1 / left_length * module.pi / 2), decay_power)
        left_arr = module.flip(left_arr)
        right_arr = module.power(module.cos(indices2 / right_length * module.pi / 2), decay_power)
    elif decay_type == "linear":
        left_arr = module.power(indices1 / left_length, decay_power)
        right_arr = module.power(indices2 / right_length, decay_power)
        right_arr = module.flip(right_arr)
    
    # Apply tapering or flip
    if tapering_or_not:
        tapered_arr = module.concatenate((left_arr, middle_arr, right_arr), axis=0)
    else:
        tapered_arr = module.concatenate((module.flip(left_arr), middle_arr, module.flip(right_arr)), axis=0)
    
    # Add constant region on the left if specified
    if constant_left_length > 0:
        constant_left_arr = module.full(constant_left_length, constant_left_value, dtype=module.float32)
        tapered_arr = module.concatenate((constant_left_arr, tapered_arr), axis=0);
    
    # Add constant region on the right if specified
    if constant_right_length > 0:
        constant_right_arr = module.full(constant_right_length, constant_right_value, dtype=module.float32);
        tapered_arr = module.concatenate((tapered_arr, constant_right_arr), axis=0);
    
    return module.ascontiguousarray(tapered_arr.astype(module.float32))


def cuda_record_time_dict(time_dict, key, start_event, end_event, cpu_start_time=None, cpu_end_time=None):
    """Accumulate GPU elapsed time (and optionally CPU elapsed time) into time_dict."""
    end_event.synchronize()
    elapsed_time_ms     = cp.cuda.get_elapsed_time(start_event, end_event)
    cuda_elapsed_time_s = elapsed_time_ms / 1000.0

    time_dict[key] = time_dict.get(key, 0.0) + cuda_elapsed_time_s

    if cpu_start_time is not None and cpu_end_time is not None:
        elapsed_time = cpu_end_time - cpu_start_time
        cpu_key = key + '-cpu_time'
        time_dict[cpu_key] = time_dict.get(cpu_key, 0.0) + elapsed_time


def cpu_record_time_dict(time_dict, key, start_time, end_time):
    """Accumulate CPU elapsed time (seconds) into time_dict."""
    time_dict[key] = time_dict.get(key, 0.0) + (end_time - start_time)

# -----------------------------------------------------------------------------
# Array / grid utilities
# -----------------------------------------------------------------------------

def allocate_N_Narray(shape: list, module=cp, N: int = 1) -> list:
    """Allocate N zero arrays of the given shape in the given module."""
    return [module.zeros(shape, dtype=module.float32) for _ in range(N)]


def cal_grid_reverse(dims: list, block: tuple) -> tuple:
    """
    Return the CUDA grid tuple for a dims=[nz, ny, nx] / dims=[nz, nx] array,
    reversing the axis order so the kernel's (ix, iy, iz) loops match.
    """
    if len(dims) == 3:
        nz, ny, nx = dims
        return (
            (nx + block[0] - 1) // block[0],
            (ny + block[1] - 1) // block[1],
            (nz + block[2] - 1) // block[2],
        )
    elif len(dims) == 2:
        nz, nx = dims
        return (
            (nx + block[0] - 1) // block[0],
            (nz + block[1] - 1) // block[1],
        )
    else:
        raise ValueError(f"dims must be 2-D or 3-D, got {dims}")


def expand_ND_with_boundary_cp(arr: cp.ndarray, pad_list: list) -> cp.ndarray:
    """
    Edge-pad a CuPy array.

    pad_list : [ [before0, after0], [before1, after1], ... ]
    """
    assert len(pad_list) == arr.ndim
    pad_width = tuple((int(p[0]), int(p[1])) for p in pad_list)
    return cp.ascontiguousarray(cp.pad(arr, pad_width, mode='edge').astype(cp.float32))


def save_oneslice(dst, src):
    """Copy src (cp array) into dst (cp or np array)."""
    if isinstance(dst, cp.ndarray):
        dst[...] = src
    else:
        dst[...] = cp.asnumpy(src)


def load_oneslice(dst_cp, src):
    """Copy src (cp or np array) into dst_cp (cp array)."""
    if isinstance(src, cp.ndarray):
        dst_cp[:] = src
    else:
        dst_cp[:] = cp.asarray(src)



def build_regular_2d_grid_pos(x_range, y_range):
    """
    Build a regular 2-D grid of (x, y, z) positions in grid-point units.
    Works for both source arrays and receiver arrays.

    Parameters
    ----------
    x_range : tuple (start, stop[, step])  or  1-D int array-like
        X positions in grid points.  A tuple is passed to np.arange;
        a list/array is used directly.
    y_range : same as x_range, for Y positions.
    z : int
        Depth in grid-point units, shared by every point.

    Returns
    -------
    x_all   : np.ndarray int32  shape (nx_grid * ny_grid,)
    y_all   : np.ndarray int32  shape (nx_grid * ny_grid,)

    Examples
    --------
    # receiver array: regular 2-D grid
    gx, gy = build_regular_2d_grid_pos(
        x_range=(5, nx - 5, 2), y_range=(3, ny - 3, 2))

    # source array: explicit list of positions
    sx, sy = build_regular_2d_grid_pos(
        x_range=[nx//4, nx//2, 3*nx//4], y_range=[ny//2])
    """
    if isinstance(x_range, tuple):
        x_1d = np.arange(*x_range, dtype=np.int32) 
    else:
        x_1d = np.asarray(x_range, dtype=np.int32).ravel()

    if isinstance(y_range, tuple):
        y_1d = np.arange(*y_range, dtype=np.int32) 
    else:
        y_1d = np.asarray(y_range, dtype=np.int32).ravel()

    # nx_grid = len(x_1d)
    # ny_grid = len(y_1d)  ## do not delte this line

    GX, GY = np.meshgrid(x_1d, y_1d)          # (ny_grid, nx_grid)
    x_all  = GX.ravel().astype(np.int32)
    y_all  = GY.ravel().astype(np.int32)

    return x_all, y_all


# -----------------------------------------------------------------------------
# CuPy ElementwiseKernels  (from wave_numba.py)
# -----------------------------------------------------------------------------

# Sochacki ABC - with external source term
acoustic_Sochacki_with_source = cp.ElementwiseKernel(
    'float32 r1att_dt, float32 att_dt, float32 p1, float32 p2, '
    'float32 vel2, float32 laplace, float32 source, float32 dt2',
    'float32 p3',
    '''
    float tmp = (2.0f - att_dt * att_dt) * r1att_dt * p2
              - (1.0f - att_dt)           * r1att_dt * p1;
    p3 = tmp + r1att_dt * dt2 * vel2 * laplace + source;
    ''',
    'acoustic_Sochacki_with_source'
)



acoustic_extrapolation_Sochacki_kernel_merged_source = cp.ElementwiseKernel(
    'float32 reciprocal_1_attenuation_arr_dt, float32 attenuation_arr_dt, float32 p1, float32 p2, float32 vel_vel, float32 high_ord_time1_d, float32 source, float32 dt_dt',  # Input parameters
    'float32 p3',  # Output
    '''
    float temp = (2.0f - attenuation_arr_dt * attenuation_arr_dt) * reciprocal_1_attenuation_arr_dt * p2
        - (1.0f - attenuation_arr_dt) * reciprocal_1_attenuation_arr_dt * p1;

    p3 = temp + reciprocal_1_attenuation_arr_dt * dt_dt * vel_vel * (high_ord_time1_d) + source ;
    ''',
    'acoustic_extrapolation_Sochacki_kernel_merged_source'  # Kernel name
)

# Sochacki ABC - no external source
acoustic_Sochacki = cp.ElementwiseKernel(
    'float32 r1att_dt, float32 att_dt, float32 p1, float32 p2, '
    'float32 vel2, float32 laplace, float32 dt2',
    'float32 p3',
    '''
    float tmp = (2.0f - att_dt * att_dt) * r1att_dt * p2
              - (1.0f - att_dt)           * r1att_dt * p1;
    p3 = tmp + r1att_dt * dt2 * vel2 * laplace;
    ''',
    'acoustic_Sochacki'
)

# Lax-Wendroff high-order time variant: lw_sum already contains the full
# Σ coe[k]*(dt²v²∇²)^k p2 accumulation computed by _extrapolation.
acoustic_Sochacki_lw = cp.ElementwiseKernel(
    'float32 r1att_dt, float32 att_dt, float32 p1, float32 p2, float32 lw_sum',
    'float32 p3',
    '''
    p3 = (2.0f - att_dt * att_dt) * r1att_dt * p2
       - (1.0f - att_dt)           * r1att_dt * p1
       + r1att_dt * lw_sum;
    ''',
    'acoustic_Sochacki_lw'
)

# C-PML: standard leapfrog with no Sochacki damping
acoustic_cpml_leapfrog = cp.ElementwiseKernel(
    'float32 p1, float32 p2, float32 vel2, float32 lap_cpml, float32 dt2',
    'float32 p3',
    'p3 = 2.0f * p2 - p1 + dt2 * vel2 * lap_cpml;',
    'acoustic_cpml_leapfrog'
)

# C-PML: fused kernel — builds Lap_cpml and runs leapfrog in ONE elementwise pass.
# psi_x/y/z must already be updated before calling this kernel.
# Fuses the lap_cpml build (9-term sum) + leapfrog into a single GPU pass,
# reducing the number of kernel launches and large-array reads.
acoustic_cpml_update_and_leapfrog = cp.ElementwiseKernel(
    'float32 p1, float32 p2, float32 vel2, float32 dt2, '
    'float32 dxx, float32 dyy, float32 dzz, '
    'float32 ki_x, float32 ki_y, float32 ki_z, '
    'float32 psi_x, float32 psi_y, float32 psi_z',
    'float32 p3',
    '''
    float lap_cpml = ki_x * dxx + ki_y * dyy + ki_z * dzz
                   + psi_x + psi_y + psi_z;
    p3 = 2.0f * p2 - p1 + dt2 * vel2 * lap_cpml;
    ''',
    'acoustic_cpml_update_and_leapfrog'
)

# Cross-correlation imaging condition (accumulate)
cc_gradient_accumulate = cp.ElementwiseKernel(
    'float32 forward_p, float32 backward_p',
    'float32 output',
    'output += forward_p * backward_p;',
    'cc_gradient_accumulate'
)


# -----------------------------------------------------------------------------
# CUDA kernel loaders
# -----------------------------------------------------------------------------

def _compile(cuda_str: str) -> dict:
    """Compile a CUDA source string and return a dict of kernel functions."""
    mod = cp.RawModule(code=cuda_str)
    # discover all __global__ kernels by trying known patterns
    # We parse function names from the source instead
    import re
    names = re.findall(r'__global__\s+void\s+(\w+)\s*\(', cuda_str)
    return {name: mod.get_function(name) for name in names}


def _kernel_dir() -> str:
    """Return the absolute path to the project-level kernel/ directory."""
    # common.py lives in  <project>/src/common.py
    # kernel/ lives in    <project>/kernel/
    src_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(os.path.dirname(src_dir), 'kernel')


def load_FD2d_kernels(log_file: str = "log.txt") -> dict:
    """Load 2-D FD kernels from kernel/D2_fd_global.py."""
    kdir = _kernel_dir()
    sys.path.insert(0, kdir)
    from D2_fd_global import D2_fd_global
    d = _compile(D2_fd_global)
    with open(log_file, 'a') as f:
        f.write(f"FD3d kernels: {list(d.keys())}\n")
    return d


def load_FD3d_kernels(log_file: str = "log.txt") -> dict:
    """Load 3-D FD kernels from kernel/D3_fd_global.py."""
    kdir = _kernel_dir()
    sys.path.insert(0, kdir)
    from D3_fd_global import D3_fd_global
    d = _compile(D3_fd_global)
    with open(log_file, 'a') as f:
        f.write(f"FD3d kernels: {list(d.keys())}\n")
    return d


def load_FD3d_shared_kernels_32x16x1(log_file: str = "log.txt") -> dict:
    """Load FD_order=10 shared-memory kernels from kernel/D3_fd10_shared_32x16x1.py.

    Block must be (32, 16, 1) — hardcoded in the CUDA source.
    """
    kdir = _kernel_dir()
    sys.path.insert(0, kdir)
    from D3_fd10_shared_32x16x1 import D3_fd10_shared_32x16x1
    d = _compile(D3_fd10_shared_32x16x1)
    with open(log_file, 'a') as f:
        f.write(f"FD3d shared kernels (fd10, 32x16x1): {list(d.keys())}\n")
    return d


def load_FD3d_shared_kernels_8x8x8(log_file: str = "log.txt") -> dict:
    """Load FD_order=10 shared-memory lap_3D kernel from kernel/D3_fd10_shared_8x8x8.py.

    Full 3-D tile in shared memory (18^3 = 22.8 KB/block).
    Block must be (8, 8, 8).  Only lap_3D is overridden; all other FD
    operators keep their global-memory implementations.
    """
    kdir = _kernel_dir()
    sys.path.insert(0, kdir)
    from D3_fd10_shared_8x8x8 import D3_fd10_shared_8x8x8
    d = _compile(D3_fd10_shared_8x8x8)
    with open(log_file, 'a') as f:
        f.write(f"FD3d shared kernels (fd10, 8x8x8): {list(d.keys())}\n")
    return d


def load_FD3d_shared_kernels_16x16x2(log_file: str = "log.txt") -> dict:
    """Load FD_order=10 shared-memory lap_3D kernel from kernel/D3_fd10_shared_16x16x2.py.

    Tile (26,26,12) = 31.7 KB/block → 2 blocks/SM = 100% occupancy.
    Block must be (16, 16, 2).  Only lap_3D is overridden.
    """
    kdir = _kernel_dir()
    sys.path.insert(0, kdir)
    from D3_fd10_shared_16x16x2 import D3_fd10_shared_16x16x2
    d = _compile(D3_fd10_shared_16x16x2)
    with open(log_file, 'a') as f:
        f.write(f"FD3d shared kernels (fd10, 16x16x2): {list(d.keys())}\n")
    return d


def load_FD3d_shared_kernels_16x8x4(log_file: str = "log.txt") -> dict:
    """Load FD_order=10 shared-memory lap_3D kernel from kernel/D3_fd10_shared_16x8x4.py.

    Tile (26,18,14) = 25.6 KB/block → 2 blocks/SM = 100% occupancy.
    Block must be (16, 8, 4).  Only lap_3D is overridden.
    """
    kdir = _kernel_dir()
    sys.path.insert(0, kdir)
    from D3_fd10_shared_16x8x4 import D3_fd10_shared_16x8x4
    d = _compile(D3_fd10_shared_16x8x4)
    with open(log_file, 'a') as f:
        f.write(f"FD3d shared kernels (fd10, 16x8x4): {list(d.keys())}\n")
    return d


def load_wave_kernels(log_file: str = "log.txt") -> dict:
    """Load wave-equation utility kernels from kernel/wave_kernel.py."""
    kdir = _kernel_dir()
    sys.path.insert(0, kdir)
    from wave_kernel import wave_kernel
    d = _compile(wave_kernel)
    with open(log_file, 'a') as f:
        f.write(f"Wave kernels: {list(d.keys())}\n")
    return d



def write_log(log_file, msg: str, w_type="a"):
    """Print to stdout and append to log_file."""
    print(msg)
    with open(log_file, w_type) as _f:
        _f.write(msg + '\n')


def path_create_output_dir_func(script_file: str, dir_name: str,
                                 print_rename: bool = False) -> str:
    """
    Create a fresh output directory alongside the calling script.

    If a directory named ``dir_name`` already exists next to ``script_file``,
    it is renamed to ``dir_name-1`` (or ``dir_name-2``, etc.) before the new
    directory is created.  This preserves previous run results automatically.

    Parameters
    ----------
    script_file  : str
        Path to the calling script; pass ``__file__`` from the caller.
        The output directory is placed in the same folder as this script.
    dir_name     : str
        Name of the output directory to create (e.g. ``'cpml-modeling'``).
    print_rename : bool
        If True, print a message when an existing directory is renamed.

    Returns
    -------
    str  Absolute path to the newly created (empty) output directory.

    Example
    -------
    data_dir = path_create_output_dir_func(__file__, 'cpml-modeling')
    """
    script_dir = os.path.dirname(os.path.abspath(script_file))
    output_dir = os.path.join(script_dir, dir_name)
    if os.path.exists(output_dir):
        rename_index = 1
        while os.path.exists(f'{output_dir}-{rename_index}'):
            rename_index += 1
        os.rename(output_dir, f'{output_dir}-{rename_index}')
        if print_rename:
            print(f"  renamed existing '{dir_name}' -> '{dir_name}-{rename_index}'")
    os.makedirs(output_dir)
    return output_dir

