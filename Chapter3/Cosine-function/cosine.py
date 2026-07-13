
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import math
from fractions import Fraction
from math import factorial





def FD_multiple_angle_formula_2cos_with_even_order_taylor_coeff_final(
    n: int,
    order_even: int,
    abs_bool: bool = True,
    scale: float = 2.0,
    np_array_bool: bool = False,
):
    """
    Compute coefficients c_n^{(M)}(i) for the multiple-angle formula of cos(x)
    using an M(=order_even)-order Taylor truncation and first-kind Chebyshev expansion.

    Returns [c(0), c(1), ..., c(P*n)] where P=order_even//2.
    """

    if order_even % 2 != 0 or order_even < 2:
        raise ValueError("order_even (M) must be an even integer >= 2")

    P = order_even // 2
    max_i = P * n

    # T_n^{(j)}(1) = prod_{k=0}^{j-1} (n^2-k^2)/(2k+1)
    def Tn_deriv_at_1(n_val, j_val):
        if j_val == 0:
            return Fraction(1, 1)
        val = Fraction(1, 1)
        for k in range(j_val):
            val *= Fraction(n_val * n_val - k * k, 2 * k + 1)
        return val

    # Φ(j,i) with BOTH constraints:
    #   sum r_m = j  AND  sum m*r_m = i
    def Phi_P(j_val, i_val):
        total = Fraction(0, 1)
        r = [0] * P

        def dfs(m, rem_j, rem_i):
            
            nonlocal total, r
            
            if m == P - 1:
                r[m] = rem_j
                if rem_i != (m + 1) * r[m]:
                    return
                mult = Fraction(factorial(j_val), 1)
                for rm in r:
                    mult /= factorial(rm)
                prod = Fraction(1, 1)
                for idx, rm in enumerate(r, start=1):
                    if rm == 0:
                        continue
                    # [(-1)^m / (2m)!]^{rm}
                    prod *= Fraction((-1) ** idx, factorial(2 * idx)) ** rm
                total += mult * prod / Fraction(n ** (2 * i_val), 1)
                return

            for rm in range(rem_j + 1):
                # prune: (m+1)*rm cannot exceed remaining weighted sum
                if (m + 1) * rm > rem_i:
                    break
                r[m] = rm
                dfs(m + 1, rem_j - rm, rem_i - (m + 1) * rm)
            r[m] = 0

        dfs(0, j_val, i_val)
        return total

    coeffs = []
    for i in range(max_i + 1):
        s = Fraction(0, 1)
        # j_min = (i + P - 1) // P  # ceil(i/P)
        # j_max = min(i, n)         # <-- 保守上界：j > n 时导数为 0
        
        j_min = 0
        j_max = n
        for j in range(j_min, j_max + 1):
            s += Tn_deriv_at_1(n, j) / factorial(j) * Phi_P(j, i)
        if abs_bool:
            s = abs(s)
        coeffs.append(s)

    # 你要求保留的尾部逻辑：不要改动
    if scale:
        scale_frac = Fraction(scale).limit_denominator()
        coeffs = [scale_frac * c for c in coeffs]

    if np_array_bool:
        coeffs = np.asarray(coeffs, dtype=np.float32)

    return coeffs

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


def FD_multiple_angle_formula_2cos_with_second_order_taylor_table(n=1, convert_to_single_coeff=True):
    """
    Time-stepping wave-equation solution for seismic modeling using a
multiple-angle formula and the Taylor expansion:
    
    Table 1. Coefficients a_i, i = 1 − 8, for the time-stepping
    wave-equation solution (equation 30).
    
    Parameters
    ----------
    n : int
        Order of multiple-angle formula (1 ≤ n ≤ 8).
    convert_to_fraction : bool
        If True, convert coefficients to Fraction type for exact representation.

    Returns
    -------
    list
        List of coefficients [a1, a2, ..., an].
    """

    table = {
        1: [1],
        2: [4, 1],
        3: [9, 6, 1],
        4: [16, 20, 8, 1],
        5: [25, 50, 35, 10, 1],
        6: [36, 105, 112, 54, 12, 1],
        7: [49, 196, 294, 210, 77, 14, 1],
        8: [64, 336, 672, 660, 352, 104, 16, 1],
    }

    if n not in table:
        raise ValueError("n must be between 1 and 8 (inclusive).")
    
    a_list = table[n].copy()
    
    '''
        I want to convert ai as a single coeffecit, which will do not depend 1/n
        see equation 30 in Edvaldo S. Araujo 1 and Reynam C. Pestana 2, 2019
    '''
    if convert_to_single_coeff:
        for idx in range(n):
            val = Fraction( a_list[idx], (n ** (2 * (idx + 1))) )
            a_list[idx] = val
    
    return a_list


def FD_multiple_angle_formula_2cos_with_fourth_order_taylor_table(n=2, convert_to_single_coeff=True):
    """
    Time-stepping wave-equation solution for seismic modeling using a
    multiple-angle formula and the Taylor expansion:
    Table 2 (exact fractional coefficients).
    """

    table = {
        1: [Fraction(1, 1), Fraction(1, 12), ],
        2: [Fraction(4, 1), Fraction(4, 3), Fraction(1, 6), Fraction(1, 144)],
        3: [Fraction(9, 1), Fraction(27, 4), Fraction(2, 1), Fraction(7, 24), Fraction(1, 48), Fraction(1, 1728)],
        4: [Fraction(16, 1), Fraction(64, 3), Fraction(34, 3), Fraction(113, 36),
            Fraction(1, 2), Fraction(5, 108), Fraction(1, 432), Fraction(1, 20736)],
        5: [Fraction(25, 1), Fraction(625, 12), Fraction(130, 3), Fraction(1375, 72),
            Fraction(81, 16), Fraction(1475, 1728), Fraction(5, 54), Fraction(65, 10368),
            Fraction(5, 20736), Fraction(1, 248832)],
    }

    if n not in table:
        raise ValueError("n must be between 2 and 5 (inclusive).")

    b_list = table[n].copy()

    # Convert to single coefficients ai (normalized by n^(2*(i+1)))
    if convert_to_single_coeff:
        for idx in range(  n*2  ):
            b_list[idx] = b_list[idx] / (n ** (2 * (idx + 1)))

    return b_list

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


def FD_multiple_angle_formula_2cos_with_second_order_taylor_coeff_simplification(
                                                       n: int,
                                                       abs_bool: bool = True,
                                                       scale: float = 2.0,
                                                       np_array_bool: bool = False,
                                                       ):
    """
    返回 [a_0, ..., a_n]，每个 a_i 是 Fraction（精确分数）
    a_i(n) = (-1)^i / (2i)! * ∏_{m=0}^{i-1} (1 - m^2 / n^2)
    a_n(j) = \frac{(-1)^j}{(2j)!}\,
        \prod_{m=0}^{j-1}\!\left(1-\frac{m^2}{n^2}\right),
        \qquad j=0,1,2,\ldots
    """
    if n <= 0 or int(n) != n:
        raise ValueError("n must be a positive integer.")

    coeffs = []
    for i in range(0, n + 1):
        if i == 0:
            coeffs.append(Fraction(1, 1))
            continue
        # ∏_{m=0}^{i-1} (1 - m^2 / n^2)；m=0 项为 1，可从 1 开始
        prod = Fraction(1, 1)
        n2 = n * n
        for m in range(1, i):
            prod *= Fraction(n2 - m*m, n2)  # 精确分数

        ai = prod * Fraction((-1)**i, math.factorial(2 * i))
        
        coeffs.append(  ai  )
    
    
    # absolute values if requested
    if abs_bool:
        coeffs = [abs(c) for c in coeffs]
    
    # apply scaling factor if needed
    if scale:
        scale_frac = Fraction(scale).limit_denominator()
        coeffs = [scale_frac * c for c in coeffs]

    if np_array_bool:
        
        coeffs = np.asarray(coeffs, dtype=np.float32)

    return coeffs


def FD_multiple_angle_formula_2cos_with_second_order_taylor_coeff(
        n: int,
        abs_bool: bool = True,
        scale: float = 2.0,
        np_array_bool: bool = False,
    ):
    """
    Compute the coefficients a_n(j) in the expansion:
        a_n(j) = T_n^{(j)}(1)/j! * (-1/(2n^2))^j

    Parameters
    ----------
    n : int
        Chebyshev polynomial order.
    abs_bool : bool, optional
        Whether to return absolute values of coefficients.
    scale : float, optional
        Scale factor applied to each coefficient (default 2).

    Returns
    -------
    list[Fraction]
        Coefficient list [a_0, a_1, ..., a_n].
    """
    if n <= 0 or int(n) != n:
        raise ValueError("n must be a positive integer.") 

    coeffs = []
    for j in range(0, n + 1):
        Tnj1   = Tn_derivative_at_1_way1(n, j)
        
        # factor = Fraction(-1, 2 * n * n) ** j
        factor = Fraction(1, 1)
        for _ in range(j):
            factor *= Fraction(-1, 2 * n * n);
        
        # ✅ use Fraction arithmetic to stay exact
        aj = Tnj1 * factor * Fraction(1, factorial(j))
        coeffs.append(aj)
    
    # absolute values if requested
    if abs_bool:
        coeffs = [abs(c) for c in coeffs]
    
    # apply scaling factor if needed
    if scale:
        scale_frac = Fraction(scale).limit_denominator()
        coeffs = [scale_frac * c for c in coeffs]
        
    if np_array_bool:
        
        coeffs = np.asarray(coeffs, dtype=np.float32)

    return coeffs

def FD_multiple_angle_formula_2cos_with_fourth_order_taylor_coeff(
        n: int,
        abs_bool: bool = True,
        scale: float = 2.0,
        np_array_bool: bool = False,
    ):
    """
    Compute analytical coefficients a_i(n) with the 4th-order term in cos(x/n).

    Parameters
    ----------
    n : int
        Multiple-angle parameter.
    N : int, optional
        Maximum order i (default = n).

    Returns
    -------
    list of Fraction
        [a_0(n), a_1(n), ..., a_N(n)]
    """
    
    N = 2*n; ###note that there is 2n
    coeffs = []

    for i in range(N + 1):
        s = Fraction(0, 1)
        for j in range((i + 1) // 2, i + 1):  # ceil(i/2)
            
            Tnj1 = Tn_derivative_at_1_way1(n, j)
            binom = math.comb(j, i - j)
            factor = Fraction(1, 2 ** (2 * j - i) * 24 ** (i - j))
            term = (
                Fraction((-1) ** i, n ** (2 * i))
                * Tnj1
                * Fraction(binom, math.factorial(j))
                * factor
            )
            s += term
        coeffs.append(s)
    
    if abs_bool:
        for idx, coeff in enumerate( coeffs ) :
            coeffs[idx] = abs(coeff)
    
    if scale:
        scale_frac = Fraction(scale).limit_denominator()
        coeffs = [scale_frac * c for c in coeffs]
    
    if np_array_bool:
        
        coeffs = np.asarray(coeffs, dtype=np.float32)
    
    return coeffs

def FD_multiple_angle_formula_2cos_with_sixth_order_taylor_coeff(
        n: int,
        abs_bool: bool = True,
        scale: float = 2.0,
        np_array_bool: bool = False,
    ):
    """
    Compute analytical coefficients c_n(i) for:
        cos x ≈ Σ_{i=0}^{3n} c_n(i) x^{2i}
    using the 6th-order truncated expansion of cos(x/n):
        cos(x/n) ≈ 1 - y + y2 - y3
        y  = x^2/(2 n^2),  y2 = x^4/(24 n^4),  y3 = x^6/(720 n^6)

    Closed form (see manuscript):
        c_n(i) = (1 / n^{2i}) * Σ_{j=ceil(i/3)}^{i} Σ_{valid r}
                  [ C(j; r, s, j-r-s) * (-1)^{j-r} /
                    ( 2^{j-r-s} 24^{r} 720^{s} ) ] * T_n^{(j)}(1)/j!
        where s = (i - j - r) / 2  ≥ 0 is integer, and r+s ≤ j.

    Parameters
    ----------
    n : int
        Multiple-angle parameter (Chebyshev order).
    abs_bool : bool
        Return absolute values if True (matches your 2阶/4阶实现习惯) 。
    scale : float
        Global scale factor (默认 2.0，因为主文中系数来源于 2 cos x)。
    np_array_bool : bool
        If True, return np.float32 array; otherwise return list of Fractions.

    Returns
    -------
    list[Fraction] or np.ndarray
        [c_0(n), c_1(n), ..., c_{3n}(n)]
    """
    if n <= 0 or int(n) != n:
        raise ValueError("n must be a positive integer.")

    N = 3 * n  # 最大 i
    coeffs = []

    for i in range(N + 1):
        s_tot = Fraction(0, 1)

        # j 从 ceil(i/3) 到 i
        j_min = (i + 2) // 3  # ceil(i/3)
        for j in range(j_min, i + 1):

            Tnj1 = Tn_derivative_at_1_way1(n, j)  # 精确分数
            j_fact = math.factorial(j)

            # r 从 0 到 min(j, i-j)
            r_max = min(j, i - j) if i - j >= 0 else -1
            for r in range(0, r_max + 1):
                rem = i - j - r
                if rem < 0:
                    continue
                if rem % 2 != 0:
                    continue  # 需要偶数，保证 s 为整数

                s_val = rem // 2
                if s_val < 0:
                    continue
                # 还需 r + s ≤ j
                if r + s_val > j:
                    continue

                # multinomial C(j; r, s, j-r-s) = j! / (r! s! (j-r-s)!)
                j_minus_r_minus_s = j - r - s_val
                if j_minus_r_minus_s < 0:
                    continue

                multinom = Fraction(
                    math.factorial(j),
                    math.factorial(r) * math.factorial(s_val) * math.factorial(j_minus_r_minus_s)
                )

                # 符号：(-y)^{j-r-s} * (y2)^r * (-y3)^s  ⇒ (-1)^{j-r}
                sign = -1 if ((j - r) % 2) else 1

                # 常数因子： 1 / ( 2^{j-r-s} 24^{r} 720^{s} )
                denom_const = (2 ** (j - r - s_val)) * (24 ** r) * (720 ** s_val)

                term = multinom \
                       * Fraction(sign, 1) \
                       * Fraction(1, denom_const) \
                       * Tnj1 \
                       * Fraction(1, j_fact)

                s_tot += term

        # 乘以 1 / n^{2i}
        ci = Fraction(1, n ** (2 * i)) * s_tot
        coeffs.append(ci)

    # 绝对值（按您前面两个函数的默认行为）
    if abs_bool:
        coeffs = [abs(c) for c in coeffs]

    # 全局缩放（默认 2.0，用于 2 cos x）
    if scale:
        scale_frac = Fraction(scale).limit_denominator()
        coeffs = [scale_frac * c for c in coeffs]

    # 转 numpy
    if np_array_bool:
        coeffs = np.asarray(coeffs, dtype=np.float32)

    return coeffs



def FD_multiple_angle_formula_2cos_with_eighth_order_taylor_coeff(
    n: int,
    abs_bool: bool = True,
    scale: float = 2.0,
    np_array_bool: bool = False,
):
    """
    Compute analytical coefficients c_n(i) for:
        cos x ≈ Σ_{i=0}^{4n} c_n(i) x^{2i}
    using the 8th-order truncated expansion of cos(x/n):
        cos(x/n) ≈ 1 - y + y2 - y3 + y4
        y  = x^2/(2 n^2)
        y2 = x^4/(24 n^4)
        y3 = x^6/(720 n^6)
        y4 = x^8/(40320 n^8)

    c_n(i) = (1 / n^{2i}) * Σ_{j=ceil(i/4)}^{i}
             Σ_{r,s,t ≥ 0, r+s+t ≤ j, j+r+2s+3t = i}
             [ C(j; r, s, t, j-r-s-t) * (-1)^{j - r - t} /
               ( 2^{j-r-s-t} 24^{r} 720^{s} 40320^{t} ) ] * T_n^{(j)}(1)/j!

    返回：长度 4n+1 的列表或 numpy 数组，按 [c_0, c_1, ..., c_{4n}]
    说明：若你习惯用于 2cos(x)，将 scale=2.0（默认）即可。
    """
    if n <= 0 or int(n) != n:
        raise ValueError("n must be a positive integer.")

    N = 4 * n  # 最大 i（x^(2i) 的最高 i）
    coeffs = []

    for i in range(N + 1):
        s_tot = Fraction(0, 1)

        # j 从 ceil(i/4) 到 i
        j_min = (i + 3) // 4
        for j in range(j_min, i + 1):

            Tnj1 = Tn_derivative_at_1_way1(n, j)  # 精确分数
            j_fact = math.factorial(j)

            # 约束：r,s,t ≥0, r+s+t ≤ j, 且 j + r + 2s + 3t = i
            # 用 t 外层、s 中层，r 由等式确定
            if i - j < 0:
                continue
            t_max = min(j, (i - j) // 3)
            for t in range(0, t_max + 1):
                # 现在满足 i - j - 3t - 2s ≥ 0
                remain = i - j - 3*t
                if remain < 0:
                    continue
                s_max = min(j - t, remain // 2)
                for s in range(0, s_max + 1):
                    r_val = i - j - 2*s - 3*t
                    if r_val < 0:
                        continue
                    if r_val + s + t > j:
                        continue

                    a = j - r_val - s - t  # (-y) 的幂
                    if a < 0:
                        continue

                    # 多项式系数：j! / (r! s! t! a!)
                    multinom = Fraction(
                        math.factorial(j),
                        math.factorial(r_val) * math.factorial(s) * math.factorial(t) * math.factorial(a)
                    )

                    # 符号：(-y)^a * (y2)^r * (-y3)^s * (y4)^t = (-1)^{a+s} = (-1)^{j - r - t}
                    sign = -1 if ((j - r_val - t) % 2) else 1

                    # 常数：1 / ( 2^a * 24^r * 720^s * 40320^t )
                    denom_const = (2 ** a) * (24 ** r_val) * (720 ** s) * (40320 ** t)

                    term = multinom \
                           * Fraction(sign, 1) \
                           * Fraction(1, denom_const) \
                           * Tnj1 \
                           * Fraction(1, j_fact)

                    s_tot += term

        # 乘以 1 / n^{2i}
        ci = Fraction(1, n ** (2 * i)) * s_tot
        coeffs.append(ci)

    # 是否取绝对值（与你之前 2/4/6 阶默认一致）
    if abs_bool:
        coeffs = [abs(c) for c in coeffs]

    # 全局缩放（你常用 2*cos x）
    if scale:
        scale_frac = Fraction(scale).limit_denominator()
        coeffs = [scale_frac * c for c in coeffs]

    # 可选：转 numpy 数组
    if np_array_bool:
        coeffs = np.asarray(coeffs, dtype=np.float32)
        
    return coeffs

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

def FD_multiple_stablity_condition_dict():
    
    stablity_condition_dict = {}
    
    m_list = [4, 6, 8, 10, 12, 14, 16, 18, 20, 22]
    n_list = [i for i in range(1, 4)]
    
    for n in n_list:
        
        stablity_condition_dict[2, n] = 2*n
    
    
    for m in m_list:
        for n in n_list:
            if m == 2:
                coeffs = FD_multiple_angle_formula_2cos_with_second_order_taylor_coeff(
                    n, abs_bool=False, scale=2.0)
            elif m == 4:
                coeffs = FD_multiple_angle_formula_2cos_with_fourth_order_taylor_coeff(
                    n, abs_bool=False, scale=2.0)
            elif m == 6:
                coeffs = FD_multiple_angle_formula_2cos_with_sixth_order_taylor_coeff(
                    n, abs_bool=False, scale=2.0)
            elif m == 8:
                coeffs = FD_multiple_angle_formula_2cos_with_eighth_order_taylor_coeff(
                    n, abs_bool=False, scale=2.0)
            
            else:
                coeffs = FD_multiple_angle_formula_2cos_with_even_order_taylor_coeff(
                        n,
                        order_even=m,
                        abs_bool  = False,
                        scale = 2.0,
                    )
            

            coeffs = coeffs[1:]

            coeffs = [-1*scale for scale in coeffs]

            new_coeffs = coeffs[::-1]

            if m in [6, 10, 14, 18, 22, 26] and n % 2 == 1:
                new_coeffs.append(-4)
            else:
                new_coeffs.append(0)
            
            
            # new_coeffs = new_coeffs.astype(np.float128);
            
            
            roots = np.roots(new_coeffs)
            real_roots = roots[np.isreal(roots)].real

            # 再筛选出大于 0 的实根
            positive_real_roots = real_roots[real_roots > 0]
            
            # print("实根为：", positive_real_roots)
            
            positive_real_roots = np.min(positive_real_roots)

            # print("stability condition  dt^2 k^2 v <= ", np.sqrt(positive_real_roots))
            
            
            stablity_condition_dict[m, n] = np.sqrt( positive_real_roots )
    
    return  stablity_condition_dict



output_path = "";


# 特殊标签说明
# if M == 2 and N == 1:
#     label += r" (Standard 2$^{\mathrm{nd}}$–order)"
# elif M == 2 and N == 2:
#     label += r" (Modified 4$^{\mathrm{th}}$–order Lax–Wendroff)"
# elif M == 4 and N == 1:
#     label += r" (Standard 4$^{\mathrm{th}}$–order Lax–Wendroff)"
# elif M == 6 and N == 1:
#     label += r" (6$^{\mathrm{th}}$–order Lax–Wendroff)"


stablity_condition_dict = FD_multiple_stablity_condition_dict();

num = 100
plot_pi = 1.2 * np.pi;
x   = np.linspace(0.0, plot_pi, num, dtype=np.float64)

y_cos = np.cos(x)


'''plot 1'''
line_color_list = ["orange", "green", "red", "purple", "brown", "blue", "gray", "black"]
M1_list = [2, 4, 2, 6, 2, 8, 4, 2]#4
N1_list = [1, 1, 2, 1, 3, 1, 2, 4]#2
y_list  = []

for (M,N) in zip( M1_list, N1_list ):
    
    coeffs = FD_multiple_angle_formula_2cos_with_even_order_taylor_coeff_final(
            n=N, order_even=M, abs_bool=False, scale=1.0, np_array_bool=False)
    
    coeffs = np.array([float(c) for c in coeffs], dtype=np.float64)
    
    y = np.zeros_like(x)
    x2 = x * x
    power = np.ones_like(x)
    for ci in coeffs:
        y += ci * power
        power *= x2
    
    y_list.append(y)

plt.figure(figsize=(9, 4.5))
plt.plot(x, y_cos, linewidth=1.6, label=rf"Cos x")  ##color="blue", 
for (M, N, y, linecolor) in zip( M1_list, N1_list, y_list, line_color_list ):
    
    
    CMn = stablity_condition_dict[M, 1] * N
    label = rf"$M={M}, n={N}, C_{{{M},{N}}}={CMn:.2f}$"
    
    plt.plot(x, y, linewidth=1.6, color=linecolor, label=label);
    

plt.xlim(0, plot_pi)
plt.ylim(-1.0, 1.0)
plt.gca().yaxis.set_major_locator(ticker.LinearLocator(5))
# formatter = ticker.ScalarFormatter(useMathText=True)
# formatter.set_powerlimits((-2, 2))
# plt.gca().yaxis.set_major_formatter(formatter)


plt.xlabel(r"$\theta$ (rad)", fontsize=12)
plt.ylabel(r"Value of cosine function", fontsize=12)
plt.legend(fontsize=10, loc="best")#upper right
plt.tight_layout()
plt.grid(True, linestyle='--', linewidth=0.8, color='gray', alpha=0.6)


plt.savefig(output_path + "cosine_1.png", dpi=300, bbox_inches="tight")
plt.savefig(output_path + "cosine_1.pdf", dpi=300, bbox_inches="tight")
plt.close()


plt.figure(figsize=(9, 4.5))
for (M, N, y, linecolor) in zip( M1_list, N1_list, y_list, line_color_list ):
    
    CMn = stablity_condition_dict[M, 1] * N
    label = rf"$M={M}, n={N}, C_{{{M},{N}}}={CMn:.2f}$"
    
    plt.plot(x, np.abs(y-y_cos), linewidth=1.6, color=linecolor, label=label);
    

plt.xlim(0, plot_pi)
plt.ylim(0, 0.3)
plt.gca().yaxis.set_major_locator(ticker.LinearLocator(5))
# formatter = ticker.ScalarFormatter(useMathText=True)
# formatter.set_powerlimits((-2, 2))
# plt.gca().yaxis.set_major_formatter(formatter)


plt.xlabel(r"$\theta$ (rad)", fontsize=12)
plt.ylabel(r"Absolute error", fontsize=12)
plt.legend(fontsize=10, loc="upper left")
plt.tight_layout()
plt.grid(True, linestyle='--', linewidth=0.8, color='gray', alpha=0.6)


plt.savefig(output_path + "cosine_1_res.png", dpi=300, bbox_inches="tight")
plt.savefig(output_path + "cosine_1_res.pdf", dpi=300, bbox_inches="tight")
plt.close()