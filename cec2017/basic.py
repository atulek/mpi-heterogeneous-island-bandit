# cec2017.basic
# Author: Duncan Tilley
# Basic function definitions

from typing import Optional
import numpy as np


def bent_cigar(x: np.ndarray) -> np.ndarray:
    sm = np.sum(x[:, 1:] * x[:, 1:], axis=1)
    sm = sm * 1e6
    return x[:, 0]*x[:, 0] + sm


def sum_diff_pow(x: np.ndarray) -> np.ndarray:
    i = np.expand_dims(np.arange(x.shape[1]) + 1, 0)
    x_pow = np.power(np.abs(x), i)
    return np.sum(x_pow, axis=1)


def zakharov(x: np.ndarray) -> np.ndarray:
    # NOTE: the i+1 term is not in the CEC function definitions, but is in the
    # code and in any definition you find online
    i = np.expand_dims(np.arange(x.shape[1]) + 1, 0)
    sm = np.sum(i * x, axis=1)
    sms = np.sum(x * x, axis=1)
    sm = 0.5 * sm
    sm = sm * sm
    return sms + sm + (sm * sm)


def rosenbrock(x: np.ndarray) -> np.ndarray:
    x = 0.02048 * x + 1.0
    t1 = x[:, :-1] * x[:, :-1] - x[:, 1:]
    t1 = 100 * t1 * t1
    t2 = x[:, :-1] - 1
    t2 = t2 * t2
    return np.sum(t1 + t2, axis=1)


def rastrigin(x: np.ndarray) -> np.ndarray:
    # NOTE: the 0.0512 shrinking is omitted in the problem definitions but is
    # present in the provided code
    x = 0.0512 * x
    cs = np.cos(2 * np.pi * x)
    xs = x*x - 10*cs + 10
    return np.sum(xs, axis=1)


def expanded_schaffers_f6(x: np.ndarray) -> np.ndarray:
    t = x[:, :-1]*x[:, :-1] + x[:, 1:]*x[:, 1:]
    t1 = np.sin(np.sqrt(t))
    t1 = t1*t1 - 0.5
    t2 = 1 + 0.001*t
    t2 = t2*t2
    sm = np.sum(0.5 + t1/t2, axis=1)

    t_last = x[:, -1]*x[:, -1] + x[:, 0]*x[:, 0]
    t1_last = np.sin(np.sqrt(t_last))
    t1_last = t1_last*t1_last - 0.5
    t2_last = 1 + 0.001*t_last
    t2_last = t2_last*t2_last
    return sm + 0.5 + t1_last/t2_last


def lunacek_bi_rastrigin(
    x: np.ndarray,
    shift: Optional[np.ndarray] = None,
    rotation: Optional[np.ndarray] = None,
) -> np.ndarray:
    # a special case; we need the shift vector and rotation matrix
    nx = x.shape[1]
    if shift is None:
        shift = np.zeros((1, nx))
    else:
        shift = np.expand_dims(shift, 0)

    # calculate the coefficients
    mu0 = 2.5
    s = 1 - 1 / (2 * ((nx+20)**0.5) - 8.2)
    mu1 = -((mu0*mu0-1)/s)**0.5

    # shift and scale
    y = 0.1 * (x - shift)

    tmpx = 2 * y
    tmpx[:, shift[0] < 0] *= -1

    z = tmpx.copy()
    tmpx = tmpx + mu0

    t1 = tmpx - mu0
    t1 = t1 * t1
    t1 = np.sum(t1, axis=1)
    t2 = tmpx - mu1
    t2 = s * t2 * t2
    t2 = np.sum(t2, axis=1) + nx

    if rotation is None:
        y = z
    else:
        y = np.dot(z, rotation.T)

    y = np.cos(2.0*np.pi*y)
    t = np.sum(y, axis=1)

    r = t1
    r[t1 >= t2] = t2[t1 >= t2]
    return r + 10.0*(nx-t)


def non_cont_rastrigin(
    x: np.ndarray,
    shift: Optional[np.ndarray] = None,
    rotation: Optional[np.ndarray] = None,
) -> np.ndarray:
    # a special case; we need the shift vector and rotation matrix
    nx = x.shape[1]
    if shift is None:
        shift = np.zeros((1, nx))
    else:
        shift = np.expand_dims(shift, 0)
    shifted = x - shift

    sm = 0.0
    x = x.copy()
    mask = np.abs(shifted) > 0.5
    x[mask] = (shift + np.floor(2*shifted+0.5) * 0.5)[mask]

    # for i in range(0, nx):
    #     if abs(x[i]-shift[i]) > 0.5:
    #         x[i] = shift[i] + np.floor(2*(x[i]-shift[i])+0.5)/2

    z = 0.0512 * shifted
    if rotation is not None:
        z = np.dot(z, rotation.T)

    sm = z*z - 10*np.cos(2*np.pi*z) + 10
    sm = np.sum(sm, axis=1)
    # for i in range(0, nx):
    #     sm += (z[i]*z[i] - 10.0*np.cos(2.0*np.pi*z[i]) + 10.0)
    return sm


def levy(x: np.ndarray) -> np.ndarray:
    # NOTE: the function definitions state to scale by 5.12/100, but the code
    # doesn't do this, and the example graph in the definitions correspond to
    # the version without scaling
    # x = 0.0512 * x
    w = 1.0 + 0.25*(x - 1.0)

    term1 = (np.sin(np.pi*w[:, 0]))**2
    term3 = ((w[:, -1] - 1)**2) * (1 + ((np.sin(2*np.pi*w[:, -1]))**2))

    sm = 0.0

    wi = w[:, :-1]
    newv = ((wi - 1)**2) * (1 + 10*((np.sin(np.pi*wi+1))**2))
    sm = np.sum(newv, axis=1)

    return term1 + sm + term3


def modified_schwefel(x: np.ndarray) -> np.ndarray:
    nx = x.shape[1]
    x = 10.0 * x # scale to search range

    z = x + 420.9687462275036
    mask1 = z < -500
    mask2 = z > 500
    sm = z * np.sin(np.sqrt(np.abs(z)))

    zm = np.mod(np.abs(z), 500)
    zm[mask1] = (zm[mask1] - 500)
    zm[mask2] = (500 - zm[mask2])
    t = z + 500
    t[mask2] = z[mask2] - 500
    t = t*t

    mask1_or_2 = np.logical_or(mask1, mask2)
    sm[mask1_or_2] = (zm * np.sin(np.sqrt(np.abs(zm))) - t / (10_000*nx))[mask1_or_2]
    return 418.9828872724338*nx - np.sum(sm, axis=1)


def high_conditioned_elliptic(x: np.ndarray) -> np.ndarray:
    factor = 6 / (x.shape[1] - 1)
    i = np.expand_dims(np.arange(x.shape[1]), 0)
    sm = x*x * 10**(i * factor)
    return np.sum(sm, axis=1)


def discus(x: np.ndarray) -> np.ndarray:
    sm0 = 1e+6*x[:, 0]*x[:, 0]
    sm = np.sum(x[:, 1:]*x[:, 1:], axis=1)
    return sm0 + sm


def ackley(x: np.ndarray) -> np.ndarray:
    smsq = np.sum(x*x, axis=1)
    smcs = np.sum(np.cos((2*np.pi)*x), axis=1)
    inx = 1/x.shape[1]
    return -20*np.exp(-0.2*np.sqrt(inx*smsq)) - np.exp(inx*smcs) + 20 + np.e


_WEIER_K = np.arange(start=0, stop=21, step=1).reshape(1, 1, 21)
_WEIER_AK = 0.5 ** _WEIER_K
_WEIER_BK = np.pi * (3 ** _WEIER_K)
_WEIER_KSM = float(np.sum(_WEIER_AK * np.cos(_WEIER_BK)))

_KATS_TJ = (2 ** np.arange(start=1, stop=33, step=1, dtype=np.int64)).reshape(1, 1, 32)
_KATS_INV_TJ = 1.0 / _KATS_TJ


def weierstrass(x: np.ndarray) -> np.ndarray:
    x = 0.005 * x
    kcs = _WEIER_AK * np.cos(2 * (np.expand_dims(x, -1) + 0.5) * _WEIER_BK)
    sm = np.sum(kcs, axis=(1, 2))
    return sm - x.shape[1] * _WEIER_KSM


def griewank(x: np.ndarray) -> np.ndarray:
    nx = x.shape[1]
    x = 6.0 * x
    factor = 1/4000
    d = np.expand_dims(np.arange(start=1, stop=nx + 1), 0)
    cs = np.cos(x / d)
    sm = np.sum(factor*x*x, axis=1)
    pd = np.prod(cs, axis=1)
    return sm - pd + 1


def katsuura(x: np.ndarray) -> np.ndarray:
    x = 0.05 * x
    nx = x.shape[1]
    pw = 10/(nx**1.2)
    tjx = _KATS_TJ * np.expand_dims(x, -1)
    t = np.abs(tjx - np.round(tjx)) * _KATS_INV_TJ
    tsm = np.sum(t, axis=2)

    i = np.arange(1, nx + 1)
    prd = np.prod((1 + i*tsm)**pw, axis=1)
    df = 10/(nx*nx)
    return df*prd - df


def happy_cat(x: np.ndarray) -> np.ndarray:
    x = (0.05 * x) - 1
    nx = x.shape[1]
    sm = np.sum(x, axis=1)
    smsq = np.sum(x*x, axis=1)
    return (np.abs(smsq - nx))**0.25 + (0.5*smsq + sm)/nx + 0.5


def h_g_bat(x: np.ndarray) -> np.ndarray:
    x = (0.05 * x) - 1
    nx = x.shape[1]
    sm = np.sum(x, axis=1)
    smsq = np.sum(x*x, axis=1)
    return (np.abs(smsq*smsq - sm*sm))**0.5 + (0.5*smsq + sm)/nx + 0.5


def expanded_griewanks_plus_rosenbrock(x: np.ndarray) -> np.ndarray:
    x = (0.05 * x) + 1

    tmp1 = x[:, :-1]*x[:, :-1] - x[:, 1:]
    tmp2 = x[:, :-1] - 1.0
    temp = 100*tmp1*tmp1 + tmp2*tmp2
    sm = np.sum((temp*temp)/4000 - np.cos(temp) + 1, axis=1)

    tmp1_last = x[:, -1]*x[:, -1] - x[:, 0]
    tmp2_last = x[:, -1] - 1.0
    temp_last = 100*tmp1_last*tmp1_last + tmp2_last*tmp2_last
    sm = sm + (temp_last*temp_last)/4000 - np.cos(temp_last) + 1

    return sm


def schaffers_f7(x: np.ndarray) -> np.ndarray:
    nx = x.shape[1]
    # NOTE: the function definitions state to scale by 0.5/100, but the code
    # doesn't do this, and the example graph in the definitions correspond to
    # the version without scaling
    # x = 0.005 * x
    sm = 0.0
    si = np.sqrt(x[:, :-1]*x[:, :-1] + x[:, 1:]*x[:, 1:])
    tmp = np.sin(50*(np.power(si, 0.2)))
    # NOTE: the original code has this error here (tmp shouldn't be squared)
    # that I'm keeping for consistency.
    sm = np.sqrt(si) * (tmp*tmp + 1)
    sm = np.sum(sm, axis=1)
    sm = (sm*sm) / (nx*nx - 2*nx + 1)
    return sm


all_functions = [
    bent_cigar,
    sum_diff_pow,
    zakharov,
    rosenbrock,
    rastrigin,
    expanded_schaffers_f6,
    lunacek_bi_rastrigin,
    non_cont_rastrigin,
    levy,
    modified_schwefel,
    high_conditioned_elliptic,
    discus,
    ackley,
    weierstrass,
    griewank,
    katsuura,
    happy_cat,
    h_g_bat,
    expanded_griewanks_plus_rosenbrock,
    schaffers_f7
]
