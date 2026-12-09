"""
CEC 2017 Single-Objective Bound-Constrained Numerical Optimization Wrapper.

Search domain: [-100.0, 100.0]^D
Supported dimensions (D): 2, 10, 20, 30, 50, 100 (10, 30, 50, 100 for hybrid/composition).

CEC 2017 evaluation convention:
    - Raw global optimum: f_i* = 100 * i
    - Reported error:     E(x) = f_i(x) - 100 * i  (target optimum = 0.0)
    - Errors strictly below 1e-8 are treated as 0.0 per CEC 2017 rules.
    - Function f2 is excluded in standard CEC 2017 evaluations (29 functions total).
"""
from cec2017 import functions as cec_funcs

CEC_ZERO_THRESHOLD = 1e-8


class TestFunc:

    def __init__(self):
        self.code = None       # Short code ("f1".."f30")
        self.name = None       # Descriptive benchmark name (e.g., "bent_cigar")
        self.costfunc = None   # Error objective E(x) = f_i(x) - f_i*
        self.varmin = -100.0
        self.varmax = 100.0

        self._REGISTRY = {
            "f1":  ("bent_cigar",           cec_funcs.f1,  100.0),
            "f2":  ("sum_diff_pow",         cec_funcs.f2,  200.0),
            "f3":  ("zakharov",             cec_funcs.f3,  300.0),
            "f4":  ("rosenbrock",           cec_funcs.f4,  400.0),
            "f5":  ("rastrigin",            cec_funcs.f5,  500.0),
            "f6":  ("schaffers_f7",         cec_funcs.f6,  600.0),
            "f7":  ("lunacek_bi_rastrigin", cec_funcs.f7,  700.0),
            "f8":  ("non_cont_rastrigin",   cec_funcs.f8,  800.0),
            "f9":  ("levy",                 cec_funcs.f9,  900.0),
            "f10": ("schwefel",             cec_funcs.f10, 1000.0),
            "f11": ("hybrid_1",             cec_funcs.f11, 1100.0),
            "f12": ("hybrid_2",             cec_funcs.f12, 1200.0),
            "f13": ("hybrid_3",             cec_funcs.f13, 1300.0),
            "f14": ("hybrid_4",             cec_funcs.f14, 1400.0),
            "f15": ("hybrid_5",             cec_funcs.f15, 1500.0),
            "f16": ("hybrid_6",             cec_funcs.f16, 1600.0),
            "f17": ("hybrid_7",             cec_funcs.f17, 1700.0),
            "f18": ("hybrid_8",             cec_funcs.f18, 1800.0),
            "f19": ("hybrid_9",             cec_funcs.f19, 1900.0),
            "f20": ("hybrid_10",            cec_funcs.f20, 2000.0),
            "f21": ("composition_1",        cec_funcs.f21, 2100.0),
            "f22": ("composition_2",        cec_funcs.f22, 2200.0),
            "f23": ("composition_3",        cec_funcs.f23, 2300.0),
            "f24": ("composition_4",        cec_funcs.f24, 2400.0),
            "f25": ("composition_5",        cec_funcs.f25, 2500.0),
            "f26": ("composition_6",        cec_funcs.f26, 2600.0),
            "f27": ("composition_7",        cec_funcs.f27, 2700.0),
            "f28": ("composition_8",        cec_funcs.f28, 2800.0),
            "f29": ("composition_9",        cec_funcs.f29, 2900.0),
            "f30": ("composition_10",       cec_funcs.f30, 3000.0),
        }

        self._NAME_TO_CODE = {info[0]: code for code, info in self._REGISTRY.items()}

    def get_function(self, key):
        """Load a CEC 2017 benchmark function by short code ('f1'..'f30') or name."""
        key = str(key).strip().lower()
        code = key if key in self._REGISTRY else self._NAME_TO_CODE.get(key)

        if code is None:
            valid_keys = [f"{c} ({info[0]})" for c, info in self._REGISTRY.items()]
            raise ValueError(f"Unknown CEC 2017 function: '{key}'. Valid options: {', '.join(valid_keys)}")

        name, cec_fn, bias = self._REGISTRY[code]
        self.code = code
        self.name = name
        self.varmin = -100.0
        self.varmax = 100.0

        def evaluate(x):
            err = float(cec_fn(x[None, :])[0]) - bias
            return 0.0 if err < CEC_ZERO_THRESHOLD else err

        self.costfunc = evaluate
        return self
