"""
Generate Table 4 (D=50) and Table 5 (D=100) in Markdown format from raw
experiment files: 29 CEC 2017 functions showing Median (IQR) for AHIM, HIM,
AHIM-R, and Best Homogeneous (Oracle) with two-sided Mann-Whitney U signs
(+ / = / -) relative to AHIM and bottom W/T/L summary row.

Usage
-----
    python scripts/generate_tables.py [--results results] [--outdir results]
"""
import argparse
import glob
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analyze import parse_result_file, model_key, model_name, mwu_sign, problem_sort_key


HOM_KEYS = [
    ("ABC",  10, "none", ""), ("DE",   10, "none", ""),
    ("TLBO", 10, "none", ""), ("ARO",  10, "none", ""),
    ("ABC",  0,  "none", ""), ("DE",   0,  "none", ""),
    ("TLBO", 0,  "none", ""), ("ARO",  0,  "none", ""),
]
K_AHIM = ("ABC, DE, TLBO, ARO", 10, "alg", "bandit")
K_HIM  = ("ABC, DE, TLBO, ARO", 10, "none", "")
K_RAND = ("ABC, DE, TLBO, ARO", 10, "alg", "random")


def fmt_med_iqr(runs):
    arr = np.asarray(runs, dtype=np.float64)
    med = float(np.median(arr))
    q75, q25 = np.percentile(arr, [75, 25])
    iqr = float(q75 - q25)
    return f"{med:.2e} ({iqr:.2e})"


def build_table(dim_dir, dim_label, table_num):
    records = []
    for path in sorted(glob.glob(os.path.join(dim_dir, "**", "*.txt"), recursive=True)):
        rec = parse_result_file(path)
        if rec["problem"] and rec["runs"]:
            records.append(rec)

    by_prob = {}
    for rec in records:
        by_prob.setdefault(rec["problem"], {})[model_key(rec)] = rec

    probs = sorted(by_prob.keys(), key=problem_sort_key)

    wtl_him = [0, 0, 0]
    wtl_rnd = [0, 0, 0]
    wtl_hom = [0, 0, 0]

    lines = [
        f"### Tablo {table_num}: `{dim_label}` Fonksiyon Bazlı Sonuçlar — Medyan (IQR) ve `AHIM`'e Göre MWU (`+ / = / −`)",
        "",
        "| Fonk. | `AHIM` | `HIM` | `AHIM-R` | En İyi Homojen *(oracle)* |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]

    def bump(counter, s):
        if s == "+":
            counter[0] += 1
        elif s == "=":
            counter[1] += 1
        else:
            counter[2] += 1

    for p in probs:
        code = p.split()[0]
        fnum = code[1:]
        r_ahim = by_prob[p][K_AHIM]
        r_him  = by_prob[p][K_HIM]
        r_rnd  = by_prob[p][K_RAND]

        best_hom_k = min(HOM_KEYS, key=lambda k: (by_prob[p][k]["median"], by_prob[p][k]["mean"]))
        r_hom = by_prob[p][best_hom_k]

        s_him = mwu_sign(r_ahim["runs"], r_him["runs"])
        s_rnd = mwu_sign(r_ahim["runs"], r_rnd["runs"])
        s_hom = mwu_sign(r_ahim["runs"], r_hom["runs"])
        bump(wtl_him, s_him)
        bump(wtl_rnd, s_rnd)
        bump(wtl_hom, s_hom)

        # Bold lowest median among the three heterogeneous models (AHIM, HIM, AHIM-R)
        het_meds = [r_ahim["median"], r_him["median"], r_rnd["median"]]
        min_het = min(het_meds)

        c_ahim = fmt_med_iqr(r_ahim["runs"])
        if r_ahim["median"] == min_het:
            c_ahim = f"**{c_ahim}**"

        c_him = fmt_med_iqr(r_him["runs"])
        if r_him["median"] == min_het and r_him["median"] < r_ahim["median"]:
            c_him = f"**{c_him}**"
        c_him = f"{c_him} `{s_him.replace('-', '−')}`"

        c_rnd = fmt_med_iqr(r_rnd["runs"])
        if r_rnd["median"] == min_het and r_rnd["median"] < r_ahim["median"]:
            c_rnd = f"**{c_rnd}**"
        c_rnd = f"{c_rnd} `{s_rnd.replace('-', '−')}`"

        c_hom = f"{fmt_med_iqr(r_hom['runs'])} ({model_name(best_hom_k)}) `{s_hom.replace('-', '−')}`"

        lines.append(f"| $f_{{{fnum}}}$ | {c_ahim} | {c_him} | {c_rnd} | {c_hom} |")

    lines.append(
        f"| **W / T / L** | — | **`{wtl_him[0]} / {wtl_him[1]} / {wtl_him[2]}`** "
        f"| **`{wtl_rnd[0]} / {wtl_rnd[1]} / {wtl_rnd[2]}`** "
        f"| `{wtl_hom[0]} / {wtl_hom[1]} / {wtl_hom[2]}` |"
    )
    lines.append("")
    lines.append(
        "*Değerler 51 bağımsız tekrarın medyanı ve çeyrekler arası açıklığıdır (IQR, 3 anlamlı basamak). "
        "İşaretler `AHIM`'e göre çift yönlü Mann–Whitney U testini ($\\alpha = 0.05$) gösterir: "
        "`+` = `AHIM` anlamlı daha iyi, `=` = fark yok, `−` = ilgili model anlamlı daha iyi. "
        "En iyi homojen sütunu, sekiz homojen modelden medyanı en düşük olanını (parantezde model adı) verir (oracle kıyası). "
        "Kalın değer, `AHIM`, `HIM` ve `AHIM-R` arasında en düşük medyanı gösterir; oracle sütunu bu karşılaştırmaya dahil değildir. "
        "Bazı fonksiyonlarda medyanlar gösterilen basamakta eşit görünse de dağılımlar anlamlı biçimde farklı olabilir "
        "(ör. IQR'si $10^{-7}$ düzeyinde olan $f_{28}$, `D = 50`).*"
    )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Generate Table 4 (D=50) and Table 5 (D=100) Markdown tables")
    parser.add_argument("--results", type=str, default="results", help="Path to results/ directory")
    parser.add_argument("--outdir", type=str, default="results", help="Directory to write table4_D50.md and table5_D100.md")
    args = parser.parse_args()

    t4 = build_table(os.path.join(args.results, "D50"), "D = 50", 4)
    t5 = build_table(os.path.join(args.results, "D100"), "D = 100", 5)

    p4 = os.path.join(args.outdir, "D50", "summary", "table4_D50.md")
    p5 = os.path.join(args.outdir, "D100", "summary", "table5_D100.md")
    os.makedirs(os.path.dirname(p4), exist_ok=True)
    os.makedirs(os.path.dirname(p5), exist_ok=True)
    with open(p4, "w", encoding="utf-8") as f:
        f.write(t4)
    with open(p5, "w", encoding="utf-8") as f:
        f.write(t5)
    print(f"Saved: {p4}")
    print(f"Saved: {p5}")


if __name__ == "__main__":
    main()
