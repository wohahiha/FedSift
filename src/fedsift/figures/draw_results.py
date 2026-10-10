"""Draw mechanism, privacy-budget and attack comparisons from saved values."""
from fedsift.paths import RESOURCE_ROOT, RESULTS_ROOT
from pathlib import Path
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = Path(os.environ.get("FEDSIFT_FIGURE_OUTPUT", str(RESULTS_ROOT / "figures")))
BLUE = "#2671A3"
TEAL = "#258779"
GOLD = "#CA8B31"
GRAY = "#75818B"


def save_figure(figure, name, *, padding=None):
    options = {"bbox_inches": "tight", "pad_inches": padding} if padding is not None else {}
    for extension in ("pdf", "svg", "png"):
        figure.savefig(OUTPUT / f"{name}.{extension}", dpi=300, facecolor="white", **options)
    plt.close(figure)


def read_values():
    with (RESOURCE_ROOT / "figures/mechanism_budget_values.csv").open(encoding="utf-8-sig") as source:
        return {row["identity"]: float(row["plot_value"]) for row in csv.DictReader(source)}


def draw_mechanism_effects(values):
    labels = ["优化尺度", "二阶矩修正", "裁剪与正则化", "公共初始化", "扩展步长", "公共曲率"]
    figure, axes = plt.subplots(1, 2, figsize=(6.25, 2.25), sharey=True)
    for index, (axis, task) in enumerate(zip(axes, ("pima", "debrecen"))):
        means, lower, upper = (np.array([values[f"{task}/{direction}/{field}"] for direction in "ABCPLG"])
                               for field in ("vals", "lo", "hi"))
        positions = np.arange(6)[::-1]
        axis.errorbar(means, positions, xerr=[means-lower, upper-means], fmt="o", ms=3.8,
                      color=BLUE, ecolor=BLUE, lw=1, capsize=2)
        axis.axvline(0, color=GRAY, ls="--", lw=.75)
        axis.axhline(2.5, color="#DFE5E9", lw=.65)
        axis.set_title(("(a) Pima", "(b) Debrecen")[index], fontsize=9.3)
        axis.set_yticks(positions, labels, fontsize=8)
        axis.set_xlabel("平均对数损失差", fontsize=8)
        axis.tick_params(axis="x", labelsize=8)
        axis.spines[["top", "right"]].set_visible(False)
    figure.subplots_adjust(left=.19, right=.98, top=.87, bottom=.24, wspace=.24)
    save_figure(figure, "fig06_mechanism_effects", padding=.06)


def draw_privacy_budget(values):
    budgets = np.array([4, 8, 12])
    methods = ["baseline_sift", "P_sift", "L_sift", "G_sift", "comb_PLG_101_sift"]
    labels = ["基础配置", "公共初始化", "扩展步长", "公共曲率", "初始化与曲率"]
    colors = [GRAY, BLUE, GOLD, TEAL, "#85618B"]
    figure, axes = plt.subplots(1, 2, figsize=(6.25, 2.55))
    for index, (axis, task) in enumerate(zip(axes, ("pima", "debrecen"))):
        for method_index, method in enumerate(methods):
            losses = [values[f"{task}/{method}/epsilon={budget}"] for budget in budgets]
            axis.plot(budgets, losses, marker=["o", "s", "^", "D", "v"][method_index], ms=3, lw=1,
                      color=colors[method_index], label=labels[method_index])
        axis.set_title(("(a) Pima", "(b) Debrecen")[index], fontsize=9.3)
        axis.set(xlabel="隐私预算 ε", xticks=budgets)
        axis.set_ylabel("平均对数损失", fontsize=8)
        axis.tick_params(labelsize=8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#E6EBEE", lw=.55)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False,
                  fontsize=7.4, columnspacing=1.2)
    figure.subplots_adjust(left=.11, right=.98, top=.88, bottom=.28, wspace=.33)
    save_figure(figure, "fig07_privacy_budget")


def draw_attack_effects():
    plt.rcdefaults()
    plt.rcParams.update({"font.family": "Microsoft YaHei", "font.size": 9, "axes.labelsize": 9,
                         "axes.titlesize": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": .7, "xtick.major.width": .7, "ytick.major.width": .7,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": False,
                         "savefig.dpi": 300})
    with (RESOURCE_ROOT / "figures/attack_comparison.csv").open(encoding="utf-8-sig") as source:
        rows = list(csv.DictReader(source))
    lookup = {(row["task"], row["method"], row["condition"], row["variant_or_client"]): row for row in rows}
    colors = {"fedavg_nonprivate": "#6C7780", "P_dp_fedavg": "#356D9B", "P_sift": "#24847C", "comb_PLG_101_sift": "#24847C"}
    markers = {"fedavg_nonprivate": "s", "P_dp_fedavg": "o", "P_sift": "D", "comb_PLG_101_sift": "D"}
    labels = {"fedavg_nonprivate": "FedAvg", "P_dp_fedavg": "DP-FedAvg", "P_sift": "FedSift", "comb_PLG_101_sift": "FedSift"}
    figure, axes = plt.subplots(2, 2, figsize=(7.2, 5.3))
    for task_index, task in enumerate(("pima", "debrecen")):
        adopted = "P_sift" if task == "pima" else "comb_PLG_101_sift"
        for attack_index, attack in enumerate(("label_flip", "sign_flip")):
            axis = axes[task_index, attack_index]
            for method_index, method in enumerate(("fedavg_nonprivate", "P_dp_fedavg", adopted)):
                for client in range(5):
                    row = lookup[(task, method, attack, str(client))]
                    mean, lower, upper = (float(row[field]) for field in ("mean", "lower_95", "upper_95"))
                    axis.errorbar(client+1+(method_index-1)*.17, mean,
                                  yerr=[[max(0, mean-lower)], [max(0, upper-mean)]],
                                  fmt=markers[method], color=colors[method], ms=5, lw=1.05, capsize=3,
                                  label=labels[method])
            attack_label = "标签翻转" if attack == "label_flip" else "符号攻击"
            axis.set_title(f"({chr(97+2*task_index+attack_index)}) {task.capitalize()}：{attack_label}", loc="left")
            axis.set_xticks(range(1, 6))
            axis.set_xlabel("受攻击的客户端位置")
            axis.set_ylabel("平均损失增量")
            axis.axhline(0, color="#A4ADB4", ls="--", lw=.8)
            axis.grid(axis="y", color="#DDE3E7", lw=.55)
            axis.set_axisbelow(True)
            axis.margins(x=.10)
    from matplotlib.lines import Line2D
    legend_methods = ("fedavg_nonprivate", "P_dp_fedavg", "P_sift")
    figure.legend(handles=[Line2D([], [], color=colors[method], marker=markers[method], linestyle="none", label=labels[method])
                           for method in legend_methods], loc="lower center", ncol=3, frameon=False,
                  bbox_to_anchor=(.5, -.005), handletextpad=.4, columnspacing=1.3)
    figure.tight_layout(rect=(0, .07, 1, 1), w_pad=1.8, h_pad=1.5)
    save_figure(figure, "fig08_attack_effects", padding=.08)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    assert matplotlib.__version__ == "3.10.7" and np.__version__ in ("2.2.6", "2.3.5")
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"], "font.size": 9,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
                         "axes.unicode_minus": False, "mathtext.fontset": "stix"})
    values = read_values()
    draw_mechanism_effects(values)
    draw_privacy_budget(values)
    draw_attack_effects()
    print(json.dumps({"mechanism_budget_values": len(values), "attack_points": 60, "output": str(OUTPUT)}))


if __name__ == "__main__":
    main()
