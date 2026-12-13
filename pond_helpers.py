"""Core clustering, evaluation, and plotting utilities for the Pond DNA puzzle."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import squareform
from pond import Pond


def build_tree(reads: pd.DataFrame):
    """Return integer-coded reads and an average-linkage tree in mismatched bases."""
    bases = pd.Categorical(reads.to_numpy().ravel(), categories=list("ACGT")).codes
    if (bases < 0).any():
        raise ValueError("Every position must contain one of A, C, G or T.")
    bases = bases.reshape(reads.shape)
    one_hot = np.eye(4, dtype=np.float32)[bases].reshape(len(reads), -1)
    distances = np.clip(reads.shape[1] - one_hot @ one_hot.T, 0, None)
    np.fill_diagonal(distances, 0)
    return bases, linkage(squareform(distances, checks=False), method="average")


def consensus(group: np.ndarray) -> np.ndarray:
    """Return the most frequent base (0..3) at each position."""
    votes = np.stack([(group == base).sum(axis=0) for base in range(4)])
    return votes.argmax(axis=0)


def clean_clusters(bases, tree, height=8.5, merge_distance=4, singleton_distance=10):
    """Cut average-linkage tree and clean up splits using group consensus sequences."""
    labels = fcluster(tree, t=height, criterion="distance")
    ids, sizes = np.unique(labels, return_counts=True)
    centers = {i: consensus(bases[labels == i]) for i in ids[sizes >= 2]}

    while len(centers) > 1:
        groups = list(centers)
        seqs = np.stack(list(centers.values()))
        gaps = (seqs[:, None] != seqs[None, :]).sum(axis=2)
        np.fill_diagonal(gaps, bases.shape[1] + 1)
        i, j = np.unravel_index(gaps.argmin(), gaps.shape)
        if gaps[i, j] > merge_distance:
            break
        keep, drop = groups[i], groups[j]
        labels[labels == drop] = keep
        centers[keep] = consensus(bases[labels == keep])
        del centers[drop]

    if centers:
        groups = np.array(list(centers))
        seqs = np.stack(list(centers.values()))
        for single_id in ids[sizes == 1]:
            row = np.flatnonzero(labels == single_id)[0]
            gaps = (seqs != bases[row]).sum(axis=1)
            nearest = gaps.argmin()
            if gaps[nearest] <= singleton_distance:
                labels[row] = groups[nearest]

    ids, inverse, sizes = np.unique(labels, return_inverse=True, return_counts=True)
    order = np.argsort(-sizes, kind="stable")
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, len(ids) + 1)
    return ranks[inverse]


def analyze_mystery_pond(reads: pd.DataFrame):
    """Cluster pond_reads.csv and return tree, labels, and abundance table."""
    bases, tree = build_tree(reads)
    labels = clean_clusters(bases, tree)
    groups, counts = np.unique(labels, return_counts=True)
    abundance = pd.DataFrame({
        "Group": groups,
        "Reads": counts,
        "Share": counts / len(reads),
    }).set_index("Group")
    return tree, labels, abundance


def same_groups_across_cuts(reads: pd.DataFrame, labels, heights=np.arange(7.5, 12.01, 0.5)) -> bool:
    """True if consensus cleanup returns the same groups for every initial cut height."""
    bases, tree = build_tree(reads)
    same = lambda other: len(set(zip(labels, other))) == len(set(labels)) == len(set(other))
    return all(same(clean_clusters(bases, tree, height=h)) for h in heights)


def plot_mystery_pond(reads: pd.DataFrame, tree, abundance: pd.DataFrame):
    """Plot the average-linkage dendrogram and inferred species shares."""
    n_groups = len(abundance)
    lower, upper = tree[-n_groups, 2], tree[-n_groups + 1, 2]

    fig, (tree_ax, share_ax) = plt.subplots(1, 2, figsize=(10.8, 4.2), layout="constrained")
    leaf_size = lambda node: str(1 if node < len(reads) else int(tree[node - len(reads), 3]))
    dendrogram(
        tree, truncate_mode="lastp", p=22, ax=tree_ax, leaf_font_size=8,
        leaf_label_func=leaf_size, leaf_rotation=90, link_color_func=lambda _: "#406887"
    )
    tree_ax.axhspan(lower, upper, color="#358774", alpha=0.18, label=f"{n_groups}-group gap ({lower:.1f}–{upper:.1f})")
    tree_ax.axhline(8.5, color="#ac5127", linestyle="--", label="Initial cut (h = 8.5)")
    tree_ax.set(xlabel="Reads per branch tip", ylabel="Average mismatches", title="A. Tree cut on pond_reads.csv")
    tree_ax.legend(frameon=False, fontsize=8, loc="upper right")

    share = 100 * abundance["Share"]
    groups = abundance.index.to_numpy()
    share_ax.barh(groups, share, color="#358774", alpha=0.88)
    share_ax.invert_yaxis()
    for g, r, pct in zip(groups, abundance["Reads"], share):
        share_ax.text(pct + 0.6, g, f"{r} ({pct:.1f}%)", va="center", fontsize=8)
    share_ax.set(xlim=(0, 50), yticks=groups, xlabel="Share of 2,000 reads (%)",
                 ylabel="Species group", title=f"B. {n_groups} inferred species")
    share_ax.spines[["right", "top"]].set_visible(False)
    plt.show()


def evaluate_fresh_ponds(seeds=range(1000, 1100)) -> pd.DataFrame:
    """Compare the tree alone against consensus cleanup on fresh default ponds; list missed species' reads."""
    rows = []
    for seed in seeds:
        jar = Pond(seed=seed)
        bases, tree = build_tree(jar.reads)
        preds = {
            "Tree only (h=11)": fcluster(tree, 11, criterion="distance"),
            "Tree only (h=8.5)": fcluster(tree, 8.5, criterion="distance"),
            "Tree + cleanup (h=8.5)": clean_clusters(bases, tree),
        }
        for method, pred in preds.items():
            res = jar.evaluate(pred)
            rows.append({
                "Method": method,
                "Exact": (res["n_found"] == res["n_species"]) and (res["n_extra"] == 0),
                "Found": res["n_found"],
                "Species": res["n_species"],
                "Extra": res["n_extra"],
                "Missed": res["species_reads"][~res["species_found"]].tolist(),
            })
    df = pd.DataFrame(rows)
    return df.groupby("Method", sort=False).agg(
        Exact_pct=("Exact", lambda s: 100 * s.mean()),
        Found_pct=("Found", lambda s: 100 * s.sum() / df.loc[s.index, "Species"].sum()),
        Extra=("Extra", "sum"),
        Missed_reads=("Missed", lambda s: ", ".join(str(r) for lst in s for r in lst) or "none"),
    ).round(1)


def _wilson_ci(k, n, z=1.96):
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = (z / denom) * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)
    return max(0.0, center - half), min(1.0, center + half)


def evaluate_crowded_rarity(seeds=range(100, 300), n_species=80) -> pd.DataFrame:
    """Measure rare-species recovery for read counts 1..10 in crowded ponds; count extra groups."""
    target_counts = np.arange(1, 11)
    rng = np.random.default_rng(42)
    records, extra = [], 0
    for seed in seeds:
        jar = Pond(seed=seed, n_species=n_species)
        bases, tree = build_tree(jar.reads)
        res = jar.evaluate(clean_clusters(bases, tree))
        extra += res["n_extra"]
        for k in target_counts:
            eligible = np.flatnonzero(res["species_reads"] == k)
            if eligible.size:
                idx = rng.choice(eligible)
                records.append((k, bool(res["species_found"][idx])))

    sample = pd.DataFrame(records, columns=["Reads", "Found"])
    summary = sample.groupby("Reads")["Found"].agg(Trials="count", Found="sum")
    summary["Recovery"] = summary["Found"] / summary["Trials"]
    cis = [_wilson_ci(f, n) for f, n in zip(summary["Found"], summary["Trials"])]
    summary["Lower"] = [c[0] for c in cis]
    summary["Upper"] = [c[1] for c in cis]
    summary.attrs["extra_groups"] = extra
    return summary


def plot_validation(fresh_summary: pd.DataFrame, rare_summary: pd.DataFrame):
    """Plot fresh-pond accuracy and rare-species recovery side by side."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.8), layout="constrained")

    methods = fresh_summary.index.tolist()
    x = np.arange(len(methods))
    ax1.bar(x - 0.18, fresh_summary["Exact_pct"], width=0.34, color="#406887", label="Exact pond (0 extra)")
    ax1.bar(x + 0.18, fresh_summary["Found_pct"], width=0.34, color="#358774", label="Species found")
    for i, (e, f) in enumerate(zip(fresh_summary["Exact_pct"], fresh_summary["Found_pct"])):
        ax1.text(i - 0.18, e + 1.5, f"{e:.0f}%", ha="center", fontsize=8.5)
        ax1.text(i + 0.18, f + 1.5, f"{f:.1f}%", ha="center", fontsize=8.5)
    ax1.set(xticks=x, xticklabels=methods, ylim=(0, 114), ylabel="Accuracy (%)",
            title="A. 100 fresh default ponds (seeds 1000–1099)")
    ax1.spines[["right", "top"]].set_visible(False)
    ax1.legend(frameon=False, fontsize=8, loc="lower right")

    rate = 100 * rare_summary["Recovery"]
    err = np.vstack([rate - 100 * rare_summary["Lower"], 100 * rare_summary["Upper"] - rate])
    ax2.errorbar(rare_summary.index, rate, yerr=np.maximum(0, err), fmt="o", capsize=4,
                 color="#206d60", label="Recovery (95% Wilson CI)")
    ax2.axhline(95, linestyle="--", color="#ac5127", label="Reliable: CI above 95%")
    ax2.set(xticks=rare_summary.index, ylim=(93.5, 101.2), xlabel="Reads from target species",
            ylabel="Recovery (%)", title="B. Rare-species recovery (200 crowded ponds)")
    ax2.spines[["right", "top"]].set_visible(False)
    ax2.legend(frameon=False, fontsize=8, loc="lower right")
    extra = rare_summary.attrs.get("extra_groups")
    if extra is not None:
        ax2.text(0.02, 0.04, f"{extra} extra groups across these ponds", transform=ax2.transAxes, fontsize=8)
    plt.show()