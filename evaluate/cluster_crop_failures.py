"""Unsupervised failure analysis for the stage-2 tip model (MTH 4224 Project 2).

Question: are there *kinds* of crops the two-channel TipUNet gets wrong?

Plain-English recipe
--------------------
1. Run every tip crop through the trained TipUNet once.
   - Keep its normal output (the anther/stigma heatmaps) so we can score it.
   - Also grab the "bottleneck" activations: the middle of the U, where the
     network has squeezed a 256x256 crop down to 128 numbers per 32x32 cell.
     Averaging over the 32x32 grid gives one 128-number "description" of the
     crop in the model's own terms (an embedding).
2. Standardise those 128 numbers, compress them with PCA, then group the crops
   with k-means. No labels are used here: this is the unsupervised part.
3. Only afterwards, bring the labels back and compute anther/stigma precision
   and recall inside each cluster. If one cluster scores much worse, that
   cluster is a "kind of crop the model fails on".
4. Distance to the nearest cluster centre is an "unusualness" score. We check
   whether crops that are far from every centre (unlike the training data)
   score worse, which is what a Pi-side "don't trust this crop" flag needs.

Run from the repo root:  python evaluate/cluster_crop_failures.py --dataset datasets/tip_crops_v2 \
          --run runs/tips_w16_256_calibrated_v1 --out runs/crop_clusters_v1
Needs: torch, numpy, pillow, scikit-learn, matplotlib. CPU is fine (~1 min).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repo root, so `lilycascade` imports work


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', type=Path, required=True, help='tip crop folder with manifest.json')
    p.add_argument('--run', type=Path, required=True, help='training run with best.pt, source/, suggested_thresholds.json')
    p.add_argument('--out', type=Path, required=True, help='new output folder')
    p.add_argument('--k', type=int, default=0, help='number of clusters; 0 = pick 3..6 by silhouette score')
    p.add_argument('--pca-variance', type=float, default=0.90, help='keep enough PCA components for this share of variance')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--names', default='', help='optional comma-separated cluster names for the chart, e.g. after looking at cluster_examples.png')
    return p.parse_args()


def load_model(run):
    """Load best.pt with the shared lilycascade package code."""
    from lilycascade.tip_model import load_tip_model, find_peaks
    from lilycascade.training import valid_heatmap, match_points
    model, ckpt = load_tip_model(run / 'best.pt')
    model.eval()
    return model, find_peaks, valid_heatmap, match_points, ckpt


def assign_cluster(bottleneck, cluster_model):
    """Pi-side helper: bottleneck is the 128x32x32 array from model.bottom for ONE crop."""
    z = np.asarray(bottleneck, dtype=np.float64)
    e = np.concatenate([z.mean((1, 2)), z.std((1, 2), ddof=1)])   # torch .std() is the n-1 version
    f = ((e - cluster_model['scaler_mean']) / cluster_model['scaler_scale'] - cluster_model['pca_mean']) @ cluster_model['pca_components'].T
    d = np.linalg.norm(cluster_model['centroids'] - f, axis=1)
    return int(d.argmin()), float(d.min())


def colour_stats(rgb, record):
    """A few human-readable numbers per crop, used only to *describe* clusters."""
    x0, y0 = record['padding_xy']; w, h = record['resized_wh']
    real = rgb[y0:y0 + h, x0:x0 + w]                      # ignore letterbox padding
    mx, mn = real.max(-1), real.min(-1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    r, g, b = real[..., 0], real[..., 1], real[..., 2]
    return {
        'brightness': float(real.mean()),
        'saturation': float(sat.mean()),
        'green_share': float(((g > r * 1.05) & (g > b)).mean()),   # share of leaf-ish pixels
        'contrast': float(real.mean(-1).std()),
        'crop_width_px': int(record['crop_xyxy'][2] - record['crop_xyxy'][0]),  # in the original photo
    }


@torch.inference_mode()
def run_model(model, dataset, records):
    """One forward pass per crop; a hook copies the bottleneck activations."""
    grabbed = {}
    hook = model.bottom.register_forward_hook(lambda m, i, o: grabbed.__setitem__('z', o))
    embeddings, heatmaps, images = [], [], []
    for r in records:
        with Image.open(dataset / r['image']) as im:
            rgb = np.asarray(im.convert('RGB'), dtype=np.float32) / 255.
        x = torch.from_numpy(rgb.transpose(2, 0, 1).copy())[None]
        heatmaps.append(model(x).sigmoid()[0].numpy())
        z = grabbed['z'][0]                                    # 128 x 32 x 32
        embeddings.append(torch.cat([z.mean((1, 2)), z.std((1, 2))]).numpy())  # 256 numbers
        images.append(rgb)
    hook.remove()
    return np.stack(embeddings), heatmaps, images


def score(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else float('nan')
    r = tp / (tp + fn) if tp + fn else float('nan')
    return p, r


def main():
    a = parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((a.dataset / 'manifest.json').read_text())
    records = manifest['samples']
    thresholds = json.loads((a.run / 'suggested_thresholds.json').read_text())
    thr = [thresholds['thresholds']['anther_tip'], thresholds['thresholds']['stigma_tip']]
    radius = thresholds['match_radius_crop_px']
    model, find_peaks, valid_heatmap, match_points, ckpt = load_model(a.run)
    min_dist = ckpt['config']['min_peak_distance']

    # 1. embeddings + predictions
    emb, maps, images = run_model(model, a.dataset, records)

    # 2. unsupervised grouping (labels not touched)
    scaler = StandardScaler().fit(emb)
    scaled = scaler.transform(emb)
    pca = PCA(n_components=a.pca_variance, random_state=a.seed).fit(scaled)
    feats = pca.transform(scaled)
    sil = {}
    for k in range(3, 7):
        sil[k] = float(silhouette_score(feats, KMeans(k, n_init=20, random_state=a.seed).fit_predict(feats)))
    k = a.k or max(sil, key=sil.get)
    km = KMeans(k, n_init=20, random_state=a.seed).fit(feats)
    labels = km.labels_
    dist = np.linalg.norm(feats - km.cluster_centers_[labels], axis=1)
    # Re-number clusters so 0 is the biggest; easier to talk about.
    order = np.argsort(-np.bincount(labels, minlength=k))
    remap = {int(old): new for new, old in enumerate(order)}
    labels = np.array([remap[int(l)] for l in labels])

    # 3. score every crop with the normal post-processing
    rows = []
    for i, r in enumerate(records):
        row = {'id': r['id'], 'split': r['split'], 'kind': r['kind'], 'cluster': int(labels[i]),
               'distance_to_centre': float(dist[i]), **colour_stats(images[i], r)}
        for c, name in enumerate(['anther', 'stigma']):
            peaks = find_peaks(valid_heatmap(maps[i][c], r), thr[c], min_dist)
            tp, fp, fn, _ = match_points(peaks, r['points_xy'][c], radius)
            row.update({f'{name}_gt': len(r['points_xy'][c]), f'{name}_tp': tp, f'{name}_fp': fp, f'{name}_fn': fn})
        errs = row['anther_fp'] + row['anther_fn'] + row['stigma_fp'] + row['stigma_fn']
        row['errors'] = errs
        row['error_rate'] = errs / max(row['anther_gt'] + row['stigma_gt'], 1)   # mistakes per true tip
        row['pc1'], row['pc2'] = float(feats[i, 0]), float(feats[i, 1])
        rows.append(row)

    with open(a.out / 'per_crop.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    # 4. per-cluster summary, split by train / val
    summary = {'k': k, 'silhouette_by_k': sil, 'pca_components': int(pca.n_components_),
               'pca_variance_kept': float(pca.explained_variance_ratio_.sum()),
               'thresholds': {'anther': thr[0], 'stigma': thr[1]}, 'match_radius_px': radius, 'clusters': []}
    for c in range(k):
        entry = {'cluster': c}
        for split in ('train', 'val', 'all'):
            sel = [r for r in rows if r['cluster'] == c and (split == 'all' or r['split'] == split)]
            e = {'crops': len(sel)}
            for name in ('anther', 'stigma'):
                tp, fp, fn = (sum(r[f'{name}_{s}'] for r in sel) for s in ('tp', 'fp', 'fn'))
                p, rc = score(tp, fp, fn)
                e[name] = {'tp': tp, 'fp': fp, 'fn': fn, 'precision': p, 'recall': rc}
            entry[split] = e
        sel = [r for r in rows if r['cluster'] == c]
        entry['describe'] = {key: float(np.mean([r[key] for r in sel])) for key in
                             ('brightness', 'saturation', 'green_share', 'contrast', 'crop_width_px', 'anther_gt', 'stigma_gt')}
        entry['describe']['background_crops'] = sum(r['kind'] == 'background' for r in sel)
        entry['describe']['session01_share'] = float(np.mean([r['id'].startswith('session01') for r in sel]))
        summary['clusters'].append(entry)

    # 5. does "far from any centre" predict failure? (Spearman rank correlation)
    def spearman(x, y):
        rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
        return float(np.corrcoef(rx, ry)[0, 1])
    flower = [r for r in rows if r['kind'] == 'flower']
    for split in ('train', 'val'):
        s = [r for r in flower if r['split'] == split]
        summary[f'spearman_distance_vs_errors_{split}'] = spearman([r['distance_to_centre'] for r in s],
                                                                    [r['error_rate'] for r in s])
    (a.out / 'cluster_summary.json').write_text(json.dumps(summary, indent=2))

    # Everything needed to put a NEW crop into a cluster, numpy only (for the Pi):
    #   f = ((embedding - scaler_mean) / scaler_scale - pca_mean) @ pca_components.T
    #   cluster = argmin ||f - centroids||   (centroids already re-numbered)
    np.savez(a.out / 'cluster_model.npz', scaler_mean=scaler.mean_, scaler_scale=scaler.scale_,
             pca_mean=pca.mean_, pca_components=pca.components_,
             centroids=km.cluster_centers_[order],
             val_anther_recall=np.array([summary['clusters'][c]['val']['anther']['recall'] for c in range(k)]))

    make_figures(a.out, rows, summary, images, records, [n.strip() for n in a.names.split(',')] if a.names else [])
    print(json.dumps(summary, indent=2))


def make_figures(out, rows, summary, images, records, names):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    k = summary['k']
    colours = ['#2a6fdb', '#e8833a', '#3aa676', '#c23b5a', '#8a5cc2', '#7a7a7a'][:k]

    # (a) slide chart: precision & recall per cluster on held-out validation crops
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, name in zip(axes, ('anther', 'stigma')):
        xs = np.arange(k); width = 0.38
        P = [summary['clusters'][c]['val'][name]['precision'] for c in range(k)]
        R = [summary['clusters'][c]['val'][name]['recall'] for c in range(k)]
        bp = ax.bar(xs - width / 2, np.nan_to_num(P), width, color='#2a6fdb', label='precision')
        br = ax.bar(xs + width / 2, np.nan_to_num(R), width, color='#e8833a', label='recall')
        for bars, vals in ((bp, P), (br, R)):
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, (0 if np.isnan(v) else v) + 0.02,
                        'n/a' if np.isnan(v) else f'{v:.2f}', ha='center', fontsize=8)
        n = [summary['clusters'][c]['val']['crops'] for c in range(k)]
        gt = [summary['clusters'][c]['val'][name]['tp'] + summary['clusters'][c]['val'][name]['fn'] for c in range(k)]
        label = lambda c: f'C{c}: {names[c]}' if c < len(names) else f'C{c}'
        ax.set_xticks(xs, [f'{label(c)}\n{n[c]} crops, {gt[c]} tips' for c in range(k)], fontsize=8)
        ax.set_title(f'{name.capitalize()} tips (validation crops)')
        ax.set_ylim(0, 1.1); ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('score'); axes[0].legend(frameon=False, loc='upper left')
    fig.suptitle('TipUNet accuracy by k-means cluster of its bottleneck features', fontsize=12)
    fig.tight_layout(); fig.savefig(out / 'cluster_precision_recall.png', dpi=200); plt.close(fig)

    # (b) PCA map coloured by cluster, marker size = errors
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for c in range(k):
        for split, marker in (('train', 'o'), ('val', '^')):
            s = [r for r in rows if r['cluster'] == c and r['split'] == split]
            ax.scatter([r['pc1'] for r in s], [r['pc2'] for r in s], s=[20 + 12 * r['errors'] for r in s],
                       c=colours[c], marker=marker, alpha=0.75, edgecolors='white', linewidths=0.5,
                       label=f'C{c}' if split == 'train' else None)
    ax.set_xlabel('PC 1'); ax.set_ylabel('PC 2'); ax.legend(frameon=False, title='cluster')
    ax.set_title('Crops in feature space (circle=train, triangle=val, size=errors)', fontsize=10)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(); fig.savefig(out / 'cluster_map.png', dpi=200); plt.close(fig)

    # (c) example crops per cluster, so a person can name each cluster
    per = 6
    fig, axes = plt.subplots(k, per, figsize=(per * 1.6, k * 1.75))
    axes = np.atleast_2d(axes)
    for c in range(k):
        idx = sorted([i for i, r in enumerate(rows) if r['cluster'] == c], key=lambda i: rows[i]['distance_to_centre'])
        pick = idx[:per]
        for j in range(per):
            ax = axes[c, j]; ax.axis('off')
            if j < len(pick):
                ax.imshow(images[pick[j]])
                r = rows[pick[j]]
                ax.set_title(f"{r['split']} err {r['errors']}", fontsize=7)
        axes[c, 0].text(-30, 128, f'C{c}', fontsize=12, ha='right', va='center', color=colours[c], weight='bold')
    fig.suptitle('Most typical crops in each cluster', fontsize=11)
    fig.tight_layout(); fig.savefig(out / 'cluster_examples.png', dpi=150); plt.close(fig)


if __name__ == '__main__':
    main()
