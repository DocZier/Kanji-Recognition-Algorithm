import os
import glob
import json
import math
import time
from pathlib import Path
from collections import defaultdict, namedtuple, deque
import numpy as np
import cv2
import matplotlib.pyplot as plt
from skimage import color, filters, morphology
from skimage.morphology import disk, skeletonize
from scipy import ndimage as ndi

BASE_DIR = "kanji_dataset_strokes_filt"
IMAGES_DIR = os.path.join(BASE_DIR, "Images")
ANN_DIR = os.path.join(BASE_DIR, "annotations")
TEST_SUBSET_FP = os.path.join(BASE_DIR, "test_subset.json")

IMG_SZ = 256
SNAP_MAX_SEARCH = 32
NODE_MERGE_TOL = 6.0
NODE_DIR_RADIUS = 10
STEP_PX = 3.0
STEP_SEARCH_RADIUS = 2.0
MAX_STEPS = 1000
ANGLE_BIN_COUNT = 12
MERGE_ANGLE_THRESH_DEG = 45.0
ANGLE_TOL = 12.0
VERTICAL_DEPTH_THRESH_PX = 6.0

def unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n < 1e-8:
        return np.array([0.0, 0.0])
    return v / n

def ang_diff(a, b):
    if np.linalg.norm(a) < 1e-8 or np.linalg.norm(b) < 1e-8:
        return math.pi
    an = math.atan2(a[1], a[0])
    bn = math.atan2(b[1], b[0])
    d = abs(an - bn)
    if d > math.pi:
        d = 2*math.pi - d
    return d

class KanjiDatabase:
    def __init__(self, annotations_dir):
        self.seq_map = defaultdict(list)
        self.kanji_by_seq = defaultdict(list)
        annotations_dir = Path(annotations_dir)
        for p in annotations_dir.glob("*.json"):
            try:
                with open(p, 'r', encoding='utf-8') as f:
                    ann = json.load(f)
            except Exception:
                continue
            kanji = ann.get("kanji", None)
            strokes = ann.get("strokes", [])
            style = ann.get("style", "STYLE:unknown")
            if kanji is None or len(strokes) == 0:
                continue
            seq = []
            seq.append(f"STYLE:{style}")
            seq += self._sequence_from_strokes_sorted(strokes)
            seq = tuple(seq)
            if len(seq) == 0:
                continue
            self.seq_map[kanji].append(seq)
            self.kanji_by_seq[seq].append(kanji)

    def _sequence_from_strokes_sorted(self, strokes):
        seq_items = []
        for i, s in enumerate(strokes):
            cls = s.get('class', None)
            if cls is None:
                cls = f"IDX_{i}"
            a = np.array(s['start'], dtype=float)
            b = np.array(s['end'], dtype=float)
            centroid = ((a + b) / 2.0).tolist()
            seq_items.append((centroid, str(cls)))
        seq_items.sort(key=lambda it: (it[0][1], it[0][0]))
        return [cls for _, cls in seq_items]

    def all_sequences(self):
        return list(self.kanji_by_seq.keys())

    def match_sequence(self, seq_pred, topk=5):
      def levenshtein_distance(a, b):
          n, m = len(a), len(b)
          if n == 0:
              return 1.0 * m
          if m == 0:
              return 1.0 * n

          dp = [[0.0] * (m + 1) for _ in range(n + 1)]

          for i in range(1, n + 1):
              dp[i][0] = dp[i - 1][0] + 1.0
          for j in range(1, m + 1):
              dp[0][j] = dp[0][j - 1] + 1.0

          for i in range(1, n + 1):
              for j in range(1, m + 1):
                  if a[i - 1] == b[j - 1]:
                      cost = 0.0
                  else:
                      cost = 1.0
                  dp[i][j] = min(
                      dp[i - 1][j] + 1.0,
                      dp[i][j - 1] + 1.0,
                      dp[i - 1][j - 1] + cost
                  )

          return dp[n][m]

      dists = []
      all_seq_keys = self.all_sequences()
      for seq in all_seq_keys:
          d = levenshtein_distance(seq_pred, list(seq))
          dists.append((d, seq))

      dists.sort(key=lambda x: x[0])

      results = []
      for d, seq in dists[:topk]:
          results.append((d, seq, self.kanji_by_seq.get(seq, [])))
      return results

def image_to_mask(img):
    if img.ndim == 3:
        gray = color.rgb2gray(img)
    else:
        gray = img.astype(float)/255.0
    thresh = filters.threshold_otsu(gray)
    mask = gray < thresh
    return mask

def compute_thin_mask(mask):
    th = mask.copy()
    return th.astype(bool)

def get_skeleton_from_mask_bool(mask_bool):
    th = mask_bool.copy()
    skel = skeletonize(th).astype(np.uint8)
    return skel

def skeleton_pixels_list(skel):
    ys, xs = np.nonzero(skel)
    if ys.size == 0:
        return np.empty((0,2), dtype=int)
    return np.vstack([xs, ys]).T

def skeleton_degrees(skel):
    kernel = np.ones((3,3), dtype=int)
    neigh_count = ndi.convolve(skel.astype(int), kernel, mode='constant', cval=0)
    neigh_count = neigh_count - skel
    deg = (skel > 0) * neigh_count
    return deg

class Node:
    def __init__(self, coord, id=None):
        self.coord = np.array(coord, dtype=float)
        self.dirs = []
        self.id = id
        self.initial_degree = 0
        self.used_count = 0

    def add_direction(self, vec):
        u = unit(vec)
        for d in self.dirs:
            if ang_diff(d['vec'], u) < math.radians(18):
                return
        self.dirs.append({'vec': u, 'available': True})

    def finalize_degree(self):
        self.initial_degree = len(self.dirs)

    def mark_direction_as_used(self, vec):
        u = unit(vec)
        best_idx = None
        best_ang = 1e9
        for i, d in enumerate(self.dirs):
            a = ang_diff(d['vec'], u)
            if a < best_ang:
                best_ang = a
                best_idx = i
        if best_idx is not None and best_ang < math.radians(60):
            if self.dirs[best_idx]['available']:
                self.dirs[best_idx]['available'] = False
                self.used_count += 1

    def remove_direction_close_to(self, vec):
        u = unit(vec)
        remove_idx = None
        best_ang = 1e9
        for i, d in enumerate(self.dirs):
            a = ang_diff(d['vec'], u)
            if a < best_ang:
                best_ang = a
                remove_idx = i
        if remove_idx is not None and best_ang < math.radians(60):
            self.dirs.pop(remove_idx)

    def available_count(self):
        return sum(1 for d in self.dirs if d['available'])

    def is_saturated(self):
        return self.available_count() == 0

    def get_available_dirs(self):
        return [d for d in self.dirs if d['available']]

    def __repr__(self):
        return f"Node(id={self.id}, coord={self.coord.tolist()}, deg={self.initial_degree}, used={self.used_count})"

def find_image_for_stem(images_dir, stem):
    p = Path(images_dir)
    candidates = list(p.rglob(f"{stem}*"))
    if candidates:
        for c in candidates:
            if c.is_file():
                return str(c)
    patterns = [f"{stem}.png", f"{stem}.jpg", f"{stem}.jpeg", f"{stem}.bmp", f"{stem}.tif"]
    for pat in patterns:
        files = list(p.rglob(pat))
        if files:
            return str(files[0])
    return None

def normalize_point_to_skeleton_nearest(pt, skel, max_search=SNAP_MAX_SEARCH):
    h,w = skel.shape
    x0, y0 = int(round(pt[0])), int(round(pt[1]))
    x0 = np.clip(x0, 0, w-1)
    y0 = np.clip(y0, 0, h-1)
    if skel[y0, x0]:
        return np.array([float(x0), float(y0)])
    best_coord = None
    best_dist = 1e9
    for r in range(1, max_search+1):
        x_min = max(0, x0 - r)
        x_max = min(w-1, x0 + r)
        y_min = max(0, y0 - r)
        y_max = min(h-1, y0 + r)
        sub = skel[y_min:y_max+1, x_min:x_max+1]
        if sub.size == 0 or not np.any(sub):
            continue
        ys, xs = np.nonzero(sub)
        coords = np.vstack([xs + x_min, ys + y_min]).T
        dists = np.linalg.norm(coords - np.array([x0,y0]), axis=1)
        idx = np.argmin(dists)
        if dists[idx] < best_dist:
            best_dist = dists[idx]
            best_coord = coords[idx]
        if best_coord is not None:
            break
    if best_coord is not None:
        return np.array([float(best_coord[0]), float(best_coord[1])])
    return np.array([float(x0), float(y0)])

def build_nodes_from_annotation_pref(strokes, skel):
    pts = []
    for s in strokes:
        pts.append(tuple(s['start']))
        pts.append(tuple(s['end']))
    snapped = [tuple(normalize_point_to_skeleton_nearest(p, skel, max_search=SNAP_MAX_SEARCH)) for p in pts]
    uniq = []
    for p in snapped:
        found = False
        for u in uniq:
            if np.linalg.norm(np.array(u) - np.array(p)) <= NODE_MERGE_TOL:
                found = True
                break
        if not found:
            uniq.append(p)
    nodes = [Node(coord=np.array(u), id=i) for i,u in enumerate(uniq)]
    return nodes

def _neighbors8(pt, h, w):
    x, y = int(pt[0]), int(pt[1])
    nbrs = []
    for dy in (-1,0,1):
        for dx in (-1,0,1):
            if dx == 0 and dy == 0:
                continue
            nx = x + dx
            ny = y + dy
            if 0 <= nx < w and 0 <= ny < h:
                nbrs.append((nx, ny))
    return nbrs

def _analyze_directions_dfs(skel, node, radius):
    h_full, w_full = skel.shape
    cx, cy = int(round(node.coord[0])), int(round(node.coord[1]))

    y_min = max(0, cy - radius)
    y_max = min(h_full - 1, cy + radius)
    x_min = max(0, cx - radius)
    x_max = min(w_full - 1, cx + radius)

    visited = set()
    exits = []
    paths_map = {}

    def is_border(y, x):
        return y == y_min or y == y_max or x == x_min or x == x_max

    def dfs(y, x, current_path):
        if (y, x) in visited:
            return False

        visited.add((y, x))
        current_path.append((x, y))

        if is_border(y, x):
            if not (y == cy and x == cx):
                exits.append((y, x))
                paths_map[(y, x)] = list(current_path)
                return True
            else:
                return False

        for ny, nx in _neighbors8((y, x), h_full, w_full):
            if skel[ny, nx] == 1:
                dfs(ny, nx, current_path)

        current_path.pop()
        return len(exits) > 0

    visited.clear()
    exits.clear()
    paths_map.clear()

    dfs(cy, cx, [])

    unique_dirs = []
    seen_angles = set()
    neighbors_info = []

    for ey, ex in exits:
        vec = np.array([ex - cx, ey - cy], dtype=float)
        u = unit(vec)

        angle = math.atan2(u[1], u[0])
        angle_bin = round(angle, 1)

        if angle_bin not in seen_angles:
            seen_angles.add(angle_bin)
            unique_dirs.append(vec)
            path = paths_map.get((ey, ex), [])
            neighbors_info.append({
                'px': (ex, ey),
                'vec': u,
                'valid': True,
                'path': path
            })

    for vec in unique_dirs:
        node.add_direction(vec)

    return neighbors_info

def detect_node_directions(nodes, skel, radius=NODE_DIR_RADIUS, bins=ANGLE_BIN_COUNT):
    skel_pts = skeleton_pixels_list(skel)
    if skel_pts.size == 0:
        for n in nodes:
            n.finalize_degree()
        return

    for node in nodes:
        _analyze_directions_dfs(skel, node, radius)
        node.finalize_degree()

Pair = namedtuple('Pair', ['a_id', 'b_id', 'path_points'])

def find_node_by_coordinate(nodes, coord, tol=STEP_PX):
    for n in nodes:
        if np.linalg.norm(n.coord - coord) <= tol:
            return n.id
    return None

def trace_from_node(node, dir_vec, nodes, skel, comp_labels, visited_mask, step_px_local=STEP_PX):
    h,w = skel.shape
    current_pt = node.coord.copy()
    prev_vec = unit(dir_vec)
    path_pts = [current_pt.copy()]
    steps = 0
    start_label = comp_labels[int(round(current_pt[1])), int(round(current_pt[0]))]

    while steps < MAX_STEPS:
        steps += 1
        predicted = current_pt + prev_vec * step_px_local

        for other in nodes:
            if other.id == node.id:
                continue
            if np.linalg.norm(other.coord - predicted) <= step_px_local:
                lab = comp_labels[int(round(other.coord[1])), int(round(other.coord[0]))]
                if lab != start_label or lab == 0:
                    return None, path_pts, prev_vec
                if node.is_saturated() or other.is_saturated():
                    return None, path_pts, prev_vec
                path_pts.append(other.coord.copy())
                return other.id, path_pts, prev_vec

        x0,y0 = int(round(predicted[0])), int(round(predicted[1]))
        x_min = max(0, x0 - int(math.ceil(STEP_SEARCH_RADIUS)))
        x_max = min(w-1, x0 + int(math.ceil(STEP_SEARCH_RADIUS)))
        y_min = max(0, y0 - int(math.ceil(STEP_SEARCH_RADIUS)))
        y_max = min(h-1, y0 + int(math.ceil(STEP_SEARCH_RADIUS)))
        sub = skel[y_min:y_max+1, x_min:x_max+1]

        if sub.size == 0 or not np.any(sub):
            search_r = int(math.ceil(STEP_SEARCH_RADIUS*2))
            x_min = max(0, x0 - search_r)
            x_max = min(w-1, x0 + search_r)
            y_min = max(0, y0 - search_r)
            y_max = min(h-1, y0 + search_r)
            sub = skel[y_min:y_max+1, x_min:x_max+1]

        if sub.size == 0 or not np.any(sub):
            return None, path_pts, prev_vec

        ys, xs = np.nonzero(sub)
        coords = np.vstack([xs + x_min, ys + y_min]).T.astype(float)
        cand_vecs_from_current = coords - current_pt
        norms = np.linalg.norm(cand_vecs_from_current, axis=1)
        norms[norms < 1e-6] = 1e-6
        cand_dir_unit = (cand_vecs_from_current.T / norms).T
        angs = np.array([ang_diff(d, prev_vec) for d in cand_dir_unit])

        penalties = np.zeros_like(angs)
        for i, c in enumerate(coords):
            yi = int(round(c[1]))
            xi = int(round(c[0]))
            if 0 <= yi < h and 0 <= xi < w and visited_mask[yi, xi]:
                penalties[i] += math.radians(30)

        scores = angs + penalties
        best_idx = np.argmin(scores)
        best_pt = coords[best_idx]
        best_dir = cand_dir_unit[best_idx]

        current_pt = best_pt
        prev_vec = unit(best_dir)
        path_pts.append(current_pt.copy())

        yi = int(round(current_pt[1]))
        xi = int(round(current_pt[0]))
        if 0 <= yi < h and 0 <= xi < w:
            visited_mask[yi, xi] = True

        nid = find_node_by_coordinate(nodes, current_pt, tol=step_px_local)
        if nid is not None and nid != node.id:
            lab = comp_labels[int(round(current_pt[1])), int(round(current_pt[0]))]
            if lab != start_label or lab == 0:
                return None, path_pts, prev_vec
            other_node = next((n for n in nodes if n.id == nid), None)
            if other_node is None:
                return None, path_pts, prev_vec
            if node.is_saturated() or other_node.is_saturated():
                return None, path_pts, prev_vec
            return nid, path_pts, prev_vec

    return None, path_pts, prev_vec

def stage1_tracing(nodes, skel, comp_labels):
    nodes_sorted = sorted(nodes, key=lambda n:(n.coord[1], n.coord[0]))
    id2node = {n.id:n for n in nodes_sorted}
    visited_mask = np.zeros_like(skel, dtype=bool)
    pairs = {}

    def nodes_already_paired(node, other, pairs_dict):

        key = tuple(sorted((node.id, other.id)))
        if key in pairs_dict:
            return True
        if hasattr(node, 'has_pair_with') and callable(getattr(node, 'has_pair_with')):
            try:
                if node.has_pair_with(other.id):
                    return True
            except Exception:
                pass

        if hasattr(other, 'has_pair_with') and callable(getattr(other, 'has_pair_with')):
            try:
                if other.has_pair_with(node.id):
                    return True
            except Exception:
                pass
        for attr in ('paired_ids', 'paired', 'paired_with'):
            if hasattr(node, attr):
                try:
                    col = getattr(node, attr)
                    if other.id in col:
                        return True
                except Exception:
                    pass
            if hasattr(other, attr):
                try:
                    col = getattr(other, attr)
                    if node.id in col:
                        return True
                except Exception:
                    pass
        for attr in ('pairs',):
            if hasattr(node, attr):
                try:
                    col = getattr(node, attr)
                    for item in col:
                        if hasattr(item, 'a_id') and hasattr(item, 'b_id'):
                            if other.id in (item.a_id, item.b_id):
                                return True
                        elif isinstance(item, (tuple, list)) and len(item) >= 2:
                            if other.id in item:
                                return True
                        elif item == other.id:
                            return True
                except Exception:
                    pass
            if hasattr(other, attr):
                try:
                    col = getattr(other, attr)
                    for item in col:
                        if hasattr(item, 'a_id') and hasattr(item, 'b_id'):
                            if node.id in (item.a_id, item.b_id):
                                return True
                        elif isinstance(item, (tuple, list)) and len(item) >= 2:
                            if node.id in item:
                                return True
                        elif item == node.id:
                            return True
                except Exception:
                    pass

        return False

    for node in nodes_sorted:
        if node.initial_degree == 0:
            continue
        if node.is_saturated():
            continue
        for d in list(node.dirs):
            if not d.get('available', False):
                continue
            if node.is_saturated():
                break
            found_nid, path_pts, final_vec = trace_from_node(
                node, d['vec'], nodes, skel, comp_labels, visited_mask, step_px_local=STEP_PX
            )
            if found_nid is None:
                node.mark_direction_as_used(d['vec'])
                continue

            other = id2node[found_nid]
            if nodes_already_paired(node, other, pairs):
                node.mark_direction_as_used(d['vec'])
                continue
            a_lab = comp_labels[int(round(node.coord[1])), int(round(node.coord[0]))]
            b_lab = comp_labels[int(round(other.coord[1])), int(round(other.coord[0]))]
            if a_lab == 0 or b_lab == 0 or a_lab != b_lab:
                node.mark_direction_as_used(d['vec'])
                continue

            if node.is_saturated() or other.is_saturated():
                node.mark_direction_as_used(d['vec'])
                continue
            pair_key = tuple(sorted((node.id, other.id)))
            if pair_key in pairs:
                node.mark_direction_as_used(d['vec'])
                continue
            pairs[pair_key] = Pair(a_id=pair_key[0], b_id=pair_key[1],
                                   path_points=[np.array(p) for p in path_pts])

            node.mark_direction_as_used(d['vec'])
            try:
                other.mark_direction_as_used(-unit(final_vec))
            except Exception:
                pass

    return list(pairs.values())

def stage2_merge_min_angle_delete(initial_pairs, nodes_map, angle_thresh_deg=MERGE_ANGLE_THRESH_DEG):
    edges = { tuple(sorted((p.a_id,p.b_id))): p for p in initial_pairs }
    changed = True
    while changed:
        changed = False
        adj = defaultdict(list)
        for k in edges.keys():
            a,b = k
            adj[a].append((b,k))
            adj[b].append((a,k))
        for B in list(adj.keys()):
            neigh = adj[B]
            if len(neigh) < 2:
                continue
            best = None
            best_ang = 1e9
            for i in range(len(neigh)):
                for j in range(len(neigh)):
                    if i == j: continue
                    A, key_ab = neigh[i]
                    C, key_cb = neigh[j]
                    if key_ab not in edges or key_cb not in edges:
                        continue
                    coordA = nodes_map[A].coord
                    coordB = nodes_map[B].coord
                    coordC = nodes_map[C].coord
                    v_in = unit(coordB - coordA)
                    v_out = unit(coordC - coordB)
                    angle_deg = math.degrees(ang_diff(v_in, v_out))
                    if angle_deg < best_ang:
                        best_ang = angle_deg
                        best = (A, key_ab, C, key_cb, angle_deg)
            if best is None:
                continue
            A, key_ab, C, key_cb, angle_deg = best
            if angle_deg > angle_thresh_deg:
                continue
            p_ab = edges[key_ab].path_points
            p_bc = edges[key_cb].path_points
            if np.linalg.norm(np.array(p_ab[0]) - nodes_map[A].coord) < np.linalg.norm(np.array(p_ab[-1]) - nodes_map[A].coord):
                path_ab = [np.array(x) for x in p_ab]
            else:
                path_ab = [np.array(x) for x in reversed(p_ab)]
            if np.linalg.norm(np.array(p_bc[0]) - nodes_map[B].coord) < np.linalg.norm(np.array(p_bc[-1]) - nodes_map[B].coord):
                path_bc = [np.array(x) for x in p_bc]
            else:
                path_bc = [np.array(x) for x in reversed(p_bc)]
            merged_path = list(path_ab) + list(path_bc[1:])
            key_ac = tuple(sorted((A, C)))
            prospective = dict(edges)
            prospective.pop(key_ab, None)
            prospective.pop(key_cb, None)
            prospective[key_ac] = Pair(a_id=key_ac[0], b_id=key_ac[1], path_points=merged_path)
            original_nodes = set()
            for kk in edges.keys():
                original_nodes.add(kk[0])
                original_nodes.add(kk[1])
            deg = defaultdict(int)
            for kk in prospective.keys():
                deg[kk[0]] += 1
                deg[kk[1]] += 1
            isolated = [n for n in original_nodes if deg.get(n,0) == 0]
            if len(isolated) > 0:
                continue
            edges = prospective
            changed = True
            break
    return list(edges.values())

def build_ground_truth_pairs_from_strokes(strokes, nodes):
    gt = set()
    pair_to_class = {}
    for idx, s in enumerate(strokes):
        s_start = np.array(s['start'])
        s_end = np.array(s['end'])
        if len(nodes) == 0:
            continue
        dists_s = [np.linalg.norm(n.coord - s_start) for n in nodes]
        dists_e = [np.linalg.norm(n.coord - s_end) for n in nodes]
        aid = int(np.argmin(dists_s))
        bid = int(np.argmin(dists_e))
        if nodes[aid].id == nodes[bid].id:
            continue
        key = tuple(sorted((nodes[aid].id, nodes[bid].id)))
        gt.add(key)
        cls = s.get('class', None)
        if cls is None:
            cls = f"IDX_{idx}"
        pair_to_class[key] = str(cls)
    return gt, pair_to_class

def evaluate_pairs(found_pairs, gt_pairs):
    found_keys = set(tuple(sorted((p.a_id, p.b_id))) for p in found_pairs)
    tp_set = found_keys & gt_pairs
    fp_set = found_keys - gt_pairs
    fn_set = gt_pairs - found_keys
    tp = len(tp_set)
    fp = len(fp_set)
    fn = len(fn_set)
    gt_total = len(gt_pairs)
    found_total = len(found_keys)
    pct_correct = (tp/gt_total*100.0) if gt_total>0 else (100.0 if found_total==0 else 0.0)
    pct_errors = (fp/(found_total)*100.0) if found_total>0 else 0.0
    return {'tp':tp,'fp':fp,'fn':fn,'gt_total':gt_total,'found_total':found_total, 'pct_correct_of_gt':pct_correct,'pct_fp_of_found':pct_errors}

def random_color(seed):
    rng = np.random.RandomState(seed)
    return tuple(rng.rand(3).tolist())

def plot_image(ax,img,title=""):
    ax.imshow(img, cmap='gray', vmin=0, vmax=255)
    ax.set_title(title)
    ax.axis('off')

def plot_mask(ax,mask_bool,title=""):
    ax.imshow(mask_bool, cmap='gray')
    ax.set_title(title)
    ax.axis('off')

def plot_skeleton(ax,skel,title=""):
    ax.imshow(skel*255, cmap='gray', vmin=0, vmax=255)
    ax.set_title(title)
    ax.axis('off')

def plot_pairs_on_ax(ax, nodes_map, pairs, show_nodes=True, title=""):
    ax.set_title(title)
    ax.axis('off')
    ax.imshow(np.zeros((IMG_SZ, IMG_SZ)), cmap='gray', vmin=0, vmax=255)
    for i,p in enumerate(pairs):
        seed = i + p.a_id*7 + p.b_id*13
        col = random_color(seed)
        pts = np.array(p.path_points)
        if pts.shape[0] >= 2:
            ax.plot(pts[:,0], pts[:,1], '-', linewidth=2.0, color=col, alpha=0.95)
        a_coord = nodes_map[p.a_id].coord
        b_coord = nodes_map[p.b_id].coord
        ax.plot([a_coord[0], b_coord[0]], [a_coord[1], b_coord[1]], '--', linewidth=1.0, color=col, alpha=0.6)
        if show_nodes:
            ax.plot(nodes_map[p.a_id].coord[0], nodes_map[p.a_id].coord[1], 'o', markersize=5, color=col)
            ax.plot(nodes_map[p.b_id].coord[0], nodes_map[p.b_id].coord[1], 's', markersize=5, color=col)

def plot_ground_truth(ax, nodes_map, gt_pairs, title="GT"):
    ax.imshow(np.zeros((IMG_SZ, IMG_SZ)), cmap='gray', vmin=0, vmax=255)
    for i,k in enumerate(sorted(list(gt_pairs))):
        a,b = k
        col = random_color(i+31)
        a_coord = nodes_map[a].coord
        b_coord = nodes_map[b].coord
        ax.plot([a_coord[0], b_coord[0]], [a_coord[1], b_coord[1]], '-', linewidth=2.0, color=col)
        ax.plot(a_coord[0], a_coord[1], 'o', markersize=4, color=col)
        ax.plot(b_coord[0], b_coord[1], 's', markersize=4, color=col)
    ax.set_title(title)
    ax.axis('off')

def angle_deg(p_start, p_end):
    dx = p_end[0] - p_start[0]
    dy = p_end[1] - p_start[1]
    ang = math.degrees(math.atan2(dy, dx))
    return ang

def classify_segment(p_start, p_end, stroke_type=None):
    if stroke_type == "ã‡":
        return 4
    ang = angle_deg(p_start, p_end)
    if abs(ang) <= ANGLE_TOL or abs(abs(ang)-180) <= ANGLE_TOL:
        return 1
    if abs(abs(ang)-90) <= ANGLE_TOL:
        return 0
    if -90 < ang < 90:
        return 2
    return 3

def build_predicted_sequence_from_found_pairs(found_pairs, nodes_map):
    items = []
    for p in found_pairs:
        pts = np.array(p.path_points)
        if pts.shape[0] == 0:
            continue
        p_start = pts[0]
        p_end = pts[-1]
        if (p_start[1] > p_end[1]) or (abs(p_start[1]-p_end[1]) <= 1e-6 and p_start[0] > p_end[0]):
            p_start, p_end = p_end, p_start
        cls = classify_segment(p_start, p_end, stroke_type=None)
        if cls == 0:
            lowest_y = np.max(pts[:,1])
            if (lowest_y - p_end[1]) > VERTICAL_DEPTH_THRESH_PX:
                cls = 4
        centroid = ((p_start + p_end) / 2.0).tolist()
        items.append((centroid, str(cls)))
    items.sort(key=lambda it: (it[0][1], it[0][0]))
    return [cls for _,cls in items]

def process_all_items(images_dir=IMAGES_DIR, ann_dir=ANN_DIR, test_subset_fp=TEST_SUBSET_FP, max_items=None):
    try:
        with open(test_subset_fp, 'r', encoding='utf-8') as f:
            test_subset = json.load(f)
    except Exception:
        test_subset = {}

    allowed = set()
    groups_info = {}
    for g in test_subset.get('groups', []):
        gid = g.get('group_id')
        groups_info[gid] = g
        for s in g.get('samples', []):
            fs = s.get('file_stem')
            if fs:
                allowed.add(fs)

    ann_files = sorted(glob.glob(os.path.join(ann_dir, "*.json")))
    ann_files = [p for p in ann_files if (Path(p).stem in allowed)]

    if len(ann_files) == 0:
        print("No annotation JSON files found in", ann_dir)
        return

    kanji_db = KanjiDatabase(ann_dir)

    if max_items is not None:
        ann_files = ann_files[:max_items]

    stats = {'all': {'total':0, 'top1':0, 'top2':0, 'top3':0, 'stroke_time_sum':0.0, 'match_time_sum':0.0}}
    group_stats = {}
    for g in groups_info.keys():
        group_stats[g] = {'total':0, 'top1':0, 'top2':0, 'top3':0, 'stroke_time_sum':0.0, 'match_time_sum':0.0}

    file_counter = 0
    for idx, ann_fp in enumerate(ann_files):
        with open(ann_fp, 'r', encoding='utf-8') as f:
            data = json.load(f)

        file_stem = data.get('file_stem') or Path(ann_fp).stem
        true_kanji = data.get('kanji', None)
        strokes = data.get('strokes', [])
        style = data.get('style', "unknown")

        group_id = None
        for gid, g in groups_info.items():
            for s in g.get('samples', []):
                if s.get('file_stem') == file_stem:
                    group_id = gid
                    break
            if group_id is not None:
                break

        img_fp = find_image_for_stem(images_dir, file_stem)
        if img_fp is None:
            continue
        img = cv2.imread(img_fp, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        if img.shape[0] != IMG_SZ or img.shape[1] != IMG_SZ:
            img = cv2.resize(img, (IMG_SZ, IMG_SZ), interpolation=cv2.INTER_AREA)

        mask_bool = image_to_mask(img)
        thin_mask = compute_thin_mask(mask_bool)
        skel = get_skeleton_from_mask_bool(thin_mask)
        nodes = build_nodes_from_annotation_pref(strokes, skel)

        for n in nodes:
            xi = int(round(n.coord[0]))
            yi = int(round(n.coord[1]))
            if 0 <= xi < skel.shape[1] and 0 <= yi < skel.shape[0]:
                skel[yi, xi] = 1

        deg_map = skeleton_degrees(skel)
        comp_labels, num_comp = ndi.label(skel, structure=np.array([[1,1,1],[1,1,1],[1,1,1]]))

        if len(nodes) == 0:
            continue

        t0 = time.perf_counter()
        detect_node_directions(nodes, skel, radius=NODE_DIR_RADIUS, bins=ANGLE_BIN_COUNT)
        nodes_map = {n.id:n for n in nodes}
        gt_pairs, pair_to_class_gt = build_ground_truth_pairs_from_strokes(strokes, nodes)
        stage1_pairs = stage1_tracing(nodes, skel, comp_labels)
        stage2_pairs = stage2_merge_min_angle_delete(stage1_pairs, nodes_map, angle_thresh_deg=MERGE_ANGLE_THRESH_DEG)
        seq_pred_body = build_predicted_sequence_from_found_pairs(stage2_pairs, nodes_map)
        seq_pred = []
        seq_pred.append(f"STYLE:{style}")
        seq_pred += seq_pred_body
        t1 = time.perf_counter()
        stroke_time = t1 - t0

        t2 = time.perf_counter()
        match_results = kanji_db.match_sequence(seq_pred, topk=5)
        t3 = time.perf_counter()
        match_time = t3 - t2

        top_candidates = []
        for d, seq_key, kanjis in match_results:
            for k in kanjis:
                top_candidates.append((d, k))

        seen = set()
        uniq_candidates = []
        for d,k in top_candidates:
            if k in seen:
                continue
            seen.add(k)
            uniq_candidates.append((d,k))

        top1 = uniq_candidates[0] if len(uniq_candidates) > 0 else (None, None)
        top2_list = [k for _,k in uniq_candidates[:2]]
        top3_list = [k for _,k in uniq_candidates[:3]]

        def in_top_k(k, topk_list):
            if k is None:
                return False
            return k in topk_list

        stats['all']['total'] += 1
        stats['all']['stroke_time_sum'] += stroke_time
        stats['all']['match_time_sum'] += match_time

        if in_top_k(true_kanji, [top1[1]]):
            stats['all']['top1'] += 1
        if in_top_k(true_kanji, top2_list):
            stats['all']['top2'] += 1
        if in_top_k(true_kanji, top3_list):
            stats['all']['top3'] += 1

        if group_id is not None:
            g = group_stats[group_id]
            g['total'] += 1
            g['stroke_time_sum'] += stroke_time
            g['match_time_sum'] += match_time
            if in_top_k(true_kanji, [top1[1]]):
                g['top1'] += 1
            if in_top_k(true_kanji, top2_list):
                g['top2'] += 1
            if in_top_k(true_kanji, top3_list):
                g['top3'] += 1

        visualize = ((file_counter % 100) < 10)
        file_counter += 1

        if visualize:
            fig, axs = plt.subplots(1,5, figsize=(24,4))
            plot_image(axs[0], img, title=f"{file_stem}")
            plot_mask(axs[1], mask_bool, title="Mask")
            plot_skeleton(axs[2], skel, title="Skeleton")
            plot_ground_truth(axs[3], nodes_map, gt_pairs, title=f"GT")
            plot_pairs_on_ax(axs[4], nodes_map, stage2_pairs, show_nodes=True, title=f"Detected")
            plt.tight_layout()
            plt.show()


        top1_mark = '+' if top1[1] == true_kanji else '-'
        top2_mark = '+' if in_top_k(true_kanji, top2_list) else '-'
        top3_mark = '+' if in_top_k(true_kanji, top3_list) else '-'
        print_str = (f"File: {file_stem} | True: {true_kanji} | "
                     f"TOP-1: {top1[1]} {top1_mark} | "
                     f"TOP-2: {top2_list} {top2_mark} | "
                     f"TOP-3: {top3_list} {top3_mark} | "
                     f"stroke_time={stroke_time:.3f}s | match_time={match_time:.3f}s")
        print(print_str)

        if stats['all']['total'] % 100 == 0:
            print(f"Processed {stats['all']['total']} files...")

    total = stats['all']['total']
    print("OVERALL STATS")
    print(f"Total: {total}")
    if total > 0:
        print(f"Top-1 accuracy: {stats['all']['top1']}/{total} = {stats['all']['top1']/total*100:.2f}%")
        print(f"Top-2 accuracy: {stats['all']['top2']}/{total} = {stats['all']['top2']/total*100:.2f}%")
        print(f"Top-3 accuracy: {stats['all']['top3']}/{total} = {stats['all']['top3']/total*100:.2f}%")
        avg_stroke = stats['all']['stroke_time_sum']/total
        avg_match = stats['all']['match_time_sum']/total
        print(f"Avg stroke extraction: {avg_stroke:.4f}s")
        print(f"Avg kanji matching: {avg_match:.4f}s")

    if group_stats:
        print("\nPer-group stats:")
        for gid, g in group_stats.items():
            t = g['total']
            if t == 0:
                continue
            print(f"Group {gid}: total={t}, top1={g['top1']} ({g['top1']/t*100:.2f}%), top2={g['top2']} ({g['top2']/t*100:.2f}%), top3={g['top3']} ({g['top3']/t*100:.2f}%)")
            print(f" Group avg stroke: {g['stroke_time_sum']/t:.4f}s, avg match time: {g['match_time_sum']/t:.4f}s")

if __name__ == "__main__":
    process_all_items()