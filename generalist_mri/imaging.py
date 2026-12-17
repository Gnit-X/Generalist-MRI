"""Generic NIfTI inspection, rendering and label storage; no inference algorithms."""
from pathlib import Path
import gzip
import json
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

PLANES = {"sagittal": 0, "coronal": 1, "axial": 2}


def load_header(path):
    path = Path(path)
    if not path.name.endswith(".nii.gz"):
        raise ValueError("Only .nii.gz inputs/outputs are supported")
    img = nib.load(str(path))
    if not isinstance(img, (nib.Nifti1Image, nib.Nifti2Image)) or len(img.shape) != 3:
        raise ValueError("Expected a 3D NIfTI image")
    if min(img.shape) < 1 or not np.isfinite(img.affine).all() or abs(np.linalg.det(img.affine[:3, :3])) < 1e-12:
        raise ValueError("Invalid shape/affine")
    return img


def load_volume(path):
    img = load_header(path)
    with gzip.open(path, "rb") as f:
        while f.read(1024 * 1024):
            pass  # Force CRC/trailer validation, including truncated gzip files.
    return img, np.asanyarray(img.dataobj)


def geometry(img):
    q, qc = img.get_qform(coded=True)
    s, sc = img.get_sform(coded=True)
    return {"shape": list(img.shape), "dtype": str(img.get_data_dtype()),
            "orientation": list(nib.aff2axcodes(img.affine)),
            "spacing": nib.affines.voxel_sizes(img.affine).tolist(),
            "header_zooms": list(map(float, img.header.get_zooms())),
            "affine": img.affine.tolist(), "units": list(img.header.get_xyzt_units()),
            "qform_code": int(qc), "qform": None if q is None else q.tolist(),
            "sform_code": int(sc), "sform": None if s is None else s.tolist(),
            "obliquity_degrees": np.rad2deg(nib.affines.obliquity(img.affine)).tolist()}


def same_grid(a, b, atol=1e-5):
    return (a.shape == b.shape and np.allclose(a.affine, b.affine, atol=atol, rtol=0)
            and a.header.get_xyzt_units()[0] == b.header.get_xyzt_units()[0])


def inspect_volume(volumes, reference=None):
    if not volumes:
        raise ValueError("No volumes")
    reference = reference or next(iter(volumes))
    ref, _ = load_volume(volumes[reference])
    out = {"reference": reference, "volumes": {}, "alignment_scope": "grid_only_not_anatomical_registration"}
    for name, path in volumes.items():
        img, data = load_volume(path)
        finite = data[np.isfinite(data)]
        stats = {"finite_count": int(finite.size), "nonfinite_count": int(data.size - finite.size)}
        if finite.size:
            stats.update(min=float(finite.min()), max=float(finite.max()),
                         mean=float(finite.mean(dtype=np.float64)), std=float(finite.std(dtype=np.float64)),
                         percentiles=dict(zip(["p0", "p1", "p50", "p99", "p100"],
                                              map(float, np.percentile(finite, [0, 1, 50, 99, 100])))))
        out["volumes"][name] = dict(geometry(img), statistics=stats, aligned_to_reference=same_grid(img, ref))
    out["all_aligned"] = all(v["aligned_to_reference"] for v in out["volumes"].values())
    return out


def label_dtype(labels, dtype=None):
    values = [int(k) for k in labels]
    if not values:
        raise ValueError("Explicit nonempty labels required")
    lo, hi = min(values), max(values)
    if dtype is None:
        candidates = ["uint8", "uint16", "uint32", "uint64"] if lo >= 0 else ["int8", "int16", "int32", "int64"]
        dtype = next((d for d in candidates if np.iinfo(d).min <= lo and hi <= np.iinfo(d).max), None)
    if dtype is None or np.dtype(dtype).kind not in "ui":
        raise ValueError("Integer label dtype required")
    info = np.iinfo(dtype)
    if lo < info.min or hi > info.max:
        raise ValueError("Configured labels do not fit dtype; truncation is forbidden")
    return np.dtype(dtype)


def validate_mask(mask_path, reference_path, labels, dtype=None, atol=1e-5):
    errors = []
    out = {"valid": False, "errors": errors}
    try:
        expected = label_dtype(labels, dtype)
        img, data = load_volume(mask_path)
        ref, _ = load_volume(reference_path)
        if img.get_data_dtype().kind not in "ui":
            errors.append("Mask storage must be integer")
        elif img.get_data_dtype().name != expected.name:
            errors.append(f"Expected storage dtype {expected.name}")
        if not np.isfinite(data).all() or not np.isin(data, list(map(int, labels))).all():
            errors.append("Illegal/nonfinite label values")
        if not same_grid(img, ref, atol):
            errors.append("Shape, affine or spatial units differ from reference")
        for getter in ["get_qform", "get_sform"]:
            a, ac = getattr(img, getter)(coded=True)
            b, bc = getattr(ref, getter)(coded=True)
            if ac != bc or (ac and not np.allclose(a, b, atol=atol, rtol=0)):
                errors.append(f"{getter} matrix/code differs from reference")
        if not np.allclose(img.header.get_zooms(), ref.header.get_zooms(), atol=atol, rtol=0):
            errors.append("Header spacing differs from reference")
        out.update(geometry=geometry(img), labels=np.unique(data).tolist())
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
    out["valid"] = not errors
    return out


def save_mask(data, reference_path, output_path, labels, dtype=None):
    """Save supplied labels without clipping or inference; preserve native reference grid."""
    ref, _ = load_volume(reference_path)
    data = np.asarray(data)
    dt = label_dtype(labels, dtype)
    if data.shape != ref.shape or not np.isfinite(data).all() or not np.isin(data, list(map(int, labels))).all():
        raise ValueError("Invalid shape/labels")
    hdr = ref.header.copy()
    hdr.set_data_dtype(dt)
    hdr.set_slope_inter(1, 0)
    img = type(ref)(data.astype(dt), ref.affine, header=hdr)
    for setter, getter in [("set_qform", "get_qform"), ("set_sform", "get_sform")]:
        matrix, code = getattr(ref, getter)(coded=True)
        getattr(img, setter)(matrix, int(code))
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    nib.save(img, str(output_path))
    return validate_mask(output_path, reference_path, labels, dt.name)


def _region_stats(binary, img):
    coords = np.argwhere(binary)
    native_volume = float(len(coords) * abs(np.linalg.det(img.affine[:3, :3])))
    factor = {"mm": 1., "meter": 1000., "micron": .001}.get(img.header.get_xyzt_units()[0])
    out = {"voxels": len(coords), "volume_native3": native_volume,
           "volume_mm3": None if factor is None else native_volume * factor**3,
           "bbox_native_half_open": None if not len(coords) else [coords.min(0).tolist(), (coords.max(0)+1).tolist()],
           "centroid_world": None if not len(coords) else nib.affines.apply_affine(img.affine, coords.mean(0)).tolist()}
    for connectivity, rank in [(6, 1), (26, 3)]:
        components, count = ndi.label(binary, ndi.generate_binary_structure(3, rank))
        sizes = np.bincount(components.ravel())[1:]
        out[f"components_{connectivity}"] = {"count": int(count), "sizes_voxels": sorted(sizes.tolist(), reverse=True)}
    out["continuity_native_axes"] = {}
    for axis in range(3):
        planes = np.moveaxis(binary, axis, 0)
        counts = planes.sum(axis=(1, 2))
        occupied = np.flatnonzero(counts)
        dice = []
        for a, b in zip(planes[:-1], planes[1:]):
            denom = int(a.sum() + b.sum())
            dice.append(None if not denom else float(2 * (a & b).sum() / denom))
        gaps = [] if not len(occupied) else [int(i) for i in range(occupied[0], occupied[-1]+1) if counts[i] == 0]
        out["continuity_native_axes"][str(axis)] = {"slice_voxels": counts.tolist(), "adjacent_slice_dice": dice, "internal_empty_slices": gaps}
    return out


def inspect_mask(mask_path, labels, regions=None):
    img, data = load_volume(mask_path)
    if img.get_data_dtype().kind not in "ui" or not np.isin(data, list(map(int, labels))).all():
        raise ValueError("Invalid mask labels/storage")
    return {"geometry": geometry(img),
            "classes": {str(k): dict(name=v, **_region_stats(data == int(k), img)) for k, v in labels.items()},
            "regions": {k: _region_stats(np.isin(data, v), img) for k, v in (regions or {}).items()},
            "note": "Descriptive continuity only; not an anatomical correctness assessment."}


def render_slices(volumes, output_path, plane="axial", slices=None, roi=None, windows=None,
                  sequences=None, mask_path=None, labels=None, background_label=0, alpha=.4):
    """Canonical RAS voxel planes, no implicit resampling. ROI: [[x0,x1],[y0,y1],[z0,z1]].

    Slice indices are absolute in canonical grid. windows={name:[low,high]}.
    Oblique input remains oblique; JSON sidecar records native/canonical transform.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    if plane not in PLANES or not 0 < alpha <= 1:
        raise ValueError("Invalid plane/alpha")
    sequences = list(volumes) if sequences is None else sequences
    if not sequences or len(set(sequences)) != len(sequences):
        raise ValueError("Empty/duplicate sequences")
    native, _ = load_volume(volumes[sequences[0]])
    canon = nib.as_closest_canonical(native)
    shape = canon.shape
    roi = [[0, n] for n in shape] if roi is None else roi
    if len(roi) != 3 or any(len(v) != 2 or any(type(x) is not int for x in v) or not 0 <= v[0] < v[1] <= n for v, n in zip(roi, shape)):
        raise ValueError("Invalid canonical ROI")
    axis = PLANES[plane]
    slices = [(roi[axis][0]+roi[axis][1]-1)//2] if slices is None else slices
    if not slices or any(type(i) is not int or not roi[axis][0] <= i < roi[axis][1] for i in slices):
        raise ValueError("Slice outside ROI/canonical grid")
    if len(slices)*len(sequences) > 64:
        raise ValueError("At most 64 panels per render")
    arrays, used_windows = {}, {}
    for name in sequences:
        img, _ = load_volume(volumes[name])
        if not same_grid(native, img):
            raise ValueError("Combination display requires same grid. Inspect/resample explicitly first.")
        data = np.asanyarray(nib.as_closest_canonical(img).dataobj)
        finite = data[np.isfinite(data)]
        lo, hi = (windows or {}).get(name, np.percentile(finite, [1,99]) if finite.size else [0,1])
        if not np.isfinite([lo,hi]).all() or hi < lo:
            raise ValueError("Invalid window")
        hi = lo+1 if hi == lo else hi
        arrays[name] = data
        used_windows[name] = [float(lo), float(hi)]
    mask = None
    visible_labels = []
    if mask_path is not None:
        if labels is None:
            raise ValueError("Overlay requires task labels")
        mi, md = load_volume(mask_path)
        if not same_grid(native, mi) or mi.get_data_dtype().kind not in "ui" or not np.isin(md, list(map(int, labels))).all():
            raise ValueError("Overlay mask grid/labels/storage invalid")
        mask = np.asanyarray(nib.as_closest_canonical(mi).dataobj)
        visible_labels = [int(k) for k in labels if int(k) != background_label]
    remaining = [i for i in range(3) if i != axis]
    spacing = nib.affines.voxel_sizes(canon.affine)
    aspect = spacing[remaining[1]]/spacing[remaining[0]]
    fig, axes = plt.subplots(len(slices), len(sequences), squeeze=False,
                             figsize=(4*len(sequences), 4*len(slices)))
    cmap = ListedColormap(plt.get_cmap("turbo")(np.linspace(.05, .95, max(1,len(visible_labels)))))
    norm = BoundaryNorm(np.arange(max(1,len(visible_labels))+1)-.5, cmap.N)
    def take(data, index):
        selection = [slice(*r) for r in roi]
        selection[axis] = index
        return data[tuple(selection)].T
    for row, index in enumerate(slices):
        for col, name in enumerate(sequences):
            ax = axes[row,col]
            ax.imshow(take(arrays[name], index), cmap="gray", origin="lower", aspect=aspect,
                      vmin=used_windows[name][0], vmax=used_windows[name][1], interpolation="nearest")
            if mask is not None:
                sl = take(mask, index)
                mapped = np.full(sl.shape, -1, dtype=int)
                for color_index, value in enumerate(visible_labels):
                    mapped[sl == value] = color_index
                ax.imshow(np.ma.masked_equal(mapped,-1), cmap=cmap, norm=norm, alpha=alpha,
                          origin="lower", aspect=aspect, interpolation="nearest")
            ax.set_title(f"{name} | {plane} RAS index={index}")
            ax.set_xlabel(["L → R", "P → A", "I → S"][remaining[0]])
            ax.set_ylabel(["L → R", "P → A", "I → S"][remaining[1]])
    if visible_labels:
        from matplotlib.patches import Patch
        fig.legend(handles=[Patch(color=cmap(i), label=f"{v}: {labels.get(str(v), labels.get(v))}")
                            for i,v in enumerate(visible_labels)], loc="upper center", ncol=min(4,len(visible_labels)))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() != ".png":
        plt.close(fig)
        raise ValueError("Output must be PNG")
    try:
        fig.tight_layout(rect=(0,0,1,.92) if visible_labels else (0,0,1,1))
        fig.savefig(output_path, dpi=110)
    finally:
        plt.close(fig)
    metadata = {"plane": plane, "slices": slices, "roi_canonical": roi, "windows": used_windows,
                "sequences": sequences, "mask_path": None if mask_path is None else str(mask_path),
                "canonical_shape": list(shape), "canonical_affine": canon.affine.tolist(),
                "canonical_to_native_voxel": (np.linalg.inv(native.affine) @ canon.affine).tolist(),
                "oblique_note": "Reoriented voxel planes, not resampled world-orthogonal planes."}
    output_path.with_suffix(".json").write_text(json.dumps(metadata, indent=2))
    return {"png": str(output_path), "metadata": metadata}


def render_overlay(volumes, mask_path, output_path, labels, **kwargs):
    return render_slices(volumes, output_path, mask_path=mask_path, labels=labels, **kwargs)
