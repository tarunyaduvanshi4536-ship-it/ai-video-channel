"""स्मार्ट मंगा पैनल डिटेक्टर और क्रॉपर:
CBZ/ZIP/PDF/इमेज से पेज निकालकर सही पैनल क्रम (RTL/LTR/Webtoon) में पैनल काटता है,
ताकि किसी कैरेक्टर का सिर या सीन बीच से आधा न कटे।"""
import gc
import os
import re
import zipfile

import numpy as np
from PIL import Image

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")


def _natural_key(text):
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r"(\d+)", text)]


def _extract_pages(source_path, pages_dir):
    """CBZ, ZIP, PDF, फ़ोल्डर या सिंगल इमेज से क्रमवार पेज PNG/JPG निकालता है।"""
    os.makedirs(pages_dir, exist_ok=True)
    lower = source_path.lower()

    if os.path.isdir(source_path):
        files = sorted(
            [
                os.path.join(source_path, f)
                for f in os.listdir(source_path)
                if f.lower().endswith(IMAGE_EXTS)
            ],
            key=lambda p: _natural_key(os.path.basename(p)),
        )
        return files

    if lower.endswith((".cbz", ".zip")):
        extracted = []
        with zipfile.ZipFile(source_path, "r") as zf:
            names = sorted(
                [
                    n
                    for n in zf.namelist()
                    if not n.endswith("/")
                    and "__MACOSX" not in n
                    and n.lower().endswith(IMAGE_EXTS)
                ],
                key=_natural_key,
            )
            for idx, name in enumerate(names):
                ext = os.path.splitext(name)[1].lower() or ".png"
                dst = os.path.join(pages_dir, f"page_{idx:04d}{ext}")
                with zf.open(name) as src, open(dst, "wb") as out:
                    out.write(src.read())
                extracted.append(dst)
        return extracted

    if lower.endswith(".pdf"):
        return _extract_pdf_pages(source_path, pages_dir)

    if lower.endswith(IMAGE_EXTS):
        return [source_path]

    raise ValueError(f"असमर्थित मंगा फ़ाइल फ़ॉर्मेट: {source_path}")


def _extract_pdf_pages(pdf_path, pages_dir):
    """PyMuPDF (fitz) या pypdfium2 से PDF के पेज इमेज में बदलता है।"""
    extracted = []
    try:
        import fitz  # PyMuPDF

        doc = fitz.open(pdf_path)
        for idx, page in enumerate(doc):
            pix = page.get_pixmap(dpi=180)
            dst = os.path.join(pages_dir, f"page_{idx:04d}.png")
            pix.save(dst)
            extracted.append(dst)
        return extracted
    except ImportError:
        pass

    try:
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(pdf_path)
        for idx in range(len(pdf)):
            page = pdf[idx]
            pil_image = page.render(scale=2.0).to_pil()
            dst = os.path.join(pages_dir, f"page_{idx:04d}.png")
            pil_image.save(dst)
            extracted.append(dst)
        return extracted
    except ImportError as exc:
        raise RuntimeError(
            "PDF पढ़ने के लिए 'pymupdf' या 'pypdfium2' इंस्टॉल होना ज़रूरी है"
        ) from exc


def _box_area(box):
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)


def _intersection_area(a, b):
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    return max(0, ix2 - ix1) * max(0, iy2 - iy1)


def _merge_boxes(boxes, min_area):
    """छोटे टुकड़ों या ओवरलैप होते बक्सों को मिलाता है ताकि स्पीच बबल या सिर न कटें।"""
    if not boxes:
        return []
    boxes = sorted(boxes, key=_box_area, reverse=True)
    merged = []
    for box in boxes:
        area = _box_area(box)
        if area <= 0:
            continue
        attached = False
        for i, target in enumerate(merged):
            inter = _intersection_area(box, target)
            # अगर छोटा बक्सा बड़े के अंदर है या 25%+ ओवरलैप है, तो उसे बड़े में मिला दें
            if inter > 0.25 * min(area, _box_area(target)):
                merged[i] = (
                    min(target[0], box[0]),
                    min(target[1], box[1]),
                    max(target[2], box[2]),
                    max(target[3], box[3]),
                )
                attached = True
                break
        if not attached and area >= min_area:
            merged.append(box)
    return merged


def _detect_with_cv2(gray):
    """OpenCV कंटूर और व्हाइट/ब्लैक गटर से पैनल बॉक्स खोजता है।"""
    import cv2

    h, w = gray.shape
    border_val = float(np.median(np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])))
    is_dark_bg = border_val < 80

    if is_dark_bg:
        mask = (gray > 35).astype(np.uint8) * 255
    else:
        mask = (gray < 235).astype(np.uint8) * 255

    # हल्का close/dilate ताकि पैनल के अंदर के गैप भर जाएँ पर अलग पैनल न जुड़ें
    k = max(3, int(min(w, h) * 0.008))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw >= w * 0.08 and bh >= h * 0.06:
            boxes.append((x, y, x + bw, y + bh))
    return _merge_boxes(boxes, min_area=w * h * 0.03)


def _find_gutter_runs(active_1d, min_gutter):
    """1D प्रोजेक्शन में खाली गटर की जगहें ढूँढता है ताकि पैनल बीच से न कटें।"""
    runs = []
    start = None
    for idx, val in enumerate(active_1d):
        if not val and start is None:
            start = idx
        elif val and start is not None:
            if idx - start >= min_gutter:
                runs.append((start, idx))
            start = None
    if start is not None and len(active_1d) - start >= min_gutter:
        runs.append((start, len(active_1d)))
    return runs


def _split_xy_recursive(fg_mask, x1, y1, x2, y2, min_w, min_h, min_gutter, depth=0):
    """बिना OpenCV के NumPy से साफ़ गटर (horizontal/vertical) के आधार पर पैनल बाँटता है।"""
    bw, bh = x2 - x1, y2 - y1
    if depth >= 5 or (bw < min_w * 1.5 and bh < min_h * 1.5):
        return [(x1, y1, x2, y2)]

    sub = fg_mask[y1:y2, x1:x2]
    # किसी लाइन को गटर मानें अगर 98.5% पिक्सेल खाली हों
    row_active = np.mean(sub, axis=1) > 0.015
    col_active = np.mean(sub, axis=0) > 0.015

    # पहले क्षैतिज (row) गटर से बाँटें
    h_gutters = _find_gutter_runs(row_active, min_gutter)
    internal_h = [g for g in h_gutters if g[0] > min_h * 0.4 and g[1] < bh - min_h * 0.4]
    if internal_h:
        cuts = [0] + [int((g[0] + g[1]) / 2) for g in internal_h] + [bh]
        boxes = []
        for a, b in zip(cuts, cuts[1:]):
            if b - a >= min_h:
                boxes.extend(_split_xy_recursive(fg_mask, x1, y1 + a, x2, y1 + b, min_w, min_h, min_gutter, depth + 1))
        if boxes:
            return boxes

    # फिर ऊर्ध्वाधर (column) गटर से बाँटें
    v_gutters = _find_gutter_runs(col_active, min_gutter)
    internal_v = [g for g in v_gutters if g[0] > min_w * 0.4 and g[1] < bw - min_w * 0.4]
    if internal_v:
        cuts = [0] + [int((g[0] + g[1]) / 2) for g in internal_v] + [bw]
        boxes = []
        for a, b in zip(cuts, cuts[1:]):
            if b - a >= min_w:
                boxes.extend(_split_xy_recursive(fg_mask, x1 + a, y1, x1 + b, y2, min_w, min_h, min_gutter, depth + 1))
        if boxes:
            return boxes

    return [(x1, y1, x2, y2)]


def _detect_with_numpy(gray):
    h, w = gray.shape
    border_val = float(np.median(np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])))
    fg = (gray > 35) if border_val < 80 else (gray < 235)

    ys, xs = np.where(fg)
    if len(xs) == 0:
        return [(0, 0, w, h)]
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    raw = _split_xy_recursive(
        fg,
        x1,
        y1,
        x2,
        y2,
        min_w=int(w * 0.14),
        min_h=int(h * 0.10),
        min_gutter=max(6, int(min(w, h) * 0.01)),
    )
    # हर बॉक्स को असली कंटेंट के किनारों तक कसें
    tight = []
    for bx1, by1, bx2, by2 in raw:
        sub = fg[by1:by2, bx1:bx2]
        sys_, sxs_ = np.where(sub)
        if len(sxs_) == 0:
            continue
        tight.append((
            bx1 + int(sxs_.min()),
            by1 + int(sys_.min()),
            bx1 + int(sxs_.max()) + 1,
            by1 + int(sys_.max()) + 1,
        ))
    return _merge_boxes(tight, min_area=w * h * 0.03)


def sort_panels(boxes, reading_order="rtl"):
    """पैनल्स को मंगा के पढ़ने के सही क्रम (RTL, LTR या Webtoon) में सजाता है।"""
    if len(boxes) <= 1:
        return boxes
    order = (reading_order or "rtl").lower()
    if order == "webtoon":
        return sorted(boxes, key=lambda b: (b[1], b[0]))

    # जो पैनल एक ही रो (ऊँचाई में 40%+ ओवरलैप) में हैं, उन्हें एक ग्रुप में रखकर क्रम तय करें
    by_top = sorted(boxes, key=lambda b: b[1])
    rows = []
    for box in by_top:
        placed = False
        bh = max(1, box[3] - box[1])
        for row in rows:
            ref = row[0]
            rh = max(1, ref[3] - ref[1])
            y_overlap = max(0, min(box[3], ref[3]) - max(box[1], ref[1]))
            if y_overlap >= 0.35 * min(bh, rh):
                row.append(box)
                placed = True
                break
        if not placed:
            rows.append([box])

    ordered = []
    for row in rows:
        reverse_x = order == "rtl"
        row.sort(key=lambda b: b[0], reverse=reverse_x)
        ordered.extend(row)
    return ordered


def _should_use_cv2():
    pref = os.environ.get("USE_CV2_PANELS", "auto").strip().lower()
    if pref in ("1", "true", "yes"):
        return True
    if pref in ("0", "false", "no") or os.path.exists("/kaggle"):
        return False
    return True


def detect_panels(image_path, reading_order="rtl", pad_ratio=0.015, max_dim=2200):
    """पेज से बिना सिर/सीन काटे साफ़ पैनल बॉक्स निकालता है।"""
    with Image.open(image_path) as raw_img:
        img = raw_img.convert("RGB")
    if max(img.size) > max_dim:
        img.thumbnail((max_dim, max_dim), Image.LANCZOS)
    w, h = img.size
    gray = np.asarray(img.convert("L"))

    boxes = None
    if _should_use_cv2():
        try:
            import cv2  # noqa: F401
            boxes = _detect_with_cv2(gray)
        except ImportError:
            boxes = None
    if boxes is None:
        boxes = _detect_with_numpy(gray)
    del gray

    # अगर कोई साफ़ विभाजन नहीं मिला या एक ही बड़ा स्प्लैश पेज है, तो पूरा पेज सुरक्षित रखें
    if not boxes or (len(boxes) == 1 and _box_area(boxes[0]) >= 0.80 * w * h):
        boxes = [(0, 0, w, h)]
    else:
        boxes = sort_panels(boxes, reading_order=reading_order)

    # थोड़ा सेफ़ पैडिंग जोड़ें ताकि किनारे या बालों/बबल्स का हिस्सा न कटे
    padded = []
    for x1, y1, x2, y2 in boxes:
        px = int((x2 - x1) * pad_ratio)
        py = int((y2 - y1) * pad_ratio)
        padded.append((
            max(0, x1 - px),
            max(0, y1 - py),
            min(w, x2 + px),
            min(h, y2 + py),
        ))
    return img, padded


def extract_manga_panels(source_path, out_dir, reading_order="rtl"):
    """मंगा फ़ाइल से सारे पैनल क्रॉप करके PNG के रूप में सेव करता है।"""
    os.makedirs(out_dir, exist_ok=True)
    pages_dir = os.path.join(out_dir, "_pages")
    pages = _extract_pages(source_path, pages_dir)
    if not pages:
        raise RuntimeError(f"मंगा फ़ाइल में कोई पेज नहीं मिला: {source_path}")

    panels = []
    idx = 0
    for p_idx, page_path in enumerate(pages):
        img, boxes = detect_panels(page_path, reading_order=reading_order)
        try:
            for sub_idx, box in enumerate(boxes):
                with img.crop(box) as crop:
                    out_path = os.path.join(out_dir, f"panel_{idx:04d}.png")
                    crop.save(out_path, format="PNG", compress_level=1)
                    panels.append({
                        "index": idx,
                        "page": p_idx,
                        "panel_on_page": sub_idx,
                        "bbox": list(box),
                        "width": crop.width,
                        "height": crop.height,
                        "path": out_path,
                    })
                    idx += 1
        finally:
            img.close()
        if p_idx % 15 == 14:
            gc.collect()
    return panels
