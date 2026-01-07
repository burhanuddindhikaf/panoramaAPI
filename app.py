import os
import io
from datetime import datetime
from typing import List, Tuple

import numpy as np
import cv2
from flask import Flask, request, render_template, send_file, jsonify, url_for, Response


# =========================
# Utils: image normalization
# =========================
def _to_bgr(img):
    if img is None:
        return None
    if len(img.shape) == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img


# ==========================================
# SIFT + FLANN + Lowe ratio test (matching)
# ==========================================
def detect_and_match(
    imgA: np.ndarray,
    imgB: np.ndarray,
    ratio: float = 0.75
) -> Tuple[np.ndarray, np.ndarray, list]:
    """SIFT + FLANN(KDTree) + Lowe ratio test."""
    sift = cv2.SIFT_create()

    grayA = cv2.cvtColor(imgA, cv2.COLOR_BGR2GRAY)
    grayB = cv2.cvtColor(imgB, cv2.COLOR_BGR2GRAY)

    kpA, desA = sift.detectAndCompute(grayA, None)
    kpB, desB = sift.detectAndCompute(grayB, None)

    if desA is None or desB is None or len(desA) == 0 or len(desB) == 0:
        return None, None, []

    # FLANN matcher for float descriptors
    index_params = dict(algorithm=1, trees=5)  # 1 = KDTree
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)

    matches = flann.knnMatch(
        desA.astype(np.float32),
        desB.astype(np.float32),
        k=2
    )

    good = []
    for m_n in matches:
        if m_n is None or len(m_n) < 2:
            continue
        m, n = m_n
        if m.distance < ratio * n.distance:
            good.append(m)

    return (np.array(kpA, dtype=object), np.array(kpB, dtype=object), good)


def estimate_homography(kpA, kpB, good, ransac_thresh: float = 4.0):
    if good is None or len(good) < 4:
        return None
    src = np.float32([kpA[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kpB[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_thresh)
    return H


def warp_and_blend(base: np.ndarray, new: np.ndarray, H: np.ndarray) -> np.ndarray:
    h1, w1 = base.shape[:2]
    h2, w2 = new.shape[:2]

    # sudut base diproyeksikan ke koordinat new
    corners_base = np.float32([[0, 0], [w1, 0], [w1, h1], [0, h1]]).reshape(-1, 1, 2)
    corners_base_in_new = cv2.perspectiveTransform(corners_base, H)

    # hitung bounding box kanvas
    corners = np.vstack((
        corners_base_in_new,
        np.float32([[0, 0], [w2, 0], [w2, h2], [0, h2]]).reshape(-1, 1, 2)
    ))
    xmin, ymin = np.int32(corners.min(axis=0).ravel() - 10)
    xmax, ymax = np.int32(corners.max(axis=0).ravel() + 10)

    # translasi agar koordinat positif
    T = np.array([[1, 0, -xmin], [0, 1, -ymin], [0, 0, 1]], dtype=np.float32)

    # warp base ke kanvas
    W, Hh = (xmax - xmin), (ymax - ymin)
    pano = cv2.warpPerspective(base, T @ H, (W, Hh))

    # taruh new ke kanvas yang sama
    overlay = np.zeros_like(pano)
    oy, ox = -ymin, -xmin
    overlay[oy:oy + h2, ox:ox + w2] = new

    # buat mask 2D lalu blur (feather)
    mask_pano = (cv2.cvtColor(pano, cv2.COLOR_BGR2GRAY) > 0).astype(np.float32)
    mask_ovly = (cv2.cvtColor(overlay, cv2.COLOR_BGR2GRAY) > 0).astype(np.float32)
    mask_pano = cv2.GaussianBlur(mask_pano, (31, 31), 0)
    mask_ovly = cv2.GaussianBlur(mask_ovly, (31, 31), 0)

    # perluas ke 3D untuk cocok dengan (H,W,3)
    mask_pano_3 = mask_pano[..., None]
    mask_ovly_3 = mask_ovly[..., None]
    denom = (mask_pano_3 + mask_ovly_3)
    denom[denom == 0] = 1.0

    # blend
    pano_f = pano.astype(np.float32)
    ovly_f = overlay.astype(np.float32)
    blended = (pano_f * (mask_pano_3 / denom) + ovly_f * (mask_ovly_3 / denom))
    return np.clip(blended, 0, 255).astype(np.uint8)


def stitch_sift(
    images: List[np.ndarray],
    ratio: float = 0.75,
    ransac_thresh: float = 4.0
) -> np.ndarray:
    """Stitch berantai kiri→kanan menggunakan SIFT, homografi, dan feather blending."""
    if len(images) < 2:
        raise ValueError("Minimal 2 gambar untuk panorama")

    # normalisasi ke BGR
    imgs = [_to_bgr(img) for img in images]
    panorama = imgs[0]

    for i in range(1, len(imgs)):
        img = imgs[i]
        kpA, kpB, good = detect_and_match(panorama, img, ratio=ratio)
        if kpA is None or kpB is None or len(good) < 4:
            raise RuntimeError(f"Fitur kurang antara frame {i-1} dan {i}")

        H = estimate_homography(kpA, kpB, good, ransac_thresh=ransac_thresh)
        if H is None:
            raise RuntimeError(f"Homografi gagal (frame {i-1}->{i})")

        panorama = warp_and_blend(panorama, img, H)

    return panorama


# =========================
# Flask App
# =========================
def create_app():
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024  # 64MB upload limit
    os.makedirs("static", exist_ok=True)

    # ---------------------------------------
    # (Opsional) halaman web UI
    # - ini tetap ada kalau kamu punya templates/index.html
    # - kalau tidak punya, boleh hapus route ini
    # ---------------------------------------
    @app.get("/")
    def index():
        # kalau file templates/index.html tidak ada, route ini akan error
        # silakan hapus route ini jika backend hanya untuk mobile
        return {"ok": True, "service": "panorama-stitch"}
    # ---------------------------------------
    # ✅ API untuk Flutter (KOMPATIBEL)
    # Endpoint: POST /stitch
    # Field: files (sesuai Flutter)
    # Return: image/jpeg (binary)
    # ---------------------------------------
    @app.post("/stitch")
    def stitch_mobile_api():
        # Flutter kirim multipart/form-data dengan key "files"
        files = request.files.getlist("files")
        ratio = float(request.form.get("ratio", 0.75))
        ransac_thresh = float(request.form.get("ransac", 4.0))

        if not files or len(files) < 2:
            return jsonify({"error": "Minimal 2 gambar"}), 400

        imgs = []
        for f in files:
            data = np.frombuffer(f.read(), np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if img is None:
                return jsonify({"error": f"Gagal decode: {f.filename}"}), 400
            imgs.append(img)

        try:
            pano = stitch_sift(imgs, ratio=ratio, ransac_thresh=ransac_thresh)
        except Exception as e:
            return jsonify({"error": str(e)}), 400

        ok, buf = cv2.imencode(".jpg", pano, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            return jsonify({"error": "Gagal encode panorama"}), 500

        data = buf.tobytes()
        return Response(
            data,
            mimetype="image/jpeg",
            headers={
                "Content-Length": str(len(data)),
                "Connection": "close",
                "Cache-Control": "no-cache",
            },
        )

    # ---------------------------------------
    # (Opsional) endpoint UI upload web (kalau kamu butuh)
    # Endpoint: POST /ui/stitch
    # Field: images (bebas, khusus web)
    # Return: render template dengan hasil tersimpan di static/
    # ---------------------------------------
    @app.post("/ui/stitch")
    def stitch_ui():
        files = request.files.getlist("images")
        if not files or len(files) < 2:
            return "Minimal unggah 2 gambar", 400

        imgs = []
        for f in files:
            data = np.frombuffer(f.read(), np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if img is None:
                return f"Gagal membaca file: {f.filename}", 400
            imgs.append(img)

        try:
            pano = stitch_sift(imgs, ratio=float(request.form.get("ratio", 0.75)))
        except Exception as e:
            return f"Gagal stitch: {e}", 400

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join("static", f"panorama_{ts}.jpg")
        cv2.imwrite(out_path, pano)

        return render_template(
            "index.html",
            result_url=url_for("static", filename=os.path.basename(out_path))
        )

    return app


app = create_app()

if __name__ == "__main__":
    # jalankan untuk dev
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True, use_reloader=False)
