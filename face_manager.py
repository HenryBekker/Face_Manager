#!/usr/bin/env python3
"""
Face Manager – the whole application in one file.

Keep this file in the main project folder, next to the data and models folders.
Run:  python face_manager.py
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import shutil
import sqlite3
import sys
import threading
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from PySide6.QtCore import QObject, QPoint, QRect, QSize, Qt, QUrl, Signal, QTimer
from PySide6.QtGui import (
    QAction, QColor, QDesktopServices, QIcon, QImage, QKeySequence,
    QPainter, QPen, QPixmap
)
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QDialog, QDialogButtonBox,
    QFileDialog, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QMainWindow, QMenu, QMessageBox, QProgressBar,
    QProgressDialog, QPushButton, QRubberBand, QStatusBar, QToolBar,
    QVBoxLayout, QWidget, QSizePolicy
)


# ======================================================================
# Packaged (exe) support
# ======================================================================
IS_FROZEN = bool(getattr(sys, "frozen", False))
# Folder holding data/ and models/: next to the exe, or next to this script
APP_DIR = Path(sys.executable if IS_FROZEN else __file__).resolve().parent

# A windowed exe has no console (stdout/stderr are None), which crashes
# libraries that write progress bars. Send that output to a log file.
# This is at module level so that worker processes get it too.
if sys.stdout is None or sys.stderr is None:
    _log = open(APP_DIR / "face_manager.log", "a", encoding="utf-8", buffering=1)
    sys.stdout = sys.stdout or _log
    sys.stderr = sys.stderr or _log


# ======================================================================
# Version & auto-update
# ======================================================================
# Bump this every time you release a new face_manager.py
APP_VERSION = "1.2.1"

# JSON manifest that describes the latest release. Example content:
# {
#   "version": "1.2.1",
#   "download_url": "https://example.com/face_manager.py",
#   "notes": "Bug fixes and multi-select tagging"
# }
# Put the real URL of your hosted manifest here (GitHub raw, your web server, etc.)
UPDATE_MANIFEST_URL = (
    "https://raw.githubusercontent.com/YOUR_USERNAME/face_manager/main/version.json"
)

# Set to False to disable the startup update check entirely
UPDATE_CHECK_ENABLED = True


def _parse_version(v: str) -> Tuple[int, ...]:
    """Turn '1.2.3' / '1.2' into a comparable tuple of ints."""
    parts = []
    for p in (v or "").strip().lstrip("vV").split("."):
        try:
            parts.append(int(p))
        except ValueError:
            parts.append(0)
    return tuple(parts) if parts else (0,)


def _version_is_newer(remote: str, local: str) -> bool:
    return _parse_version(remote) > _parse_version(local)


def fetch_update_manifest(timeout: float = 8.0) -> Optional[Dict[str, Any]]:
    """Download and parse the remote version manifest. Returns None on any failure."""
    if not UPDATE_CHECK_ENABLED or not UPDATE_MANIFEST_URL or "HenryBekker" in UPDATE_MANIFEST_URL:
        return None
    try:
        req = urllib.request.Request(
            UPDATE_MANIFEST_URL,
            headers={"User-Agent": f"FaceManager/{APP_VERSION}"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read().decode("utf-8", errors="replace")
        info = json.loads(data)
        if not isinstance(info, dict) or "version" not in info or "download_url" not in info:
            return None
        return info
    except Exception as e:
        print(f"[Update] Could not check for updates: {e}")
        return None


def download_update_file(url: str, timeout: float = 120.0) -> Optional[bytes]:
    """Download the new program file. Returns the raw bytes or None."""
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": f"FaceManager/{APP_VERSION}"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
        # Basic sanity check: must look like our Python app
        text_head = data[:200].decode("utf-8", errors="replace")
        if "Face Manager" not in text_head and "face_manager" not in text_head.lower():
            if not text_head.lstrip().startswith(("#!/", "\"\"\"", "from ", "import ")):
                print("[Update] Downloaded file does not look like Face Manager source")
                return None
        return data
    except Exception as e:
        print(f"[Update] Download failed: {e}")
        return None


def install_update_bytes(data: bytes) -> Tuple[bool, str]:
    """
    Replace the running script (or the frozen exe directory companion script)
    with the downloaded content. Keeps a .bak backup of the previous file.
    Returns (success, message).
    """
    try:
        target = Path(__file__).resolve()

        backup = target.with_suffix(target.suffix + ".bak")
        if target.exists():
            shutil.copy2(target, backup)
        target.write_bytes(data)
        return True, str(target)
    except Exception as e:
        return False, str(e)


# ======================================================================
# Image helpers
# ======================================================================
# Register HEIC / HEIF support
try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
    HEIC_SUPPORTED = True
except ImportError:
    HEIC_SUPPORTED = False

# Common photo extensions (case-insensitive)
SUPPORTED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff",
    ".bmp", ".gif", ".heic", ".heif", ".jfif", ".avif"
}


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_EXTENSIONS


def file_hash(path: Path, chunk_size: int = 1 << 20) -> str:
    """Fast content hash (MD5 is fine for change detection)."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_image_rgb(path: Path) -> Optional[np.ndarray]:
    """
    Load any supported image as RGB numpy array (H, W, 3) uint8.
    Returns None on failure.
    """
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)  # respect orientation
            if im.mode != "RGB":
                im = im.convert("RGB")
            return np.array(im)
    except (UnidentifiedImageError, OSError, ValueError) as e:
        print(f"[image_utils] Failed to load {path}: {e}")
        return None


def load_image_bgr(path: Path) -> Optional[np.ndarray]:
    """Load as BGR for OpenCV / InsightFace."""
    rgb = load_image_rgb(path)
    if rgb is None:
        return None
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def load_pixmap_upright(path: Path | str, max_side: int = 0) -> QPixmap:
    """
    Load an image as QPixmap with EXIF orientation applied so the picture
    is always upright on screen. Optional max_side scales the longest side
    down (useful for thumbnails).
    """
    path = Path(path)
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)  # rotate/flip to upright
            if im.mode != "RGB":
                im = im.convert("RGB")
            if max_side and max(im.size) > max_side:
                im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            data = im.tobytes("raw", "RGB")
            qimg = QImage(data, im.width, im.height, im.width * 3,
                          QImage.Format_RGB888)
            # .copy() so the buffer is owned by Qt after the PIL image closes
            return QPixmap.fromImage(qimg.copy())
    except Exception as e:
        print(f"[image_utils] upright load failed for {path}: {e}")
        # Fallback to Qt native load (may ignore orientation)
        pix = QPixmap(str(path))
        return pix


def limit_image_size(img_bgr: np.ndarray, max_side: int = 1600) -> np.ndarray:
    """
    Shrink very large images before face detection. The detector works at
    512 px internally, so 4K / 12 MP pictures only cost time and memory.
    """
    h, w = img_bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return img_bgr
    scale = max_side / longest
    return cv2.resize(img_bgr, (max(1, int(w * scale)), max(1, int(h * scale))),
                      interpolation=cv2.INTER_AREA)


def make_face_thumbnail(img_rgb: np.ndarray, bbox: List[float],
                        size: int = 160, padding: float = 0.25) -> Image.Image:
    """
    Crop face with some padding and resize to square thumbnail.
    bbox = [x1, y1, x2, y2]
    """
    h, w = img_rgb.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    # expand
    x1 = max(0, int(x1 - bw * padding))
    y1 = max(0, int(y1 - bh * padding))
    x2 = min(w, int(x2 + bw * padding))
    y2 = min(h, int(y2 + bh * padding))

    crop = img_rgb[y1:y2, x1:x2]
    if crop.size == 0:
        # fallback empty
        return Image.new("RGB", (size, size), (40, 40, 40))

    pil = Image.fromarray(crop)
    # letterbox to square
    pil.thumbnail((size, size), Image.Resampling.LANCZOS)
    # paste onto square canvas
    canvas = Image.new("RGB", (size, size), (30, 30, 30))
    offset = ((size - pil.width) // 2, (size - pil.height) // 2)
    canvas.paste(pil, offset)
    return canvas


def get_image_size(path: Path) -> Tuple[int, int]:
    try:
        with Image.open(path) as im:
            w, h = im.size
            if im.getexif().get(274) in (5, 6, 7, 8):  # rotated 90 degrees
                w, h = h, w
            return w, h
    except Exception:
        return 0, 0


# ======================================================================
# Database
# ======================================================================
# Thread-local storage so each worker thread gets its own connection
_local = threading.local()


class Database:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _get_conn(self) -> sqlite3.Connection:
        # Recover automatically if a previous close left a dead connection object
        if hasattr(_local, "conn") and _local.conn is not None:
            try:
                _local.conn.execute("SELECT 1")
            except (sqlite3.ProgrammingError, sqlite3.OperationalError):
                try:
                    _local.conn.close()
                except Exception:
                    pass
                _local.conn = None

        if not hasattr(_local, "conn") or _local.conn is None:
            _local.conn = sqlite3.connect(
                str(self.db_path),
                timeout=60,
                check_same_thread=False,
            )
            _local.conn.row_factory = sqlite3.Row
            _local.conn.execute("PRAGMA journal_mode=WAL")
            _local.conn.execute("PRAGMA synchronous=NORMAL")
            _local.conn.execute("PRAGMA busy_timeout=60000")
            _local.conn.execute("PRAGMA foreign_keys=ON")
        return _local.conn

    def backup_database(self, reason: str = "manual") -> Optional[Path]:
        """
        Create a timestamped copy of the database (checkpoint WAL first).
        Keeps the newest 8 backups; older ones are removed.
        """
        try:
            conn = self._get_conn()
            conn.execute("PRAGMA wal_checkpoint(FULL)")
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            safe_reason = "".join(
                c if c.isalnum() or c in "-_" else "_" for c in reason
            )[:40]
            backup_name = f"faces.bak-{stamp}-{safe_reason}.db"
            backup_path = self.db_path.parent / backup_name
            shutil.copy2(self.db_path, backup_path)
            backups = sorted(
                self.db_path.parent.glob("faces.bak-*.db"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for old in backups[8:]:
                try:
                    old.unlink()
                except OSError:
                    pass
            print(f"[Database] Backup created: {backup_path.name}")
            return backup_path
        except Exception as e:
            print(f"[Database] Backup failed: {e}")
            return None

    def _init_schema(self):
        conn = self._get_conn()
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS photos (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                path            TEXT UNIQUE NOT NULL,
                file_hash       TEXT,
                mtime           REAL,
                size            INTEGER,
                width           INTEGER,
                height          INTEGER,
                processed       INTEGER DEFAULT 0,
                process_error   TEXT,
                added_at        TEXT,
                processed_at    TEXT
            );

            CREATE TABLE IF NOT EXISTS faces (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                photo_id        INTEGER NOT NULL,
                bbox            TEXT NOT NULL,          -- JSON [x1,y1,x2,y2]
                det_score       REAL,
                embedding       BLOB,                   -- float32 512-d
                face_thumb_path TEXT,                   -- relative path to crop
                cluster_id      INTEGER,
                quality         REAL,
                FOREIGN KEY (photo_id) REFERENCES photos(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS clusters (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                name            TEXT,                   -- user tag, NULL = untagged
                representative_face_id INTEGER,
                face_count      INTEGER DEFAULT 0,
                created_at      TEXT,
                updated_at      TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_photos_path ON photos(path);
            CREATE INDEX IF NOT EXISTS idx_photos_processed ON photos(processed);
            CREATE INDEX IF NOT EXISTS idx_photos_hash ON photos(file_hash);
            CREATE INDEX IF NOT EXISTS idx_faces_photo ON faces(photo_id);
            CREATE INDEX IF NOT EXISTS idx_faces_cluster ON faces(cluster_id);
            CREATE INDEX IF NOT EXISTS idx_clusters_name ON clusters(name);
        """)
        conn.commit()

    # ------------------------------------------------------------------
    # Photos
    # ------------------------------------------------------------------
    def upsert_photo(self, path: str, file_hash: str, mtime: float, size: int,
                     width: int = 0, height: int = 0) -> int:
        conn = self._get_conn()
        now = datetime.utcnow().isoformat()
        cur = conn.execute(
            """
            INSERT INTO photos (path, file_hash, mtime, size, width, height, added_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(path) DO UPDATE SET
                file_hash = excluded.file_hash,
                mtime = excluded.mtime,
                size = excluded.size,
                width = excluded.width,
                height = excluded.height
            RETURNING id
            """,
            (path, file_hash, mtime, size, width, height, now)
        )
        row = cur.fetchone()
        conn.commit()
        return row["id"]

    def mark_photo_processed(self, photo_id: int, error: Optional[str] = None):
        conn = self._get_conn()
        conn.execute(
            """
            UPDATE photos
            SET processed = 1, process_error = ?, processed_at = ?
            WHERE id = ?
            """,
            (error, datetime.utcnow().isoformat(), photo_id)
        )
        conn.commit()

    def get_unprocessed_photos(self, limit: int = 500) -> List[sqlite3.Row]:
        conn = self._get_conn()
        cur = conn.execute(
            "SELECT * FROM photos WHERE processed = 0 ORDER BY id LIMIT ?",
            (limit,)
        )
        return cur.fetchall()

    def get_photo_by_path(self, path: str) -> Optional[sqlite3.Row]:
        conn = self._get_conn()
        cur = conn.execute("SELECT * FROM photos WHERE path = ?", (path,))
        return cur.fetchone()

    def get_photo_by_hash(self, file_hash: str) -> Optional[sqlite3.Row]:
        """Return any photo that already has this content hash (used to skip duplicates)."""
        conn = self._get_conn()
        cur = conn.execute(
            "SELECT * FROM photos WHERE file_hash = ? LIMIT 1",
            (file_hash,)
        )
        return cur.fetchone()

    def get_all_photo_paths(self) -> set[str]:
        conn = self._get_conn()
        cur = conn.execute("SELECT path FROM photos")
        return {row["path"] for row in cur.fetchall()}

    # ------------------------------------------------------------------
    # Faces
    # ------------------------------------------------------------------
    def add_face(self, photo_id: int, bbox: List[float], det_score: float,
                 embedding: np.ndarray, face_thumb_path: str,
                 quality: float = 0.0) -> int:
        conn = self._get_conn()
        emb_bytes = embedding.astype(np.float32).tobytes()
        cur = conn.execute(
            """
            INSERT INTO faces (photo_id, bbox, det_score, embedding, face_thumb_path, quality)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (photo_id, json.dumps(bbox), float(det_score), emb_bytes, face_thumb_path, quality)
        )
        conn.commit()
        return cur.lastrowid

    def save_photo_faces(self, photo_id: int, faces: List[Dict[str, Any]]):
        """
        Atomically replace a photo's faces and mark it processed.
        A crash mid-write cannot leave a photo marked processed with zero faces.
        """
        conn = self._get_conn()
        with conn:  # single transaction – all or nothing
            conn.execute("DELETE FROM faces WHERE photo_id = ?", (photo_id,))
            for f in faces:
                conn.execute(
                    """
                    INSERT INTO faces (photo_id, bbox, det_score, embedding,
                                       face_thumb_path, quality)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (photo_id, json.dumps(f["bbox"]), f["det_score"],
                     f["embedding"].tobytes(), f["face_thumb_path"], f["quality"])
                )
            conn.execute(
                "UPDATE photos SET processed = 1, process_error = NULL, "
                "processed_at = ? WHERE id = ?",
                (datetime.utcnow().isoformat(), photo_id)
            )

    def get_faces_without_cluster(self) -> List[sqlite3.Row]:
        conn = self._get_conn()
        cur = conn.execute("SELECT id, embedding FROM faces WHERE cluster_id IS NULL")
        return cur.fetchall()

    def get_all_embeddings(self) -> Tuple[List[int], np.ndarray]:
        """Return (face_ids, embeddings matrix) for clustering."""
        conn = self._get_conn()
        cur = conn.execute("SELECT id, embedding FROM faces WHERE embedding IS NOT NULL")
        rows = cur.fetchall()
        if not rows:
            return [], np.empty((0, 512), dtype=np.float32)
        ids = [r["id"] for r in rows]
        emb = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
        return ids, emb

    def assign_cluster(self, face_id: int, cluster_id: int):
        conn = self._get_conn()
        conn.execute("UPDATE faces SET cluster_id = ? WHERE id = ?", (cluster_id, face_id))
        conn.commit()

    def get_faces_for_cluster(self, cluster_id: int) -> List[sqlite3.Row]:
        conn = self._get_conn()
        cur = conn.execute(
            """
            SELECT f.*, p.path as photo_path
            FROM faces f
            JOIN photos p ON p.id = f.photo_id
            WHERE f.cluster_id = ?
            ORDER BY f.det_score DESC
            """,
            (cluster_id,)
        )
        return cur.fetchall()

    # ------------------------------------------------------------------
    # Clusters / People
    # ------------------------------------------------------------------
    def create_cluster(self, representative_face_id: Optional[int] = None,
                       name: Optional[str] = None) -> int:
        conn = self._get_conn()
        now = datetime.utcnow().isoformat()
        cur = conn.execute(
            """
            INSERT INTO clusters (name, representative_face_id, created_at, updated_at)
            VALUES (?, ?, ?, ?)
            """,
            (name, representative_face_id, now, now)
        )
        conn.commit()
        return cur.lastrowid

    def update_cluster_name(self, cluster_id: int, name: str):
        conn = self._get_conn()
        conn.execute(
            "UPDATE clusters SET name = ?, updated_at = ? WHERE id = ?",
            (name, datetime.utcnow().isoformat(), cluster_id)
        )
        conn.commit()

    def update_cluster_stats(self, cluster_id: int):
        conn = self._get_conn()
        conn.execute(
            """
            UPDATE clusters
            SET face_count = (SELECT COUNT(*) FROM faces WHERE cluster_id = ?),
                updated_at = ?
            WHERE id = ?
            """,
            (cluster_id, datetime.utcnow().isoformat(), cluster_id)
        )
        conn.commit()

    def get_all_clusters(self) -> List[sqlite3.Row]:
        conn = self._get_conn()
        cur = conn.execute(
            """
            SELECT c.*,
                   f.face_thumb_path as rep_thumb,
                   f.det_score as rep_score,
                   (SELECT COUNT(DISTINCT photo_id)
                    FROM faces
                    WHERE cluster_id = c.id) as photo_count
            FROM clusters c
            LEFT JOIN faces f ON f.id = c.representative_face_id
            ORDER BY
                CASE WHEN c.name IS NULL OR c.name = '' THEN 1 ELSE 0 END,
                c.name COLLATE NOCASE,
                photo_count DESC
            """
        )
        return cur.fetchall()

    def get_cluster(self, cluster_id: int) -> Optional[sqlite3.Row]:
        conn = self._get_conn()
        cur = conn.execute("SELECT * FROM clusters WHERE id = ?", (cluster_id,))
        return cur.fetchone()

    def get_cluster_by_name(self, name: str) -> Optional[sqlite3.Row]:
        """Case-insensitive lookup of a named cluster."""
        conn = self._get_conn()
        cur = conn.execute(
            "SELECT * FROM clusters WHERE name IS NOT NULL AND LOWER(name) = LOWER(?) LIMIT 1",
            (name.strip(),)
        )
        return cur.fetchone()

    def get_cluster_centroids(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return (cluster_ids, embeddings) where each row is the L2-normalised
        average embedding of one cluster. Used for fast face search.
        """
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT cluster_id, embedding FROM faces "
            "WHERE embedding IS NOT NULL AND cluster_id IS NOT NULL"
        ).fetchall()
        if not rows:
            return np.empty(0, dtype=np.int64), np.empty((0, 512), dtype=np.float32)

        # Group embeddings by cluster
        groups: Dict[int, List[np.ndarray]] = defaultdict(list)
        for r in rows:
            emb = np.frombuffer(r["embedding"], dtype=np.float32)
            groups[r["cluster_id"]].append(emb)

        cids = []
        centroids = []
        for cid, embs in groups.items():
            mat = np.stack(embs)
            cen = mat.mean(axis=0)
            cen = cen / (np.linalg.norm(cen) + 1e-8)
            cids.append(cid)
            centroids.append(cen)

        return (
            np.array(cids, dtype=np.int64),
            np.stack(centroids).astype(np.float32),
        )

    def set_representative(self, cluster_id: int, face_id: int):
        conn = self._get_conn()
        conn.execute(
            "UPDATE clusters SET representative_face_id = ?, updated_at = ? WHERE id = ?",
            (face_id, datetime.utcnow().isoformat(), cluster_id)
        )
        conn.commit()

    def merge_clusters(self, source_cluster_id: int, target_cluster_id: int):
        """
        Move all faces from source_cluster into target_cluster,
        then delete the source cluster.
        """
        if source_cluster_id == target_cluster_id:
            return
        conn = self._get_conn()
        conn.execute(
            "UPDATE faces SET cluster_id = ? WHERE cluster_id = ?",
            (target_cluster_id, source_cluster_id)
        )
        conn.execute("DELETE FROM clusters WHERE id = ?", (source_cluster_id,))
        conn.commit()
        self.update_cluster_stats(target_cluster_id)

    def cleanup_clusters(self):
        """
        - Delete clusters that have zero faces
        - Merge clusters that share the same name (case-insensitive)
        - Recalculate all face_count values
        Returns (deleted_empty, merged_duplicates)
        """
        conn = self._get_conn()
        deleted = 0
        merged = 0

        # 1. Remove empty clusters
        empty = conn.execute("""
            SELECT c.id FROM clusters c
            LEFT JOIN faces f ON f.cluster_id = c.id
            GROUP BY c.id
            HAVING COUNT(f.id) = 0
        """).fetchall()
        for row in empty:
            conn.execute("DELETE FROM clusters WHERE id = ?", (row["id"],))
            deleted += 1
        conn.commit()

        # 2. Merge clusters that have the same name
        # Find duplicate names
        dupes = conn.execute("""
            SELECT LOWER(name) as lname, COUNT(*) as cnt
            FROM clusters
            WHERE name IS NOT NULL AND TRIM(name) != ''
            GROUP BY LOWER(name)
            HAVING cnt > 1
        """).fetchall()

        for d in dupes:
            lname = d["lname"]
            # Get all clusters with this name, keep the one with most faces
            candidates = conn.execute("""
                SELECT c.id, COUNT(f.id) as face_count
                FROM clusters c
                LEFT JOIN faces f ON f.cluster_id = c.id
                WHERE LOWER(c.name) = ?
                GROUP BY c.id
                ORDER BY face_count DESC
            """, (lname,)).fetchall()

            if len(candidates) < 2:
                continue

            target_id = candidates[0]["id"]
            for other in candidates[1:]:
                self.merge_clusters(other["id"], target_id)
                merged += 1

        # 3. Recalculate all face counts
        all_cids = conn.execute("SELECT id FROM clusters").fetchall()
        for row in all_cids:
            self.update_cluster_stats(row["id"])

        # 4. Give groups a new thumbnail face if theirs was removed
        conn.execute("""
            UPDATE clusters
            SET representative_face_id = (
                SELECT id FROM faces WHERE cluster_id = clusters.id
                ORDER BY det_score DESC LIMIT 1)
            WHERE representative_face_id IS NULL
               OR representative_face_id NOT IN (SELECT id FROM faces)
        """)
        conn.commit()

        return deleted, merged

    def remove_singleton_clusters(self) -> int:
        """
        Once-off (and reusable) cleanup: delete every cluster that contains
        only a single face, and delete those faces as well.
        Returns the number of clusters removed.
        Always creates a backup first so data can be restored if needed.
        """
        self.backup_database("before-remove-singletons")
        conn = self._get_conn()
        rows = conn.execute("""
            SELECT c.id
            FROM clusters c
            JOIN faces f ON f.cluster_id = c.id
            GROUP BY c.id
            HAVING COUNT(f.id) = 1
        """).fetchall()

        removed = 0
        with conn:
            for row in rows:
                cid = row["id"]
                conn.execute("DELETE FROM faces WHERE cluster_id = ?", (cid,))
                conn.execute("DELETE FROM clusters WHERE id = ?", (cid,))
                removed += 1
        return removed

    def remove_duplicate_photos_by_hash(self) -> int:
        """
        Once-off cleanup: when multiple photos share the same content hash,
        keep only the one with the lowest id and delete the rest
        (including their faces via CASCADE).
        Returns the number of duplicate photo rows removed.
        Always creates a backup first so data can be restored if needed.
        """
        self.backup_database("before-remove-dup-photos")
        conn = self._get_conn()
        dupes = conn.execute("""
            SELECT file_hash, COUNT(*) as cnt
            FROM photos
            WHERE file_hash IS NOT NULL AND file_hash != ''
            GROUP BY file_hash
            HAVING cnt > 1
        """).fetchall()

        removed = 0
        with conn:
            for d in dupes:
                h = d["file_hash"]
                keep = conn.execute(
                    "SELECT id FROM photos WHERE file_hash = ? ORDER BY id LIMIT 1",
                    (h,)
                ).fetchone()
                if not keep:
                    continue
                keep_id = keep["id"]
                cur = conn.execute(
                    "DELETE FROM photos WHERE file_hash = ? AND id != ?",
                    (h, keep_id)
                )
                removed += cur.rowcount
        return removed

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------
    def get_stats(self) -> Dict[str, int]:
        conn = self._get_conn()
        photos = conn.execute("SELECT COUNT(*) FROM photos").fetchone()[0]
        processed = conn.execute("SELECT COUNT(*) FROM photos WHERE processed = 1").fetchone()[0]
        faces = conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0]
        clusters = conn.execute("SELECT COUNT(*) FROM clusters").fetchone()[0]
        named = conn.execute("SELECT COUNT(*) FROM clusters WHERE name IS NOT NULL AND name != ''").fetchone()[0]
        return {
            "photos": photos,
            "processed": processed,
            "faces": faces,
            "clusters": clusters,
            "named_people": named,
        }

    def close(self):
        if hasattr(_local, "conn") and _local.conn:
            _local.conn.close()
            _local.conn = None


# ======================================================================
# Face detection (runs in worker processes)
# ======================================================================

# Number of photos processed at the same time.
# Lower this (for example to 4) if the laptop runs out of memory.
MAX_WORKERS = max(1, min(61, (os.cpu_count() or 2) - 1))

_face_app = None  # one model per worker process


def _init_face_app(models_dir: str):
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(
        name="buffalo_l",
        root=models_dir,
        allowed_modules=["detection", "recognition"],  # all we use
        providers=["CPUExecutionProvider"]
    )
    # Slightly smaller det_size = noticeable speed gain
    app.prepare(ctx_id=-1, det_size=(512, 512))
    return app


def _init_worker(models_dir: str):
    """Runs once in each worker process."""
    global _face_app
    import onnxruntime as ort

    # One thread per process, so the processes don't fight over the cores
    cv2.setNumThreads(1)
    original = ort.InferenceSession.__init__

    def limited(self, model, sess_options=None, *args, **kwargs):
        opts = sess_options or ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        original(self, model, opts, *args, **kwargs)

    ort.InferenceSession.__init__ = limited
    _face_app = _init_face_app(models_dir)


def process_single_photo(
    photo_path: str,
    photo_id: int,
    thumbs_dir: str,
    min_score: float = 0.55,
    min_side: int = 48,
) -> Tuple[int, List[Dict[str, Any]]]:
    """
    Worker function – runs in a separate process.
    Returns: (photo_id, list of face dicts ready for DB)
    """
    img_bgr = load_image_bgr(Path(photo_path))
    if img_bgr is None:
        raise ValueError("Could not read image")

    faces = _face_app.get(img_bgr)

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    thumbs_path = Path(thumbs_dir)
    thumbs_path.mkdir(parents=True, exist_ok=True)

    results = []
    for i, f in enumerate(faces):
        if f.det_score < min_score:
            continue

        x1, y1, x2, y2 = f.bbox
        face_w, face_h = x2 - x1, y2 - y1
        if min(face_w, face_h) < min_side or face_w * face_h < 2800:
            continue

        # Create thumbnail
        thumb = make_face_thumbnail(img_rgb, f.bbox, size=160)
        thumb_name = f"{photo_id}_{i}.jpg"
        thumb_path = thumbs_path / thumb_name
        thumb.save(thumb_path, quality=85)

        results.append({
            "bbox": f.bbox.astype(float).tolist(),
            "det_score": float(f.det_score),
            "embedding": f.normed_embedding.astype(np.float32),
            "face_thumb_path": str(Path("thumbs") / thumb_name),
            "quality": float(f.det_score),
        })

    return photo_id, results


# ======================================================================
# Grouping faces into people
# ======================================================================
def cluster_faces(db: Database,
                  similarity_threshold: float = 0.45,
                  named_match_threshold: float = 0.48,
                  min_cluster_size: int = 1) -> int:
    """
    Smart re-clustering that preserves tags.

    Returns number of new clusters created.
    """
    print("[Clusterer] Starting smart clustering (preserves tags)...")

    # ------------------------------------------------------------------
    # 1. Load all faces + embeddings
    # ------------------------------------------------------------------
    conn = db._get_conn()
    rows = conn.execute("""
        SELECT f.id, f.embedding, f.cluster_id, c.name
        FROM faces f
        LEFT JOIN clusters c ON c.id = f.cluster_id
        WHERE f.embedding IS NOT NULL
    """).fetchall()

    if not rows:
        return 0

    face_ids = []
    embeddings = []
    current_cluster = []
    current_name = []

    for r in rows:
        face_ids.append(r["id"])
        emb = np.frombuffer(r["embedding"], dtype=np.float32)
        embeddings.append(emb)
        current_cluster.append(r["cluster_id"])
        current_name.append(r["name"] if r["name"] else None)

    face_ids = np.array(face_ids)
    embeddings = np.stack(embeddings)
    # L2 normalise
    embeddings = embeddings / np.clip(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-8, None)

    n = len(face_ids)
    print(f"[Clusterer] {n} faces loaded")

    # ------------------------------------------------------------------
    # 2. Build centroids of already-named people
    # ------------------------------------------------------------------
    named_centroids: Dict[int, np.ndarray] = {}   # cluster_id → centroid
    named_cluster_ids = set()

    name_to_cluster = {}
    for i, name in enumerate(current_name):
        if name:
            cid = current_cluster[i]
            named_cluster_ids.add(cid)
            name_to_cluster[name.lower()] = cid

    # Compute centroids
    for cid in named_cluster_ids:
        idxs = [i for i, c in enumerate(current_cluster) if c == cid]
        if idxs:
            named_centroids[cid] = embeddings[idxs].mean(axis=0)
            named_centroids[cid] /= np.linalg.norm(named_centroids[cid]) + 1e-8

    print(f"[Clusterer] {len(named_centroids)} named people preserved")

    # ------------------------------------------------------------------
    # 3. Assign unlabeled faces to nearest named person (if close enough)
    # ------------------------------------------------------------------
    unlabeled_indices = [i for i, name in enumerate(current_name) if name is None]

    assigned_to_named = 0
    still_unlabeled = []

    if named_centroids and unlabeled_indices:
        named_cids = list(named_centroids.keys())
        named_embs = np.stack([named_centroids[cid] for cid in named_cids])

        for idx in unlabeled_indices:
            sims = named_embs @ embeddings[idx]
            best = int(np.argmax(sims))
            if sims[best] >= named_match_threshold:
                # Assign to this named person
                target_cid = named_cids[best]
                db.assign_cluster(int(face_ids[idx]), target_cid)
                assigned_to_named += 1
            else:
                still_unlabeled.append(idx)
    else:
        still_unlabeled = unlabeled_indices

    print(f"[Clusterer] Attached {assigned_to_named} faces to existing named people")

    # Update stats of named clusters
    for cid in named_cluster_ids:
        db.update_cluster_stats(cid)

    # ------------------------------------------------------------------
    # 4. Cluster the remaining unlabeled faces among themselves
    # ------------------------------------------------------------------
    if not still_unlabeled:
        print("[Clusterer] No remaining faces to cluster")
        return 0

    rem_ids = face_ids[still_unlabeled]
    rem_emb = embeddings[still_unlabeled]

    print(f"[Clusterer] Clustering {len(rem_ids)} remaining unlabeled faces...")

    if len(rem_ids) > 12000:
        labels = _approximate_cluster(rem_emb, similarity_threshold)
    else:
        sim = rem_emb @ rem_emb.T  # embeddings are already normalised
        labels = _connected_components(sim, similarity_threshold)

    # Group
    groups: Dict[int, List[int]] = defaultdict(list)
    for fid, lab in zip(rem_ids, labels):
        if lab >= 0:
            groups[lab].append(int(fid))

    created = 0
    for lab, fids in groups.items():
        if len(fids) < min_cluster_size:
            continue

        # Pick representative (first one is fine for now)
        rep_id = fids[0]
        new_cid = db.create_cluster(representative_face_id=rep_id)
        for fid in fids:
            db.assign_cluster(fid, new_cid)
        db.update_cluster_stats(new_cid)
        db.set_representative(new_cid, rep_id)
        created += 1

    print(f"[Clusterer] Created {created} new unlabeled clusters")

    # Final cleanup: remove empty clusters and merge any duplicate names
    deleted, merged = db.cleanup_clusters()
    if deleted or merged:
        print(f"[Clusterer] Cleanup: removed {deleted} empty clusters, "
              f"merged {merged} duplicate names")

    return created


def _connected_components(sim: np.ndarray, threshold: float) -> np.ndarray:
    n = sim.shape[0]
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        # only look at upper triangle, and only promising similarities
        for j in np.nonzero(sim[i, i + 1:] >= threshold)[0]:
            union(i, i + 1 + int(j))

    labels = np.array([find(i) for i in range(n)])
    unique = {old: new for new, old in enumerate(sorted(set(labels)))}
    return np.array([unique[l] for l in labels])


def _approximate_cluster(embeddings: np.ndarray, threshold: float) -> np.ndarray:
    """Memory-friendly greedy clustering for large N."""
    n = embeddings.shape[0]
    labels = np.full(n, -1, dtype=int)
    next_label = 0

    for i in range(n):
        if labels[i] != -1:
            continue
        labels[i] = next_label
        sims = embeddings[i] @ embeddings.T
        members = np.where((sims >= threshold) & (labels == -1))[0]
        labels[members] = next_label
        next_label += 1

    return labels


# ======================================================================
# Selectable image label (drag to mark a region)
# ======================================================================

class SelectableImageLabel(QLabel):
    """
    QLabel that shows a pixmap and lets the user drag a rectangle selection.
    Stores the full-resolution pixmap so selections can be mapped back to it.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet("background-color: #1e1e1e;")
        self.setMinimumSize(400, 300)
        self.setMouseTracking(True)

        self._full_pixmap = QPixmap()   # original upright image
        self._display_pixmap = QPixmap()
        self._origin = QPoint()
        self._rubber = QRubberBand(QRubberBand.Rectangle, self)
        self._selecting = False
        self._selection_rect = QRect()  # in label coordinates

    def set_full_pixmap(self, pix: QPixmap):
        self._full_pixmap = pix
        self._selection_rect = QRect()
        self._rubber.hide()
        self._update_display()

    def full_pixmap(self) -> QPixmap:
        return self._full_pixmap

    def has_selection(self) -> bool:
        return self._selection_rect.isValid() and self._selection_rect.width() > 2 and self._selection_rect.height() > 2

    def clear_selection(self):
        self._selection_rect = QRect()
        self._rubber.hide()
        self.update()

    def selection_on_full_image(self) -> Optional[QRect]:
        """Map the on-screen selection rectangle to full-image pixel coordinates."""
        if not self.has_selection() or self._full_pixmap.isNull() or self._display_pixmap.isNull():
            return None

        # Where the scaled pixmap sits inside the label (centered)
        lw, lh = self.width(), self.height()
        dw, dh = self._display_pixmap.width(), self._display_pixmap.height()
        ox = (lw - dw) // 2
        oy = (lh - dh) // 2
        display_rect = QRect(ox, oy, dw, dh)

        sel = self._selection_rect.intersected(display_rect)
        if sel.isEmpty():
            return None

        scale_x = self._full_pixmap.width() / dw
        scale_y = self._full_pixmap.height() / dh
        x1 = int((sel.left() - ox) * scale_x)
        y1 = int((sel.top() - oy) * scale_y)
        x2 = int((sel.right() - ox) * scale_x)
        y2 = int((sel.bottom() - oy) * scale_y)
        x1 = max(0, min(x1, self._full_pixmap.width() - 1))
        y1 = max(0, min(y1, self._full_pixmap.height() - 1))
        x2 = max(0, min(x2, self._full_pixmap.width() - 1))
        y2 = max(0, min(y2, self._full_pixmap.height() - 1))
        if x2 <= x1 or y2 <= y1:
            return None
        return QRect(x1, y1, x2 - x1, y2 - y1)

    def selected_pixmap(self) -> QPixmap:
        """Return the cropped selection from the full image, or null if none."""
        rect = self.selection_on_full_image()
        if rect is None:
            return QPixmap()
        return self._full_pixmap.copy(rect)

    def _update_display(self):
        if self._full_pixmap.isNull():
            self.clear()
            return
        self._display_pixmap = self._full_pixmap.scaled(
            self.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self.setPixmap(self._display_pixmap)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not self._full_pixmap.isNull():
            self._update_display()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and not self._full_pixmap.isNull():
            self._origin = event.position().toPoint()
            self._selecting = True
            self._rubber.setGeometry(QRect(self._origin, QSize()))
            self._rubber.show()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._selecting:
            self._rubber.setGeometry(
                QRect(self._origin, event.position().toPoint()).normalized()
            )
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self._selecting:
            self._selecting = False
            self._selection_rect = QRect(
                self._origin, event.position().toPoint()
            ).normalized()
            if self._selection_rect.width() < 3 or self._selection_rect.height() < 3:
                self.clear_selection()
            else:
                self._rubber.setGeometry(self._selection_rect)
        super().mouseReleaseEvent(event)


# ======================================================================
# Photo Viewer (single photo with navigation)
# ======================================================================

class PhotoViewer(QMainWindow):
    """
    Shows one full photo at a time with Previous / Next navigation
    through all photos of the selected person.
    """

    def __init__(self, photo_paths: List[str], start_index: int = 0,
                 show_file_names: bool = True,
                 cluster_id: Optional[int] = None,
                 person_name: str = "",
                 db: Optional[Database] = None,
                 main_window=None,
                 parent=None):
        super().__init__(parent)
        self.photo_paths = photo_paths
        self.index = max(0, min(start_index, len(photo_paths) - 1)) if photo_paths else 0
        self.show_file_names = show_file_names
        self.cluster_id = cluster_id
        self.person_name = person_name or ""
        self.db = db
        self.main_window = main_window

        self.setWindowTitle("Photo Viewer")
        self.resize(1100, 800)

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(8, 8, 8, 8)

        # Image display (supports drag-selection)
        self.image_label = SelectableImageLabel()
        self.image_label.setContextMenuPolicy(Qt.CustomContextMenu)
        self.image_label.customContextMenuRequested.connect(self._image_context_menu)
        layout.addWidget(self.image_label, stretch=1)

        # Filename label (controlled by checkbox)
        self.filename_label = QLabel()
        self.filename_label.setAlignment(Qt.AlignCenter)
        self.filename_label.setStyleSheet("color: #ccc; padding: 4px;")
        layout.addWidget(self.filename_label)

        # Navigation + controls
        btn_row = QHBoxLayout()
        btn_row.setSpacing(12)

        self.btn_prev = QPushButton("◀  Previous")
        self.btn_prev.setFixedWidth(140)
        self.btn_prev.clicked.connect(self.show_previous)
        btn_row.addWidget(self.btn_prev)

        self.position_label = QLabel()
        self.position_label.setAlignment(Qt.AlignCenter)
        btn_row.addWidget(self.position_label, stretch=1)

        self.btn_next = QPushButton("Next  ▶")
        self.btn_next.setFixedWidth(140)
        self.btn_next.clicked.connect(self.show_next)
        btn_row.addWidget(self.btn_next)

        layout.addLayout(btn_row)

        # Checkbox + Tag + Exit
        bottom = QHBoxLayout()
        self.chk_names = QCheckBox("Show file names")
        self.chk_names.setChecked(self.show_file_names)
        self.chk_names.toggled.connect(self._on_names_toggled)
        bottom.addWidget(self.chk_names)

        bottom.addStretch()

        if self.cluster_id is not None and self.db is not None:
            btn_tag = QPushButton("Tag person…")
            btn_tag.setToolTip(
                "Name this person. If the name already exists, "
                "this group is merged with the existing one."
            )
            btn_tag.clicked.connect(self._tag_person)
            bottom.addWidget(btn_tag)

        btn_exit = QPushButton("Exit")
        btn_exit.setFixedWidth(100)
        btn_exit.clicked.connect(self.close)
        bottom.addWidget(btn_exit)

        layout.addLayout(bottom)

        # Keyboard shortcuts
        self.btn_prev.setShortcut(QKeySequence(Qt.Key_Left))
        self.btn_next.setShortcut(QKeySequence(Qt.Key_Right))

        self._load_current()

    def _on_names_toggled(self, checked: bool):
        self.show_file_names = checked
        self._update_filename()

    def _update_filename(self):
        if not self.photo_paths:
            self.filename_label.setText("")
            return
        path = self.photo_paths[self.index]
        if self.show_file_names:
            self.filename_label.setText(Path(path).name)
            self.filename_label.setToolTip(path)
        else:
            self.filename_label.setText("")
            self.filename_label.setToolTip("")

    def _load_current(self):
        if not self.photo_paths:
            self.image_label.clear()
            self.image_label.setText("No photos")
            self.position_label.setText("")
            self.filename_label.setText("")
            self.btn_prev.setEnabled(False)
            self.btn_next.setEnabled(False)
            return

        path = self.photo_paths[self.index]
        # Always load with EXIF orientation so the picture is upright
        pix = load_pixmap_upright(path)
        if pix.isNull():
            self.image_label.clear()
            self.image_label.setText(f"Could not load:\n{path}")
        else:
            self.image_label.set_full_pixmap(pix)

        self.position_label.setText(f"{self.index + 1} / {len(self.photo_paths)}")
        self._update_filename()
        self.btn_prev.setEnabled(self.index > 0)
        self.btn_next.setEnabled(self.index < len(self.photo_paths) - 1)
        self.setWindowTitle(f"Photo Viewer – {Path(path).name}")

    def _image_context_menu(self, pos):
        menu = QMenu(self)
        act_copy_sel = menu.addAction("Copy selection to clipboard")
        act_copy_sel.setEnabled(self.image_label.has_selection())
        act_copy_full = menu.addAction("Copy full image to clipboard")
        act_save = menu.addAction("Save image as…")
        act_clear = menu.addAction("Clear selection")
        act_clear.setEnabled(self.image_label.has_selection())

        action = menu.exec(self.image_label.mapToGlobal(pos))
        if action == act_copy_sel:
            self._copy_selection_to_clipboard()
        elif action == act_copy_full:
            self._copy_full_to_clipboard()
        elif action == act_save:
            self._save_image_as()
        elif action == act_clear:
            self.image_label.clear_selection()

    def _copy_selection_to_clipboard(self):
        pix = self.image_label.selected_pixmap()
        if pix.isNull():
            QMessageBox.information(
                self, "No selection",
                "Drag on the image to mark a rectangular selection first."
            )
            return
        QApplication.clipboard().setPixmap(pix)
        self.statusBar().showMessage("Selection copied to clipboard")

    def _copy_full_to_clipboard(self):
        pix = self.image_label.full_pixmap()
        if pix.isNull():
            QMessageBox.warning(self, "Copy failed", "No image loaded.")
            return
        QApplication.clipboard().setPixmap(pix)
        self.statusBar().showMessage("Full image copied to clipboard")

    def _save_image_as(self):
        """Save the current full image (or the selection if one exists)."""
        if self.image_label.has_selection():
            pix = self.image_label.selected_pixmap()
            default_name = "selection.png"
        else:
            pix = self.image_label.full_pixmap()
            if not self.photo_paths:
                return
            default_name = Path(self.photo_paths[self.index]).name

        if pix.isNull():
            QMessageBox.warning(self, "Save failed", "No image to save.")
            return

        path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Save image",
            default_name,
            "JPEG (*.jpg *.jpeg);;PNG (*.png);;All files (*)",
        )
        if not path:
            return

        # Ensure a sensible extension
        lower = path.lower()
        if not (lower.endswith(".jpg") or lower.endswith(".jpeg")
                or lower.endswith(".png") or lower.endswith(".bmp")
                or lower.endswith(".webp")):
            if "PNG" in selected_filter:
                path += ".png"
            else:
                path += ".jpg"

        if not pix.save(path):
            QMessageBox.warning(self, "Save failed", f"Could not save to:\n{path}")
        else:
            self.statusBar().showMessage(f"Saved: {path}")

    def _tag_person(self):
        if self.cluster_id is None or self.db is None:
            return
        result = tag_cluster_dialog(
            self, self.db, self.cluster_id, self.person_name
        )
        if result is None:
            return
        new_name, merged_into_id = result
        self.person_name = new_name
        if merged_into_id is not None:
            self.cluster_id = merged_into_id
        if self.main_window is not None:
            self.main_window._rebuild_search_cache()
            self.main_window._refresh_people()
            self.main_window._update_stats()
            self.main_window.status.showMessage(
                f'Tagged as "{new_name}"'
                + (" (merged)" if merged_into_id is not None else "")
            )
        self.setWindowTitle(new_name or "Photo Viewer")

    def show_previous(self):
        if self.index > 0:
            self.index -= 1
            self._load_current()

    def show_next(self):
        if self.index < len(self.photo_paths) - 1:
            self.index += 1
            self._load_current()


# ======================================================================
# Photos window (grid of full photos belonging to one person)
# ======================================================================

def tag_cluster_dialog(
    parent,
    db: Database,
    cluster_id: int,
    current_name: str = "",
) -> Optional[Tuple[str, Optional[int]]]:
    """
    Prompt the user for a person name and apply it to the cluster.
    If the name already exists on another cluster, offer to merge.

    Returns:
        (final_name, merged_into_id) on success
        merged_into_id is set when this cluster was merged into an existing one
        None if the user cancelled
    """
    name, ok = QInputDialog.getText(
        parent,
        "Tag Person",
        "Enter name for this person:\n\n"
        "(If the name already exists, this group will be merged into it)",
        text=current_name or "",
    )
    if not ok or not name.strip():
        return None

    name = name.strip()
    existing = db.get_cluster_by_name(name)

    if existing and existing["id"] != cluster_id:
        reply = QMessageBox.question(
            parent,
            "Name already exists",
            f'A person named "{name}" already exists.\n\n'
            f'Do you want to merge this group into the existing "{name}"?\n'
            f"All photos will be combined under that person.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes,
        )
        if reply != QMessageBox.Yes:
            return None
        db.merge_clusters(
            source_cluster_id=cluster_id,
            target_cluster_id=existing["id"],
        )
        return name, existing["id"]

    db.update_cluster_name(cluster_id, name)
    return name, None


class PhotosWindow(QMainWindow):
    """
    Shows the full photos (not face crops) that contain the selected person.
    Double-click a photo to open it in the PhotoViewer with navigation.
    """

    def __init__(self, cluster_id: int, name: str, db: Database,
                 data_dir: Path, show_file_names: bool = True,
                 main_window=None, parent=None):
        super().__init__(parent)
        self.cluster_id = cluster_id
        self.person_name = name or ""
        self.db = db
        self.data_dir = data_dir
        self.show_file_names = show_file_names
        self.main_window = main_window
        self.photo_paths: List[str] = []   # ordered unique paths

        self.setWindowTitle(self.person_name or f"Unknown #{cluster_id}")
        self.resize(1000, 700)

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(6, 6, 6, 6)

        # Top bar: checkbox + Save selected + Tag + Exit
        top = QHBoxLayout()
        self.chk_names = QCheckBox("Show file names")
        self.chk_names.setChecked(self.show_file_names)
        self.chk_names.toggled.connect(self._on_names_toggled)
        top.addWidget(self.chk_names)

        tip = QLabel("  (Ctrl/Shift-click to select several)")
        tip.setStyleSheet("color: #888;")
        top.addWidget(tip)
        top.addStretch()

        btn_save_sel = QPushButton("Save selected to folder…")
        btn_save_sel.setToolTip(
            "Save the selected photos into a folder you choose"
        )
        btn_save_sel.clicked.connect(self._save_selected_to_folder)
        top.addWidget(btn_save_sel)

        btn_tag = QPushButton("Tag person…")
        btn_tag.setToolTip(
            "Name this person. If the name already exists, "
            "this group is merged with the existing one."
        )
        btn_tag.clicked.connect(self._tag_person)
        top.addWidget(btn_tag)

        btn_exit = QPushButton("Exit")
        btn_exit.setFixedWidth(90)
        btn_exit.clicked.connect(self.close)
        top.addWidget(btn_exit)
        layout.addLayout(top)

        # Photo grid – multi-select enabled
        self.list = QListWidget()
        self.list.setViewMode(QListWidget.IconMode)
        self.list.setIconSize(QSize(160, 160))
        self.list.setResizeMode(QListWidget.Adjust)
        self.list.setMovement(QListWidget.Static)
        self.list.setSpacing(12)
        self.list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.list.itemDoubleClicked.connect(self.open_photo)
        self.list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self._context_menu)
        layout.addWidget(self.list)

        self.statusBar().showMessage("Loading photos…")

        self._populate()

    def _on_names_toggled(self, checked: bool):
        self.show_file_names = checked
        # Update text of every existing item without reloading images
        for i in range(self.list.count()):
            item = self.list.item(i)
            path = item.data(Qt.UserRole)
            if self.show_file_names:
                item.setText(Path(path).name)
            else:
                item.setText("")

    def _populate(self):
        self.list.clear()
        self.photo_paths = []
        seen = set()
        added = 0

        for face in self.db.get_faces_for_cluster(self.cluster_id):
            path = face["photo_path"]
            if path in seen:
                continue
            seen.add(path)
            self.photo_paths.append(path)

            # Create thumbnail of the FULL photo, always upright (EXIF)
            item = QListWidgetItem()
            item.setData(Qt.UserRole, path)
            item.setToolTip(path)

            if self.show_file_names:
                item.setText(Path(path).name)
            else:
                item.setText("")

            pix = load_pixmap_upright(path, max_side=320)
            if not pix.isNull():
                scaled = pix.scaled(
                    160, 160,
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation
                )
                item.setIcon(QIcon(scaled))
            else:
                # Fallback: try the face thumb if the full image cannot be loaded
                thumb = self.data_dir / face["face_thumb_path"]
                if thumb.exists():
                    item.setIcon(QIcon(str(thumb)))

            self.list.addItem(item)
            added += 1
            if added % 15 == 0:
                QApplication.processEvents()

        self.statusBar().showMessage(f"{len(self.photo_paths)} photos")

    def open_photo(self, item: QListWidgetItem):
        path = item.data(Qt.UserRole)
        try:
            idx = self.photo_paths.index(path)
        except ValueError:
            idx = 0
        viewer = PhotoViewer(
            self.photo_paths,
            start_index=idx,
            show_file_names=self.show_file_names,
            cluster_id=self.cluster_id,
            person_name=self.person_name,
            db=self.db,
            main_window=self.main_window,
            parent=self
        )
        viewer.show()

    def _tag_person(self):
        result = tag_cluster_dialog(
            self, self.db, self.cluster_id, self.person_name
        )
        if result is None:
            return
        new_name, merged_into_id = result
        self.person_name = new_name
        if merged_into_id is not None:
            self.cluster_id = merged_into_id
            # After merge, reload photos from the target cluster
            self._populate()
        self.setWindowTitle(new_name or f"Unknown #{self.cluster_id}")
        if self.main_window is not None:
            self.main_window._rebuild_search_cache()
            self.main_window._refresh_people()
            self.main_window._update_stats()
            self.main_window.status.showMessage(
                f'Tagged as "{new_name}"'
                + (" (merged)" if merged_into_id is not None else "")
            )

    def _context_menu(self, pos):
        item = self.list.itemAt(pos)
        menu = QMenu(self)
        act_tag = menu.addAction("Tag person…")
        act_open = menu.addAction("Open photo")
        act_copy = menu.addAction("Copy face to clipboard")
        act_save = menu.addAction("Save selected to folder…")
        action = menu.exec(self.list.mapToGlobal(pos))
        if action == act_tag:
            self._tag_person()
        elif action == act_open:
            if item:
                self.open_photo(item)
        elif action == act_copy:
            if item:
                self._copy_face_to_clipboard(item)
        elif action == act_save:
            self._save_selected_to_folder()

    def _save_selected_to_folder(self):
        """Copy selected photos into a user-chosen folder."""
        selected = self.list.selectedItems()
        if not selected:
            QMessageBox.information(
                self, "Nothing selected",
                "Select one or more photos first.\n"
                "(Ctrl-click or Shift-click to select several.)"
            )
            return

        folder = QFileDialog.getExistingDirectory(
            self, "Choose folder to save selected photos"
        )
        if not folder:
            return

        dest_dir = Path(folder)
        saved = 0
        skipped = 0
        for item in selected:
            src = Path(item.data(Qt.UserRole))
            if not src.exists():
                skipped += 1
                continue
            dest = dest_dir / src.name
            # Avoid overwriting: add a suffix if needed
            if dest.exists():
                stem, suffix = src.stem, src.suffix
                n = 1
                while dest.exists():
                    dest = dest_dir / f"{stem}_{n}{suffix}"
                    n += 1
            try:
                # Copy file bytes (preserves original file)
                dest.write_bytes(src.read_bytes())
                saved += 1
            except OSError:
                skipped += 1

        msg = f"Saved {saved} photo(s) to:\n{dest_dir}"
        if skipped:
            msg += f"\n({skipped} skipped)"
        self.statusBar().showMessage(f"Saved {saved} photo(s)")
        QMessageBox.information(self, "Save complete", msg)

    def _copy_face_to_clipboard(self, item: QListWidgetItem):
        """Copy the face crop for this photo (or the photo itself) to the clipboard."""
        path = item.data(Qt.UserRole)
        if not path:
            return

        # Prefer the stored face thumbnail for this photo in the current cluster
        face_thumb = None
        for face in self.db.get_faces_for_cluster(self.cluster_id):
            if face["photo_path"] == path and face["face_thumb_path"]:
                candidate = self.data_dir / face["face_thumb_path"]
                if candidate.exists():
                    face_thumb = candidate
                    break

        if face_thumb is not None:
            pix = QPixmap(str(face_thumb))
        else:
            # Fallback: upright full photo
            pix = load_pixmap_upright(path, max_side=800)

        if pix.isNull():
            QMessageBox.warning(self, "Copy failed", "Could not load the face image.")
            return

        QApplication.clipboard().setPixmap(pix)
        self.statusBar().showMessage("Face copied to clipboard")


# ======================================================================
# Main window
# ======================================================================
class WorkerSignals(QObject):
    progress = Signal(str, int, int)      # message, current, total
    finished = Signal()
    cluster_done = Signal(int)
    failed = Signal(str)


class ScanWorker(threading.Thread):
    def __init__(self, folder: Path, db: Database, models_dir: Path,
                 data_dir: Path, signals: WorkerSignals):
        super().__init__(daemon=True)
        self.folder = folder
        self.db = db
        self.models_dir = models_dir
        self.data_dir = data_dir
        self.signals = signals
        self._stop_requested = False

    def stop(self):
        self._stop_requested = True

    def run(self):
        try:
            self._scan()
        except Exception as e:
            self.signals.failed.emit(str(e))
        finally:
            self.db.close()
            self.signals.finished.emit()

    def _scan(self):
        thumbs_dir = self.data_dir / "thumbs"
        thumbs_dir.mkdir(parents=True, exist_ok=True)

        # Safety backup if faces already exist
        stats = self.db.get_stats()
        if stats.get("faces", 0) > 0:
            self.signals.progress.emit("Creating safety backup…", 0, 0)
            self.db.backup_database("before-scan")

        # 1. Discover new / changed files
        self.signals.progress.emit("Scanning folder for photos…", 0, 0)
        for p in self.folder.rglob("*"):
            if self._stop_requested:
                self.signals.progress.emit("Scan stopped by user", 0, 0)
                return
            if not (p.is_file() and is_image_file(p)):
                continue
            path = str(p.resolve())
            try:
                stat = p.stat()
                row = self.db.get_photo_by_path(path)
                if row is not None and row["mtime"] == stat.st_mtime:
                    continue  # unchanged
                h = file_hash(p)
            except OSError:
                continue

            existing_by_hash = self.db.get_photo_by_hash(h)
            if existing_by_hash is not None and existing_by_hash["path"] != path:
                continue

            w, hgt = get_image_size(p)
            photo_id = self.db.upsert_photo(path, h, stat.st_mtime, stat.st_size, w, hgt)
            if row is not None and row["file_hash"] != h:
                conn = self.db._get_conn()
                conn.execute("UPDATE photos SET processed = 0 WHERE id = ?", (photo_id,))
                conn.commit()

        # 2. Process photos in parallel
        unprocessed = self.db.get_unprocessed_photos(limit=100000)
        total = len(unprocessed)
        if total:
            self.signals.progress.emit(
                "Loading face model (first time may download ~275 MB)…", 0, 0)
            _init_face_app(str(self.models_dir))

            pool = ProcessPoolExecutor(
                max_workers=min(MAX_WORKERS, total),
                initializer=_init_worker,
                initargs=(str(self.models_dir),),
            )
            try:
                futures = {
                    pool.submit(process_single_photo, row["path"], row["id"],
                                str(thumbs_dir)): row["id"]
                    for row in unprocessed
                }
                for done, future in enumerate(as_completed(futures), 1):
                    # Always save a finished result, even if stop was requested
                    photo_id = futures[future]
                    try:
                        _, faces = future.result()
                    except BrokenProcessPool:
                        raise RuntimeError(
                            "A worker process stopped. Try a lower MAX_WORKERS.")
                    except Exception as e:
                        self.db.mark_photo_processed(photo_id, error=str(e))
                    else:
                        self.db.save_photo_faces(photo_id, faces)
                    self.signals.progress.emit(
                        f"Processing faces… ({done}/{total})", done, total)
                    if self._stop_requested:
                        self.signals.progress.emit(
                            f"Stopping… saved {done}/{total} photos", done, total)
                        break
            finally:
                pool.shutdown(wait=False, cancel_futures=True)

        if self._stop_requested:
            self.signals.progress.emit("Scan stopped – progress saved", 0, 0)
            return

        # 3. Re-cluster only if not stopped
        self.signals.progress.emit("Clustering similar faces…", 0, 0)
        self.db.backup_database("before-cluster")
        n_clusters = cluster_faces(self.db)
        self.db.cleanup_clusters()
        self.signals.cluster_done.emit(n_clusters)


class MainWindow(QMainWindow):
    # Emitted from a background thread with the remote manifest dict, or None
    _update_check_done = Signal(object)

    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"Face Manager  v{APP_VERSION}")
        self.resize(1280, 860)

        self.base_dir = APP_DIR
        self.data_dir = self.base_dir / "data"
        self.models_dir = self.base_dir / "models"
        self.data_dir.mkdir(exist_ok=True)

        self.db = Database(self.data_dir / "faces.db")
        self.current_folder: Optional[Path] = None
        self.worker: Optional[ScanWorker] = None
        self.signals = WorkerSignals()
        self.signals.progress.connect(self.on_progress)
        self.signals.finished.connect(self.on_scan_finished)
        self.signals.cluster_done.connect(self.on_cluster_done)
        self.signals.failed.connect(
            lambda msg: QMessageBox.warning(self, "Scan problem", msg))
        self._update_check_done.connect(self._on_update_check_done)

        # Shared preference for showing file names
        self.show_file_names = True

        # Fast face-search cache: one normalised centroid per person
        self._search_cids: Optional[np.ndarray] = None   # shape (N,)
        self._search_embs: Optional[np.ndarray] = None   # shape (N, 512)
        self._face_app = None
        self._face_app_lock = threading.Lock()
        self._busy_dialog: Optional[QProgressDialog] = None
        self._ui_pump: Optional[QTimer] = None
        self._update_manual = False  # True when user chose Help → Check for Updates

        self._build_ui()
        self._refresh_people()
        self._update_stats()
        self._rebuild_search_cache()

        # Load the face model in the background so the first search is instant
        QTimer.singleShot(1000, self._preload_face_app)

        # Quiet automatic update check a moment after startup
        if UPDATE_CHECK_ENABLED:
            QTimer.singleShot(2500, self._start_update_check)

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        # Menu bar
        menubar = self.menuBar()
        help_menu = menubar.addMenu("&Help")
        act_check_updates = QAction("Check for &Updates…", self)
        act_check_updates.triggered.connect(self._manual_update_check)
        help_menu.addAction(act_check_updates)
        help_menu.addSeparator()
        act_about = QAction("&About Face Manager", self)
        act_about.triggered.connect(self._show_about)
        help_menu.addAction(act_about)

        # Toolbar
        toolbar = QToolBar("Main")
        self.addToolBar(toolbar)

        act_folder = QAction("Select Photo Folder", self)
        act_folder.triggered.connect(self.select_folder)
        toolbar.addAction(act_folder)

        act_rescan = QAction("Scan / Process New Photos", self)
        act_rescan.triggered.connect(self.start_scan)
        toolbar.addAction(act_rescan)

        act_cluster = QAction("Re-cluster Faces", self)
        act_cluster.triggered.connect(self.force_recluster)
        toolbar.addAction(act_cluster)

        toolbar.addSeparator()

        act_tag = QAction("Tag Selected Person(s)", self)
        act_tag.setToolTip(
            "Name the selected person(s). Select several with Ctrl/Shift-click "
            "to give them all the same tag (they will be merged)."
        )
        act_tag.triggered.connect(self.tag_selected)
        toolbar.addAction(act_tag)

        act_select_all = QAction("Select All", self)
        act_select_all.setShortcut(QKeySequence.SelectAll)  # Ctrl+A
        act_select_all.setToolTip("Select all people in the list (Ctrl+A)")
        act_select_all.triggered.connect(self._select_all_people)
        toolbar.addAction(act_select_all)

        toolbar.addSeparator()

        # Once-off cleanups
        act_remove_singletons = QAction("Remove Single-Face People", self)
        act_remove_singletons.setToolTip(
            "Delete every person/cluster that contains only one face. "
            "Useful as a once-off clean-up of noise detections."
        )
        act_remove_singletons.triggered.connect(self.remove_singletons)
        toolbar.addAction(act_remove_singletons)

        act_remove_dupe_photos = QAction("Remove Duplicate Photos", self)
        act_remove_dupe_photos.setToolTip(
            "If the same picture exists under multiple paths (same content hash), "
            "keep only one copy and delete the rest."
        )
        act_remove_dupe_photos.triggered.connect(self.remove_duplicate_photos)
        toolbar.addAction(act_remove_dupe_photos)

        toolbar.addSeparator()

        # Show file names checkbox
        self.chk_show_names = QCheckBox("Show file names")
        self.chk_show_names.setChecked(True)
        self.chk_show_names.toggled.connect(self._on_show_names_toggled)
        toolbar.addWidget(self.chk_show_names)

        toolbar.addSeparator()

        # Exit button
        act_exit = QAction("Exit", self)
        act_exit.triggered.connect(self._exit_app)
        toolbar.addAction(act_exit)

        # ----- Search bar -----
        search_row = QHBoxLayout()
        search_row.setSpacing(8)

        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Search by name (or part of a name)…")
        self.search_edit.returnPressed.connect(self._do_name_search)
        search_row.addWidget(self.search_edit, stretch=1)

        btn_search = QPushButton("Search")
        btn_search.clicked.connect(self._do_name_search)
        search_row.addWidget(btn_search)

        btn_clear = QPushButton("Clear")
        btn_clear.clicked.connect(self._clear_search)
        search_row.addWidget(btn_clear)

        btn_photo = QPushButton("Search by Photo…")
        btn_photo.setToolTip("Upload a picture and find matching people")
        btn_photo.clicked.connect(self._search_by_photo)
        search_row.addWidget(btn_photo)

        btn_clipboard = QPushButton("Search by Clipboard…")
        btn_clipboard.setToolTip(
            "Use the image currently on the clipboard (e.g. after Copy or a screenshot)"
        )
        btn_clipboard.clicked.connect(self._search_by_clipboard)
        search_row.addWidget(btn_clipboard)

        btn_camera = QPushButton("Search by Camera…")
        btn_camera.setToolTip("Take a photo with the webcam and find matching people")
        btn_camera.clicked.connect(self._search_by_camera)
        search_row.addWidget(btn_camera)

        layout.addLayout(search_row)

        # People grid
        self.people_list = QListWidget()
        self.people_list.setViewMode(QListWidget.IconMode)
        self.people_list.setIconSize(QSize(140, 140))
        self.people_list.setResizeMode(QListWidget.Adjust)
        # Ctrl/Shift-click to select several people and tag them together
        self.people_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.people_list.setSpacing(16)
        self.people_list.setMovement(QListWidget.Static)
        self.people_list.itemDoubleClicked.connect(self.open_person_photos)
        self.people_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.people_list.customContextMenuRequested.connect(self._context_menu)

        layout.addWidget(self.people_list)

        # Progress + status
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        layout.addWidget(self.progress)

        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.status.showMessage("Select a photo folder to begin")

    def _on_show_names_toggled(self, checked: bool):
        self.show_file_names = checked
        # The main people list shows person names, not file names,
        # so nothing to update here. Child windows read the flag when opened
        # and also have their own checkbox.

    def _exit_app(self):
        """Cleanly stop any running worker and quit."""
        if self.worker and self.worker.is_alive():
            self.worker.stop()
            self.worker.join(timeout=3)
        self.db.close()
        QApplication.instance().quit()

    def select_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select root photo folder")
        if folder:
            self.current_folder = Path(folder)
            self.status.showMessage(f"Folder: {self.current_folder}")
            self.start_scan()

    def start_scan(self):
        if self.current_folder is None:
            QMessageBox.information(self, "No folder", "Please select a photo folder first.")
            return
        if self.worker and self.worker.is_alive():
            QMessageBox.information(self, "Busy", "A scan is already running.")
            return

        self.progress.setVisible(True)
        self.progress.setRange(0, 0)  # indeterminate spinner until we know total
        self.status.showMessage("Starting scan…")
        self._begin_busy_ui("Processing photos…\nPlease wait – the window stays responsive.")

        self.worker = ScanWorker(
            self.current_folder, self.db, self.models_dir,
            self.data_dir, self.signals
        )
        self.worker.start()

    def on_progress(self, message: str, current: int, total: int):
        self.status.showMessage(message)
        if total > 0:
            self.progress.setRange(0, total)
            self.progress.setValue(current)
        else:
            self.progress.setRange(0, 0)
        # Keep the busy dialog text in sync
        if hasattr(self, "_busy_dialog") and self._busy_dialog is not None:
            self._busy_dialog.setLabelText(message)
        QApplication.processEvents()

    def on_scan_finished(self):
        self.progress.setVisible(False)
        self._end_busy_ui()

        busy = self._show_busy("Updating people list and search index…")
        try:
            self._rebuild_search_cache()
            self._refresh_people()
            self._update_stats()
        finally:
            busy.close()
            self._clear_wait_cursor()
        self.status.showMessage("Scan finished")

    def on_cluster_done(self, n: int):
        self.status.showMessage(f"Clustering finished – {n} people/groups")

    def force_recluster(self):
        if self.worker and self.worker.is_alive():
            return
        busy = self._show_busy("Re-clustering faces…\nThis may take a minute.")
        try:
            self.status.showMessage("Re-clustering (this may take a minute)…")
            QApplication.processEvents()
            self.db.backup_database("before-recluster")
            n = cluster_faces(self.db)
            deleted, merged = self.db.cleanup_clusters()
            self._rebuild_search_cache()
            self._refresh_people()
            self._update_stats()
            msg = f"Re-cluster finished – {n} new groups"
            if deleted or merged:
                msg += f" | cleaned {deleted} empty, merged {merged} duplicate names"
            self.status.showMessage(msg)
        finally:
            busy.close()
            self._clear_wait_cursor()

    def remove_singletons(self):
        """Once-off (and reusable) removal of people that appear only once."""
        if self.worker and self.worker.is_alive():
            QMessageBox.information(self, "Busy", "Wait for the current scan to finish.")
            return

        reply = QMessageBox.question(
            self,
            "Remove single-face people",
            "This will permanently delete every person/cluster that contains "
            "only ONE face (and the face itself).\n\n"
            "This is useful to clear noise detections.\n\n"
            "Continue?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        if reply != QMessageBox.Yes:
            return

        busy = self._show_busy("Removing single-face people…")
        try:
            removed = self.db.remove_singleton_clusters()
            self._rebuild_search_cache()
            self._refresh_people()
            self._update_stats()
            self.status.showMessage(f"Removed {removed} single-face people")
        finally:
            busy.close()
            self._clear_wait_cursor()

    def remove_duplicate_photos(self):
        """Once-off cleanup of photos that have identical content (same hash)."""
        if self.worker and self.worker.is_alive():
            QMessageBox.information(self, "Busy", "Wait for the current scan to finish.")
            return

        reply = QMessageBox.question(
            self,
            "Remove duplicate photos",
            "If the same picture exists under several different paths "
            "(identical content hash), only the first one will be kept "
            "and the other copies will be deleted from the database.\n\n"
            "Continue?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        if reply != QMessageBox.Yes:
            return

        busy = self._show_busy("Removing duplicate photos…")
        try:
            removed = self.db.remove_duplicate_photos_by_hash()
            self.db.cleanup_clusters()
            self._rebuild_search_cache()
            self._refresh_people()
            self._update_stats()
            self.status.showMessage(f"Removed {removed} duplicate photo entries")
        finally:
            busy.close()
            self._clear_wait_cursor()

    def _refresh_people(self, name_filter: str = ""):
        """
        Rebuild the people grid.
        If name_filter is non-empty, only show people whose name contains it
        (case-insensitive).
        """
        self.people_list.clear()
        clusters = self.db.get_all_clusters()
        name_filter = (name_filter or "").strip().lower()
        added = 0

        for c in clusters:
            # Use unique photo count so the number matches what the user sees
            count = c["photo_count"] if c["photo_count"] is not None else 0
            if count == 0:
                continue  # never show empty groups

            name = c["name"] if c["name"] else f"Unknown #{c['id']}"

            # Text / partial-name filter
            if name_filter and name_filter not in name.lower():
                continue

            item = QListWidgetItem(f"{name}\n({count} photos)")
            item.setData(Qt.UserRole, c["id"])
            item.setData(Qt.UserRole + 1, c["name"] or "")
            item.setTextAlignment(Qt.AlignHCenter | Qt.AlignBottom)

            # Load representative thumbnail
            if c["rep_thumb"]:
                thumb_path = self.data_dir / c["rep_thumb"]
                if thumb_path.exists():
                    pix = QPixmap(str(thumb_path))
                    if not pix.isNull():
                        item.setIcon(QIcon(pix))

            self.people_list.addItem(item)
            added += 1
            # Keep UI responsive when building a large grid
            if added % 25 == 0:
                QApplication.processEvents()

    def _update_stats(self):
        s = self.db.get_stats()
        self.status.showMessage(
            f"Photos: {s['photos']} (processed {s['processed']})  |  "
            f"Faces: {s['faces']}  |  People: {s['clusters']} (named {s['named_people']})"
        )

    def open_person_photos(self, item: QListWidgetItem):
        cluster_id = item.data(Qt.UserRole)
        name = item.data(Qt.UserRole + 1)
        win = PhotosWindow(
            cluster_id, name, self.db, self.data_dir,
            show_file_names=self.show_file_names,
            main_window=self,
            parent=self
        )
        win.show()

    def _select_all_people(self):
        """Select every person currently shown in the people grid."""
        self.people_list.selectAll()
        n = len(self.people_list.selectedItems())
        self.status.showMessage(f"Selected {n} people")

    def tag_selected(self):
        """
        Tag one or more selected people with the same name.
        Multiple selection (Ctrl/Shift-click) merges them under that name.
        """
        items = self.people_list.selectedItems()
        if not items:
            QMessageBox.information(
                self, "Nothing selected",
                "Select one or more people first.\n"
                "(Ctrl-click or Shift-click to select several.)"
            )
            return

        current_name = ""
        for it in items:
            n = it.data(Qt.UserRole + 1) or ""
            if n:
                current_name = n
                break

        if len(items) == 1:
            cluster_id = items[0].data(Qt.UserRole)
            result = tag_cluster_dialog(self, self.db, cluster_id, current_name)
            if result is None:
                return
            name, merged_into_id = result
            self.status.showMessage(
                f'Tagged as "{name}"'
                + (" (merged)" if merged_into_id is not None else "")
            )
        else:
            name, ok = QInputDialog.getText(
                self,
                "Tag selected people",
                f"Enter one name for the {len(items)} selected people:\n\n"
                "(They will all be merged under this name)",
                text=current_name,
            )
            if not ok or not name.strip():
                return
            name = name.strip()

            selected_ids = [it.data(Qt.UserRole) for it in items]
            existing = self.db.get_cluster_by_name(name)

            if existing and existing["id"] not in selected_ids:
                reply = QMessageBox.question(
                    self,
                    "Name already exists",
                    f'A person named "{name}" already exists.\n\n'
                    f"Merge all {len(selected_ids)} selected groups into "
                    f'the existing "{name}"?',
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.Yes,
                )
                if reply != QMessageBox.Yes:
                    return
                target_id = existing["id"]
            else:
                target_id = selected_ids[0]
                if existing and existing["id"] in selected_ids:
                    target_id = existing["id"]
                self.db.update_cluster_name(target_id, name)

            merged_count = 0
            for cid in selected_ids:
                if cid == target_id:
                    continue
                self.db.merge_clusters(
                    source_cluster_id=cid, target_cluster_id=target_id
                )
                merged_count += 1

            self.status.showMessage(
                f'Tagged {len(selected_ids)} people as "{name}"'
                + (f" ({merged_count} groups merged)" if merged_count else "")
            )

        self._rebuild_search_cache()
        self._refresh_people()
        self._update_stats()

    def _show_about(self):
        QMessageBox.about(
            self,
            "About Face Manager",
            "<h3>Face Manager</h3>"
            f"<p>Version <b>{APP_VERSION}</b></p>"
            "<p>Created by <b>Henry Bekker</b></p>"
            "<p>A desktop tool for organising personal photo collections by face. "
            "It detects faces in your pictures, groups similar faces into people, "
            "lets you name them, and search by name or by another photo "
            "(file, clipboard, or camera).</p>"
            "<p>Photos stay on your computer — nothing is uploaded.</p>"
        )

    # ------------------------------------------------------------------
    # Auto-update
    # ------------------------------------------------------------------
    def _manual_update_check(self):
        self._update_manual = True
        self.status.showMessage("Checking for updates…")
        self._start_update_check()

    def _start_update_check(self):
        def worker():
            info = fetch_update_manifest()
            self._update_check_done.emit(info)

        threading.Thread(target=worker, daemon=True).start()

    def _on_update_check_done(self, info: object):
        manual = self._update_manual
        self._update_manual = False

        if info is None:
            if manual:
                if not UPDATE_CHECK_ENABLED or "YOUR_USERNAME" in UPDATE_MANIFEST_URL:
                    QMessageBox.information(
                        self,
                        "Updates not configured",
                        "Automatic updates are not set up yet.\n\n"
                        "To enable them, edit face_manager.py and set\n"
                        "UPDATE_MANIFEST_URL to the address of your version.json file.",
                    )
                else:
                    QMessageBox.information(
                        self,
                        "No update information",
                        "Could not reach the update server.\n"
                        "Check your internet connection and try again.",
                    )
            return

        remote_ver = str(info.get("version", "")).strip()
        download_url = str(info.get("download_url", "")).strip()
        notes = str(info.get("notes", "")).strip()

        if not remote_ver or not download_url:
            if manual:
                QMessageBox.warning(
                    self, "Invalid update info",
                    "The update server returned incomplete information."
                )
            return

        if not _version_is_newer(remote_ver, APP_VERSION):
            if manual:
                QMessageBox.information(
                    self,
                    "Up to date",
                    f"You already have the latest version ({APP_VERSION}).",
                )
            return

        # Newer version available — ask the user
        msg = (
            f"A new version of Face Manager is available.\n\n"
            f"Current version:  {APP_VERSION}\n"
            f"New version:      {remote_ver}\n"
        )
        if notes:
            msg += f"\nWhat's new:\n{notes}\n"
        msg += "\nDo you want to download and install the update now?"

        reply = QMessageBox.question(
            self,
            "Update available",
            msg,
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes,
        )
        if reply != QMessageBox.Yes:
            self.status.showMessage(
                f"Update to {remote_ver} skipped — you can install it later from Help"
            )
            return

        if IS_FROZEN:
            # An exe can't overwrite itself: open the download page instead
            page = str(info.get("page_url", "")).strip()
            if page.startswith("https://github.com/"):
                QDesktopServices.openUrl(QUrl(page))
            return

        self._download_and_install_update(download_url, remote_ver)

    def _download_and_install_update(self, url: str, remote_ver: str):
        busy = self._show_busy(f"Downloading Face Manager {remote_ver}…")
        result: Dict[str, Any] = {"ok": False, "path": "", "error": ""}

        def worker():
            data = download_update_file(url)
            if data is None:
                result["error"] = "Download failed or file was invalid."
                return
            ok, msg = install_update_bytes(data)
            result["ok"] = ok
            if ok:
                result["path"] = msg
            else:
                result["error"] = msg

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        while t.is_alive():
            QApplication.processEvents()
            t.join(0.05)
        busy.close()
        self._clear_wait_cursor()

        if not result["ok"]:
            QMessageBox.warning(
                self,
                "Update failed",
                f"Could not install the update:\n{result['error']}",
            )
            return

        QMessageBox.information(
            self,
            "Update installed",
            f"Face Manager has been updated to version {remote_ver}.\n\n"
            f"Saved to:\n{result['path']}\n\n"
            "A backup of the previous file was kept as .bak\n\n"
            "Please close and restart Face Manager to use the new version.",
        )
        self.status.showMessage(
            f"Updated to {remote_ver} — restart the program to use it"
        )

    def _context_menu(self, pos):
        item = self.people_list.itemAt(pos)
        if not item:
            return
        if item not in self.people_list.selectedItems():
            self.people_list.clearSelection()
            item.setSelected(True)

        n = len(self.people_list.selectedItems())
        menu = QMenu(self)
        act_tag = menu.addAction(
            "Tag / Rename…" if n <= 1 else f"Tag {n} selected people…"
        )
        act_select_all = menu.addAction("Select all")
        act_open = menu.addAction("Open photos")
        act_open.setEnabled(n == 1)
        act_copy = menu.addAction("Copy face to clipboard")
        act_copy.setEnabled(n == 1)
        action = menu.exec(self.people_list.mapToGlobal(pos))
        if action == act_tag:
            self.tag_selected()
        elif action == act_select_all:
            self._select_all_people()
        elif action == act_open and item:
            self.open_person_photos(item)
        elif action == act_copy and item:
            self._copy_person_face_to_clipboard(item)

    def _copy_person_face_to_clipboard(self, item: QListWidgetItem):
        """Copy this person's representative face thumbnail to the clipboard."""
        cluster_id = item.data(Qt.UserRole)
        # Prefer the representative face from the DB
        cluster = self.db.get_cluster(cluster_id)
        pix = QPixmap()
        if cluster and cluster["representative_face_id"]:
            conn = self.db._get_conn()
            row = conn.execute(
                "SELECT face_thumb_path FROM faces WHERE id = ?",
                (cluster["representative_face_id"],)
            ).fetchone()
            if row and row["face_thumb_path"]:
                thumb = self.data_dir / row["face_thumb_path"]
                if thumb.exists():
                    pix = QPixmap(str(thumb))

        # Fallback: any face thumb from this cluster
        if pix.isNull():
            faces = self.db.get_faces_for_cluster(cluster_id)
            for face in faces:
                if face["face_thumb_path"]:
                    thumb = self.data_dir / face["face_thumb_path"]
                    if thumb.exists():
                        pix = QPixmap(str(thumb))
                        break

        if pix.isNull():
            QMessageBox.warning(self, "Copy failed", "No face image available for this person.")
            return

        QApplication.clipboard().setPixmap(pix)
        self.status.showMessage("Face copied to clipboard")

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------
    def _do_name_search(self):
        query = self.search_edit.text().strip()
        self._refresh_people(name_filter=query)
        n = self.people_list.count()
        if query:
            self.status.showMessage(f"Name search “{query}”: {n} people found")
        else:
            self._update_stats()

    def _clear_search(self):
        self.search_edit.clear()
        self._refresh_people()
        self._update_stats()

    # ------------------------------------------------------------------
    # Busy UI helpers (spinner + hourglass cursor)
    # ------------------------------------------------------------------
    def _clear_wait_cursor(self):
        """Remove every stacked wait-cursor override so the pointer returns to normal."""
        while QApplication.overrideCursor() is not None:
            QApplication.restoreOverrideCursor()

    def _show_busy(self, message: str) -> QProgressDialog:
        """
        Centered progress dialog with an indeterminate (circling) bar and
        hourglass cursor. Always pair with busy.close() and _clear_wait_cursor().
        """
        self._clear_wait_cursor()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        dlg = QProgressDialog(message, None, 0, 0, self)
        dlg.setWindowTitle("Please wait")
        dlg.setWindowModality(Qt.ApplicationModal)
        dlg.setMinimumDuration(0)
        dlg.setCancelButton(None)
        dlg.setMinimumWidth(400)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        dlg.setRange(0, 0)
        dlg.show()
        QApplication.processEvents()
        return dlg

    def _begin_busy_ui(self, message: str):
        """Long-running background work (scan): spinner + cursor + UI pump timer."""
        self._clear_wait_cursor()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        self._busy_dialog = QProgressDialog(message, None, 0, 0, self)
        self._busy_dialog.setWindowTitle("Please wait")
        self._busy_dialog.setWindowModality(Qt.WindowModal)
        self._busy_dialog.setMinimumDuration(0)
        self._busy_dialog.setCancelButton(None)
        self._busy_dialog.setMinimumWidth(400)
        self._busy_dialog.setAutoClose(False)
        self._busy_dialog.setAutoReset(False)
        self._busy_dialog.setRange(0, 0)
        self._busy_dialog.show()

        if not hasattr(self, "_ui_pump") or self._ui_pump is None:
            self._ui_pump = QTimer(self)
            self._ui_pump.timeout.connect(self._pump_ui)
        self._ui_pump.start(100)
        QApplication.processEvents()

    def _pump_ui(self):
        QApplication.processEvents()

    def _end_busy_ui(self):
        if hasattr(self, "_ui_pump") and self._ui_pump is not None:
            self._ui_pump.stop()
        if hasattr(self, "_busy_dialog") and self._busy_dialog is not None:
            self._busy_dialog.close()
            self._busy_dialog = None
        self._clear_wait_cursor()
        QApplication.processEvents()

    def _rebuild_search_cache(self):
        """Load one normalised centroid per person into memory for instant search."""
        try:
            cids, embs = self.db.get_cluster_centroids()
            self._search_cids = cids
            self._search_embs = embs
        except Exception as e:
            print(f"[Search cache] Failed to build: {e}")
            self._search_cids = np.empty(0, dtype=np.int64)
            self._search_embs = np.empty((0, 512), dtype=np.float32)

    def _load_face_app_blocking(self):
        """
        Load the InsightFace model once (thread-safe). Safe to call from a
        background thread; if another thread is already loading it, this waits
        for that load to finish instead of loading it a second time.
        """
        with self._face_app_lock:
            if self._face_app is None:
                self._face_app = _init_face_app(str(self.models_dir))
            return self._face_app

    def _preload_face_app(self):
        """Load the search model in the background so the first search is instant."""
        def worker():
            try:
                self._load_face_app_blocking()
                print("[Search] Face model preloaded")
            except Exception as e:
                print(f"[Search] Model preload failed: {e}")

        threading.Thread(target=worker, daemon=True).start()

    def _run_in_background(self, func, message: str):
        """
        Run func() in a worker thread while keeping the window alive
        (animated busy dialog, no 'Not responding'). Returns func's result or
        re-raises its exception.
        """
        busy = self._show_busy(message)
        outcome: Dict[str, Any] = {"value": None, "error": None}

        def worker():
            try:
                outcome["value"] = func()
            except Exception as e:  # noqa: BLE001
                outcome["error"] = e

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        try:
            while t.is_alive():
                QApplication.processEvents()
                t.join(0.03)
        finally:
            busy.close()
            self._clear_wait_cursor()
        if outcome["error"] is not None:
            raise outcome["error"]
        return outcome["value"]

    def _search_by_embedding(self, embedding: np.ndarray, threshold: float = 0.40, top_k: int = 30):
        """Fast vectorised search against the in-memory centroid cache."""
        if self._search_embs is None or len(self._search_embs) == 0:
            # Cache empty – try rebuilding once
            self._rebuild_search_cache()
        if self._search_embs is None or len(self._search_embs) == 0:
            QMessageBox.information(
                self, "No data",
                "No people are available to search against yet."
            )
            return

        query = embedding.astype(np.float32)
        query = query / (np.linalg.norm(query) + 1e-8)

        # Single matrix multiply – milliseconds even with thousands of people
        sims = self._search_embs @ query
        order = np.argsort(-sims)  # descending
        matches = []
        for idx in order:
            score = float(sims[idx])
            # Strictly MORE than the threshold (40 %)
            if score <= threshold:
                break
            matches.append((int(self._search_cids[idx]), score))
            if len(matches) >= top_k:
                break

        # Always wipe the previous list first, so nothing that is not a
        # match can stay on screen (the old code left the full list showing
        # when there were no matches).
        self.people_list.clear()

        if not matches:
            self.status.showMessage(
                f"Face search: no one is more than {threshold:.0%} similar "
                f"(press Clear to show everyone again)"
            )
            QMessageBox.information(
                self, "No matches",
                f"No people were more than {threshold:.0%} similar.\n\n"
                "Press Clear to show everyone again."
            )
            return

        scores = dict(matches)
        clusters_by_id = {c["id"]: c for c in self.db.get_all_clusters()}
        shown = 0
        # Highest similarity first (matches is already sorted that way)
        for cid, score in matches:
            c = clusters_by_id.get(cid)
            if c is None:
                continue
            count = c["photo_count"] if c["photo_count"] is not None else 0
            if count == 0:
                continue
            name = c["name"] if c["name"] else f"Unknown #{c['id']}"
            item = QListWidgetItem(f"{name}\n({count} photos)  {score:.0%}")
            item.setData(Qt.UserRole, c["id"])
            item.setData(Qt.UserRole + 1, c["name"] or "")
            item.setTextAlignment(Qt.AlignHCenter | Qt.AlignBottom)
            if c["rep_thumb"]:
                thumb_path = self.data_dir / c["rep_thumb"]
                if thumb_path.exists():
                    pix = QPixmap(str(thumb_path))
                    if not pix.isNull():
                        item.setIcon(QIcon(pix))
            self.people_list.addItem(item)
            shown += 1

        self.status.showMessage(
            f"Face search: {shown} matching people (sorted by similarity)"
        )

    def _detect_best_face(self, img_bgr: np.ndarray) -> Optional[np.ndarray]:
        """Run detection and return the embedding of the best face."""
        def job():
            app = self._load_face_app_blocking()   # instant once preloaded
            small = limit_image_size(img_bgr, 1600)
            faces = app.get(small)
            if not faces:
                return None
            best = max(faces, key=lambda f: float(f.det_score))
            return best.normed_embedding.astype(np.float32)

        message = ("Detecting face…" if self._face_app is not None else
                   "Loading face recognition model…\nThis only happens once.")
        try:
            return self._run_in_background(job, message)
        except Exception as e:
            QMessageBox.warning(
                self, "Face detection error",
                f"Could not run face detection:\n{e}"
            )
            return None

    def _search_by_photo(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select a photo to search with",
            "",
            "Images (*.jpg *.jpeg *.png *.webp *.bmp *.tif *.tiff *.heic *.heif);;All files (*)"
        )
        if not path:
            return

        busy = self._show_busy("Loading image…")
        try:
            img_bgr = load_image_bgr(Path(path))
        finally:
            busy.close()
            self._clear_wait_cursor()

        if img_bgr is None:
            QMessageBox.warning(self, "Load error", "Could not read the selected image.")
            return

        emb = self._detect_best_face(img_bgr)
        if emb is None:
            QMessageBox.information(
                self, "No face found",
                "No face could be detected in the selected photo."
            )
            self.status.showMessage("No face found in uploaded photo")
            return

        self._search_by_embedding(emb)

    def _clipboard_image_to_bgr(self) -> Optional[np.ndarray]:
        """Read an image from the system clipboard and return BGR numpy array."""
        clipboard = QApplication.clipboard()
        if clipboard is None:
            return None

        mime = clipboard.mimeData()

        # A file copied in Explorer (Ctrl+C on a picture file)
        if mime is not None and not mime.hasImage() and mime.hasUrls():
            for url in mime.urls():
                p = Path(url.toLocalFile())
                if p.is_file() and is_image_file(p):
                    img = load_image_bgr(p)
                    return limit_image_size(img) if img is not None else None
            return None

        # Prefer a full QImage if present
        qimg = clipboard.image()
        if qimg is None or qimg.isNull():
            # Some apps put a pixmap on the clipboard instead
            pix = clipboard.pixmap()
            if pix is None or pix.isNull():
                return None
            qimg = pix.toImage()

        if qimg.isNull():
            return None

        # Shrink inside Qt first (fast, native) so we never push a
        # 12-megapixel photo through numpy just to detect one face.
        max_side = 1600
        if max(qimg.width(), qimg.height()) > max_side:
            qimg = qimg.scaled(max_side, max_side, Qt.KeepAspectRatio,
                               Qt.SmoothTransformation)

        # Convert to a consistent RGB888 format for easy numpy conversion
        qimg = qimg.convertToFormat(QImage.Format_RGB888)
        width = qimg.width()
        height = qimg.height()
        bytes_per_line = qimg.bytesPerLine()
        buf = qimg.constBits()

        # Copy into a contiguous array (Qt may pad rows)
        arr = np.frombuffer(buf, dtype=np.uint8, count=bytes_per_line * height)
        arr = arr.reshape((height, bytes_per_line))[:, : width * 3]
        arr = np.ascontiguousarray(arr.reshape((height, width, 3)))

        # RGB → BGR for InsightFace / OpenCV
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

    def _search_by_clipboard(self):
        # No modal dialog around the clipboard read: it is quick now, and a
        # modal dialog can interfere with Windows clipboard rendering.
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            img_bgr = self._clipboard_image_to_bgr()
        finally:
            self._clear_wait_cursor()

        if img_bgr is None:
            QMessageBox.information(
                self,
                "No image on clipboard",
                "The clipboard does not contain an image.\n\n"
                "Copy a picture first (or take a screenshot), then try again."
            )
            self.status.showMessage("No image found on clipboard")
            return

        emb = self._detect_best_face(img_bgr)
        if emb is None:
            QMessageBox.information(
                self, "No face found",
                "No face could be detected in the clipboard image."
            )
            self.status.showMessage("No face found in clipboard image")
            return

        self._search_by_embedding(emb)

    def _search_by_camera(self):
        dlg = CameraCaptureDialog(self)
        if dlg.exec() != QDialog.Accepted:
            return
        frame = dlg.captured_frame
        if frame is None:
            return

        emb = self._detect_best_face(frame)
        if emb is None:
            QMessageBox.information(
                self, "No face found",
                "No face could be detected in the camera photo."
            )
            self.status.showMessage("No face found in camera photo")
            return

        self._search_by_embedding(emb)

    def closeEvent(self, event):
        if self.worker and self.worker.is_alive():
            self.worker.stop()
            self.worker.join()
        self.db.close()
        super().closeEvent(event)


# ======================================================================
# Camera capture dialog
# ======================================================================

class CameraCaptureDialog(QDialog):
    """Simple webcam preview + capture dialog."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Search by Camera")
        self.resize(640, 520)
        self.captured_frame: Optional[np.ndarray] = None
        self._cap = None
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._update_frame)

        layout = QVBoxLayout(self)

        self.preview = QLabel("Starting camera…")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumSize(480, 360)
        self.preview.setStyleSheet("background-color: #222; color: #aaa;")
        layout.addWidget(self.preview, stretch=1)

        btn_row = QHBoxLayout()
        self.btn_capture = QPushButton("Capture")
        self.btn_capture.clicked.connect(self._capture)
        btn_row.addWidget(self.btn_capture)

        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.clicked.connect(self.reject)
        btn_row.addWidget(self.btn_cancel)
        layout.addLayout(btn_row)

        self._start_camera()

    def _start_camera(self):
        self._cap = cv2.VideoCapture(0)
        if not self._cap.isOpened():
            self.preview.setText("Could not open camera")
            self.btn_capture.setEnabled(False)
            return
        self._timer.start(30)  # ~30 fps

    def _update_frame(self):
        if self._cap is None:
            return
        ok, frame = self._cap.read()
        if not ok:
            return
        # Store latest frame for capture
        self._latest = frame
        # Show in label (BGR → RGB)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        self.preview.setPixmap(
            QPixmap.fromImage(qimg).scaled(
                self.preview.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
        )

    def _capture(self):
        if hasattr(self, "_latest") and self._latest is not None:
            self.captured_frame = self._latest.copy()
            self.accept()
        else:
            QMessageBox.warning(self, "Capture failed", "No frame available.")

    def closeEvent(self, event):
        self._timer.stop()
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        super().closeEvent(event)

    def reject(self):
        self._timer.stop()
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        super().reject()


# ======================================================================
# Start the app
# ======================================================================

def self_test() -> int:
    """Used by the build: check that a packaged copy can really find faces."""
    try:
        import tempfile
        import insightface
        assert HEIC_SUPPORTED, "HEIC support missing"
        sample = Path(insightface.__file__).parent / "data" / "images" / "t1.jpg"
        models = str(APP_DIR / "models")
        _init_face_app(models)
        with tempfile.TemporaryDirectory() as tmp:
            with ProcessPoolExecutor(1, initializer=_init_worker,
                                     initargs=(models,)) as pool:
                _, faces = pool.submit(
                    process_single_photo, str(sample), 1, tmp).result()
        assert faces, "no faces found in the sample picture"
        app = QApplication(sys.argv)
        MainWindow().close()
        print(f"[SelfTest] OK - {len(faces)} faces")
        return 0
    except Exception:
        import traceback
        traceback.print_exc()
        return 1


def main():
    if "--self-test" in sys.argv:
        sys.exit(self_test())

    # High-DPI support
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    app.setApplicationName("Face Manager")
    app.setOrganizationName("FaceManager")
    app.setStyle("Fusion")  # clean native-ish look on Windows

    window = MainWindow()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
