#!/usr/bin/env python3
"""
High-Concurrency SQLite WAL Database & Analytics Store
Supports non-blocking background logging, automatic schema migration,
face thumbnail snapshots, proctoring alerts, and rich analytics queries.
"""

import csv
import io
import os
import queue
import sqlite3
import threading
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional


class BiometricDatabase:
    """Thread-safe SQLite WAL database with zero-latency async logging queue."""

    def __init__(self, db_path: str = "logs/integrated_log.sqlite", csv_path: str = "logs/integrated_log.csv"):
        self.db_path = db_path
        self.csv_path = csv_path
        os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)

        self._write_queue: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue(maxsize=2000)
        self._lock = threading.Lock()
        self._init_schema()
        self._init_csv()

        self._worker = threading.Thread(target=self._writer_loop, name="DBWriterThread", daemon=True)
        self._worker.start()

    def _get_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_schema(self) -> None:
        conn = self._get_conn()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS recognition_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    name TEXT NOT NULL,
                    similarity REAL DEFAULT 0.0,
                    liveness TEXT DEFAULT 'LIVE',
                    liveness_score REAL DEFAULT 1.0,
                    pose TEXT DEFAULT 'Straight',
                    yaw REAL DEFAULT 0.0,
                    pitch REAL DEFAULT 0.0,
                    roll REAL DEFAULT 0.0,
                    age INTEGER DEFAULT NULL,
                    gender TEXT DEFAULT NULL,
                    attention_score REAL DEFAULT 100.0,
                    event_type TEXT DEFAULT 'RECOGNITION',
                    snapshot TEXT DEFAULT NULL,
                    x1 INTEGER DEFAULT 0,
                    y1 INTEGER DEFAULT 0,
                    x2 INTEGER DEFAULT 0,
                    y2 INTEGER DEFAULT 0
                )
                """
            )
            # Migrate existing legacy tables gracefully if columns are missing
            cur = conn.execute("PRAGMA table_info(recognition_log)")
            existing_cols = {row["name"] for row in cur.fetchall()}
            migrations = {
                "liveness": "TEXT DEFAULT 'LIVE'",
                "liveness_score": "REAL DEFAULT 1.0",
                "pose": "TEXT DEFAULT 'Straight'",
                "yaw": "REAL DEFAULT 0.0",
                "pitch": "REAL DEFAULT 0.0",
                "roll": "REAL DEFAULT 0.0",
                "age": "INTEGER DEFAULT NULL",
                "gender": "TEXT DEFAULT NULL",
                "attention_score": "REAL DEFAULT 100.0",
                "event_type": "TEXT DEFAULT 'RECOGNITION'",
                "snapshot": "TEXT DEFAULT NULL",
                "x1": "INTEGER DEFAULT 0",
                "y1": "INTEGER DEFAULT 0",
                "x2": "INTEGER DEFAULT 0",
                "y2": "INTEGER DEFAULT 0",
            }
            for col, col_def in migrations.items():
                if col not in existing_cols:
                    conn.execute(f"ALTER TABLE recognition_log ADD COLUMN {col} {col_def}")

            conn.execute("CREATE INDEX IF NOT EXISTS idx_rec_timestamp ON recognition_log(timestamp DESC)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_rec_name ON recognition_log(name)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_rec_event ON recognition_log(event_type)")
            conn.commit()
        finally:
            conn.close()

    def _init_csv(self) -> None:
        os.makedirs(os.path.dirname(self.csv_path) or ".", exist_ok=True)
        if not os.path.isfile(self.csv_path):
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "timestamp", "name", "similarity", "liveness", "liveness_score",
                    "pose", "yaw", "pitch", "roll", "age", "gender",
                    "attention_score", "event_type", "x1", "y1", "x2", "y2"
                ])

    def log_event_async(
        self,
        name: str,
        similarity: float,
        liveness: str = "LIVE",
        liveness_score: float = 1.0,
        pose: str = "Straight",
        yaw: float = 0.0,
        pitch: float = 0.0,
        roll: float = 0.0,
        age: Optional[int] = None,
        gender: Optional[str] = None,
        attention_score: float = 100.0,
        event_type: str = "RECOGNITION",
        snapshot: Optional[str] = None,
        bbox: tuple = (0, 0, 0, 0),
        timestamp: Optional[str] = None,
    ) -> None:
        """Enqueue log entry without blocking video inference pipeline."""
        ts = timestamp or datetime.now().isoformat(timespec="seconds")
        x1, y1, x2, y2 = (int(v) for v in bbox)
        record = {
            "timestamp": ts,
            "name": name,
            "similarity": float(similarity),
            "liveness": liveness,
            "liveness_score": float(liveness_score),
            "pose": pose,
            "yaw": float(yaw),
            "pitch": float(pitch),
            "roll": float(roll),
            "age": int(age) if age is not None else None,
            "gender": gender,
            "attention_score": float(attention_score),
            "event_type": event_type,
            "snapshot": snapshot,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
        }
        try:
            self._write_queue.put_nowait(record)
        except queue.Full:
            pass

    def _writer_loop(self) -> None:
        conn = self._get_conn()
        try:
            while True:
                item = self._write_queue.get()
                if item is None:
                    break
                batch = [item]
                while len(batch) < 32:
                    try:
                        nxt = self._write_queue.get_nowait()
                        if nxt is None:
                            self._flush_batch(conn, batch)
                            return
                        batch.append(nxt)
                    except queue.Empty:
                        break
                self._flush_batch(conn, batch)
        finally:
            conn.close()

    def _flush_batch(self, conn: sqlite3.Connection, batch: List[Dict[str, Any]]) -> None:
        try:
            with self._lock:
                conn.executemany(
                    """
                    INSERT INTO recognition_log (
                        timestamp, name, similarity, liveness, liveness_score,
                        pose, yaw, pitch, roll, age, gender,
                        attention_score, event_type, snapshot, x1, y1, x2, y2
                    ) VALUES (
                        :timestamp, :name, :similarity, :liveness, :liveness_score,
                        :pose, :yaw, :pitch, :roll, :age, :gender,
                        :attention_score, :event_type, :snapshot, :x1, :y1, :x2, :y2
                    )
                    """,
                    batch,
                )
                conn.commit()

                with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    for r in batch:
                        writer.writerow([
                            r["timestamp"], r["name"], f"{r['similarity']:.4f}",
                            r["liveness"], f"{r['liveness_score']:.3f}",
                            r["pose"], f"{r['yaw']:.1f}", f"{r['pitch']:.1f}", f"{r['roll']:.1f}",
                            r["age"] or "", r["gender"] or "", f"{r['attention_score']:.1f}",
                            r["event_type"], r["x1"], r["y1"], r["x2"], r["y2"]
                        ])
        except Exception as e:
            print(f"[WARNING] Async DB flush error: {e}")

    def get_dashboard_stats(self, limit: int = 25) -> Dict[str, Any]:
        conn = self._get_conn()
        try:
            total_logs = conn.execute("SELECT COUNT(*) FROM recognition_log").fetchone()[0]
            unique_persons = conn.execute(
                "SELECT COUNT(DISTINCT name) FROM recognition_log WHERE name != 'Unknown'"
            ).fetchone()[0]
            spoof_alerts = conn.execute(
                "SELECT COUNT(*) FROM recognition_log WHERE liveness = 'FAKE' OR event_type = 'SPOOF_ALERT'"
            ).fetchone()[0]
            avg_sim_row = conn.execute(
                "SELECT AVG(similarity) FROM recognition_log WHERE name != 'Unknown' AND similarity > 0"
            ).fetchone()[0]
            avg_similarity = round(float(avg_sim_row or 0.0), 4)

            today_prefix = datetime.now().strftime("%Y-%m-%d")
            today_count = conn.execute(
                "SELECT COUNT(*) FROM recognition_log WHERE timestamp LIKE ?",
                (f"{today_prefix}%",),
            ).fetchone()[0]

            # Pose breakdown
            pose_rows = conn.execute(
                "SELECT pose, COUNT(*) as cnt FROM recognition_log GROUP BY pose"
            ).fetchall()
            pose_distribution = {(r["pose"] or "Unknown"): r["cnt"] for r in pose_rows}

            # Top identities
            top_rows = conn.execute(
                """
                SELECT name, COUNT(*) as count, AVG(similarity) as avg_sim, MAX(timestamp) as last_seen
                FROM recognition_log
                WHERE name != 'Unknown'
                GROUP BY name
                ORDER BY count DESC
                LIMIT 8
                """
            ).fetchall()
            top_identities = [
                {
                    "name": r["name"],
                    "count": r["count"],
                    "avg_similarity": round(float(r["avg_sim"] or 0.0), 4),
                    "last_seen": r["last_seen"],
                }
                for r in top_rows
            ]

            # Hourly activity (last 12 hours)
            since = (datetime.now() - timedelta(hours=24)).isoformat(timespec="seconds")
            hourly_rows = conn.execute(
                """
                SELECT substr(timestamp, 1, 13) as hour_bucket, COUNT(*) as cnt
                FROM recognition_log
                WHERE timestamp >= ?
                GROUP BY hour_bucket
                ORDER BY hour_bucket ASC
                """,
                (since,),
            ).fetchall()
            hourly_activity = [{"hour": r["hour_bucket"], "count": r["cnt"]} for r in hourly_rows]

            # Detailed recent logs
            recent_rows = conn.execute(
                """
                SELECT id, timestamp, name, similarity, liveness, liveness_score,
                       pose, yaw, pitch, roll, age, gender, attention_score,
                       event_type, snapshot
                FROM recognition_log
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

            recent_items = [dict(r) for r in recent_rows]
            # Legacy format array for backward compatibility with /stats consumers
            legacy_recent = [
                [r["timestamp"], r["name"], r["similarity"], r["pose"] or "Straight"]
                for r in recent_rows[:10]
            ]

            return {
                "total_logs": total_logs,
                "today_logs": today_count,
                "unique_persons": unique_persons,
                "spoof_alerts": spoof_alerts,
                "avg_similarity": avg_similarity,
                "pose_distribution": pose_distribution,
                "top_identities": top_identities,
                "hourly_activity": hourly_activity,
                "recent_items": recent_items,
                "recent_logs": legacy_recent,
            }
        finally:
            conn.close()

    def query_logs(
        self,
        search: str = "",
        liveness: str = "",
        pose: str = "",
        event_type: str = "",
        limit: int = 100,
        offset: int = 0,
    ) -> Dict[str, Any]:
        conn = self._get_conn()
        try:
            clauses = []
            params: List[Any] = []
            if search:
                clauses.append("LOWER(name) LIKE ?")
                params.append(f"%{search.lower()}%")
            if liveness:
                clauses.append("UPPER(liveness) = ?")
                params.append(liveness.upper())
            if pose:
                clauses.append("LOWER(pose) = ?")
                params.append(pose.lower())
            if event_type:
                clauses.append("UPPER(event_type) = ?")
                params.append(event_type.upper())

            where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
            total = conn.execute(f"SELECT COUNT(*) FROM recognition_log {where_sql}", params).fetchone()[0]

            rows = conn.execute(
                f"""
                SELECT id, timestamp, name, similarity, liveness, liveness_score,
                       pose, yaw, pitch, roll, age, gender, attention_score,
                       event_type, snapshot
                FROM recognition_log
                {where_sql}
                ORDER BY id DESC
                LIMIT ? OFFSET ?
                """,
                params + [limit, offset],
            ).fetchall()

            return {
                "total": total,
                "items": [dict(r) for r in rows],
            }
        finally:
            conn.close()

    def export_csv_string(self) -> str:
        conn = self._get_conn()
        try:
            rows = conn.execute(
                """
                SELECT id, timestamp, name, similarity, liveness, liveness_score,
                       pose, yaw, pitch, roll, age, gender, attention_score,
                       event_type, x1, y1, x2, y2
                FROM recognition_log
                ORDER BY id DESC
                LIMIT 5000
                """
            ).fetchall()
            buf = io.StringIO()
            writer = csv.writer(buf)
            writer.writerow([
                "id", "timestamp", "name", "similarity", "liveness", "liveness_score",
                "pose", "yaw", "pitch", "roll", "age", "gender",
                "attention_score", "event_type", "x1", "y1", "x2", "y2"
            ])
            for r in rows:
                writer.writerow([r[k] for k in r.keys()])
            return buf.getvalue()
        finally:
            conn.close()

    def clear_logs(self) -> None:
        conn = self._get_conn()
        try:
            with self._lock:
                conn.execute("DELETE FROM recognition_log")
                conn.commit()
                if os.path.exists(self.csv_path):
                    os.remove(self.csv_path)
                self._init_csv()
        finally:
            conn.close()

    def close(self) -> None:
        try:
            self._write_queue.put_nowait(None)
            self._worker.join(timeout=2.0)
        except Exception:
            pass
