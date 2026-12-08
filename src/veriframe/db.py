from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

MAX_ATTEMPTS_PER_DEFECT = 2


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def hash_payload(data: dict) -> str:
    encoded = json.dumps(data, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


class StateDB:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS shots (
                    shot_id TEXT PRIMARY KEY,
                    episode_id TEXT NOT NULL,
                    scene_id TEXT NOT NULL,
                    prompt_hash TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    audio_path TEXT,
                    duration_sec REAL,
                    best_frame_path TEXT,
                    best_score REAL DEFAULT 0.0,
                    video_path TEXT,
                    unresolved_defects TEXT DEFAULT '[]',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS defect_attempts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    shot_id TEXT NOT NULL,
                    defect_id TEXT NOT NULL,
                    attempt_num INTEGER NOT NULL,
                    bbox_json TEXT NOT NULL,
                    repair_prompt TEXT NOT NULL,
                    candidate_path TEXT NOT NULL,
                    score REAL NOT NULL,
                    cleared INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (shot_id) REFERENCES shots(shot_id)
                );

                CREATE INDEX IF NOT EXISTS idx_defect_lookup
                ON defect_attempts (shot_id, defect_id);
                """
            )

    def upsert_shot(
        self,
        shot_id: str,
        episode_id: str,
        scene_id: str,
        prompt_hash: str,
        duration_sec: float,
    ) -> None:
        with self._connect() as conn:
            previous = conn.execute("SELECT episode_id, prompt_hash FROM shots WHERE shot_id=?", (shot_id,)).fetchone()
            if previous and previous["episode_id"] != episode_id:
                raise ValueError(f"Shot ID {shot_id} is already used in another episode")
            if previous and previous["prompt_hash"] != prompt_hash:
                conn.execute("DELETE FROM defect_attempts WHERE shot_id=?", (shot_id,))
                conn.execute("UPDATE shots SET best_score=0, best_frame_path=NULL, video_path=NULL, audio_path=NULL, unresolved_defects='[]' WHERE shot_id=?", (shot_id,))
            conn.execute(
                """
                INSERT INTO shots (shot_id, episode_id, scene_id, prompt_hash, duration_sec, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(shot_id) DO UPDATE SET
                    prompt_hash = excluded.prompt_hash,
                    duration_sec = excluded.duration_sec,
                    status = CASE
                        WHEN shots.prompt_hash != excluded.prompt_hash THEN 'pending'
                        ELSE shots.status
                    END,
                    updated_at = excluded.updated_at
                """,
                (shot_id, episode_id, scene_id, prompt_hash, duration_sec, _utc_now()),
            )

    def defect_attempt_count(self, shot_id: str, defect_id: str) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM defect_attempts WHERE shot_id = ? AND defect_id = ?",
                (shot_id, defect_id),
            ).fetchone()
            return int(row["cnt"])

    def can_retry_defect(
        self,
        shot_id: str,
        defect_id: str,
        max_attempts: int = MAX_ATTEMPTS_PER_DEFECT,
    ) -> bool:
        return self.defect_attempt_count(shot_id, defect_id) < max_attempts

    def record_defect_attempt(
        self,
        shot_id: str,
        defect_id: str,
        bbox_2d: list[int],
        repair_prompt: str,
        candidate_path: str,
        score: float,
        cleared: bool,
    ) -> int:
        attempt_num = self.defect_attempt_count(shot_id, defect_id) + 1
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO defect_attempts
                    (shot_id, defect_id, attempt_num, bbox_json, repair_prompt,
                     candidate_path, score, cleared, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    shot_id,
                    defect_id,
                    attempt_num,
                    json.dumps(bbox_2d),
                    repair_prompt,
                    candidate_path,
                    score,
                    int(cleared),
                    _utc_now(),
                ),
            )
        return attempt_num

    def promote_frame_if_better(self, shot_id: str, frame_path: str, score: float) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT best_score FROM shots WHERE shot_id = ?",
                (shot_id,),
            ).fetchone()
            current_best = float(row["best_score"]) if row and row["best_score"] is not None else -1.0
            if score > current_best:
                conn.execute(
                    """
                    UPDATE shots
                    SET best_frame_path = ?, best_score = ?, updated_at = ?
                    WHERE shot_id = ?
                    """,
                    (frame_path, score, _utc_now(), shot_id),
                )
                return True
            return False

    def set_shot_status(
        self,
        shot_id: str,
        status: str,
        unresolved_defects: list[dict] | None = None,
    ) -> None:
        with self._connect() as conn:
            if unresolved_defects is not None:
                conn.execute(
                    """
                    UPDATE shots
                    SET status = ?, unresolved_defects = ?, updated_at = ?
                    WHERE shot_id = ?
                    """,
                    (status, json.dumps(unresolved_defects), _utc_now(), shot_id),
                )
            else:
                conn.execute(
                    "UPDATE shots SET status = ?, updated_at = ? WHERE shot_id = ?",
                    (status, _utc_now(), shot_id),
                )

    def get_shot(self, shot_id: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM shots WHERE shot_id = ?", (shot_id,)).fetchone()
            return dict(row) if row else None

    def set_shot_audio(self, shot_id: str, audio_path: str, duration_sec: float) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE shots
                SET audio_path = ?, duration_sec = ?, status = 'voiced', updated_at = ?
                WHERE shot_id = ?
                """,
                (audio_path, duration_sec, _utc_now(), shot_id),
            )

    def set_shot_video(self, shot_id: str, video_path: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE shots
                SET video_path = ?, status = 'animated', updated_at = ?
                WHERE shot_id = ?
                """,
                (video_path, _utc_now(), shot_id),
            )

    def reset_visuals(self, shot_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM defect_attempts WHERE shot_id=?", (shot_id,))
            conn.execute("UPDATE shots SET best_score=0, best_frame_path=NULL, video_path=NULL, unresolved_defects='[]', status='voiced' WHERE shot_id=?", (shot_id,))
