-- SPDX-License-Identifier: MIT
-- config/sql/episodic_schema.sql
-- Tier 2 CLS episodic memory schema (SQLite3 WAL, zero raw content in 256N Tier 0).

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS schema_meta (
    key         TEXT PRIMARY KEY,
    value       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS episodes (
    episode_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    tier0_key       INTEGER NOT NULL,
    tier1_attr_id   INTEGER NOT NULL CHECK (tier1_attr_id >= 0 AND tier1_attr_id <= 65535),
    ts_utc_ms       INTEGER NOT NULL CHECK (ts_utc_ms >= 0),
    clip_id         TEXT    NOT NULL DEFAULT '' CHECK (length(clip_id) <= 96),
    clip_path       TEXT    NOT NULL DEFAULT '' CHECK (length(clip_path) <= 511),
    clip_codec      INTEGER NOT NULL DEFAULT 0  CHECK (clip_codec IN (0, 1)),
    start_pts_us    INTEGER NOT NULL DEFAULT 0,
    end_pts_us      INTEGER NOT NULL DEFAULT 0  CHECK (end_pts_us >= start_pts_us),
    frames_encoded  INTEGER NOT NULL DEFAULT 0  CHECK (frames_encoded >= 0),
    bytes_written   INTEGER NOT NULL DEFAULT 0  CHECK (bytes_written >= 0),
    summary         TEXT    NOT NULL DEFAULT '',
    payload_crc32c  INTEGER NOT NULL DEFAULT 0,
    source_trust    TEXT    NOT NULL CHECK (source_trust IN (
                        'curator_verified', 'sensor_observed', 'self_consolidated', 'untrusted_web'
                    )),
    quarantined     INTEGER NOT NULL DEFAULT 0 CHECK (quarantined IN (0, 1)),
    is_self_voice   INTEGER NOT NULL CHECK (is_self_voice IN (0, 1)),
    context_modality TEXT   NOT NULL DEFAULT 'voice' CHECK (context_modality IN ('voice', 'vision', 'fused')),
    CHECK (source_trust != 'untrusted_web' OR quarantined = 1)
);

CREATE INDEX IF NOT EXISTS idx_episodes_tier0_key  ON episodes(tier0_key);
CREATE INDEX IF NOT EXISTS idx_episodes_tier1_attr ON episodes(tier1_attr_id);
CREATE INDEX IF NOT EXISTS idx_episodes_clip_path  ON episodes(clip_path);
CREATE INDEX IF NOT EXISTS idx_episodes_ts         ON episodes(ts_utc_ms);
CREATE INDEX IF NOT EXISTS idx_episodes_trust_quar ON episodes(source_trust, quarantined);
CREATE INDEX IF NOT EXISTS idx_episodes_modality   ON episodes(context_modality, is_self_voice, quarantined);

CREATE TABLE IF NOT EXISTS episode_tags (
    episode_id  INTEGER NOT NULL REFERENCES episodes(episode_id) ON DELETE CASCADE,
    tag         TEXT    NOT NULL CHECK (length(tag) > 0 AND length(tag) <= 64),
    PRIMARY KEY (episode_id, tag)
);

INSERT OR IGNORE INTO schema_meta(key, value) VALUES ('episodic_schema_version', '2');
