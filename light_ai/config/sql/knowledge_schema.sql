-- SPDX-License-Identifier: MIT
-- config/sql/knowledge_schema.sql
-- Tier 2 CLS semantic/knowledge memory schema (SQLite3 WAL, untrusted_web quarantine).

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS schema_meta (
    key         TEXT PRIMARY KEY,
    value       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS knowledge_facts (
    fact_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    tier0_key       INTEGER NOT NULL,
    tier1_attr_id   INTEGER NOT NULL CHECK (tier1_attr_id >= 0 AND tier1_attr_id <= 65535),
    subject         TEXT    NOT NULL CHECK (length(subject) > 0),
    predicate       TEXT    NOT NULL CHECK (length(predicate) > 0),
    object          TEXT    NOT NULL,
    confidence_q15  INTEGER NOT NULL DEFAULT 32767 CHECK (confidence_q15 >= 0 AND confidence_q15 <= 32767),
    updated_utc_ms  INTEGER NOT NULL CHECK (updated_utc_ms >= 0),
    payload_crc32c  INTEGER NOT NULL DEFAULT 0,
    source_trust    TEXT    NOT NULL CHECK (source_trust IN (
                        'curator_verified', 'sensor_observed', 'self_consolidated', 'untrusted_web'
                    )),
    quarantined     INTEGER NOT NULL DEFAULT 0 CHECK (quarantined IN (0, 1)),
    CHECK (source_trust != 'untrusted_web' OR quarantined = 1)
);

CREATE INDEX IF NOT EXISTS idx_facts_tier0_key  ON knowledge_facts(tier0_key);
CREATE INDEX IF NOT EXISTS idx_facts_tier1_attr ON knowledge_facts(tier1_attr_id);
CREATE INDEX IF NOT EXISTS idx_facts_subject    ON knowledge_facts(subject);
CREATE INDEX IF NOT EXISTS idx_facts_trust_quar ON knowledge_facts(source_trust, quarantined);

CREATE TABLE IF NOT EXISTS attractor_links (
    tier0_key       INTEGER NOT NULL,
    tier1_attr_id   INTEGER NOT NULL CHECK (tier1_attr_id >= 0 AND tier1_attr_id <= 65535),
    fact_id         INTEGER NOT NULL REFERENCES knowledge_facts(fact_id) ON DELETE CASCADE,
    weight_q15      INTEGER NOT NULL DEFAULT 0 CHECK (weight_q15 >= -32768 AND weight_q15 <= 32767),
    PRIMARY KEY (tier0_key, tier1_attr_id, fact_id)
);

INSERT OR IGNORE INTO schema_meta(key, value) VALUES ('knowledge_schema_version', '1');
