BEGIN;

CREATE TABLE tge_actors (
  id TEXT PRIMARY KEY,
  display_name TEXT,
  kind TEXT NOT NULL,
  metadata_json TEXT NOT NULL DEFAULT '{}',
  created_at TIMESTAMP NOT NULL,
  updated_at TIMESTAMP NOT NULL
);

CREATE TABLE tge_campaigns (
  id TEXT PRIMARY KEY,
  namespace TEXT NOT NULL DEFAULT 'default',
  name TEXT NOT NULL,
  name_normalized TEXT NOT NULL,
  created_by_actor_id TEXT REFERENCES tge_actors(id),
  summary TEXT NOT NULL DEFAULT '',
  state_json TEXT NOT NULL DEFAULT '{}',
  characters_json TEXT NOT NULL DEFAULT '{}',
  last_narration TEXT,
  memory_visible_max_turn_id BIGINT,
  row_version INTEGER NOT NULL DEFAULT 1,
  created_at TIMESTAMP NOT NULL,
  updated_at TIMESTAMP NOT NULL,
  CONSTRAINT uq_tge_campaign_namespace_name_norm UNIQUE(namespace, name_normalized)
);

CREATE TABLE tge_sessions (
  id TEXT PRIMARY KEY,
  campaign_id TEXT NOT NULL REFERENCES tge_campaigns(id),
  surface TEXT NOT NULL,
  surface_key TEXT NOT NULL UNIQUE,
  surface_guild_id TEXT,
  surface_channel_id TEXT,
  surface_thread_id TEXT,
  enabled BOOLEAN NOT NULL DEFAULT 1,
  metadata_json TEXT NOT NULL DEFAULT '{}',
  created_at TIMESTAMP NOT NULL,
  updated_at TIMESTAMP NOT NULL
);

CREATE TABLE tge_actor_external_refs (
  id TEXT PRIMARY KEY,
  actor_id TEXT NOT NULL REFERENCES tge_actors(id),
  provider TEXT NOT NULL,
  external_id TEXT NOT NULL,
  metadata_json TEXT NOT NULL DEFAULT '{}',
