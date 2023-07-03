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
