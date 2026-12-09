//! SQLite persistence for dictation history, dictionary words, and settings.
//!
//! One database file (`dictate.db`) with three tables. All methods take `&self`
//! so a `Db` can be shared; sqlite serializes writers internally.

use std::path::{Path, PathBuf};

use rusqlite::{Connection, params};

pub fn db_path() -> PathBuf {
    if let Some(path) = std::env::var_os("VOICE_DICTATE_DB") {
        return PathBuf::from(path);
    }
    dirs::data_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("voice")
        .join("dictate.db")
}

pub struct Db {
    conn: Connection,
}

/// One transcription-history row.
#[derive(Clone, Debug)]
pub struct HistoryEntry {
    pub id: i64,
    /// Seconds since the Unix epoch.
    pub timestamp: i64,
    pub text: String,
    /// `"mic"` for dictation, `"file"` for file transcription.
    pub source: String,
    pub model: String,
    pub language: Option<String>,
}

impl Db {
    pub fn open(path: &Path) -> Result<Self, String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("creating {}: {e}", parent.display()))?;
        }
        let conn =
            Connection::open(path).map_err(|e| format!("opening {}: {e}", path.display()))?;
        conn.execute_batch(
            "PRAGMA busy_timeout = 2000;
             CREATE TABLE IF NOT EXISTS history (
                 id INTEGER PRIMARY KEY,
                 timestamp INTEGER NOT NULL,
                 text TEXT NOT NULL,
                 source TEXT NOT NULL,
                 model TEXT NOT NULL,
                 language TEXT
             );
             CREATE INDEX IF NOT EXISTS history_timestamp ON history(timestamp DESC);
             CREATE TABLE IF NOT EXISTS dictionary (
                 word TEXT PRIMARY KEY COLLATE NOCASE
             );
             CREATE TABLE IF NOT EXISTS settings (
                 key TEXT PRIMARY KEY,
                 value TEXT NOT NULL
             );",
        )
        .map_err(|e| format!("initializing {}: {e}", path.display()))?;
        Ok(Self { conn })
    }

    pub fn open_default() -> Result<Self, String> {
        Self::open(&db_path())
    }

    // ---- history ----

    pub fn add_history(
        &self,
        text: &str,
        source: &str,
        model: &str,
        language: Option<&str>,
    ) -> Result<i64, String> {
        let timestamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        self.conn
            .execute(
                "INSERT INTO history (timestamp, text, source, model, language)
                 VALUES (?1, ?2, ?3, ?4, ?5)",
                params![timestamp, text, source, model, language],
            )
            .map_err(|e| format!("writing history: {e}"))?;
        Ok(self.conn.last_insert_rowid())
    }

    /// Newest first.
    pub fn list_history(&self) -> Result<Vec<HistoryEntry>, String> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT id, timestamp, text, source, model, language
                 FROM history ORDER BY timestamp DESC, id DESC",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map([], |row| {
                Ok(HistoryEntry {
                    id: row.get(0)?,
                    timestamp: row.get(1)?,
                    text: row.get(2)?,
                    source: row.get(3)?,
                    model: row.get(4)?,
                    language: row.get(5)?,
                })
            })
            .map_err(|e| e.to_string())?;
        rows.collect::<Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())
    }

    pub fn remove_history(&self, id: i64) -> Result<bool, String> {
        let changed = self
            .conn
            .execute("DELETE FROM history WHERE id = ?1", params![id])
            .map_err(|e| format!("deleting history: {e}"))?;
        Ok(changed > 0)
    }

    // ---- dictionary ----

    /// Returns false when the word (case-insensitive) already exists.
    pub fn dict_add(&self, word: &str) -> Result<bool, String> {
        let word = word.trim();
        if word.is_empty() || word.chars().any(char::is_control) {
            return Err("dictionary entries cannot be empty or contain control characters".into());
        }
        let changed = self
            .conn
            .execute(
                "INSERT OR IGNORE INTO dictionary (word) VALUES (?1)",
                params![word],
            )
            .map_err(|e| format!("adding dictionary entry: {e}"))?;
        Ok(changed > 0)
    }

    pub fn dict_list(&self) -> Result<Vec<String>, String> {
        let mut stmt = self
            .conn
            .prepare("SELECT word FROM dictionary ORDER BY word COLLATE NOCASE")
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map([], |row| row.get::<_, String>(0))
            .map_err(|e| e.to_string())?;
        rows.collect::<Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())
    }

    pub fn dict_remove(&self, word: &str) -> Result<bool, String> {
        let changed = self
            .conn
            .execute(
                "DELETE FROM dictionary WHERE word = ?1 COLLATE NOCASE",
                params![word.trim()],
            )
            .map_err(|e| format!("removing dictionary entry: {e}"))?;
        Ok(changed > 0)
    }

    // ---- settings ----

    pub fn setting_get(&self, key: &str) -> Result<Option<String>, String> {
        let mut stmt = self
            .conn
            .prepare("SELECT value FROM settings WHERE key = ?1")
            .map_err(|e| e.to_string())?;
        let mut rows = stmt
            .query_map(params![key], |row| row.get::<_, String>(0))
            .map_err(|e| e.to_string())?;
        match rows.next() {
            Some(row) => row.map(Some).map_err(|e| e.to_string()),
            None => Ok(None),
        }
    }

    pub fn setting_delete(&self, key: &str) -> Result<(), String> {
        self.conn
            .execute("DELETE FROM settings WHERE key = ?1", params![key])
            .map(|_| ())
            .map_err(|e| format!("deleting setting {key}: {e}"))
    }

    pub fn setting_set(&self, key: &str, value: &str) -> Result<(), String> {
        self.conn
            .execute(
                "INSERT INTO settings (key, value) VALUES (?1, ?2)
                 ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                params![key, value],
            )
            .map(|_| ())
            .map_err(|e| format!("saving setting {key}: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_db(name: &str) -> (PathBuf, Db) {
        let path =
            std::env::temp_dir().join(format!("dictate-db-{name}-{}.sqlite", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let db = Db::open(&path).unwrap();
        (path, db)
    }

    #[test]
    fn history_round_trip_newest_first() {
        let (path, db) = test_db("history");
        db.add_history("first", "mic", "base", None).unwrap();
        db.add_history("second", "file", "turbo", Some("vi"))
            .unwrap();
        let entries = db.list_history().unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].text, "second");
        assert_eq!(entries[0].source, "file");
        assert_eq!(entries[0].language.as_deref(), Some("vi"));
        assert!(db.remove_history(entries[1].id).unwrap());
        assert!(!db.remove_history(entries[1].id).unwrap());
        assert_eq!(db.list_history().unwrap().len(), 1);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn dictionary_is_case_insensitive() {
        let (path, db) = test_db("dict");
        assert!(db.dict_add("OpenDictate").unwrap());
        assert!(!db.dict_add("opendictate").unwrap());
        assert_eq!(db.dict_list().unwrap(), vec!["OpenDictate"]);
        assert!(db.dict_remove("OPENDICTATE").unwrap());
        assert!(db.dict_list().unwrap().is_empty());
        assert!(db.dict_add("  ").is_err());
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn settings_upsert() {
        let (path, db) = test_db("settings");
        assert_eq!(db.setting_get("model").unwrap(), None);
        db.setting_set("model", "turbo").unwrap();
        db.setting_set("model", "base").unwrap();
        assert_eq!(db.setting_get("model").unwrap().as_deref(), Some("base"));
        let _ = std::fs::remove_file(path);
    }
}
