// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! What the user says about a run: a note and tags.
//!
//! The record of a run is what `zernel run` observed. This is what its
//! owner adds afterwards, kept apart from it in the folder of the run:
//!
//! ```text
//! ~/.zernel/experiments/<id>/notes.json
//! {"schema":1,"note":"lr too high, loss jumps after epoch 12","tags":["baseline"]}
//! ```
//!
//! A run without a note or a tag has no such file.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

pub const FILE_NAME: &str = "notes.json";
/// The longest note, in characters.
pub const MAX_NOTE_CHARS: usize = 2000;
/// The longest tag, in characters.
pub const MAX_TAG_CHARS: usize = 32;
/// The most tags one run takes.
pub const MAX_TAGS: usize = 16;

#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq, Eq)]
pub struct Notes {
    #[serde(default)]
    pub note: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
}

#[derive(Serialize, Deserialize)]
struct Stored {
    schema: u32,
    #[serde(flatten)]
    notes: Notes,
}

impl Notes {
    pub fn is_empty(&self) -> bool {
        self.note.is_none() && self.tags.is_empty()
    }

    /// Sets the note. An empty one takes the note away.
    pub fn set_note(&mut self, text: &str) -> Result<()> {
        // Line breaks are kept. Other control characters would only show
        // as boxes, or move the cursor of a terminal that prints the note.
        let text: String = text
            .chars()
            .filter(|c| !c.is_control() || *c == '\n')
            .collect();
        let text = text.trim();
        let length = text.chars().count();
        if length > MAX_NOTE_CHARS {
            bail!("a note is at most {MAX_NOTE_CHARS} characters, and this one has {length}");
        }
        self.note = (!text.is_empty()).then(|| text.to_string());
        Ok(())
    }

    /// Adds tags, each once, in the order they were first given. Returns
    /// how many were new.
    pub fn add_tags(&mut self, tags: &[String]) -> Result<usize> {
        for tag in tags {
            check_tag(tag)?;
        }
        let mut added = 0;
        for tag in tags {
            if !self.tags.contains(tag) {
                if self.tags.len() >= MAX_TAGS {
                    bail!("a run takes at most {MAX_TAGS} tags");
                }
                self.tags.push(tag.clone());
                added += 1;
            }
        }
        Ok(added)
    }

    /// Takes tags away. Returns how many were there.
    pub fn remove_tags(&mut self, tags: &[String]) -> usize {
        let before = self.tags.len();
        self.tags.retain(|tag| !tags.contains(tag));
        before - self.tags.len()
    }
}

/// A tag is a short word: letters, digits, dots, dashes and underscores,
/// starting with a letter or a digit. It is shown in lists and given on
/// command lines, so it holds nothing that needs quoting.
pub fn check_tag(tag: &str) -> Result<()> {
    let mut chars = tag.chars();
    let plain = chars.next().is_some_and(|c| c.is_ascii_alphanumeric())
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'));
    if !plain || tag.len() > MAX_TAG_CHARS {
        bail!(
            "'{tag}' cannot be a tag. A tag is up to {MAX_TAG_CHARS} letters, digits, dots, dashes and underscores, and starts with a letter or a digit"
        );
    }
    Ok(())
}

/// The note and tags of the run whose folder is `dir`. A run without any,
/// or with a file that cannot be read, has none.
pub fn read(dir: &Path) -> Notes {
    std::fs::read_to_string(dir.join(FILE_NAME))
        .ok()
        .and_then(|text| serde_json::from_str::<Stored>(&text).ok())
        .filter(|stored| stored.schema == 1)
        .map(|stored| stored.notes)
        .unwrap_or_default()
}

/// Keeps `notes` for the run whose folder is `dir`. With nothing to keep,
/// the file is removed.
pub fn write(dir: &Path, notes: &Notes) -> std::io::Result<()> {
    let path = dir.join(FILE_NAME);
    if notes.is_empty() {
        return match std::fs::remove_file(&path) {
            Err(error) if error.kind() != std::io::ErrorKind::NotFound => Err(error),
            _ => Ok(()),
        };
    }
    std::fs::create_dir_all(dir)?;
    let text = serde_json::to_string(&Stored {
        schema: 1,
        notes: notes.clone(),
    })
    .map_err(std::io::Error::other)?;
    // Written beside and moved into place, so that a reader never finds
    // half a file.
    let beside = dir.join(format!(".{FILE_NAME}.{}", std::process::id()));
    std::fs::write(&beside, text)?;
    std::fs::rename(&beside, &path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tags(names: &[&str]) -> Vec<String> {
        names.iter().map(|name| name.to_string()).collect()
    }

    #[test]
    fn a_note_is_trimmed_cleared_and_limited() {
        let mut notes = Notes::default();
        notes
            .set_note("  lr too high\nloss jumps \x1b[31mafter\x07 epoch 12  ")
            .unwrap();
        assert_eq!(
            notes.note.as_deref(),
            Some("lr too high\nloss jumps [31mafter epoch 12")
        );
        notes.set_note("   ").unwrap();
        assert_eq!(notes.note, None);
        assert!(notes.set_note(&"x".repeat(MAX_NOTE_CHARS)).is_ok());
        assert!(notes.set_note(&"x".repeat(MAX_NOTE_CHARS + 1)).is_err());
        // Characters, not bytes.
        assert!(notes.set_note(&"é".repeat(MAX_NOTE_CHARS)).is_ok());
    }

    #[test]
    fn tags_are_plain_words_kept_once_in_order() {
        let mut notes = Notes::default();
        assert_eq!(
            notes
                .add_tags(&tags(&["baseline", "lr-sweep", "baseline"]))
                .unwrap(),
            2
        );
        assert_eq!(notes.add_tags(&tags(&["best", "baseline"])).unwrap(), 1);
        assert_eq!(notes.tags, tags(&["baseline", "lr-sweep", "best"]));
        assert_eq!(notes.remove_tags(&tags(&["lr-sweep", "never-there"])), 1);
        assert_eq!(notes.tags, tags(&["baseline", "best"]));

        for bad in ["", "-x", ".hidden", "two words", "a/b", "a,b", "tag:1"] {
            assert!(check_tag(bad).is_err(), "{bad}");
        }
        assert!(check_tag(&"t".repeat(MAX_TAG_CHARS)).is_ok());
        assert!(check_tag(&"t".repeat(MAX_TAG_CHARS + 1)).is_err());
        // One bad tag and none of them is added.
        assert!(notes.add_tags(&tags(&["fine", "not fine"])).is_err());
        assert_eq!(notes.tags, tags(&["baseline", "best"]));
    }

    #[test]
    fn a_run_takes_only_so_many_tags() {
        let mut notes = Notes::default();
        let many: Vec<String> = (0..MAX_TAGS).map(|i| format!("t{i}")).collect();
        assert_eq!(notes.add_tags(&many).unwrap(), MAX_TAGS);
        assert!(notes.add_tags(&tags(&["one-more"])).is_err());
        // One that is there already is not one more.
        assert_eq!(notes.add_tags(&tags(&["t3"])).unwrap(), 0);
    }

    #[test]
    fn they_are_kept_in_the_folder_of_the_run_and_gone_when_empty() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("exp-1");
        assert_eq!(read(&dir), Notes::default());
        let mut notes = Notes::default();
        notes.set_note("first try").unwrap();
        notes.add_tags(&tags(&["baseline"])).unwrap();
        write(&dir, &notes).unwrap();
        assert_eq!(read(&dir), notes);
        assert_eq!(
            std::fs::read_dir(&dir).unwrap().count(),
            1,
            "nothing is left beside the file"
        );

        write(&dir, &Notes::default()).unwrap();
        assert!(!dir.join(FILE_NAME).exists());
        // Taking away what is not there is not an error.
        write(&dir, &Notes::default()).unwrap();

        std::fs::write(dir.join(FILE_NAME), r#"{"schema":2,"note":"x"}"#).unwrap();
        assert_eq!(read(&dir), Notes::default());
        std::fs::write(dir.join(FILE_NAME), "not json").unwrap();
        assert_eq!(read(&dir), Notes::default());
    }
}
