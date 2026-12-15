//! One locked local chat checkpoint. See docs/checkpoints.md for the on-disk format.

use std::cell::Cell;
use std::fs::{self, File, Metadata, OpenOptions, TryLockError};
use std::io::{self, Read, Write};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

use brain_core::{BrainError, Result};
use serde::{de::DeserializeOwned, Serialize};
use sha2::{Digest, Sha256};
use tempfile::NamedTempFile;

const MAGIC: &[u8; 8] = b"BRNCHAT\0";
const VERSION: u32 = 1;
const HEADER_SIZE: usize = 8 + 4 + 8 + 32;
const MAX_PAYLOAD: usize = 128 * 1024 * 1024;
const OPEN_FLAGS: i32 = libc::O_NOFOLLOW | libc::O_NONBLOCK;

type Checksum = [u8; 32];

#[derive(Clone, Copy)]
enum State {
    Missing,
    Unread,
    Loaded(Checksum),
}

pub(super) struct Checkpoint {
    path: PathBuf,
    lock_path: PathBuf,
    // Retain the locked descriptor until drop. Unlinking its name at exit would
    // let a concurrent opener lock a new inode while another holds the old one.
    lock: File,
    state: Cell<State>,
}

fn invalid(reason: &str) -> BrainError {
    BrainError::InvalidConfig(format!("chat checkpoint {reason}"))
}

/// Inspect the directory entry itself, including dangling links.
fn regular_file(path: &Path) -> Result<Option<Metadata>> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.is_file() && meta.nlink() == 1 => Ok(Some(meta)),
        Ok(_) => Err(invalid("and lock must be regular files without links")),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}

impl Checkpoint {
    pub(super) fn open(path: &Path) -> Result<Self> {
        let name = path
            .file_name()
            .ok_or_else(|| invalid("needs a filename"))?;
        let raw = path.as_os_str().as_encoded_bytes();
        if raw.ends_with(b"/")
            || raw.ends_with(b"/.")
            || raw.to_ascii_lowercase().ends_with(b".lock")
        {
            return Err(invalid("needs a filename other than a reserved .lock path"));
        }
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(parent)?;
        let parent = parent.canonicalize()?;
        let path = parent.join(name);
        let mut lock_name = name.to_owned();
        lock_name.push(".lock");
        let lock_path = parent.join(lock_name);
        regular_file(&lock_path)?;
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .custom_flags(OPEN_FLAGS)
            .open(&lock_path)?;
        lock.try_lock().map_err(|e| match e {
            TryLockError::WouldBlock => invalid(&format!(
                "{} is already in use by another session",
                path.display()
            )),
            TryLockError::Error(e) => e.into(),
        })?;
        let state = if regular_file(&path)?.is_some() {
            State::Unread
        } else {
            State::Missing
        };
        let checkpoint = Self {
            path,
            lock_path,
            lock,
            state: Cell::new(state),
        };
        checkpoint.check_lock()?;
        Ok(checkpoint)
    }

    fn check_lock(&self) -> Result<()> {
        let held = self.lock.metadata()?;
        let current = regular_file(&self.lock_path)?;
        if !current.is_some_and(|m| m.dev() == held.dev() && m.ino() == held.ino() && m.len() == 0)
        {
            return Err(invalid("lock changed or is not an empty lock file"));
        }
        Ok(())
    }

    pub(super) fn load<T: DeserializeOwned>(&self) -> Result<Option<T>> {
        self.check_lock()?;
        if matches!(self.state.get(), State::Missing) && regular_file(&self.path)?.is_none() {
            return Ok(None);
        }
        // Only successful typed decoding permits replacing an existing file.
        self.state.set(State::Unread);
        let (payload, checksum) = self.read_frame()?;
        let mut input = payload.as_slice();
        let value = ciborium::de::from_reader(&mut input)
            .map_err(|_| invalid("contains invalid or incompatible CBOR data"))?;
        if !input.is_empty() {
            return Err(invalid("contains trailing CBOR data"));
        }
        self.state.set(State::Loaded(checksum));
        Ok(Some(value))
    }

    fn read_frame(&self) -> Result<(Vec<u8>, Checksum)> {
        regular_file(&self.path)?.ok_or_else(|| invalid("disappeared while in use"))?;
        let mut file = OpenOptions::new()
            .read(true)
            .custom_flags(OPEN_FLAGS)
            .open(&self.path)?;
        let meta = file.metadata()?;
        if !meta.is_file() || meta.nlink() != 1 || meta.len() < HEADER_SIZE as u64 {
            return Err(invalid("is not a complete checkpoint file"));
        }
        let mut header = [0u8; HEADER_SIZE];
        file.read_exact(&mut header)?;
        if &header[..8] != MAGIC {
            return Err(invalid("has an unrecognized file signature"));
        }
        if header[8..12] != VERSION.to_le_bytes() {
            return Err(invalid("has an unsupported format version"));
        }
        let len = u64::from_le_bytes(header[12..20].try_into().unwrap());
        if len == 0 || len > MAX_PAYLOAD as u64 || meta.len() != HEADER_SIZE as u64 + len {
            return Err(invalid("has an invalid payload length (limit 128 MiB)"));
        }
        let mut payload = vec![0; len as usize];
        file.read_exact(&mut payload)?;
        let checksum: Checksum = Sha256::digest(&payload).into();
        if checksum != header[20..] || file.read(&mut [0])? != 0 {
            return Err(invalid("failed its integrity check"));
        }
        Ok((payload, checksum))
    }

    pub(super) fn save<T: Serialize>(&self, value: &T) -> Result<()> {
        if matches!(self.state.get(), State::Unread) {
            return Err(invalid("must load successfully before it can be replaced"));
        }
        let mut payload = Payload(Vec::new());
        ciborium::ser::into_writer(value, &mut payload)
            .map_err(|e| invalid(&format!("could not be encoded ({e})")))?;
        let checksum: Checksum = Sha256::digest(&payload.0).into();
        let parent = self.path.parent().expect("absolute checkpoint path");
        let mut tmp = NamedTempFile::new_in(parent)?;
        tmp.write_all(MAGIC)?;
        tmp.write_all(&VERSION.to_le_bytes())?;
        tmp.write_all(&(payload.0.len() as u64).to_le_bytes())?;
        tmp.write_all(&checksum)?;
        tmp.write_all(&payload.0)?;
        drop(payload);
        tmp.as_file().sync_all()?;

        // Recheck ownership and the contents immediately before publishing.
        self.check_lock()?;
        match self.state.get() {
            State::Missing => tmp.persist_noclobber(&self.path),
            State::Loaded(previous) if self.read_frame()?.1 == previous => tmp.persist(&self.path),
            _ => return Err(invalid("changed while in use, refusing to overwrite")),
        }
        .map_err(|e| e.error)?;
        self.state.set(State::Loaded(checksum));
        File::open(parent)?.sync_all()?;
        Ok(())
    }
}

// Bound encoding as well as decoding, including values written in many chunks.
struct Payload(Vec<u8>);

impl Write for Payload {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > MAX_PAYLOAD - self.0.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "checkpoint exceeds 128 MiB",
            ));
        }
        self.0.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;
    use tempfile::tempdir;

    #[test]
    fn creates_private_files_replaces_atomically_and_reopens() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("nested/brain.cbor");
        let lock_path = path.with_extension("cbor.lock");
        let cp = Checkpoint::open(&path).unwrap();
        assert_eq!(cp.load::<String>().unwrap(), None);
        assert!(!path.exists());
        assert!(Checkpoint::open(&path).is_err());
        cp.save(&"olá").unwrap();
        let old = File::open(&path).unwrap();
        let state = (u64::MAX, vec![-0.2_f32, 0.4]);
        cp.save(&state).unwrap();
        assert_ne!(
            old.metadata().unwrap().ino(),
            fs::metadata(&path).unwrap().ino()
        );
        for file in [&path, &lock_path] {
            assert_eq!(fs::metadata(file).unwrap().mode() & 0o077, 0);
        }
        drop(cp);
        assert!(lock_path.exists());
        let cp = Checkpoint::open(&path).unwrap();
        assert!(cp.save(&1).is_err());
        assert_eq!(cp.load::<(u64, Vec<f32>)>().unwrap(), Some(state));
        assert!(cp.load::<String>().is_err());
        assert!(cp.save(&1).is_err());
        assert!(cp.load::<(u64, Vec<f32>)>().is_ok());
        cp.save(&2_u8).unwrap();
        assert_eq!(cp.load::<u8>().unwrap(), Some(2));
    }

    #[test]
    fn damaged_unknown_and_trailing_data_are_never_replaced() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("brain");
        Checkpoint::open(&path).unwrap().save(&1_u8).unwrap();
        let good = fs::read(&path).unwrap();
        let mut damaged = vec![
            vec![],
            b"keep this file".to_vec(),
            good[..HEADER_SIZE].to_vec(),
        ];
        for index in [0, 8, 12, 20, HEADER_SIZE] {
            let mut bytes = good.clone();
            bytes[index] ^= 1;
            damaged.push(bytes);
        }
        let mut oversized = good.clone();
        oversized[12..20].copy_from_slice(&(MAX_PAYLOAD as u64 + 1).to_le_bytes());
        damaged.push(oversized);
        let mut extra = good;
        extra.push(2);
        damaged.push(extra.clone());
        // A valid checksum and length must not hide a second CBOR item.
        extra[12..20].copy_from_slice(&2_u64.to_le_bytes());
        extra[20..HEADER_SIZE].copy_from_slice(&Sha256::digest([1, 2]));
        damaged.push(extra);
        for bytes in damaged {
            fs::write(&path, &bytes).unwrap();
            let cp = Checkpoint::open(&path).unwrap();
            assert!(cp.load::<u8>().is_err());
            assert!(cp.save(&2).is_err());
            assert_eq!(fs::read(&path).unwrap(), bytes);
        }
    }

    #[test]
    fn refuses_new_changed_or_removed_files_and_replaced_locks() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("brain");
        let cp = Checkpoint::open(&path).unwrap();
        fs::write(&path, "unrelated").unwrap();
        assert!(cp.save(&1).is_err());
        assert_eq!(fs::read(&path).unwrap(), b"unrelated");
        fs::remove_file(&path).unwrap();
        cp.save(&1).unwrap();

        let other = dir.path().join("other");
        Checkpoint::open(&other).unwrap().save(&2).unwrap();
        fs::copy(&other, &path).unwrap();
        assert!(cp.save(&3).is_err());
        assert_eq!(cp.load::<u8>().unwrap(), Some(2));
        fs::write(&path, "edited").unwrap();
        assert!(cp.save(&3).is_err());
        assert_eq!(fs::read(&path).unwrap(), b"edited");
        fs::remove_file(&path).unwrap();
        assert!(cp.load::<u8>().is_err());
        assert!(cp.save(&4).is_err());
        drop(cp);

        let cp = Checkpoint::open(&path).unwrap();
        fs::remove_file(&cp.lock_path).unwrap();
        let replacement = Checkpoint::open(&path).unwrap();
        assert!(cp.save(&5).is_err());
        assert!(!path.exists());
        replacement.save(&6).unwrap();
    }

    #[test]
    fn rejects_links_reserved_names_and_unrelated_sidecars() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("brain");
        let lock = dir.path().join("brain.lock");
        assert!(Checkpoint::open(&lock).is_err());
        assert!(Checkpoint::open(&dir.path().join("brain.LOCK")).is_err());
        let target = dir.path().join("target");
        fs::write(&target, "untouched").unwrap();
        for name in [&lock, &path] {
            symlink(&target, name).unwrap();
            assert!(Checkpoint::open(&path).is_err());
            fs::remove_file(name).unwrap();
            fs::hard_link(&target, name).unwrap();
            assert!(Checkpoint::open(&path).is_err());
            fs::remove_file(name).unwrap();
        }
        fs::write(&lock, "unrelated").unwrap();
        assert!(Checkpoint::open(&path).is_err());
        assert_eq!(fs::read(&lock).unwrap(), b"unrelated");
        assert_eq!(fs::read(&target).unwrap(), b"untouched");
        fs::write(&lock, "").unwrap();
        Checkpoint::open(&path).unwrap();
    }

    #[test]
    fn encoding_error_leaves_previous_checkpoint_readable() {
        struct Broken;
        impl Serialize for Broken {
            fn serialize<S: serde::Serializer>(
                &self,
                _: S,
            ) -> std::result::Result<S::Ok, S::Error> {
                Err(serde::ser::Error::custom("test failure"))
            }
        }
        let dir = tempdir().unwrap();
        let cp = Checkpoint::open(&dir.path().join("brain")).unwrap();
        cp.save(&7).unwrap();
        assert!(cp.save(&Broken).is_err());
        assert_eq!(cp.load::<u8>().unwrap(), Some(7));
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 2);
    }
}
