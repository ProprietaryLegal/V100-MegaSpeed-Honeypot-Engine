// SPDX-License-Identifier: Apache-2.0
use std::sync::Arc;

/// Padding keeps addresses and the comparison length independent of the
/// configured key. The caller already knows how many bytes it submitted.
#[derive(Clone)]
pub struct ApiKey {
    bytes: Arc<[u8]>,
    len: usize,
}

impl std::fmt::Debug for ApiKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ApiKey")
    }
}

impl ApiKey {
    pub fn new(key: &str) -> Result<Self, String> {
        let max = super::Limits::default().head_bytes;
        if key.is_empty() || key.len() >= max || !key.bytes().all(|b| b.is_ascii_graphic()) {
            return Err("API key must contain visible ASCII without spaces and fit in an HTTP header".into());
        }
        let mut bytes = vec![0; max];
        bytes[..key.len()].copy_from_slice(key.as_bytes());
        Ok(Self {
            bytes: bytes.into(),
            len: key.len(),
        })
    }

    pub(crate) fn matches(&self, supplied: &str) -> bool {
        let mut difference = self.len ^ supplied.len();
        for (a, b) in self.bytes.iter().zip(supplied.bytes()) {
            // SAFETY: the immutable slice owns this initialized byte. A
            // volatile load keeps every comparison even after a mismatch.
            let byte = unsafe { std::ptr::read_volatile(a) };
            difference |= usize::from(byte ^ b);
        }
        difference == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_bytes_only() {
        let key = ApiKey::new("configured").unwrap();
        assert!(key.matches("configured"));
        for bad in ["", "configure", "configured2", "Configured", "configureD", "configurEd"] {
            assert!(!key.matches(bad));
        }
        assert!(ApiKey::new("").is_err());
        assert!(!format!("{key:?}").contains("configured"));
    }
}
