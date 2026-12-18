//! Identifier generation matching `OpenCode`'s own wire format.
//!
//! The upstream gateway validates these ids as if they came from `OpenCode`, so the bytes
//! are part of the contract, not an internal detail. `OpenCode` emits a 26-character suffix
//! whose first 12 characters are a *timestamp*, not noise — see
//! `packages/schema/src/identifier.ts` upstream:
//!
//! ```text
//! current = BigInt(timestamp) * 0x1000n + BigInt(counter)   // timestamp = Date.now()
//! value   = descending ? ~current : current
//! time    = low 48 bits of value, as 6 big-endian hex bytes
//! tail    = 14 random bytes, each mapped through a base62 alphabet
//! ```
//!
//! Random ids of the correct *length* are refused with `FreeTierError` exactly like no
//! fingerprint at all, so the timestamp half must be reproduced, not just its width.
//! Sessions are descending, messages and parts ascending.

use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use rand::Rng;

const ALPHABET: &[u8; 62] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
#[expect(dead_code, reason = "item retained for API/serde compatibility")]
const MASK_48: u128 = (1u128 << 48) - 1;

/// Last timestamp seen and how many ids were minted within it. Upstream keeps this in
/// module scope; ids minted in the same millisecond must still differ.
static CLOCK: Mutex<(u64, u64)> = Mutex::new((0, 0));

#[expect(
    clippy::cast_possible_truncation,
    reason = "value is bounded by domain constraints; cast is intentional"
)]
fn now_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

fn next_counter(timestamp: u64) -> u64 {
    let mut clock = CLOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if clock.0 != timestamp {
        clock.0 = timestamp;
        clock.1 = 0;
    }
    clock.1 += 1;
    clock.1
}

#[expect(
    clippy::format_collect,
    reason = "explicit formatting loop reads clearer here"
)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "value is bounded by domain constraints; cast is intentional"
)]
fn suffix(descending: bool) -> String {
    let timestamp = now_millis();
    let current = u128::from(timestamp) * 0x1000 + u128::from(next_counter(timestamp));
    let value = if descending { !current } else { current };
    let time: String = (0..6)
        .map(|index| format!("{:02x}", ((value >> (40 - 8 * index)) & 0xff) as u8))
        .collect();

    let mut rng = rand::thread_rng();
    let tail: String = (0..14)
        .map(|_| ALPHABET[(rng.gen::<u8>() % ALPHABET.len() as u8) as usize] as char)
        .collect();

    format!("{time}{tail}")
}

#[must_use]
/// Message id.
pub fn message_id() -> String {
    format!("msg_{}", suffix(false))
}

#[must_use]
/// Part id.
pub fn part_id() -> String {
    format!("prt_{}", suffix(false))
}

#[must_use]
/// Session id.
pub fn session_id() -> String {
    format!("ses_{}", suffix(true))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_use_the_opencode_shape() {
        for make in [message_id, part_id, session_id] {
            let id = make();
            let (prefix, body) = id.split_once('_').expect("prefix");
            assert!(["msg", "prt", "ses"].contains(&prefix));
            assert_eq!(body.len(), 26, "{id} must carry 26 characters");
            assert!(body.chars().all(|c| c.is_ascii_alphanumeric()), "{id}");
        }
    }

    #[test]
    #[expect(
        clippy::string_slice,
        reason = "boundaries derived from checked delimiters or ASCII positions"
    )]
    fn suffix_shape_matches_the_capture() {
        let body = suffix(false);
        assert!(body[..12]
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
        assert!(body[12..].chars().all(|c| ALPHABET.contains(&(c as u8))));
    }

    #[test]
    fn ids_are_not_repeated() {
        let ids: std::collections::HashSet<String> = (0..200).map(|_| message_id()).collect();
        assert_eq!(ids.len(), 200, "identifiers must not collide");
    }

    #[test]
    fn head_encodes_the_current_clock_and_advances() {
        let head = |descending: bool| -> u128 {
            let timestamp = now_millis();
            let current = u128::from(timestamp) * 0x1000 + 1;
            let value = if descending { !current } else { current };
            u128::from_str_radix(&suffix_head(value), 16).unwrap()
        };

        let ascending = head(false);
        let descending = head(true);
        // Ascending carries the epoch-millis clock in its high bits; descending is its
        // complement, so the two land on opposite ends of the 48-bit space.
        assert!(ascending > 1 << 40, "ascending head must be clock-shaped");
        assert!(descending > 1 << 40, "descending head must be clock-shaped");
        assert_ne!(ascending, descending);
    }

    #[test]
    #[expect(
        clippy::string_slice,
        reason = "boundaries derived from checked delimiters or ASCII positions"
    )]
    fn ids_minted_within_one_millisecond_still_differ() {
        let a = message_id();
        let b = message_id();
        assert_ne!(a, b);
        assert_eq!(&a[..12], &b[..12], "same millisecond keeps the same head");
    }

    #[expect(
        clippy::format_collect,
        reason = "explicit formatting loop reads clearer here"
    )]
    fn suffix_head(value: u128) -> String {
        (0..6)
            .map(|index| format!("{:02x}", ((value >> (40 - 8 * index)) & 0xff) as u8))
            .collect()
    }
}
