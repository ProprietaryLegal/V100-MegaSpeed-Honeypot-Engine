// SPDX-License-Identifier: Apache-2.0
//! SHA-256, FIPS 180-4, sections 4.1.2, 4.2.2, 5.1.1, 5.3.3 and 6.2: one message, or eight of the same length at once. A checkpoint of 510 GB is hashed
//! in pieces of one size, and eight at a time go through a processor in little more time than one alone.

#[rustfmt::skip]
const K: [u32; 64] = [
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2,
];
const FIRST: [u32; 8] = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];

pub fn sha256(data: &[u8]) -> [u8; 32] {
    lanes([data])[0]
}

/// Each message's own digest. All are of one length.
pub fn sha256_eight(data: [&[u8]; 8]) -> [[u8; 32]; 8] {
    if is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has what the function is compiled for.
        return unsafe { wide(data) };
    }
    lanes(data)
}

#[target_feature(enable = "avx2")]
fn wide(data: [&[u8]; 8]) -> [[u8; 32]; 8] {
    lanes(data)
}

#[inline(always)]
fn lanes<const N: usize>(data: [&[u8]; N]) -> [[u8; 32]; N] {
    let length = data[0].len();
    assert!(data.iter().all(|d| d.len() == length), "messages of one length");
    let full = data.map(|d| d.as_chunks::<64>().0);
    let end = if length % 64 < 56 { 64 } else { 128 };
    let last = data.map(|d| {
        let (tail, mut last) = (d.as_chunks::<64>().1, [0u8; 128]);
        last[..tail.len()].copy_from_slice(tail);
        last[tail.len()] = 0x80;
        last[end - 8..end].copy_from_slice(&(8 * length as u64).to_be_bytes());
        last
    });
    let mut state = FIRST.map(|x| [x; N]);
    for i in 0..length / 64 {
        compress(&mut state, full.map(|f| &f[i]));
    }
    for i in 0..end / 64 {
        compress(&mut state, std::array::from_fn(|n| &last[n].as_chunks::<64>().0[i]));
    }
    std::array::from_fn(|n| {
        let mut out = [0; 32];
        out.as_chunks_mut::<4>().0.iter_mut().zip(state).for_each(|(slot, word)| *slot = word[n].to_be_bytes());
        out
    })
}

#[inline(always)]
fn compress<const N: usize>(state: &mut [[u32; N]; 8], block: [&[u8; 64]; N]) {
    let mut w = [[0u32; N]; 16];
    for (i, word) in w.iter_mut().enumerate() {
        *word = std::array::from_fn(|n| u32::from_be_bytes(block[n].as_chunks::<4>().0[i]));
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        if i >= 16 {
            let (x, y, z) = (w[(i + 1) % 16], w[(i + 14) % 16], w[(i + 9) % 16]);
            for n in 0..N {
                let s0 = x[n].rotate_right(7) ^ x[n].rotate_right(18) ^ (x[n] >> 3);
                let s1 = y[n].rotate_right(17) ^ y[n].rotate_right(19) ^ (y[n] >> 10);
                w[i % 16][n] = w[i % 16][n].wrapping_add(s0).wrapping_add(z[n]).wrapping_add(s1);
            }
        }
        let word = w[i % 16];
        for n in 0..N {
            let s1 = e[n].rotate_right(6) ^ e[n].rotate_right(11) ^ e[n].rotate_right(25);
            let s0 = a[n].rotate_right(2) ^ a[n].rotate_right(13) ^ a[n].rotate_right(22);
            let t = h[n].wrapping_add(s1).wrapping_add((e[n] & f[n]) ^ (!e[n] & g[n])).wrapping_add(K[i]).wrapping_add(word[n]);
            d[n] = d[n].wrapping_add(t);
            h[n] = t.wrapping_add(s0).wrapping_add((a[n] & b[n]) ^ (a[n] & c[n]) ^ (b[n] & c[n]));
        }
        (a, b, c, d, e, f, g, h) = (h, a, b, c, d, e, f, g);
    }
    for (sum, x) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
        for n in 0..N {
            sum[n] = sum[n].wrapping_add(x[n]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(digest: [u8; 32]) -> String {
        digest.map(|b| format!("{b:02x}")).concat()
    }

    #[test]
    fn nist_examples() {
        assert_eq!(hex(sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")), "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
        assert_eq!(hex(sha256(&[b'a'; 1_000_000])), "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
    }

    /// Eight messages of 119 bytes, each all of one byte. The digests are Python's hashlib's.
    #[test]
    fn eight_at_once_are_the_same_as_each_alone() {
        let messages: [[u8; 119]; 8] = std::array::from_fn(|n| [(n * 37) as u8; 119]);
        let want = [
            "f616b0d54e78571a9611f343c9f8e022e859e920381ab0e4d3da01e193a7bd7e",
            "2231f7f502a60faf2323f968732f29931550e55c2acbb2b9a951013befcab688",
            "76350819ac2376a8597f08455e9cf11ffc49a95d63a027713ce5886b0cc116e0",
            "eac06af5aee71d22f5c92a637d4434645313abebc4f71ea473b3e4ffd7ea1fc5",
            "a6a96c52cb8031a065a2a3aec319a4207ce75cc3f18819b8aec1b3b0efb652ac",
            "23ca8adeae908c5433d8b742696e2134c288b41eaf1a9027493180a156a53d9f",
            "2d58e43aa79e5bc7a0a0af7ace50e05f2f5abb68efbb75a0d8f1783c9e9b1471",
            "9cfeea6aa586e61282ec26e109680f8ffe980c69b4a7d238b4cab0204190cbb2",
        ];
        assert_eq!(sha256_eight(messages.each_ref().map(|m| &m[..])).map(hex), want);
        assert_eq!(lanes(messages.each_ref().map(|m| &m[..])).map(hex), want);
        assert_eq!(messages.map(|m| hex(sha256(&m))), want);
        let long: [Vec<u8>; 8] = std::array::from_fn(|n| (0..4096 + 63).map(|i| (i * (n + 3) % 251) as u8).collect());
        assert_eq!(sha256_eight(long.each_ref().map(|m| &m[..])), long.each_ref().map(|m| sha256(m)));
    }
}
