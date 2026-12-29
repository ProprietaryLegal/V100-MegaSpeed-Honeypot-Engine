// SPDX-License-Identifier: Apache-2.0
use card::peers;

#[test]
fn boards_are_complete_and_faults_name_global_ranks() {
    for cards in [8, 12] {
        assert_eq!(peers::ports(cards).unwrap().len(), cards);
    }
    for n in [0, 1, 3, 5, 6, 7, 9, 10, 11, 13] {
        assert!(peers::ports(n).is_err());
    }
    let mut header = [0; 16];
    header[..4].copy_from_slice(&258u32.to_le_bytes());
    header[4] = 6;
    let fault = peers::check(10, &header).unwrap_err().to_string();
    assert!(fault.contains("card 10 and card 6") && fault.contains("CRC32C"));
    header[..4].copy_from_slice(&7u32.to_le_bytes());
    assert!(peers::check(10, &header).unwrap_err().to_string().contains("card 10 and card 11"));
}
