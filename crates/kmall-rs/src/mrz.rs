use memmap2::Mmap;
use std::fs::File;
use std::path::Path;

#[derive(Debug, Default, Clone)]
pub struct SoundingBatch {
    pub twtt_sec: Vec<f64>,
    pub beam_angle_rad: Vec<f64>,
    pub tx_depth_m: Vec<f64>,
    pub z_ref_m: Vec<f32>,
    pub y_ref_m: Vec<f32>,
    pub x_ref_m: Vec<f32>,
    pub lat_deg: Vec<f64>,
    pub lon_deg: Vec<f64>,
    pub heading_deg: Vec<f32>,
    pub sound_speed_tx: Vec<f32>,
    pub ping_time_sec: Vec<f64>,
    pub valid: Vec<u8>,
    pub total_pings: usize,
    pub total_soundings: usize,
    pub valid_soundings: usize,
    pub mrz_versions: [usize; 4],
    pub bytes_read: u64,
}

#[inline(always)]
fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

#[inline(always)]
fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline(always)]
fn read_f32_le(buf: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline(always)]
fn read_f64_le(buf: &[u8], off: usize) -> f64 {
    f64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

/// Convert a .kmall byte stream containing #MRZ v3 datagrams to #MRZ v0 headers
/// while preserving all sounding payloads bit-identically (for legacy tool compatibility).
pub fn convert_mrz_v3_to_v0(data: &[u8]) -> Vec<u8> {
    let mut out = data.to_vec();
    let len = out.len();
    let mut pos: usize = 0;
    while pos + 20 <= len {
        let dgm_len = read_u32_le(&out, pos) as usize;
        if dgm_len < 20 || pos + dgm_len > len {
            break;
        }
        if &out[pos + 4..pos + 8] == b"#MRZ" && out[pos + 8] == 3 {
            out[pos + 8] = 0;
        }
        pos += dgm_len;
    }
    out
}

/// Zero-copy datagram framing and #MRZ header scan over an already-loaded byte slice.
pub fn scan_mrz_headers_in_slice(data: &[u8]) -> (usize, usize, [usize; 4]) {
    let len = data.len();
    let mut pos: usize = 0;
    let mut total_pings = 0usize;
    let mut total_soundings = 0usize;
    let mut versions = [0usize; 4];

    while pos + 20 <= len {
        let dgm_len = read_u32_le(data, pos) as usize;
        if dgm_len < 20 || pos + dgm_len > len {
            break;
        }
        if &data[pos + 4..pos + 8] == b"#MRZ" {
            let dgm_ver = data[pos + 8] as usize;
            if dgm_ver < 4 {
                versions[dgm_ver] += 1;
            }
            let dgm_end = pos + dgm_len;
            if pos + 26 <= dgm_end {
                let cmn_nb = read_u16_le(data, pos + 24) as usize;
                let p = pos + 24 + cmn_nb;
                if p + 140 <= dgm_end {
                    let pi_nb = read_u16_le(data, p) as usize;
                    let num_tx_sectors = read_u16_le(data, p + 92) as usize;
                    let bytes_per_tx = read_u16_le(data, p + 94) as usize;
                    let rx_off = p + pi_nb + num_tx_sectors * bytes_per_tx;
                    if rx_off + 32 <= dgm_end {
                        let nb_rx = read_u16_le(data, rx_off) as usize;
                        let n_snd = read_u16_le(data, rx_off + 2) as usize;
                        let n_bytes_snd = read_u16_le(data, rx_off + 6) as usize;
                        let s0 = rx_off + nb_rx;
                        if n_bytes_snd >= 108 && s0 + n_snd * n_bytes_snd <= dgm_end {
                            total_pings += 1;
                            total_soundings += n_snd;
                        }
                    }
                }
            }
        }
        pos += dgm_len;
    }

    (total_pings, total_soundings, versions)
}

/// Parse #MRZ datagrams from an already-loaded byte slice and pack beam attributes into contiguous SoA arrays.
pub fn parse_mrz_from_slice(data: &[u8], keep_geo: bool) -> SoundingBatch {
    let len = data.len();
    let est = (len / 135).max(1024);
    let mut batch = SoundingBatch {
        twtt_sec: Vec::with_capacity(est),
        beam_angle_rad: Vec::with_capacity(est),
        tx_depth_m: Vec::with_capacity(est),
        z_ref_m: if keep_geo { Vec::with_capacity(est) } else { Vec::new() },
        y_ref_m: if keep_geo { Vec::with_capacity(est) } else { Vec::new() },
        x_ref_m: if keep_geo { Vec::with_capacity(est) } else { Vec::new() },
        lat_deg: if keep_geo { Vec::with_capacity(est) } else { Vec::new() },
        lon_deg: if keep_geo { Vec::with_capacity(est) } else { Vec::new() },
        heading_deg: if keep_geo { Vec::with_capacity(est) } else { Vec::new() },
        sound_speed_tx: if keep_geo { Vec::with_capacity(est) } else { Vec::new() },
        ping_time_sec: if keep_geo { Vec::with_capacity(est / 256 + 16) } else { Vec::new() },
        valid: Vec::with_capacity(est),
        total_pings: 0,
        total_soundings: 0,
        valid_soundings: 0,
        mrz_versions: [0; 4],
        bytes_read: len as u64,
    };

    let mut pos: usize = 0;
    while pos + 20 <= len {
        let dgm_len = read_u32_le(data, pos) as usize;
        if dgm_len < 20 || pos + dgm_len > len {
            break;
        }
        if &data[pos + 4..pos + 8] == b"#MRZ" {
            let dgm_ver = data[pos + 8] as usize;
            if dgm_ver < 4 {
                batch.mrz_versions[dgm_ver] += 1;
            }
            let dgm_end = pos + dgm_len;
            if pos + 26 > dgm_end {
                pos += dgm_len;
                continue;
            }
            let time_sec = read_u32_le(data, pos + 12) as f64
                + (read_u32_le(data, pos + 16) as f64) * 1e-9;
            let cmn_nb = read_u16_le(data, pos + 24) as usize;
            let p = pos + 24 + cmn_nb;
            if p + 140 > dgm_end {
                pos += dgm_len;
                continue;
            }
            let pi_nb = read_u16_le(data, p) as usize;
            let num_tx_sectors = read_u16_le(data, p + 92) as usize;
            let bytes_per_tx = read_u16_le(data, p + 94) as usize;
            let heading = read_f32_le(data, p + 96);
            let c0 = read_f32_le(data, p + 100);
            let tx_depth = read_f32_le(data, p + 104) as f64;
            let ping_lat = read_f64_le(data, p + 124);
            let ping_lon = read_f64_le(data, p + 132);

            let rx_off = p + pi_nb + num_tx_sectors * bytes_per_tx;
            if rx_off + 32 > dgm_end {
                pos += dgm_len;
                continue;
            }
            let nb_rx = read_u16_le(data, rx_off) as usize;
            let n_snd = read_u16_le(data, rx_off + 2) as usize;
            let n_bytes_snd = read_u16_le(data, rx_off + 6) as usize;
            let s0 = rx_off + nb_rx;

            if n_bytes_snd < 108 || s0 + n_snd * n_bytes_snd > dgm_end {
                pos += dgm_len;
                continue;
            }

            batch.total_pings += 1;
            batch.total_soundings += n_snd;
            if keep_geo {
                batch.ping_time_sec.push(time_sec);
            }

            for i in 0..n_snd {
                let sp = s0 + i * n_bytes_snd;
                let det_type = data[sp + 3];
                let rej1 = data[sp + 5];
                let ba_deg = read_f32_le(data, sp + 72) as f64;
                let bac_deg = read_f32_le(data, sp + 76) as f64;
                let twtt = read_f32_le(data, sp + 80) as f64;
                let is_valid = (det_type <= 1) && (rej1 == 0) && twtt > 0.0 && twtt.is_finite() && ba_deg.is_finite();

                if is_valid {
                    batch.valid_soundings += 1;
                }

                batch.twtt_sec.push(if twtt.is_finite() && twtt > 0.0 { twtt } else { 0.0 });
                batch.beam_angle_rad.push((ba_deg + bac_deg).to_radians());
                batch.tx_depth_m.push(if tx_depth.is_finite() { tx_depth } else { 0.0 });
                batch.valid.push(if is_valid { 1 } else { 0 });

                if keep_geo {
                    let dlat = read_f32_le(data, sp + 88) as f64;
                    let dlon = read_f32_le(data, sp + 92) as f64;
                    let z = read_f32_le(data, sp + 96);
                    let y = read_f32_le(data, sp + 100);
                    let x = read_f32_le(data, sp + 104);
                    batch.z_ref_m.push(z);
                    batch.y_ref_m.push(y);
                    batch.x_ref_m.push(x);
                    batch.lat_deg.push(ping_lat + dlat);
                    batch.lon_deg.push(ping_lon + dlon);
                    batch.heading_deg.push(heading);
                    batch.sound_speed_tx.push(c0);
                }
            }
        }
        pos += dgm_len;
    }

    batch
}

/// Native memory-mapped Kongsberg .kmall #MRZ (v0, v1, v2, v3) parser.
pub fn parse_kmall_mrz(path: &Path, keep_geo: bool) -> Result<SoundingBatch, String> {
    let file = File::open(path)
        .map_err(|e| format!("Failed to open {}: {}", path.display(), e))?;
    let meta = file
        .metadata()
        .map_err(|e| format!("Failed to stat {}: {}", path.display(), e))?;
    let file_len = meta.len();
    if file_len < 20 {
        return Ok(SoundingBatch::default());
    }

    let mmap = unsafe {
        Mmap::map(&file).map_err(|e| format!("Failed to mmap {}: {}", path.display(), e))?
    };
    Ok(parse_mrz_from_slice(&mmap, keep_geo))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_synthetic_mrz(ver: u8, sec: u32, nsec: u32, n_tx: usize, n_snd: usize) -> Vec<u8> {
        let cmn_nb: usize = 12;
        let pi_nb: usize = 140;
        let bytes_per_tx: usize = 48;
        let nb_rx: usize = 32;
        let n_bytes_snd: usize = 112;
        let dgm_len = 24 + cmn_nb + pi_nb + n_tx * bytes_per_tx + nb_rx + n_snd * n_bytes_snd + 4;
        let mut buf = vec![0u8; dgm_len];
        buf[0..4].copy_from_slice(&(dgm_len as u32).to_le_bytes());
        buf[4..8].copy_from_slice(b"#MRZ");
        buf[8] = ver;
        buf[12..16].copy_from_slice(&sec.to_le_bytes());
        buf[16..20].copy_from_slice(&nsec.to_le_bytes());
        buf[24..26].copy_from_slice(&(cmn_nb as u16).to_le_bytes());
        let p = 24 + cmn_nb;
        buf[p..p + 2].copy_from_slice(&(pi_nb as u16).to_le_bytes());
        buf[p + 92..p + 94].copy_from_slice(&(n_tx as u16).to_le_bytes());
        buf[p + 94..p + 96].copy_from_slice(&(bytes_per_tx as u16).to_le_bytes());
        buf[p + 96..p + 100].copy_from_slice(&275.0f32.to_le_bytes());
        buf[p + 100..p + 104].copy_from_slice(&1500.0f32.to_le_bytes());
        buf[p + 104..p + 108].copy_from_slice(&4.2f32.to_le_bytes());
        buf[p + 124..p + 132].copy_from_slice(&42.50_f64.to_le_bytes());
        buf[p + 132..p + 140].copy_from_slice(&(-68.10_f64).to_le_bytes());
        let rx_off = p + pi_nb + n_tx * bytes_per_tx;
        buf[rx_off..rx_off + 2].copy_from_slice(&(nb_rx as u16).to_le_bytes());
        buf[rx_off + 2..rx_off + 4].copy_from_slice(&(n_snd as u16).to_le_bytes());
        buf[rx_off + 6..rx_off + 8].copy_from_slice(&(n_bytes_snd as u16).to_le_bytes());
        let s0 = rx_off + nb_rx;
        for i in 0..n_snd {
            let sp = s0 + i * n_bytes_snd;
            buf[sp + 3] = 0;
            buf[sp + 5] = 0;
            let ang = -60.0f32 + 120.0 * (i as f32) / (n_snd.max(2) - 1) as f32;
            buf[sp + 72..sp + 76].copy_from_slice(&ang.to_le_bytes());
            buf[sp + 80..sp + 84].copy_from_slice(&0.25f32.to_le_bytes());
            buf[sp + 96..sp + 100].copy_from_slice(&185.0f32.to_le_bytes());
            buf[sp + 100..sp + 104].copy_from_slice(&(ang * 2.0).to_le_bytes());
            buf[sp + 104..sp + 108].copy_from_slice(&1.5f32.to_le_bytes());
        }
        buf
    }

    #[test]
    fn test_all_mrz_versions_v0_to_v3() {
        for ver in 0u8..=3 {
            let buf = build_synthetic_mrz(ver, 1728889200, 500_000_000, 3, 128);
            let (pings, snds, vers) = scan_mrz_headers_in_slice(&buf);
            assert_eq!(pings, 1);
            assert_eq!(snds, 128);
            assert_eq!(vers[ver as usize], 1);
            let batch = parse_mrz_from_slice(&buf, true);
            assert_eq!(batch.valid_soundings, 128);
            assert!((batch.twtt_sec[0] - 0.25).abs() < 1e-6);
        }
    }

    #[test]
    fn test_malformed_and_truncated_datagrams() {
        assert_eq!(parse_mrz_from_slice(&[], false).total_pings, 0);
        assert_eq!(parse_mrz_from_slice(&[0u8; 10], false).total_pings, 0);
        assert_eq!(parse_mrz_from_slice(&[0u8; 64], false).total_pings, 0);
        let full = build_synthetic_mrz(3, 1728889200, 0, 2, 64);
        let truncated = &full[..full.len() - 50];
        assert_eq!(parse_mrz_from_slice(truncated, true).total_pings, 0);
    }

    #[test]
    fn test_variable_sectors_and_beam_counts() {
        let mut stream = Vec::new();
        stream.extend(build_synthetic_mrz(3, 1728889200, 0, 1, 64));
        stream.extend(build_synthetic_mrz(3, 1728889201, 250_000_000, 3, 256));
        stream.extend(build_synthetic_mrz(3, 1728889202, 500_000_000, 9, 512));
        let batch = parse_mrz_from_slice(&stream, true);
        assert_eq!(batch.total_pings, 3);
        assert_eq!(batch.total_soundings, 64 + 256 + 512);
        assert_eq!(batch.ping_time_sec.len(), 3);
        assert!(batch.ping_time_sec[1] > batch.ping_time_sec[0]);
        assert!(batch.ping_time_sec[2] > batch.ping_time_sec[1]);
    }

    #[test]
    fn test_v3_to_v0_converter_bit_exact() {
        let v3 = build_synthetic_mrz(3, 1728889200, 123_000_000, 3, 256);
        let v0 = convert_mrz_v3_to_v0(&v3);
        assert_eq!(v0[8], 0);
        let b3 = parse_mrz_from_slice(&v3, true);
        let b0 = parse_mrz_from_slice(&v0, true);
        assert_eq!(b3.twtt_sec, b0.twtt_sec);
        assert_eq!(b3.beam_angle_rad, b0.beam_angle_rad);
        assert_eq!(b3.z_ref_m, b0.z_ref_m);
        assert_eq!(b3.y_ref_m, b0.y_ref_m);
        assert_eq!(b3.x_ref_m, b0.x_ref_m);
        assert_eq!(b0.mrz_versions[0], 1);
    }
}
