use std::fs;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct SoundVelocityProfile {
    pub name: String,
    pub depths: Vec<f64>,
    pub speeds: Vec<f64>,
}

impl SoundVelocityProfile {
    /// Parse either Kongsberg .asvp or NOAA/CARIS .svp ([SVP_VERSION_2]) text profiles.
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("Failed to read SVP {}: {}", path.display(), e))?;
        let name = path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "unknown.svp".to_string());
        Self::from_str(&name, &text)
    }

    pub fn from_str(name: &str, text: &str) -> Result<Self, String> {
        let mut pairs: Vec<(f64, f64)> = Vec::new();
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty()
                || trimmed.starts_with('(')
                || trimmed.starts_with('[')
                || trimmed.starts_with('#')
                || trimmed.starts_with("Section")
            {
                continue;
            }
            let parts: Vec<&str> = trimmed.split_whitespace().collect();
            if parts.len() >= 2 {
                if let (Ok(z), Ok(c)) = (parts[0].parse::<f64>(), parts[1].parse::<f64>()) {
                    if z.is_finite() && c.is_finite() && z >= 0.0 && c > 1000.0 && c < 2000.0 {
                        pairs.push((z, c));
                    }
                }
            }
        }
        if pairs.len() < 2 {
            return Err(format!("SVP {} has fewer than 2 valid depth-speed pairs", name));
        }
        pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let mut depths = Vec::with_capacity(pairs.len());
        let mut speeds = Vec::with_capacity(pairs.len());
        for (z, c) in pairs {
            if let Some(&last_z) = depths.last() {
                if z <= last_z + 1e-6 {
                    continue;
                }
            }
            depths.push(z);
            speeds.push(c);
        }
        // Decimate smoothly if > 240 layers so it fits in 256-entry GPU shared memory with margin
        if depths.len() > 240 {
            let step = (depths.len() as f64) / 239.0;
            let mut dz = Vec::with_capacity(240);
            let mut dc = Vec::with_capacity(240);
            for i in 0..239 {
                let idx = ((i as f64) * step).round() as usize;
                let idx = idx.min(depths.len() - 1);
                dz.push(depths[idx]);
                dc.push(speeds[idx]);
            }
            dz.push(*depths.last().unwrap());
            dc.push(*speeds.last().unwrap());
            depths = dz;
            speeds = dc;
        }
        Ok(Self {
            name: name.to_string(),
            depths,
            speeds,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_caris_svp_v2() {
        let sample = "[SVP_VERSION_2]\nR:\\path\\test.svp\nSection 2024-297 22:25:52 42:31:33 -67:48:57\n0.65 1501.58\n50.0 1485.20\n240.9 1488.15\n";
        let svp = SoundVelocityProfile::from_str("test.svp", sample).unwrap();
        assert_eq!(svp.depths.len(), 3);
        assert!((svp.speeds[1] - 1485.20).abs() < 1e-6);
    }
}
