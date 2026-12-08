//! Strict resource report for every named entrypoint in the Hopper image.
const ENTRIES: [&str; 14] = [
    "oboro_diagonal_add_sm90",
    "oboro_diagonal_narrow_sm90",
    "oboro_dot_m31_sm90",
    "oboro_gemm_sm90",
    "oboro_gemv_sm90",
    "oboro_gemv_packed_sm90",
    "oboro_pack_challenge_sm90",
    "oboro_circle_local_sm90",
    "oboro_circle_reverse_sm90",
    "oboro_circle_stage_sm90",
    "oboro_sha512_leaves_sm90",
    "oboro_sha512_parents_sm90",
    "oboro_source_gather_sm90",
    "oboro_source_lift_sm90",
];

pub fn check_report(report: &str) -> Result<(), &'static str> {
    let mut compiled = [false; ENTRIES.len()];
    let mut measured = [false; ENTRIES.len()];
    let mut entry = None;
    for line in report.lines() {
        let line = line.trim();
        if let Some((_, rest)) = line.split_once("Compiling entry function '") {
            let (symbol, arch) = rest
                .split_once("' for '")
                .ok_or("invalid ptxas entry report")?;
            if arch != "sm_90a'" {
                return Err("unapproved ptxas target");
            }
            let index = ENTRIES
                .iter()
                .position(|&s| s == symbol)
                .ok_or("unexpected entrypoint")?;
            if compiled[index] {
                return Err("duplicate entrypoint");
            }
            compiled[index] = true;
        } else if let Some((_, symbol)) = line.split_once("Function properties for ") {
            let index = ENTRIES
                .iter()
                .position(|&s| s == symbol)
                .ok_or("unexpected function")?;
            if entry.replace(index).is_some() || !compiled[index] {
                return Err("missing or misplaced ptxas function properties");
            }
        } else if line.contains("spill stores") || line.contains("spill loads") {
            let index = entry.take().ok_or("unattributed spill measurement")?;
            if measured[index]
                || line != "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"
            {
                return Err("stack, spill or incomplete ptxas measurement");
            }
            measured[index] = true;
        }
        let lower = line.to_ascii_lowercase();
        if lower.contains("warning") && (lower.contains("spill") || lower.contains("local memory"))
        {
            return Err("ptxas local-memory or spill warning");
        }
        if lower.contains(" bytes lmem") {
            for field in lower
                .split(',')
                .filter(|field| field.contains(" bytes lmem"))
            {
                if field.split_whitespace().rev().nth(2) != Some("0") {
                    return Err("nonzero or ambiguous ptxas local memory");
                }
            }
        }
    }
    if entry.is_some() || compiled != [true; ENTRIES.len()] || measured != [true; ENTRIES.len()] {
        return Err("incomplete ptxas coverage");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_entries_need_complete_zero_spill_evidence() {
        let one = |symbol| {
            format!("ptxas info    : Compiling entry function '{symbol}' for 'sm_90a'\nptxas info    : Function properties for {symbol}\n    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\nptxas info    : Used 64 registers, 0 bytes lmem\n")
        };
        let good = ENTRIES.iter().map(|&entry| one(entry)).collect::<String>();
        check_report(&good).unwrap();
        for entry in ENTRIES {
            let removed = good.replace(&one(entry), "");
            assert!(check_report(&removed).is_err());
            let spills = one(entry).replace("0 bytes spill loads", "8 bytes spill loads");
            assert!(check_report(&good.replace(&one(entry), &spills)).is_err());
        }
        for bad in [
            String::new(),
            one(ENTRIES[0]),
            good.replace("0 bytes spill loads", "4 bytes spill loads"),
            good.replace("0 bytes spill stores", "8 bytes spill stores"),
            good.replace("0 bytes lmem", "8 bytes lmem"),
            good.replace("sm_90a'", "sm_100'"),
            good.replace(ENTRIES[1], ENTRIES[0]),
        ] {
            assert!(check_report(&bad).is_err());
        }
    }
}
