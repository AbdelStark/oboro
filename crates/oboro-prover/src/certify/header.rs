//! Structural validation of SafeTensors storage, in little-endian C order.
//! [SafeTensors format](https://github.com/safetensors/safetensors/blob/69523112815f87f93b7c59180cc5c640ca8173ec/README.md#format)

use super::{ShardError, MAX_HEADER_BYTES};
use json::Json;
use std::borrow::Cow;

mod json;

fn invalid(reason: &'static str) -> ShardError {
    ShardError::InvalidHeader(reason)
}

/// Public metadata for a tensor in a validated shard. The byte range is relative
/// to the start of the data buffer and excludes `end`.
#[derive(Clone, Eq, PartialEq)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: TensorDtype,
    pub shape: Vec<u64>,
    pub start: u64,
    pub end: u64,
}

impl std::fmt::Debug for TensorInfo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("TensorInfo { .. }")
    }
}

/// SafeTensors element encodings. Each tensor occupies a whole number of bytes,
/// including tensors with packed four- or six-bit elements.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum TensorDtype {
    Bool,
    F4,
    F6E2M3,
    F6E3M2,
    U8,
    I8,
    F8E4M3,
    F8E5M2,
    F8E8M0,
    F8E4M3Fnuz,
    F8E5M2Fnuz,
    I16,
    U16,
    F16,
    BF16,
    I32,
    U32,
    F32,
    I64,
    U64,
    F64,
    C64,
}

impl TensorDtype {
    fn parse(name: &str) -> Result<Self, ShardError> {
        Ok(match name {
            "BOOL" => Self::Bool,
            "F4" => Self::F4,
            "F6_E2M3" => Self::F6E2M3,
            "F6_E3M2" => Self::F6E3M2,
            "U8" => Self::U8,
            "I8" => Self::I8,
            "F8_E4M3" => Self::F8E4M3,
            "F8_E5M2" => Self::F8E5M2,
            "F8_E8M0" => Self::F8E8M0,
            "F8_E4M3FNUZ" => Self::F8E4M3Fnuz,
            "F8_E5M2FNUZ" => Self::F8E5M2Fnuz,
            "I16" => Self::I16,
            "U16" => Self::U16,
            "F16" => Self::F16,
            "BF16" => Self::BF16,
            "I32" => Self::I32,
            "U32" => Self::U32,
            "F32" => Self::F32,
            "I64" => Self::I64,
            "U64" => Self::U64,
            "F64" => Self::F64,
            "C64" => Self::C64,
            _ => return Err(invalid("unsupported tensor dtype")),
        })
    }

    /// Storage width of one tensor element in bits.
    pub fn bit_width(self) -> u64 {
        match self {
            Self::F4 => 4,
            Self::F6E2M3 | Self::F6E3M2 => 6,
            Self::Bool
            | Self::U8
            | Self::I8
            | Self::F8E4M3
            | Self::F8E5M2
            | Self::F8E8M0
            | Self::F8E4M3Fnuz
            | Self::F8E5M2Fnuz => 8,
            Self::I16 | Self::U16 | Self::F16 | Self::BF16 => 16,
            Self::I32 | Self::U32 | Self::F32 => 32,
            Self::I64 | Self::U64 | Self::F64 | Self::C64 => 64,
        }
    }
}

/// Upper bound on requested live heap bytes, including the input H. A completed
/// tensor needs >40 JSON bytes, a metadata entry >=5, and a dimension >=1.
/// The three vectors (<=80, 32, and 8 bytes per item respectively on 64-bit)
/// double explicitly, so even old plus new backing stores cost <=3 times item
/// count. Stored strings together fit their raw spans. The fixed allowance
/// covers the first array entries. The sorts operate in place.
pub(super) fn header_workspace_bound(header_len: usize) -> Option<usize> {
    if header_len as u64 > MAX_HEADER_BYTES {
        return None;
    }
    header_len.checked_mul(64)?.checked_add(4096)
}

// No serialized count can request allocation. Each new item has already been
// parsed from actual bytes; requesting explicit doubling also bounds peak growth.
fn push<T>(out: &mut Vec<T>, value: T) -> Result<(), ShardError> {
    if out.len() == out.capacity() {
        out.try_reserve_exact(out.len().max(1))
            .map_err(|_| ShardError::MemoryLimit)?;
    }
    out.push(value);
    Ok(())
}

pub(super) fn parse_header(bytes: &[u8], data_len: u64) -> Result<Vec<TensorInfo>, ShardError> {
    if bytes.len() as u64 > MAX_HEADER_BYTES {
        return Err(invalid("unsupported header length"));
    }
    header_workspace_bound(bytes.len()).ok_or(ShardError::MemoryLimit)?;
    if bytes.first() != Some(&b'{') {
        return Err(invalid("header must start with an object"));
    }
    let text = std::str::from_utf8(bytes).map_err(|_| invalid("invalid UTF-8 header"))?;
    let mut json = Json(text);
    let mut tensors = Vec::new();
    let mut metadata_seen = false;
    json.members('{', '}', |json| {
        let name = json.string()?;
        json.expect(':')?;
        if name == "__metadata__" {
            if metadata_seen {
                return Err(invalid("duplicate metadata object"));
            }
            metadata_seen = true;
            let mut keys = Vec::new();
            json.members('{', '}', |json| {
                let key = json.string()?;
                json.expect(':')?;
                json.string()?; // Values must be strings, even though they are not retained.
                push(&mut keys, key)
            })?;
            keys.sort_unstable();
            if keys.windows(2).any(|p| p[0] == p[1]) {
                return Err(invalid("duplicate metadata key"));
            }
            Ok(())
        } else {
            let name = match name {
                Cow::Owned(decoded) => decoded,
                Cow::Borrowed(raw) => {
                    let mut owned = String::new();
                    owned
                        .try_reserve_exact(raw.len())
                        .map_err(|_| ShardError::MemoryLimit)?;
                    owned.push_str(raw);
                    owned
                }
            };
            let info = tensor(json, name)?;
            push(&mut tensors, info)
        }
    })?;
    if !json.0.bytes().all(|b| b == b' ') {
        return Err(invalid("invalid header padding"));
    }

    // Empty spans at a boundary precede a nonempty span with the same start.
    tensors.sort_unstable_by_key(|t| (t.start, t.end));
    let mut next = 0;
    for t in &tensors {
        if t.start != next {
            return Err(invalid("tensor ranges overlap or leave a hole"));
        }
        next = t.end;
    }
    if next != data_len {
        return Err(invalid("tensor ranges must cover the data buffer"));
    }
    tensors.sort_unstable_by(|a, b| a.name.cmp(&b.name));
    if tensors.windows(2).any(|p| p[0].name == p[1].name) {
        return Err(invalid("duplicate tensor name"));
    }
    Ok(tensors)
}

fn tensor(json: &mut Json<'_>, name: String) -> Result<TensorInfo, ShardError> {
    let (mut dtype, mut shape, mut offsets) = (None, None, None);
    json.members('{', '}', |json| {
        let key = json.string()?;
        json.expect(':')?;
        match key.as_ref() {
            "dtype" if dtype.is_none() => dtype = Some(TensorDtype::parse(&json.string()?)?),
            "shape" if shape.is_none() => {
                let mut dims = Vec::new();
                json.members('[', ']', |json| push(&mut dims, json.uint()?))?;
                shape = Some(dims);
            }
            "data_offsets" if offsets.is_none() => {
                json.expect('[')?;
                let start = json.uint()?;
                json.expect(',')?;
                let end = json.uint()?;
                json.expect(']')?;
                offsets = Some((start, end));
            }
            _ => return Err(invalid("unknown or duplicate tensor field")),
        }
        Ok(())
    })?;
    let dtype = dtype.ok_or_else(|| invalid("missing tensor dtype"))?;
    let shape = shape.ok_or_else(|| invalid("missing tensor shape"))?;
    let (start, end) = offsets.ok_or_else(|| invalid("missing tensor offsets"))?;
    // Empty tensors still expose their dimension strides to consumers. Bound
    // the product of nonzero dimensions regardless of where a zero appears.
    let extent = shape
        .iter()
        .filter(|&&d| d != 0)
        .try_fold(dtype.bit_width(), |bits, &d| bits.checked_mul(d))
        .ok_or_else(|| invalid("tensor bit extent overflows u64"))?;
    let bits = if shape.contains(&0) { 0 } else { extent };
    if bits % 8 != 0 {
        return Err(invalid("packed tensor ends inside a byte"));
    }
    if end.checked_sub(start) != Some(bits / 8) {
        return Err(invalid("tensor byte extent disagrees with shape and dtype"));
    }
    Ok(TensorInfo {
        name,
        dtype,
        shape,
        start,
        end,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(dtype: &str, dims: &str, offsets: &str) -> String {
        format!(r#"{{"shape":{dims},"data_offsets":{offsets},"dtype":"{dtype}"}}"#)
    }

    fn single(
        d: &str,
        shape: &str,
        offsets: &str,
        len: u64,
    ) -> Result<Vec<TensorInfo>, ShardError> {
        let header = format!(r#"{{"a":{}}}"#, field(d, shape, offsets));
        parse_header(header.as_bytes(), len)
    }

    #[test]
    fn unordered_tensor_records_unicode_names_and_empty_spans() {
        let text = r#"{"é𐐷":{"dtype":"BF16","data_offsets":[1,5],"shape":[1,2]},
          "__metadata__":{"\u96ea":"q\n\/\\\"","n":"\ud83c\udf31"},
          "s":{"data_offsets":[0,1],"shape":[],"dtype":"I8"},
          "e\ud801\udc37":{"dtype":"U16","shape":[2,0,9],"data_offsets":[1,1]},
          "":{"dtype":"F32","shape":[0],"data_offsets":[5,5]}}  "#;
        let records = parse_header(text.as_bytes(), 5).unwrap();
        assert_eq!(
            records.iter().map(|t| t.name.as_str()).collect::<Vec<_>>(),
            ["", "e𐐷", "s", "é𐐷"]
        );
        assert_eq!(
            (
                records[1].start,
                records[1].end,
                records[1].shape.as_slice()
            ),
            (1, 1, &[2, 0, 9][..])
        );
        assert_eq!(records[2].shape, []);
        assert_eq!(
            (records[3].dtype, records[3].start, records[3].end),
            (TensorDtype::BF16, 1, 5)
        );
        assert!(parse_header(b"{} ", 0).unwrap().is_empty());
        assert!(parse_header(b"{}", 1).is_err());
    }

    #[test]
    fn shape_bytes_and_complete_interval_partition_are_checked_in_u64() {
        for (dtype, width) in [
            ("BOOL", 1),
            ("I8", 1),
            ("U8", 1),
            ("F8_E4M3", 1),
            ("F8_E5M2", 1),
            ("F8_E8M0", 1),
            ("F8_E4M3FNUZ", 1),
            ("F8_E5M2FNUZ", 1),
            ("I16", 2),
            ("U16", 2),
            ("F16", 2),
            ("BF16", 2),
            ("I32", 4),
            ("U32", 4),
            ("F32", 4),
            ("I64", 8),
            ("U64", 8),
            ("F64", 8),
            ("C64", 8),
        ] {
            let bytes = 6 * width;
            let info = single(dtype, "[3,2]", &format!("[0,{bytes}]"), bytes).unwrap();
            assert_eq!(info[0].dtype.bit_width(), width * 8);
        }
        for (dtype, bits, shape, bytes) in [
            ("F4", 4, "[2]", 1),
            ("F6_E2M3", 6, "[2,2]", 3),
            ("F6_E3M2", 6, "[4]", 3),
            ("F4", 4, "[0,3]", 0),
        ] {
            let info = single(dtype, shape, &format!("[0,{bytes}]"), bytes).unwrap();
            assert_eq!(info[0].dtype.bit_width(), bits);
        }
        // Large data can be described without allocating its contents.
        assert!(single("I8", "[4294967297]", "[0,4294967297]", 4_294_967_297).is_ok());
        for (dtype, shape, offsets, len) in [
            ("F4", "[1]", "[0,1]", 1),
            ("F6_E2M3", "[2]", "[0,1]", 1),
            ("F6_E3M2", "[]", "[0,1]", 1),
            ("I8", "[0,18446744073709551615,2]", "[0,0]", 0),
            ("I8", "[18446744073709551615,0,2]", "[0,0]", 0),
            ("OTHER", "[1]", "[0,1]", 1),
            ("I8", "[18446744073709551615,2]", "[0,0]", 0),
            ("F32", "[18446744073709551615]", "[0,0]", 0),
            ("I8", "[18446744073709551616]", "[0,0]", 0),
            ("I8", "[0]", "[1,0]", 0),
            ("I16", "[2]", "[0,2]", 2),
            ("I8", "[]", "[1,2]", 2),
            ("F32", "[]", "[0,4]", 5),
        ] {
            assert!(
                single(dtype, shape, offsets, len).is_err(),
                "{dtype} {shape} {offsets}"
            );
        }
        let first = field("I8", "[2]", "[0,2]");
        for (second, len) in [("[1,3]", 3), ("[3,5]", 5), ("[0,2]", 2)] {
            let other = field("I8", "[2]", second);
            let header = format!(r#"{{"a":{first},"b":{other}}}"#);
            assert!(parse_header(header.as_bytes(), len).is_err());
        }
    }

    #[test]
    fn normalized_duplicate_keys_and_invalid_strings_are_rejected() {
        let tensor = field("U8", "[0]", "[0,0]");
        for (a, b) in [("X", r"\u0058"), ("𝄞", r"\uD834\uDD1E")] {
            let tensors = format!(r#"{{"{a}":{tensor},"{b}":{tensor}}}"#);
            let metadata = format!(r#"{{"__metadata__":{{"{a}":"x","{b}":"y"}}}}"#);
            assert!(parse_header(tensors.as_bytes(), 0).is_err());
            assert!(parse_header(metadata.as_bytes(), 0).is_err());
        }
        for bad in [
            r#"{"__metadata__":{},"__metad\u0061ta__":{}}"#,
            r#"{"__metadata__":{"\uD800":"x"}}"#,
            r#"{"__metadata__":{"a":"\uDE00"}}"#,
            r#"{"__metadata__":{"a":"\uD800\u0000"}}"#,
            r#"{"__metadata__":{"a":"\u110x"}}"#,
            r#"{"__metadata__":{"a":"\x20"}}"#,
            r#"{"__metadata__":{"a":1}}"#,
            "{\"__metadata__\":{\"a\":\"\n\"}}",
        ] {
            assert!(parse_header(bad.as_bytes(), 0).is_err());
        }
        assert!(parse_header(b"{\"\xff\":{}}", 0).is_err());
    }

    #[test]
    fn debug_omits_checkpoint_names_shapes_and_offsets() {
        let header = br#"{"never-print-this-checkpoint-name":{"dtype":"BF16","shape":[234],"data_offsets":[0,468]}}"#;
        let info = parse_header(header, 468).unwrap();
        assert_eq!(format!("{:?}", info[0]), "TensorInfo { .. }");
    }

    #[test]
    fn exact_json_grammar_and_workspace_admission() {
        for bad in [
            " {}",
            "{}\n",
            "{}{}",
            r#"{"x":{}}"#,
            r#"{"x":{"dtype":"U8"}}"#,
            r#"{"x":{"dtype":"U8","dtyp\u0065":"U8","shape":[],"data_offsets":[0,1]}}"#,
            r#"{"x":{"dtype":"U8","shape":[],"shape":[],"data_offsets":[0,1]}}"#,
            r#"{"x":{"dtype":"U8","shape":[],"data_offsets":[0,1],"extra":1}}"#,
            r#"{"x":{"dtype":"U8","shape":[00],"data_offsets":[0,1]}}"#,
            r#"{"x":{"dtype":"U8","shape":[-1],"data_offsets":[0,1]}}"#,
            r#"{"x":{"dtype":"U8","shape":[1e0],"data_offsets":[0,1]}}"#,
            r#"{"x":{"dtype":"U8","shape":[1,],"data_offsets":[0,1]}}"#,
            r#"{"x":{"dtype":"U8","shape":[],"data_offsets":[0,1,2]}}"#,
            r#"{"x":{"dtype":"U8","shape":[],"data_offsets":[0,1]},}"#,
            r#"{"__metadata__":{"x":{"nested":[]}}}"#,
        ] {
            assert!(parse_header(bad.as_bytes(), 1).is_err(), "{bad}");
        }
        assert!(std::mem::size_of::<TensorInfo>() <= 80);
        assert!(std::mem::size_of::<Cow<'_, str>>() <= 32);
        assert_eq!(header_workspace_bound(1024), Some(64 * 1024 + 4096));
        assert_eq!(header_workspace_bound(100_000_001), None);
    }
}
