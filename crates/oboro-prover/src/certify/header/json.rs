//! Fixed-depth JSON cursor for the SafeTensors header grammar.

use super::{invalid, ShardError};
use std::borrow::Cow;

pub(super) struct Json<'a>(pub(super) &'a str);

impl<'a> Json<'a> {
    fn whitespace(&mut self) {
        self.0 = self.0.trim_start_matches([' ', '\n', '\r', '\t']);
    }

    fn take(&mut self, token: char) -> bool {
        self.whitespace();
        if let Some(rest) = self.0.strip_prefix(token) {
            self.0 = rest;
            true
        } else {
            false
        }
    }

    pub(super) fn expect(&mut self, token: char) -> Result<(), ShardError> {
        if self.take(token) {
            Ok(())
        } else {
            Err(invalid("unexpected JSON token"))
        }
    }

    /// The caller selects a specific, statically bounded grammar for members.
    pub(super) fn members(
        &mut self,
        open: char,
        close: char,
        mut item: impl FnMut(&mut Self) -> Result<(), ShardError>,
    ) -> Result<(), ShardError> {
        self.expect(open)?;
        if self.take(close) {
            return Ok(());
        }
        loop {
            item(self)?;
            if self.take(close) {
                return Ok(());
            }
            self.expect(',')?;
        }
    }

    pub(super) fn uint(&mut self) -> Result<u64, ShardError> {
        self.whitespace();
        let count = self.0.bytes().take_while(u8::is_ascii_digit).count();
        let (digits, rest) = self.0.split_at(count);
        if count == 0 || (count > 1 && digits.starts_with('0')) {
            return Err(invalid("expected an unsigned JSON integer"));
        }
        self.0 = rest;
        digits
            .parse::<u64>()
            .map_err(|_| invalid("integer outside u64"))
    }

    pub(super) fn string(&mut self) -> Result<Cow<'a, str>, ShardError> {
        self.expect('"')?;
        let source = self.0;
        let mut escape = false;
        let mut needs_decoding = false;
        for (i, c) in source.char_indices() {
            if c < ' ' {
                return Err(invalid("control character in JSON string"));
            }
            if escape {
                escape = false;
            } else if c == '\\' {
                escape = true;
                needs_decoding = true;
            } else if c == '"' {
                self.0 = &source[i + 1..];
                let raw = &source[..i];
                return if needs_decoding {
                    Ok(Cow::Owned(unescape(raw)?))
                } else {
                    Ok(Cow::Borrowed(raw))
                };
            }
        }
        Err(invalid("unterminated JSON string"))
    }
}

fn code_unit(chars: &mut std::str::Chars<'_>) -> Result<u16, ShardError> {
    let mut unit = 0u16;
    for _ in 0..4 {
        let digit = chars
            .next()
            .and_then(|c| c.to_digit(16))
            .ok_or_else(|| invalid("invalid Unicode escape"))?;
        unit = (unit << 4) | digit as u16;
    }
    Ok(unit)
}

fn unescape(raw: &str) -> Result<String, ShardError> {
    // Every JSON escape consumes at least as many source bytes as its UTF-8 output.
    let mut result = String::new();
    result
        .try_reserve_exact(raw.len())
        .map_err(|_| ShardError::MemoryLimit)?;
    let mut chars = raw.chars();
    while let Some(c) = chars.next() {
        let decoded = if c != '\\' {
            c
        } else {
            match chars.next() {
                Some(quote @ ('"' | '\\' | '/')) => quote,
                Some('b') => '\u{8}',
                Some('f') => '\u{c}',
                Some('n') => '\n',
                Some('r') => '\r',
                Some('t') => '\t',
                Some('u') => {
                    let first = code_unit(&mut chars)?;
                    let code = if (0xd800..=0xdbff).contains(&first) {
                        if chars.next() != Some('\\') || chars.next() != Some('u') {
                            return Err(invalid("unpaired high surrogate"));
                        }
                        let low = code_unit(&mut chars)?;
                        if !(0xdc00..=0xdfff).contains(&low) {
                            return Err(invalid("invalid low surrogate"));
                        }
                        0x10000 + (u32::from(first - 0xd800) << 10) + u32::from(low - 0xdc00)
                    } else {
                        u32::from(first)
                    };
                    char::from_u32(code).ok_or_else(|| invalid("invalid Unicode scalar"))?
                }
                _ => return Err(invalid("invalid JSON escape")),
            }
        };
        result.push(decoded);
    }
    Ok(result)
}
