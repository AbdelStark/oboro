//! Text and schema-v1 JSON output for the public inspection report.

use super::{InspectDetails, InspectReport};
use oboro::core::wire::{IoBindingMode, MoeSubMode};
use oboro::{ArithmeticProfile, RegimeFlags};
use std::fmt::{Display, Write};

fn hex(bytes: &[u8; 64]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(2 * bytes.len());
    for &byte in bytes {
        out.push(char::from(HEX[usize::from(byte >> 4)]));
        out.push(char::from(HEX[usize::from(byte & 15)]));
    }
    out
}

fn profile_name(profile: ArithmeticProfile) -> &'static str {
    match profile {
        ArithmeticProfile::ExactCqis12M31WorldB => "ExactCqis12M31WorldB",
        ArithmeticProfile::ExactCqis16M31Td => "ExactCqis16M31Td",
        ArithmeticProfile::NativeFp8Ziv => "NativeFp8Ziv",
        ArithmeticProfile::NativeBf16Ziv => "NativeBf16Ziv",
        ArithmeticProfile::NativeMxfp4Ziv => "NativeMxfp4Ziv",
    }
}

fn moe_name(mode: MoeSubMode) -> &'static str {
    match mode {
        MoeSubMode::DenseNone => "DenseNone",
        MoeSubMode::MoePrivateZk => "MoePrivateZk",
        MoeSubMode::MoeActiveTouch => "MoeActiveTouch",
    }
}

fn io_name(mode: IoBindingMode) -> &'static str {
    match mode {
        IoBindingMode::PPub => "PPub",
        IoBindingMode::PZk => "PZk",
    }
}

impl InspectReport {
    pub(crate) fn render_text(&self) -> String {
        fn line(out: &mut String, label: &str, value: impl Display) {
            writeln!(out, "{label:<23} {value}").unwrap();
        }

        let mut out = String::new();
        line(&mut out, "Validation", "structural_only");
        line(&mut out, "Magic", self.magic_name());
        line(&mut out, "Version", self.version);
        line(
            &mut out,
            "Arithmetic profile",
            format_args!(
                "{} (0x{:02x})",
                profile_name(self.profile),
                self.profile as u8
            ),
        );
        let flag_names: Vec<_> = [
            (RegimeFlags::M_CACHED, "M_CACHED"),
            (RegimeFlags::B_SYNC, "B_SYNC"),
            (RegimeFlags::ACTIVE_MOE, "ACTIVE_MOE"),
            (RegimeFlags::ZK_TV0, "ZK_TV0"),
        ]
        .into_iter()
        .filter_map(|(bit, name)| self.flags.contains(bit).then_some(name))
        .collect();
        let names = if flag_names.is_empty() {
            "none".into()
        } else {
            flag_names.join(", ")
        };
        line(
            &mut out,
            "Regime flags",
            format_args!("0x{:02x} ({names})", self.flags.bits()),
        );
        line(
            &mut out,
            "Payload length",
            format_args!("{} bytes", self.payload_len),
        );
        for (id, len) in &self.sections {
            line(
                &mut out,
                &format!("Section {id} body"),
                format_args!("{len} bytes"),
            );
        }
        line(
            &mut out,
            "Model manifest digest",
            hex(&self.model_manifest_digest),
        );
        match &self.details {
            InspectDetails::Manifest { epochs_p } => {
                line(&mut out, "Epoch window", epochs_p);
                line(&mut out, "Shard map present", self.has_shard_map());
            }
            InspectDetails::PublicMatrix {
                epoch,
                public_io_digest,
                q44_segments,
            } => {
                line(&mut out, "Statement kind", "public_matrix");
                line(&mut out, "Batch size", 1);
                line(&mut out, "Epoch index", epoch);
                line(&mut out, "MoE sub-mode", "DenseNone");
                line(&mut out, "Public IO digest", hex(public_io_digest));
                line(&mut out, "Q44 segment count", q44_segments);
            }
            InspectDetails::Inference {
                batch_size,
                epoch,
                moe_mode,
                io_mode,
                private_requests,
                q44_segments,
            } => {
                line(&mut out, "Statement kind", "inference");
                line(&mut out, "Batch size", batch_size);
                line(&mut out, "Epoch index", epoch);
                line(&mut out, "MoE sub-mode", moe_name(*moe_mode));
                line(&mut out, "IO mode", io_name(*io_mode));
                if *io_mode == IoBindingMode::PZk {
                    for (i, request) in private_requests.iter().enumerate() {
                        line(
                            &mut out,
                            &format!("Request {i} padded count"),
                            request.padded_t_act,
                        );
                        line(
                            &mut out,
                            &format!("Request {i} commitment"),
                            hex(&request.io_commitment),
                        );
                    }
                }
                line(&mut out, "Q44 segment count", q44_segments);
            }
        }
        out.pop(); // The CLI terminates either report with one newline.
        out
    }

    /// JSON string values come exclusively from fixed labels or lowercase digest hex.
    pub(crate) fn render_json(&self) -> String {
        let sections = self
            .sections
            .iter()
            .map(|(id, len)| format!(r#"{{"id":{id},"body_len":{len}}}"#))
            .collect::<Vec<_>>()
            .join(",");
        let mut out = format!(
            r#"{{"schema_version":1,"validation":"structural_only","magic":"{}","version":{},"profile":"{}","profile_code":{}"#,
            self.magic_name(),
            self.version,
            profile_name(self.profile),
            self.profile as u8
        );
        write!(out, r#","regime_flags":{{"bits":{},"m_cached":{},"b_sync":{},"active_moe":{},"zk_tv0":{}}}"#,
            self.flags.bits(), self.flags.contains(RegimeFlags::M_CACHED), self.flags.contains(RegimeFlags::B_SYNC),
            self.flags.contains(RegimeFlags::ACTIVE_MOE), self.flags.contains(RegimeFlags::ZK_TV0)).unwrap();
        write!(
            out,
            r#","payload_len":{},"sections":[{sections}],"model_manifest_digest":"{}""#,
            self.payload_len,
            hex(&self.model_manifest_digest)
        )
        .unwrap();
        match &self.details {
            InspectDetails::Manifest { epochs_p } => {
                write!(
                    out,
                    r#","epochs_p":{epochs_p},"has_shard_map":{}"#,
                    self.has_shard_map()
                )
                .unwrap();
            }
            InspectDetails::PublicMatrix {
                epoch,
                public_io_digest,
                q44_segments,
            } => {
                write!(out, r#","statement_kind":"public_matrix","batch_size":1,"epoch_index":{epoch},"moe_sub_mode":"DenseNone","io_mode":null,"public_io_digest":"{}","q44_segment_count":{q44_segments}"#,
                    hex(public_io_digest)).unwrap();
            }
            InspectDetails::Inference {
                batch_size,
                epoch,
                moe_mode,
                io_mode,
                private_requests,
                q44_segments,
            } => {
                write!(out, r#","statement_kind":"inference","batch_size":{batch_size},"epoch_index":{epoch},"moe_sub_mode":"{}","io_mode":"{}","q44_segment_count":{q44_segments}"#,
                    moe_name(*moe_mode), io_name(*io_mode)).unwrap();
                if *io_mode == IoBindingMode::PZk {
                    out.push_str(r#","private_requests":["#);
                    for (i, request) in private_requests.iter().enumerate() {
                        if i != 0 {
                            out.push(',');
                        }
                        write!(
                            out,
                            r#"{{"padded_t_act":{},"io_commitment":"{}"}}"#,
                            request.padded_t_act,
                            hex(&request.io_commitment)
                        )
                        .unwrap();
                    }
                    out.push(']');
                }
            }
        }
        out.push('}');
        out
    }

    fn magic_name(&self) -> &'static str {
        match &self.magic {
            b"OBRO" => "OBRO",
            b"OBRM" => "OBRM",
            _ => unreachable!("inspection report requires a validated artifact header"),
        }
    }

    fn has_shard_map(&self) -> bool {
        self.sections.iter().any(|&(id, _)| id == 2)
    }
}
