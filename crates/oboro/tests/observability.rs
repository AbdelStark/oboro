use oboro::core::wire::{IoDescriptors, MoeSubMode, PrivateRequestIo, PublicStatement};
use oboro::core::{WireCursor, WireLimits};
use oboro::{
    ArithmeticProfile, AuditEvent, ObroHeader, ObservabilitySink, ProverMetricsSnapshot,
    ProverStage, RegimeFlags,
};
use std::sync::Mutex;

#[derive(Default)]
struct Capture(Mutex<Vec<ProverMetricsSnapshot>>);

impl ObservabilitySink for Capture {
    fn on_stage_span(&self, _: ProverStage, _: u64) {
        panic!("private snapshot emitted a timing sample");
    }

    fn on_metrics(&self, snapshot: &ProverMetricsSnapshot) {
        self.0.lock().unwrap().push(snapshot.clone());
    }

    fn on_audit(&self, _: &AuditEvent) {
        panic!("snapshot emitted an unrelated audit event");
    }
}

#[test]
fn private_io_commitments_do_not_change_the_exported_metrics() {
    let sink = Capture::default();
    let limits = WireLimits::default();
    let flags =
        RegimeFlags::from_bits_checked(RegimeFlags::ZK_TV0 | RegimeFlags::ACTIVE_MOE).unwrap();
    let header = ObroHeader::new(ArithmeticProfile::ExactCqis12M31WorldB, flags, 4096);
    for marker in [0xa5, 0x5a] {
        let statement = PublicStatement {
            session_id: [0x11; 32],
            trie_edge_id: [0x22; 32],
            e_epoch: 2,
            t_new: 1,
            t_ctx: 1024,
            t_chk: 1,
            world_b_numerator: 347_463,
            model_manifest_digest: [0x33; 64],
            ir_static_digest: [0; 64],
            lut_digest: [0; 64],
            rope_2d_root: [0; 64],
            kv_sys_root: [0; 64],
            kv_prev_root: [0; 64],
            kv_next_root: [marker; 64],
            moe_sub_mode: MoeSubMode::MoePrivateZk,
            io_descriptors: IoDescriptors::PZk(vec![PrivateRequestIo {
                io_commitment: [marker; 64],
                padded_t_act: 64,
            }]),
        };
        let body = statement.encode_section_body(&header, &limits).unwrap();
        let decoded =
            PublicStatement::decode_section_body(WireCursor::new(&body), &header, &limits).unwrap();
        ProverMetricsSnapshot::from_public_statement(&decoded, &header, &[0x44; 64], 64)
            .unwrap()
            .emit(&sink);
    }

    let snapshots = sink.0.into_inner().unwrap();
    assert_eq!(snapshots.len(), 2);
    assert_eq!(snapshots[0], snapshots[1]);
    assert_eq!(snapshots[0].world_b_margin(), Some(520_191 - 347_463));
}
