#include "oboro_ffi.h"

#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static void put_le(uint8_t *dst, uint64_t value, size_t width) {
    for (size_t i = 0; i < width; ++i) {
        dst[i] = (uint8_t)(value >> (8 * i));
    }
}

static uint8_t *copy(oboro_session_t session, uint32_t kind, size_t *size) {
    assert(oboro_bridge_v1_copy_artifact(session, kind, NULL, 0, size) == 0);
    assert(*size > 1);
    uint8_t *bytes = malloc(*size);
    assert(bytes != NULL);
    memset(bytes, 0x5a, *size);
    size_t written = 0;
    assert(oboro_bridge_v1_copy_artifact(session, kind, bytes, 1, &written) == OBORO_FFI_004);
    assert(written == *size && bytes[0] == 0x5a);
    assert(oboro_bridge_v1_copy_artifact(session, kind, bytes, *size, &written) == 0);
    assert(written == *size);
    return bytes;
}

int main(void) {
    int8_t weights[512];
    int16_t expected[32];
    uint8_t trace[212] = {'O','B','T','R',1,1,0,0};
    uint8_t digest[64];
    const char hex[] =
        "35aaff3eddeac5fa0639b3356f3b161dbf6ebd526d07413a54da83df6b9f2707"
        "01fb5053a5dfe9d6e36a6ced8623f596d8e428fe7939d0c88a2ea572d87ccc63";
    for (size_t i = 0; i < 64; ++i) {
        char pair[3] = {hex[2*i], hex[2*i+1], 0};
        digest[i] = (uint8_t)strtoul(pair, NULL, 16);
    }
    for (int i = 0; i < 512; ++i) {
        weights[i] = (int8_t)(((29*i - 113 + 240) % 240) - 120);
    }
    put_le(trace + 8, 16, 4);
    put_le(trace + 12, 32, 4);
    for (int k = 0; k < 32; ++k) {
        expected[k] = (int16_t)(257*(k%16) - 4000);
        put_le(trace + 16 + 2*k, (uint16_t)expected[k], 2);
    }
    int64_t best = INT64_MIN;
    unsigned winner = 0;
    for (unsigned j = 0; j < 16; ++j) {
        int64_t score = 0;
        for (unsigned k = 0; k < 32; ++k) {
            score += (int64_t)weights[32*j + k] * expected[k];
        }
        put_le(trace + 80 + 8*j, (uint64_t)score, 8);
        if (score > best) {
            best = score;
            winner = j;
        }
    }
    assert(winner == 3 && best == 1087360);
    put_le(trace + 208, winner, 4);

    oboro_session_t session = 0;
    assert(oboro_bridge_v1_session_new(OBORO_MODE_PUBLIC_FIXTURE, NULL, 512,
        expected, 32, digest, 64, &session) == OBORO_FFI_001);
    assert(oboro_bridge_v1_session_new(OBORO_MODE_PUBLIC_FIXTURE, weights, 511,
        expected, 32, digest, 64, &session) == OBORO_FFI_001);
    assert(oboro_bridge_v1_session_new(OBORO_MODE_STRICT, weights, 512,
        expected, 32, digest, 64, &session) == 10013);
    assert(oboro_bridge_v1_session_new(OBORO_MODE_PUBLIC_FIXTURE, weights, 512,
        expected, 32, digest, 64, &session) == 0);
    assert(session != 0);

    size_t m, s, p;
    uint8_t *manifest = copy(session, OBORO_ARTIFACT_MANIFEST, &m);
    uint8_t *statement = copy(session, OBORO_ARTIFACT_STATEMENT, &s);
    assert(oboro_bridge_v1_prove_batch(session) == OBORO_FFI_003);
    trace[208] = 4;
    assert(oboro_bridge_v1_push_layer_trace(session, trace, sizeof trace) == 9004);
    trace[208] = (uint8_t)winner;
    assert(oboro_bridge_v1_push_layer_trace(session, trace, sizeof trace) == 0);
    assert(oboro_bridge_v1_push_layer_trace(session, trace, sizeof trace) == OBORO_FFI_003);
    assert(oboro_bridge_v1_prove_batch(session) == 0);
    uint8_t *proof = copy(session, OBORO_ARTIFACT_PROOF, &p);
    assert(oboro_bridge_v1_session_free(session) == 0);
    assert(oboro_bridge_v1_session_free(session) == OBORO_FFI_002);

    oboro_verify_report_t report = {0};
    assert(oboro_verify_obp(manifest, m, statement, s, proof, p, &report) == 10013);
    assert(oboro_verify_public_fixture_obp(manifest, m, statement, s, proof, p, &report) == 0);
    assert(report.verified_queries == 872 && report.proof_bytes == p);
    assert(report.pq_qrom_bits >= 128.0);
    free(proof);
    free(statement);
    free(manifest);
    return 0;
}
