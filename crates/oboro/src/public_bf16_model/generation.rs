//! Canonical request and output authorization for public BOS/Hello greedy continuations.
use super::*;
use oboro_core::{sha512, WireCursor};

const PROMPT: [u32; 2] = [128000, 9906];
const HEADER: &[u8; 8] = b"OBGC\x01\0\0\0";
pub const MAX_GENERATION_REQUEST_BYTES: usize = 16 + 4 * (PROMPT.len() + 31);

/// The complete ordered prompt and reply, including the last predicted token.
/// Only the first T words (all but the last) are evaluated by the graph.
pub struct GenerationRequest {
    tokens: Vec<u32>,
}

impl GenerationRequest {
    pub fn new(prompt: &[u32], requested: usize, reply: &[u32]) -> Result<Self, OboroError> {
        if prompt != PROMPT || !matches!(requested, 7 | 31) || reply.len() != requested {
            return Err(invalid("wrong generation prompt or requested reply length"));
        }
        let vocabulary = crate::llama3_1_8b().vocab_size;
        if reply.iter().any(|&t| t as usize >= vocabulary) {
            return Err(invalid(
                "generation contains a token outside the registered vocabulary",
            ));
        }
        Ok(Self {
            tokens: [prompt, reply].concat(),
        })
    }

    pub fn inputs(&self) -> &[u32] {
        &self.tokens[..self.tokens.len() - 1]
    }

    pub fn reply(&self) -> &[u32] {
        &self.tokens[PROMPT.len()..]
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(16 + 4 * self.tokens.len());
        bytes.extend(HEADER);
        bytes.extend((PROMPT.len() as u32).to_le_bytes());
        bytes.extend((self.reply().len() as u32).to_le_bytes());
        for token in &self.tokens {
            bytes.extend(token.to_le_bytes());
        }
        bytes
    }

    pub fn digest(&self) -> [u8; 64] {
        sha512(&self.encode())
    }

    pub fn decode(bytes: &[u8], requested: usize, pin: [u8; 64]) -> Result<Self, OboroError> {
        if !matches!(requested, 7 | 31)
            || bytes.len() != 16 + 4 * (PROMPT.len() + requested)
            || sha512(bytes) != pin
        {
            return Err(invalid("wrong generation request length or digest"));
        }
        let mut r = WireCursor::new(bytes);
        if r.read_exact(8)? != HEADER
            || r.read_u32()? != PROMPT.len() as u32
            || r.read_u32()? != requested as u32
        {
            return Err(invalid("invalid generation request header or extent"));
        }
        let prompt = [r.read_u32()?, r.read_u32()?];
        let reply = (0..requested)
            .map(|_| r.read_u32())
            .collect::<Result<Vec<_>, _>>()?;
        Self::new(&prompt, requested, &reply)
    }

    pub(super) fn cohort_digest(&self, registry_sha512: [u8; 64]) -> [u8; 64] {
        let mut hash = Sha512::new();
        hash.update(b"OBORO-llama31-joint-greedy-generation-v1");
        hash.update(&registry_sha512);
        hash.update(&self.digest());
        hash.finalize()
    }

    pub(super) fn check_expected_winners(&self, winners: &[u32]) -> Result<(), OboroError> {
        if winners.len() != self.inputs().len()
            || winners[0] as usize >= crate::llama3_1_8b().vocab_size
            || winners[1..] != *self.reply()
        {
            return Err(invalid(
                "independent greedy tokens differ from requested continuation",
            ));
        }
        Ok(())
    }

    pub(super) fn check_feedback(&self, position: usize, winner: u32) -> Result<(), OboroError> {
        // The user supplies both prompt tokens. At and after the last prompt
        // position, the full head's winner must equal the corresponding reply word.
        if position >= self.inputs().len()
            || (position >= PROMPT.len() - 1 && self.tokens[position + 1] != winner)
        {
            return Err(invalid(
                "greedy token differs from the next generation word",
            ));
        }
        Ok(())
    }

    pub(super) fn check_result(
        &self,
        position: usize,
        result: &SingletonResult,
        winner: u32,
        logits_sha512: [u8; 64],
    ) -> Result<(), OboroError> {
        check_served_token(result, winner)?;
        self.check_feedback(position, result.token_id)?;
        let mut hash = Sha512::new();
        crate::public_bf16_singleton::write_words(&mut hash, &result.logits);
        if hash.finalize() != logits_sha512 {
            return Err(invalid(
                "full vocabulary logits differ from independent generation pin",
            ));
        }
        Ok(())
    }
}

impl ModelRegistry {
    pub fn generation_context(
        &self,
        request: &GenerationRequest,
        slot: u32,
        offset: u32,
    ) -> Result<PublicProjectionContext, OboroError> {
        self.registered_tile_context(request.cohort_digest(self.digest()), slot, offset)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn token_only_feedback_compares_every_reply_including_the_final_prediction() {
        let reply = [41, 5, 72, 81, 19, 21, 12];
        let request = GenerationRequest::new(&PROMPT, 7, &reply).unwrap();
        request.check_feedback(0, 99).unwrap(); // second prompt word is not a prediction
        for (i, &token) in reply.iter().enumerate() {
            request.check_feedback(i + 1, token).unwrap();
            assert!(request.check_feedback(i + 1, token + 1).is_err());
        }
        assert!(request.check_feedback(8, 12).is_err());
    }

    #[test]
    fn actual_head_winner_and_all_logit_words_must_match_each_ordered_pin() {
        let reply = [1, 2, 3, 4, 5, 6, 7];
        let req = GenerationRequest::new(&PROMPT, 7, &reply).unwrap();
        let hex = |d: [u8; 64]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
        assert_eq!(hex(req.digest()), "65559d60d6d6d5f817821ce4a52a23bba26125300e72b7ad9f00a08825fbca7234b87749dab39dd75eb5bfdecf3a9badaf8f120a5c15ec755656e198a38e6132");
        assert_eq!(hex(req.cohort_digest([5;64])), "8ef7417f07430636438af281ef605cfe0f40cc0d1431c52814d705f44585a1d34f274aa749f422ae1d0bec69b1e6166a77a4026e3d4c5f23ad4ea6a1dd76dcf9");
        assert_ne!(req.cohort_digest([6; 64]), req.cohort_digest([5; 64]));
        let winners = [100, 1, 2, 3, 4, 5, 6, 7]; // The second prompt word is externally supplied.
        req.check_expected_winners(&winners).unwrap();
        let mut swapped = winners;
        swapped.swap(3, 4);
        assert!(req.check_expected_winners(&swapped).is_err());
        assert!(req.check_expected_winners(&winners[..7]).is_err());
        let mut logits = vec![0; 128256];
        logits[3] = 0x3f80;
        let pin = sha512(
            &logits
                .iter()
                .flat_map(|&w: &u16| w.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        let mut result = SingletonResult {
            token_id: 3,
            logits,
            blocks: Vec::new(),
        };
        req.check_result(3, &result, 3, pin).unwrap();
        assert!(req.check_result(4, &result, 3, pin).is_err()); // Valid winner for a different append.
        assert!(req.check_result(3, &result, 8, pin).is_err());
        *result.logits.last_mut().unwrap() = 0x8000; // Argmax and its word are unchanged.
        assert!(req.check_result(3, &result, 3, pin).is_err());
    }
}
