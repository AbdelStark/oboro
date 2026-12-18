import IndexStream
import ChallengeReplay
import QueryFrames

/-! Relate the exact PCS byte preimages and eight-byte little-endian reads
to the addresses and distinct bit positions of the expansion argument. -/
namespace IndexEvents
open BitWindow
open WireOctets (view)
open ChallengeFrames (digest)
open ChallengeReplay (key)
open FieldStream (put Block)
open ExpansionMasks (blocks shape octets words)
open OracleAddress (codec)
open PcsFrames (Kind KeyAt)
open OpeningReplay (Queries Width)
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {m : Fin 4} {d : ℕ}

theorem shape_eq (i : Fin 4) :
    IndexStream.width i = Width i ∧ IndexStream.whole i = (shape i).whole ∧
    IndexStream.tail i = (shape i).tail := by
  fin_cases i <;> decide +kernel

theorem word (hd : d ≤ 8) (b : Block) (i : Fin d) :
    little b.val (8*i.val) 8 = (words hd (le_refl 64) (digest b) i).val := by
  have room : 8*i.val+8 ≤ b.val.size := by rw [b.property]; omega
  have read := little_reads (8*i.val) room
  refine unique read ⟨read.room,(words hd (le_refl 64) (digest b) i).isLt,?_⟩
  intro j hj
  change (BitVec.ofBoolListLE (List.ofFn (fun k : Fin 64 =>
    digest b (ExpansionMasks.offset hd (le_refl 64) (i,k))))).toNat.testBit j = _
  rw [BitVec.testBit_toNat,BitVec.getLsbD_ofBoolListLE,List.getD_eq_getElem?_getD,
    List.getElem?_eq_getElem (by rw [List.length_ofFn];exact hj),List.getElem_ofFn]
  change bit b.val (64*i.val+j) = bit b.val (8*(8*i.val)+j)
  congr 1
  omega

theorem masked (hd : d ≤ 8) (b : Block) :
    IndexStream.picks m d b =
    (List.ofFn (words hd (shape m).word (digest b))).map Fin.val := by
  rw [IndexStream.picks,List.map_ofFn]
  apply congrArg List.ofFn
  funext i
  rw [word hd b i, (shape_eq m).1]
  exact (ExpansionMasks.masked hd (shape m).word (digest b) i).symm

theorem frame (b : Block) (n : ℕ) (tag name data : ByteArray) :
    view (IndexStream.event b n tag name data) =
      (TranscriptHistory.Event.mk (digest b) n (view tag) (view name) (view data)).wire := by
  rw [IndexStream.event,WireOctets.append,WireOctets.append,WireOctets.append,
    WireOctets.append,ChallengeFrames.block,ChallengeFrames.uint]
  rw [← List.append_nil (view (FieldStream.part data))]
  simp only [List.append_assoc]
  simp only [ChallengeFrames.sized_part]
  rfl

theorem address {b : ByteArray} {e : TranscriptHistory.Event} (ok : e.valid)
    (wire : view b = e.wire) : key b = OracleAddress.frame e ok := by
  have limit := OracleAddress.fits e ok
  rw [ChallengeReplay.key,dite_eq_left (by rw [wire]; exact limit)]
  exact Subtype.ext wire

theorem root_frame (m : Fin 4) (b root : Block) (n : ℕ) :
    view (IndexStream.barrier m b n root) =
      ((Kind.root m).event (digest b) n (digest root)).wire := by
  have t : view (put 1 80 ++ put 1 m.val) = (Kind.root m).tag := by
    fin_cases m <;> decide +kernel
  have h : view (if m = 3 then "terminal-fold".toUTF8 else "interlevel-successor".toUTF8) =
      (Kind.root m).name := by fin_cases m <;> decide +kernel
  rw [IndexStream.barrier,frame,t,h,ChallengeFrames.block]
  rfl

theorem root_check (b root : Block) {n : ℕ} (limit : n+1 < 2^64) :
    let y := key (IndexStream.barrier m b n root)
    (Kind.root m).check (digest b) n y ∧ (Kind.root m).atByte y = digest root := by
  refine ((Kind.root m).exact (digest b) n (digest root) _).mpr ⟨limit,?_⟩
  rw [address ((Kind.root m).valid limit (digest root)) (root_frame m b root n)]
  rfl

theorem name (q : Queries m) (right : q.key.val.2.1 = if m = 3 then 1 else 0) :
    view (IndexStream.label m) = ExpansionMasks.label q.key.val.2.1 := by
  rw [right]
  clear right q
  fin_cases m <;> decide +kernel

theorem seed_frame (q : Queries m) {n : ℕ} (v : Block)
    (start : q.key.val.1.val = n+1) (right : q.key.val.2.1 = if m = 3 then 1 else 0) :
    KeyAt m (digest v) n (key (IndexStream.seed m v (n+1))) q.key := by
  refine ⟨q.valid,start,right,?_⟩
  apply address (OracleAddress.signal_valid q.key m (digest v))
  have t : view "pcs-queries".toUTF8 = octets ("pcs-queries".toList.map Char.toNat) := by
    decide +kernel
  rw [IndexStream.seed,frame,t,name q right,WireOctets.append,ChallengeFrames.uint,
    ChallengeFrames.uint,(shape_eq m).1,(shape_eq m).2.1,(shape_eq m).2.2,← start]
  rfl

theorem index_frame (q : Queries m) {seq n : ℕ} (b : Block)
    (pos : seq+1 = q.key.val.1.val + blocks q.key - n)
    (right : q.key.val.2.1 = if m = 3 then 1 else 0) :
    key (IndexStream.indices m b (seq+1)) = codec.addr q.key n (digest b) := by
  apply address (ExpansionMasks.valid _ _ _)
  have t : view "indices".toUTF8 = octets ("indices".toList.map Char.toNat) := by
    decide +kernel
  have one : view (put 1 m.val) = ExpansionMasks.byte q.key.val.2.2.1.val := by
    rw [q.valid.1,WireOctets.stored]
    rfl
  rw [IndexStream.indices,frame,t,name q right,pos,one]
  rfl

end
end IndexEvents
