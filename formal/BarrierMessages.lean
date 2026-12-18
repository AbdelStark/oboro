import DrawReplay
import BarrierStream

/-! Byte agreement for the recursive root and symbol calls. These
are complete oracle inputs, before hashing and transcript framing. -/
namespace BarrierMessages
open FieldStream (put Block Tape)
open ChallengeFrames (digest)
open ChallengeReplay (key fits log)
open JointInputs (History)
open WireOctets (view)
open ExpansionMasks (octets)
open M31Tower (E16)
open ColumnCells (cells)
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

theorem descriptor (src i rows cols blowup count : ℕ) :
    view (BarrierStream.descriptor src i rows cols blowup count) =
      PcsFrames.descriptor src i rows cols blowup count := by
  simp only [BarrierStream.descriptor,WireOctets.append,WireOctets.stored,
    PcsFrames.descriptor,octets,List.flatMap_cons,List.flatMap_nil,List.append_nil,
    List.append_assoc]
  rfl

theorem header (src first : ℕ) (i : Fin 3) :
    view (BarrierStream.header src first i) = PcsFrames.head src first i := by
  have tag : view "OBORO-PUBLIC-RECURSIVE-V1".toUTF8 =
      octets ("OBORO-PUBLIC-RECURSIVE-V1".toList.map Char.toNat) := by decide +kernel
  simp only [BarrierStream.header,WireOctets.append,WireOctets.stored,descriptor,tag,
    PcsFrames.head,octets,List.flatMap_cons,List.flatMap_nil,List.append_nil,List.append_assoc]
  rfl

variable {src first n : ℕ} {i : Fin 3} {old new root syms : Block}
    {data values : ByteArray} {l : Tape} {db : History}

theorem transition :
    view (BarrierStream.transition src first i old new data) =
      PcsFrames.transition src first i (digest old) (digest new) (view data) := by
  simp only [BarrierStream.transition,WireOctets.append,header,ChallengeFrames.block,
    PcsFrames.transition,List.append_assoc]

theorem symbols {vs : Fin n → E16} (eq : view values = cells (List.ofFn vs)) :
    view (BarrierStream.symbols i n values) = PcsSymbols.encoded i vs := by
  simp only [BarrierStream.symbols,WireOctets.append,WireOctets.stored,eq,
    PcsSymbols.encoded,PcsFrames.symbolHead,octets,List.flatMap_cons,List.flatMap_nil,
    List.append_nil,List.append_assoc]
  rfl

theorem terminal {coeff : Fin 64 → E16} (eq : view values = cells (List.ofFn coeff)) :
    view (BarrierStream.terminal src old data values) =
      PcsFrames.terminal src (digest old) (view data) coeff := by
  have tag : view "OBORO-PUBLIC-CIRCLE-TERMINAL-V1".toUTF8 =
      octets ("OBORO-PUBLIC-CIRCLE-TERMINAL-V1".toList.map Char.toNat) := by decide +kernel
  simp only [BarrierStream.terminal,WireOctets.append,WireOctets.stored,eq,tag,
    PcsFrames.terminal,PcsFrames.finalHead,octets,List.flatMap_cons,List.flatMap_nil,
    List.append_nil,List.append_assoc,ChallengeFrames.block]
  rfl

/-- Only tag and length checks and ordinary log membership enter here.
The caller identifies the state and the symbols with its computed values. -/
theorem linked {vs : Fin n → E16} (eq : view values = cells (List.ofFn vs))
    (ok : BarrierStream.step src first i old new data n values root syms = some l)
    (room : fits l) (sub : log l ⊆ db) :
    let a := key (BarrierStream.transition src first i old new data)
    let b := key (BarrierStream.symbols i n values)
    a.val = PcsFrames.transition src first i (digest old) (digest new) (view data) ∧
    (a,digest root) ∈ db ∧ b.val = PcsSymbols.encoded i vs ∧ (b,digest syms) ∈ db := by
  obtain ⟨rfl,_⟩ := BarrierStream.stepped ok
  refine ⟨(ChallengeReplay.at_key (room _ (.head _))).trans transition,
    sub (.head _), (ChallengeReplay.at_key (room _ (.tail _ (.head _)))).trans
      (symbols eq),sub (.tail _ (.head _))⟩

theorem last {coeff : Fin 64 → E16} (eq : view values = cells (List.ofFn coeff))
    (ok : BarrierStream.finish src old data values root = some l)
    (room : fits l) (sub : log l ⊆ db) :
    let a := key (BarrierStream.terminal src old data values)
    a.val = PcsFrames.terminal src (digest old) (view data) coeff ∧ (a,digest root) ∈ db := by
  obtain ⟨rfl,_⟩ := BarrierStream.finished ok
  exact ⟨(ChallengeReplay.at_key (room _ (.head _))).trans (terminal eq),sub (.head _)⟩

end
end BarrierMessages
