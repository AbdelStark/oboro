import ProductStream
import IndexEvents
import OpeningWire
import CompactCells

/-! Connect the absorbed raw bytes to the field words read in the
opening. A successful draw consumes the exact prefix up to the
sixteenth accepted component, including any intervening retries. -/
namespace ProductEvents
open WireOctets (view)
open ChallengeFrames (digest)
open ChallengeReplay (key log fits)
open FieldStream (Block Tape store)
open ProductStream (absorb draw data)
open ExpansionMasks (octets)
open M31Tower (E16)
open PointGrammar (Words)
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

def word (z : E16) := store (FieldDraw.encode z)

def polynomial (q : Words) := store ((List.ofFn q).flatMap FieldDraw.encode)

theorem words (l : List E16) :
    view (store (l.flatMap FieldDraw.encode)) = OpeningWire.words l := by
  induction l with
  | nil => rfl
  | cons z rest ih =>
    rw [List.flatMap_cons,FieldStream.extend,WireOctets.append,
      ChallengeFrames.wire (ChallengeFrames.encoded z),ih]
    rfl

theorem coefficients (q : Words) :
    view (polynomial q) = List.ofFn (PointGrammar.payload q) := by
  rw [polynomial,words,OpeningWire.words,List.flatMap_def,List.map_ofFn,
    CompactCells.chunks (PointGrammar.payload q)]
  congr 2
  funext i
  change List.ofFn (FieldDraw.wire (q i)) = _
  apply congrArg List.ofFn
  funext j
  rw [PointGrammar.payload]
  congr 1
  · apply congrArg q
    apply Fin.ext
    simp only [finProdFinEquiv_apply_val]
    omega
  · apply Fin.ext
    simp only [finProdFinEquiv_apply_val]
    omega

theorem frame (label value : ByteArray) (h : Block) (n : ℕ) :
    view (data "data".toUTF8 label value h n) = (TranscriptHistory.Event.mk (digest h) (n+1)
      (octets ("data".toList.map Char.toNat)) (view label) (view value)).wire := by
  rw [data,IndexEvents.frame]
  rw [show view "data".toUTF8 = octets ("data".toList.map Char.toNat) by decide +kernel]

theorem point (h : Block) (n : ℕ) (q : Words) :
    view (data "data".toUTF8 "indexed-polynomial".toUTF8 (polynomial q) h n) =
      (PointGrammar.message (digest h) n q).wire := by
  rw [frame,coefficients,show view "indexed-polynomial".toUTF8 =
    octets ("indexed-polynomial".toList.map Char.toNat) by decide +kernel]
  rfl

theorem pair (h : Block) (n : ℕ) (z : E16) :
    view (data "data".toUTF8 "indexed-round".toUTF8 (word z) h n) =
      (ProductGrammar.message (digest h) n z).wire := by
  rw [frame,word,ChallengeFrames.wire (ChallengeFrames.encoded z),
    show view "indexed-round".toUTF8 = octets ("indexed-round".toList.map Char.toNat) by decide +kernel]
  rfl

theorem terminal (h : Block) (n : ℕ) (z : E16) :
    view (data "data".toUTF8 "indexed-terminal".toUTF8 (word z) h n) =
      (TerminalGrammar.message (digest h) n z).wire := by
  rw [frame,word,ChallengeFrames.wire (ChallengeFrames.encoded z),
    show view "indexed-terminal".toUTF8 = octets ("indexed-terminal".toList.map Char.toNat) by decide +kernel]
  rfl

variable {label value : ByteArray} {prev h : Block} {n i : ℕ} {l t : Tape}

theorem absorbed {tag : ByteArray} (room : fits l) (ok : absorb tag label value prev n l = some (h,i,t)) :
    n+1 < 2^64 ∧ i = n+1 ∧ fits t ∧ l.length = 1+t.length ∧
    ∃ a : OracleAddress.Address, log l = (a,digest h)::log t ∧ a.val = view (data tag label value prev n) := by
  obtain ⟨step,rfl,rfl⟩ := ProductStream.absorbed.mp ok
  exact ⟨step,rfl,fun x hx => room x (List.mem_cons_of_mem _ hx),
    by rw [List.length_cons,Nat.add_comm],_,rfl,ChallengeReplay.at_key (room _ List.mem_cons_self)⟩

theorem drawn (phase : FieldDraw.Phase) {z : E16} (room : fits l)
    (ok : draw (ChallengeFrames.name phase) label (word z) prev n l = some (h,i,t)) :
    fits t ∧ ∃ used : Tape, l = used ++ t ∧ used ≠ [] ∧ i = n + used.length ∧
      FieldDraw.consume OracleAddress.wire phase (view label) (digest prev) n [] (log used) =
        some (z,digest h,i,[]) := by
  have sample := ProductStream.drawn.mp ok
  obtain ⟨used,e⟩ := ChallengeReplay.suffix sample
  change used ++ t = l at e
  subst l
  have r := (ChallengeReplay.round_iff (phase := phase) (label := label)
    (prev := prev) (seq := n) (taken := used) (rest := t) (answer := h) (z := z) (j := i)
    room).mp sample
  refine ⟨fun x hx => room x (List.mem_append_right _ hx),used,rfl,?_,?_,?_⟩
  · exact fun h => r.nonempty (by rw [h];rfl)
  · simpa only [log,List.length_map] using FieldDraw.counters r.frames
  · simpa only [List.append_nil] using r.read []

end
end ProductEvents
