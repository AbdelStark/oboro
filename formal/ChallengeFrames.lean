import WireOctets

/-! Byte equality of each public challenge preimage, 64-byte
answer, limb and reader in the indexed field-draw model. -/
namespace ChallengeFrames
open BitWindow
open WireOctets (view)
open FieldStream (put Block)
open FieldDraw (Phase)
open FieldPrefix (Digest)
open TranscriptHistory (u64 sized)
open M31Tower (E16)
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

def digest (b : Block) : Digest := fun i => bit b.val i.val

theorem block (b : Block) : view b.val = List.ofFn (digest b) := by
  refine List.ext_getElem (by rw [WireOctets.size,b.property,List.length_ofFn]) ?_
  intro i _ _
  rw [WireOctets.get,List.getElem_ofFn]
  rfl

theorem distinct : Function.Injective digest := by
  intro a b eq
  apply Subtype.ext
  exact WireOctets.faithful (by rw [block,block,eq])

def name : Phase → ByteArray
  | .sumcheck => "sumcheck".toUTF8
  | .batch => "pcs-interlevel-rlc".toUTF8
  | .reduce => "pcs-interlevel-sumcheck".toUTF8

theorem domain (p : Phase) : view (name p) = FieldDraw.domain p := by
  cases p <;> decide +kernel

theorem tag : view "field".toUTF8 =
    ExpansionMasks.octets ("field".toList.map Char.toNat) := by decide +kernel

theorem uint (n : ℕ) : view (put 8 n) = u64 n := WireOctets.stored 8 n

theorem sized_part (b : ByteArray) (tail : List Bool) :
    view (FieldStream.part b) ++ tail = sized (view b) tail := by
  rw [FieldStream.part,WireOctets.append,uint,sized,WireOctets.size,List.append_assoc,
    show 8*b.size/8=b.size by omega]

theorem exact_frame (p : Phase) (label : ByteArray) (prev : Block) (seq : ℕ) :
    view (FieldStream.frame (name p) label prev seq) =
      (FieldDraw.event p (view label) (digest prev) seq).wire := by
  rw [FieldStream.frame,WireOctets.append,WireOctets.append,WireOctets.append,
    WireOctets.append,block,uint]
  rw [← List.append_nil (view (FieldStream.part (name p ++ put 8 16 ++ put 8 0)))]
  simp only [List.append_assoc]
  simp only [sized_part,WireOctets.append,List.append_assoc,domain,uint,tag]
  rfl

theorem match_frame (p : Phase) (label input : ByteArray) (prev : Block) (seq : ℕ) :
    input = FieldStream.frame (name p) label prev seq ↔
      view input = (FieldDraw.event p (view label) (digest prev) seq).wire := by
  rw [← exact_frame]
  exact ⟨congrArg view,fun h => WireOctets.faithful h⟩

theorem chunk (b : Block) (i : Fin 16) :
    little b.val (4*i.val) 4 = FieldDraw.chunk (digest b) i := by
  have room : 4*i.val+4 ≤ b.val.size := by rw [b.property]; omega
  have read := little_reads (4*i.val) room
  have limit : FieldDraw.chunk (digest b) i < 2^32 := Nat.mod_lt _ (by decide)
  refine unique read ⟨read.room,limit,?_⟩
  intro j hj
  rw [FieldDraw.bit (digest b) i ⟨j,hj⟩]
  change bit b.val (32*i.val+j) = bit b.val (8*(4*i.val)+j)
  congr 1
  omega

theorem words (b : Block) :
    FieldStream.words b = List.ofFn (FieldDraw.chunk (digest b)) := by
  rw [FieldStream.words,funext (chunk b)]

theorem keep : FieldStream.candidate = FieldDraw.keep := rfl

theorem filtered (b : Block) : (FieldStream.words b).filterMap FieldStream.candidate =
    FieldPrefix.accepted (digest b) := by rw [words,keep,FieldDraw.block]

theorem wordAt {xs : List ℕ} {i : ℕ} (h : i < xs.length) (small : xs[i] < 2^32) :
    little (FieldStream.store xs) (4*i) 4 = xs[i] := by
  let pre := FieldStream.store (xs.take i)
  have size : pre.size = 4*i := by
    rw [FieldStream.store_size,List.length_take,min_eq_left h.le]
  have split : FieldStream.store xs =
      pre ++ put 4 xs[i] ++ FieldStream.store (xs.drop (i+1)) := by
    dsimp only [pre]
    rw [FieldStream.one,← FieldStream.extend,List.append_assoc,
      List.singleton_append,← List.drop_eq_getElem_cons h,List.take_append_drop]
  rw [← size]
  exact WireOctets.read_after 4 _ small split

def read (b : ByteArray) : Option E16 :=
  if h : b.size = 64 then FieldDraw.decode (FieldStream.words ⟨b,h⟩) else none

theorem stored {xs : List ℕ} (h : FieldDraw.Canonical xs) :
    read (FieldStream.store xs) = FieldDraw.decode xs := by
  have full : (FieldStream.store xs).size = 64 := by rw [FieldStream.store_size,h.1]
  rw [read,dite_eq_left full]
  congr 1
  unfold FieldStream.words
  refine List.ext_getElem (by rw [List.length_ofFn,h.1]) ?_
  intro i _ hi
  rw [List.getElem_ofFn]
  apply wordAt hi
  exact lt_trans (h.2 _ (List.getElem_mem hi)) (by decide)

theorem encoded (z : E16) :
    read (FieldStream.store (FieldDraw.encode z)) = some z := by
  rw [stored (FieldDraw.canonical z),FieldDraw.decode_encode]

theorem wire {b : ByteArray} {z : E16} (ok : read b = some z) :
    view b = List.ofFn (FieldDraw.wire z) := by
  unfold read at ok
  split at ok
  next h =>
    let w : Block := ⟨b,h⟩
    rw [words] at ok
    rw [FieldDraw.decode_wire (y := digest w) ok]
    exact block w
  next => contradiction

theorem canonical {b : ByteArray} {z : E16} (ok : read b = some z) :
    b = FieldStream.store (FieldDraw.encode z) :=
  WireOctets.faithful ((wire ok).trans (wire (encoded z)).symm)

end
end ChallengeFrames
