import CheckpointReplay
import M31Tower
import ExpansionMasks

/-! The canonical Ext16M31 wire order and the retry loop of sample_field. -/

namespace FieldDraw
open FieldPrefix M31Tower CheckpointCovers
open HashDependencies (Layout)
noncomputable section

set_option maxRecDepth 8192
set_option exponentiation.threshold 512

private def quad (a b c d : F) : Q4 := ⟨⟨a,b⟩,⟨c,d⟩⟩

def join (a : Fin 16 → F) : E16 :=
  pack (quad (a 0) (a 1) (a 2) (a 3)) (quad (a 4) (a 5) (a 6) (a 7))
       (quad (a 8) (a 9) (a 10) (a 11)) (quad (a 12) (a 13) (a 14) (a 15))

/-- The order on the wire is by powers of z. The tower groups even and odd powers. -/
def split (z : E16) : Fin 16 → F :=
  let a := z.re.re
  let b := z.im.re
  let c := z.re.im
  let d := z.im.im
  ![a.re.re, a.re.im, a.im.re, a.im.im, b.re.re, b.re.im, b.im.re, b.im.im,
    c.re.re, c.re.im, c.im.re, c.im.im, d.re.re, d.re.im, d.im.re, d.im.im]

theorem unjoin (a : Fin 16 → F) : split (join a) = a := by
  funext i
  fin_cases i <;> rfl

theorem rejoin (z : E16) : join (split z) = z := rfl

def encode (z : E16) := List.ofFn (fun i => (split z i).val)

abbrev Canonical (l : List ℕ) := l.length = 16 ∧ ∀ x ∈ l, x < p

theorem canonical (z : E16) : Canonical (encode z) := by
  refine ⟨List.length_ofFn, ?_⟩
  intro x hx
  obtain ⟨i,rfl⟩ := List.mem_ofFn.mp hx
  exact ZMod.val_lt _

def vector (l : List ℕ) (h : Canonical l) : Fin 16 → F :=
  fun i => l[i.val]'(by rw [h.1]; exact i.isLt)

def decode (l : List ℕ) : Option E16 :=
  if h : Canonical l then some (join (vector l h)) else none

theorem decode_encode (z : E16) : decode (encode z) = some z := by
  have inv : vector (encode z) (canonical z) = split z := by
    funext i
    simp only [vector, encode, List.getElem_ofFn, ZMod.natCast_zmod_val]
  unfold decode
  rw [dite_eq_left (canonical z), inv, rejoin]

theorem encode_decode {l : List ℕ} {z : E16} (ok : decode l = some z) :
    encode z = l := by
  unfold decode at ok
  split at ok
  next h =>
    obtain rfl := Option.some.inj ok
    apply List.ext_getElem ((canonical _).1.trans h.1.symm)
    intro i _ hi
    simp only [encode, List.getElem_ofFn, unjoin, vector, ZMod.val_natCast]
    exact Nat.mod_eq_of_lt (h.2 _ (List.getElem_mem hi))
  next => contradiction

theorem checked (l : List ℕ) (z : E16) : decode l = some z ↔ encode z = l :=
  ⟨encode_decode, fun h => h ▸ decode_encode z⟩

theorem unique : Function.Injective encode := by
  intro z w h
  exact Option.some.inj ((decode_encode z).symm.trans (h ▸ decode_encode w))

private def number (y : Digest) := (BitVec.ofBoolListLE (List.ofFn y)).toNat

private def word (x j : ℕ) := (x / 2^(32*j)) % 2^32
def chunk (y : Digest) (i : Fin 16) := word (number y) i.val

theorem bit (y : Digest) (i : Fin 16) (j : Fin 32) :
    (chunk y i).testBit j.val = y ⟨32*i.val+j.val, by omega⟩ := by
  rw [chunk, word, Nat.testBit_mod_two_pow, decide_eq_true j.isLt, Bool.true_and,
    Nat.testBit_div_two_pow, Nat.add_comm]
  unfold number
  rw [BitVec.testBit_toNat, BitVec.getLsbD_ofBoolListLE, List.getD_eq_getElem?_getD]
  rw [List.getElem?_eq_getElem (by rw [List.length_ofFn]; omega), List.getElem_ofFn]
  rfl

def wire (z : E16) : Digest :=
  fun i => (split z ⟨i.val / 32, by omega⟩).val.testBit (i.val % 32)

theorem read (z : E16) (i : Fin 16) : chunk (wire z) i = (split z i).val := by
  apply Nat.eq_of_testBit_eq
  intro j
  by_cases hj : j < 32
  · have eq := bit (wire z) i ⟨j,hj⟩
    change (chunk (wire z) i).testBit j =
      (split z ⟨(32*i.val+j)/32, by omega⟩).val.testBit ((32*i.val+j)%32) at eq
    simpa only [show (⟨(32*i.val+j)/32, by omega⟩ : Fin 16) = i from Fin.ext (by dsimp; omega),
      show (32*i.val+j)%32 = j by omega] using eq
  · have le : 2^32 ≤ 2^j := Nat.pow_le_pow_right (by decide) (by omega)
    have small : chunk (wire z) i < 2^32 := Nat.mod_lt _ (by decide)
    have val := ZMod.val_lt (split z i)
    unfold p at val
    rw [Nat.testBit_lt_two_pow (small.trans_le le), Nat.testBit_lt_two_pow (by omega : (split z i).val < 2^j)]

def fromWire (y : Digest) := decode (List.ofFn (chunk y))

theorem wire_decode (z : E16) : fromWire (wire z) = some z := by
  simp only [fromWire, funext (read z)]
  exact decode_encode z

theorem wire_injective : Function.Injective wire := by
  intro a b h
  exact Option.some.inj ((wire_decode a).symm.trans (h ▸ wire_decode b))

theorem decode_wire {y : Digest} {z : E16} (ok : fromWire y = some z) : wire z = y := by
  have inv := encode_decode ok
  have each (i : Fin 16) : (split z i).val = chunk y i := by
    have eq := congrArg (fun l : List ℕ => l[i.val]?) inv
    simpa only [encode, List.getElem?_ofFn, i.isLt, ↓reduceDIte, Option.some.injEq] using eq
  funext k
  let i : Fin 16 := ⟨k.val/32, by omega⟩
  let j : Fin 32 := ⟨k.val%32, by omega⟩
  change (split z i).val.testBit j.val = _
  rw [each, bit]
  exact congrArg y (Fin.ext (by dsimp only [i,j]; omega))

def keep (x : ℕ) : Option ℕ :=
  let d := x &&& p
  if d < p then some d else none

private theorem next (x j : ℕ) : word x (j+1) = word (x / 2^32) j := by
  rw [word, word, Nat.div_div_eq_div_mul, ← pow_add, show 32*(j+1) = 32 + 32*j by omega]

private theorem filter (n x : ℕ) :
    (List.ofFn fun i : Fin n => word x i.val).filterMap keep = limbs n x := by
  induction n generalizing x with
  | zero => rfl
  | succ n ih =>
    have zero : word x 0 &&& p = x &&& p := by
      change word x 0 &&& (2^31 - 1) = x &&& (2^31 - 1)
      simp only [word, mul_zero, pow_zero, Nat.div_one, Nat.and_two_pow_sub_one_eq_mod,
          Nat.mod_mod_of_dvd _ (by decide : 2^31 ∣ 2^32)]
    rw [List.ofFn_succ, limbs]
    simp only [List.filterMap_cons, Fin.val_zero, Fin.val_succ, next, ih]
    unfold keep
    rw [zero]
    change _ = if x &&& p < p then (x &&& p) :: limbs n (x / 2^32) else limbs n (x / 2^32)
    by_cases h : x &&& p < p <;> simp only [h, ↓reduceIte]

theorem block (y : Digest) :
    (List.ofFn (chunk y)).filterMap keep = accepted y := filter 16 (number y)

/-- Consume up to sixteen accepted words. A short stream fails closed. -/
def sample (blocks : List Digest) :=
  decode ((blocks.flatMap fun y => (List.ofFn (chunk y)).filterMap keep).take 16)

theorem succeeds (blocks : List Digest) :
    (∃ z, sample blocks = some z) ↔ 16 ≤ (blocks.flatMap accepted).length := by
  simp only [sample, block]
  constructor
  · rintro ⟨z,h⟩
    have size := (canonical z).1
    rw [encode_decode h, List.length_take] at size
    exact le_trans (le_of_eq size.symm) (min_le_right _ _)
  · intro length
    have good : Canonical ((blocks.flatMap accepted).take 16) := by
      refine ⟨by rw [List.length_take]; omega, fun a ha => ?_⟩
      obtain ⟨y,_,mem⟩ := List.mem_flatMap.mp (List.mem_of_mem_take ha)
      rw [← block] at mem
      obtain ⟨x,_,eq⟩ := List.mem_filterMap.mp mem
      simp only [keep] at eq
      split at eq
      next h => rwa [← Option.some.inj eq]
      next => contradiction
    rw [decode, dite_eq_left good]
    exact ⟨_,rfl⟩

theorem stable {l : List Digest} {z : E16} (ok : sample l = some z) (more : List Digest) :
    sample (l ++ more) = some z := by
  have n := (succeeds l).mp ⟨z,ok⟩
  simp only [sample, block] at ok ⊢
  rwa [List.flatMap_append, List.take_append_of_le_length n]

theorem first {y : Digest} {tail : List Digest} {z : E16} (ok : sample (y::tail) = some z) :
    accepted y <+: encode z := by
  have h := encode_decode ok
  simp only [block,List.flatMap_cons] at h
  rw [h, List.prefix_take_iff]
  refine ⟨List.prefix_append _ _, ?_⟩
  rw [← block]
  exact (List.length_filterMap_le _ _).trans (le_of_eq List.length_ofFn)

theorem draw {X : Type} {s : Layout X Digest} {parse : Parser s} {d : DB X}
    {probe : Probe s} {y : Digest} {tail : List Digest} {z : E16}
    (seen : Recorded parse d probe y) (ok : sample (y::tail) = some z) :
    Draw parse d probe encode z := ⟨y,seen,first ok⟩

open TranscriptHistory

inductive Phase
  | sumcheck | batch | reduce
  deriving DecidableEq

def domain : Phase → List Bool
  | .sumcheck => ExpansionMasks.octets ("sumcheck".toList.map Char.toNat)
  | .batch => ExpansionMasks.octets ("pcs-interlevel-rlc".toList.map Char.toNat)
  | .reduce => ExpansionMasks.octets ("pcs-interlevel-sumcheck".toList.map Char.toNat)

def context (phase : Phase) := domain phase ++ (u64 16 ++ u64 0)

def event (phase : Phase) (label : List Bool) (prev : Digest) (seq : ℕ) : Event where
  previous := prev
  seq := seq+1
  tag := ExpansionMasks.octets ("field".toList.map Char.toNat)
  label := label
  data := context phase

theorem valid (phase : Phase) {label : List Bool} (ok : Valid label) (prev : Digest)
    {seq : ℕ} (size : seq+1 < 2^64) : (event phase label prev seq).valid := by
  refine ⟨size,?_,ok,?_⟩
  · change Valid (ExpansionMasks.octets ("field".toList.map Char.toNat))
    unfold Valid
    decide +kernel
  · change Valid (context phase)
    unfold Valid
    cases phase <;> decide +kernel

theorem separate {a b : Phase} {u v : List Bool} {h k : Digest} {i j : ℕ}
    (hu : Valid u) (hv : Valid v) (hi : i+1 < 2^64) (hj : j+1 < 2^64)
    (eq : (event a u h i).wire = (event b v k j).wire) :
    a = b ∧ u = v ∧ h = k ∧ i = j := by
  have inv := TranscriptHistory.injective (valid a hu h hi) (valid b hv k hj) eq
  have ctx : (context a).length = (context b).length := congrArg (fun e => e.data.length) inv
  refine ⟨?_,congrArg Event.label inv,congrArg Event.previous inv,
    Nat.succ.inj (congrArg Event.seq inv)⟩
  cases a <;> cases b <;> revert ctx <;> decide +kernel

variable {X : Type}
abbrev Result (X : Type) := E16 × Digest × ℕ × Log X

/-- Parse one field and stop at its last block, even if the following
challenge has the same phase and label. -/
def consume (address : X → List Bool) (a : Phase) (label : List Bool) :
    Digest → ℕ → List ℕ → Log X → Option (Result X)
  | _, _, _, [] => none
  | prev, seq, pending, (x,y)::tail =>
    if seq+1 < 2^64 ∧ address x = (event a label prev seq).wire then
      let words := pending ++ (List.ofFn (chunk y)).filterMap keep
      if words.length < 16 then consume address a label y (seq+1) words tail
      else (decode (words.take 16)).map fun z => (z,y,seq+1,tail)
    else none

inductive Frames (address : X → List Bool) (a : Phase) (label : List Bool) :
    Digest → ℕ → Log X → Digest → ℕ → Prop where
  | nil : Frames address a label h i [] h i
  | cons : i+1 < 2^64 → address x = (event a label h i).wire →
      Frames address a label y (i+1) l k j →
      Frames address a label h i ((x,y)::l) k j

variable {address : X → List Bool} {a : Phase} {label : List Bool}
         {prev last : Digest} {i j : ℕ} {l tail : Log X} {z : E16}

def gathered (l : Log X) := (l.map Prod.snd).flatMap accepted

theorem consumed {pending : List ℕ} (size : pending.length < 16)
    (ok : consume address a label prev i pending l = some (z,last,j,tail)) :
    ∃ used, l = used ++ tail ∧ Frames address a label prev i used last j ∧
      decode ((pending ++ gathered used).take 16) = some z ∧
      ∀ left t right, used = left ++ t :: right → (pending ++ gathered left).length < 16 := by
  induction l generalizing prev i pending with
  | nil => simp [consume] at ok
  | cons h rest ih =>
    obtain ⟨x,y⟩ := h
    simp only [consume, block] at ok
    split at ok
    next ht =>
      split at ok
      next small =>
        obtain ⟨u,eq,frames,out,stop⟩ := ih small ok
        refine ⟨(x,y)::u, by rw [eq]; rfl, .cons ht.1 ht.2 frames, ?_, ?_⟩
        · simpa only [gathered, List.map_cons, List.flatMap_cons, List.append_assoc] using out
        · intro left t right split
          cases left with
          | nil => simpa only [gathered,List.map_nil,List.flatMap_nil,List.append_nil] using size
          | cons b ls =>
            rw [List.cons_append,List.cons.injEq] at split
            obtain ⟨rfl,split⟩ := split
            simpa only [gathered, List.map_cons, List.flatMap_cons, List.append_assoc] using
              stop ls t right split
      next =>
        obtain ⟨w,result,eq⟩ := Option.map_eq_some_iff.mp ok
        simp only [Prod.mk.injEq] at eq
        obtain ⟨rfl,rfl,rfl,rfl⟩ := eq
        refine ⟨[(x,y)],rfl,.cons ht.1 ht.2 .nil,?_,?_⟩
        · simpa only [gathered,List.map_cons,List.map_nil,List.flatMap_cons,List.flatMap_nil,
            List.append_nil] using result
        · intro left t right split
          have h := congrArg List.length split
          simp only [List.length_cons,List.length_append,List.length_nil] at h
          have empty : left = [] := List.eq_nil_of_length_eq_zero (by omega)
          simpa only [empty,gathered,List.map_nil,List.flatMap_nil,List.append_nil] using size
    next => contradiction

theorem counters (frames : Frames address a label prev i l last j) :
    j = i + l.length := by
  induction frames with
  | nil => rfl
  | cons _ _ _ ih => rw [List.length_cons]; omega

/-- Only the first block requires a probe, even for retries. -/
theorem parsed {s : Layout X Digest} {parse : Parser s} {d : DB X}
    {probe : Probe s} {x : X} {y : Digest}
    (seen : Recorded parse d probe y)
    (ok : consume address a label prev i [] ((x,y)::l) = some (z,last,j,tail)) :
    Draw parse d probe encode z := by
  obtain ⟨used,eq,_,result,_⟩ := consumed (by decide) ok
  cases used with
  | nil =>
    have size := (canonical z).1
    rw [encode_decode result] at size
    contradiction
  | cons head more =>
    rw [List.cons_append,List.cons.injEq] at eq
    obtain ⟨rfl,_⟩ := eq
    apply draw (tail := more.map Prod.snd) seen
    simp only [sample,block]
    exact result

theorem resume {pending : List ℕ} (size : pending.length < 16)
    (frames : Frames address a label prev i l last j)
    (ok : decode ((pending ++ gathered l).take 16) = some z)
    (stop : ∀ left t right, l = left ++ t :: right → (pending ++ gathered left).length < 16)
    (tail : Log X) :
    consume address a label prev i pending (l ++ tail) = some (z,last,j,tail) := by
  induction frames generalizing pending with
  | nil =>
    have n := (canonical z).1
    rw [encode_decode ok,List.length_take] at n
    simp only [gathered,List.map_nil,List.flatMap_nil,List.append_nil] at n
    omega
  | @cons i x h y rest k j bound eq f ih =>
    rw [List.cons_append,consume,ite_eq_left ⟨bound,eq⟩,block]
    have step : gathered ((x,y)::rest) = accepted y ++ gathered rest := rfl
    rw [step, ← List.append_assoc] at ok
    cases rest with
    | nil =>
      cases f
      simp only [gathered,List.map_nil,List.flatMap_nil,List.append_nil] at ok
      have n := (canonical z).1
      rw [encode_decode ok,List.length_take] at n
      simp only [List.nil_append, show ¬ (pending ++ accepted y).length < 16 by omega,
        ↓reduceIte, ok, Option.map_some]
    | cons h' t =>
      have small := stop [(x,y)] h' t rfl
      simp only [gathered,List.map_cons,List.map_nil,List.flatMap_nil,List.flatMap_cons,
        List.append_nil] at small
      simp only [small, ↓reduceIte]
      apply ih small ok
      intro left u right hx
      have seen := stop ((x,y)::left) u right (by rw [List.cons_append,hx])
      simpa only [gathered,List.map_cons,List.flatMap_cons,List.append_assoc] using seen

theorem specification (s : Log X) :
    consume address a label prev i [] s = some (z,last,j,tail) ↔
      ∃ used, s = used ++ tail ∧ Frames address a label prev i used last j ∧
        sample (used.map Prod.snd) = some z ∧
        ∀ left t right, used = left ++ t :: right → (gathered left).length < 16 := by
  constructor
  · intro ok
    obtain ⟨u,eq,f,out,stop⟩ := consumed (by decide) ok
    refine ⟨u,eq,f,?_,stop⟩
    simp only [sample,block]
    exact out
  · rintro ⟨u,rfl,f,out,stop⟩
    simp only [sample,block] at out
    exact resume (by decide) f out stop _

end
end FieldDraw

#print axioms FieldDraw.decode_wire
#print axioms FieldDraw.specification
#print axioms FieldDraw.parsed
