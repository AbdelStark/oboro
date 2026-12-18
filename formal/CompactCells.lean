import AuthenticatedGraph

/-! Compact transport cells. Each column uses the next 31 bits for
each M31 limb. Only the end of the last column gets octet padding. -/
namespace CompactCells
open M31Tower (F E16 p)
open BaseColumns (pack)
open FieldPrefix (Digest)
open JointInputs (History)
open ColumnCells (Column)
noncomputable section
set_option maxHeartbeats 600000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512
variable {r n : ℕ}


def raw (bs : List Bool) (i : ℕ) : ℕ :=
  (BitVec.ofBoolListLE (List.ofFn fun j : Fin 31 => bs.getD (j.val + 31*i) false)).toNat

theorem bit (bs : List Bool) (i : ℕ) (j : Fin 31) :
    (raw bs i).testBit j.val = bs.getD (j.val + 31*i) false := by
  rw [raw,BitVec.testBit_toNat,BitVec.getLsbD_ofBoolListLE,
    List.getD_eq_getElem?_getD,List.getElem?_eq_getElem (by rw [List.length_ofFn]; omega),
    List.getElem_ofFn]
  rfl

theorem limb (z : Fin r → F) (i : Fin r) : raw (pack 31 z) i.val = (z i).val := by
  apply Nat.eq_of_testBit_eq
  intro k
  by_cases small : k < 31
  · let j : Fin 31 := ⟨k,small⟩
    have size : (finProdFinEquiv (i,j)).val < (pack 31 z).length := by
      rw [pack,List.length_ofFn]
      exact Fin.isLt _
    change (raw (pack 31 z) i.val).testBit j.val = _
    rw [bit]
    change (pack 31 z).getD (finProdFinEquiv (i,j)).val false = _
    rw [List.getD_eq_getElem?_getD,List.getElem?_eq_getElem size]
    simp only [pack,List.getElem_ofFn,Option.getD_some]
    change (z (finProdFinEquiv.symm (finProdFinEquiv (i,j))).1).val.testBit
      (finProdFinEquiv.symm (finProdFinEquiv (i,j))).2.val = _
    rw [Equiv.symm_apply_apply]
  · have hi : 2^31 ≤ 2^k := Nat.pow_le_pow_right (by decide) (by omega)
    have less : raw (pack 31 z) i.val < 2^31 := by
      unfold raw
      exact lt_of_lt_of_eq (BitVec.isLt _) (by rw [List.length_ofFn])
    have below := ZMod.val_lt (z i)
    unfold p at below
    rw [Nat.testBit_lt_two_pow (lt_of_lt_of_le less hi),
      Nat.testBit_lt_two_pow (by omega : (z i).val < 2^k)]

def unpack (r : ℕ) (bs : List Bool) : Option (Fin r → F) :=
  if bs.length = r*31 ∧ ∀ i : Fin r, raw bs i.val < p then
    some (fun i => (raw bs i.val : F))
  else none

theorem read (z : Fin r → F) : unpack r (pack 31 z) = some z := by
  have valid : (pack 31 z).length = r*31 ∧ ∀ i : Fin r, raw (pack 31 z) i.val < p :=
    ⟨List.length_ofFn,fun i => (limb z i).symm ▸ ZMod.val_lt (z i)⟩
  rw [unpack,ite_eq_left valid]
  congr 1
  funext i
  rw [limb,ZMod.natCast_zmod_val]

theorem packed {bs : List Bool} {z : Fin r → F} (ok : unpack r bs = some z) :
    pack 31 z = bs := by
  unfold unpack at ok
  split at ok
  · rename_i h
    obtain ⟨size,lt⟩ := h
    have eq (i : Fin r) : (z i).val = raw bs i.val := by
      rw [← Option.some.inj ok,ZMod.val_natCast,Nat.mod_eq_of_lt (lt i)]
    have len : (pack 31 z).length = bs.length := List.length_ofFn.trans size.symm
    refine List.ext_get len ?_
    intro k h₁ h₂
    let a : Fin (r*31) := ⟨k,by omega⟩
    let q := finProdFinEquiv.symm a
    have pos : q.2.val + 31*q.1.val = k :=
      congrArg Fin.val (finProdFinEquiv.apply_symm_apply a)
    simp only [List.get_eq_getElem,pack,List.getElem_ofFn]
    change (z q.1).val.testBit q.2.val = _
    rw [eq,bit,pos,List.getD_eq_getElem?_getD,List.getElem?_eq_getElem h₂]
    rfl
  · contradiction

theorem chunks {A : Type} {a b : ℕ} (f : Fin (a*b) → A) :
    List.ofFn f = (List.ofFn fun i : Fin a =>
      List.ofFn fun j : Fin b => f (finProdFinEquiv (i,j))).flatten := by
  rw [List.ofFn_mul]
  congr 2
  funext i
  congr 1
  funext j
  congr 1
  apply Fin.ext
  rw [finProdFinEquiv_apply_val]
  exact Nat.mul_comm i.val b ▸ Nat.add_comm _ _

def part {a b : ℕ} (v : Fin (a*b) → F) (i : Fin a) :=
    fun j : Fin b => v (finProdFinEquiv (i,j))

theorem rows (bits : ℕ) (v : Fin r → F) :
    pack bits v = (List.ofFn v).flatMap (fun x =>
      List.ofFn fun j : Fin bits => x.val.testBit j.val) := by
  rw [pack,chunks,List.flatMap_def,List.map_ofFn]
  simp only [Equiv.symm_apply_apply,Function.comp_def]

theorem split {a b : ℕ} (bits : ℕ) (v : Fin (a*b) → F) :
    pack bits v = (List.ofFn fun i : Fin a => pack bits (part v i)).flatten := by
  rw [rows,chunks v,List.flatMap_def,List.map_flatten,List.flatten_flatten,
    List.map_ofFn,List.map_ofFn]
  simp only [rows,List.flatMap_def,Function.comp_def]
  rfl

def asColumn (z : Fin (r*16) → F) : Column r :=
  fun i => FieldDraw.join (part z i)

theorem word (a : Fin 16 → F) :
    pack 32 a = List.ofFn (FieldDraw.wire (FieldDraw.join a)) := by
  unfold pack
  congr 1
  funext j
  rw [FieldDraw.wire,FieldDraw.unjoin]
  rfl

theorem leaf_cells (v : Fin (r*16) → F) :
    pack 32 v = ColumnCells.cells (List.ofFn (asColumn v)) := by
  rw [split,ColumnCells.cells,List.flatMap_def,List.map_ofFn]
  simp only [word,Function.comp_def,asColumn]

/-- Number of bits unused in the final octet, including the aligned case. -/
def pad (n : ℕ) := (8-n%8)%8

theorem aligned (n : ℕ) : pad n < 8 ∧ n + pad n = 8*((n+7)/8) := by
  unfold pad
  omega

def payload (z : Fin n → F) := pack 31 z ++ List.replicate (pad (n*31)) false

def parse (n : ℕ) (bs : List Bool) : Option (Fin n → F) :=
  if bs.drop (n*31) = List.replicate (pad (n*31)) false then
    unpack n (bs.take (n*31))
  else none

theorem parsed {bs : List Bool} {v : Fin n → F} :
    parse n bs = some v ↔ bs = payload v := by
  constructor
  · intro ok
    unfold parse at ok
    split at ok
    · rename_i padOk
      rw [payload,packed ok,← padOk,List.take_append_drop]
    · contradiction
  · rintro rfl
    have size : (pack 31 v).length = n*31 := List.length_ofFn
    unfold parse payload
    rw [← size,List.drop_left,ite_eq_left rfl,List.take_left,read]

theorem bytes (v : Fin n → F) :
    (payload v).length = 8*((n*31+7)/8) := by
  rw [payload,List.length_append,pack,List.length_ofFn,List.length_replicate,(aligned _).2]

theorem column_order {m : ℕ} (v : Fin (m*r) → F) :
    payload v = (List.ofFn fun i : Fin m => pack 31 (part v i)).flatten ++
      List.replicate (pad (m*r*31)) false := by rw [payload,split]

def digests (l : Fin n → Digest) := (List.ofFn l).flatMap List.ofFn

theorem digest_bits (l : Fin n → Digest) :
    digests l = List.ofFn (fun k : Fin (n*512) =>
      let q := finProdFinEquiv.symm k
      l q.1 q.2) := by
  rw [digests,List.flatMap_def,List.map_ofFn,chunks]
  simp only [Equiv.symm_apply_apply,Function.comp_def]

theorem digest_size (l : Fin n → Digest) : (digests l).length = n*512 := by
  rw [digest_bits,List.length_ofFn]

def block (n : ℕ) (bs : List Bool) : Option (Fin n → Digest) :=
  if h : bs.length = n*512 then
    some (fun i j => bs.get (Fin.cast h.symm (finProdFinEquiv (i,j))))
  else none

theorem block_ok {l : Fin n → Digest} {bs : List Bool} :
    block n bs = some l ↔ bs = digests l := by
  constructor
  · intro ok
    unfold block at ok
    split at ok
    · rename_i h
      rw [digest_bits,← Option.some.inj ok]
      have key := List.ofFn_congr h bs.get
      rw [List.ofFn_get] at key
      simpa only [Equiv.apply_symm_apply,Prod.mk.eta] using key
    · contradiction
  · rintro rfl
    rw [block,dite_eq_left (digest_size l)]
    congr 1
    funext i j
    simp only [List.get_eq_getElem,digest_bits,List.getElem_ofFn]
    change l (finProdFinEquiv.symm (finProdFinEquiv (i,j))).1
      (finProdFinEquiv.symm (finProdFinEquiv (i,j))).2 = _
    rw [Equiv.symm_apply_apply]

structure Segment (s m r : ℕ) where
  siblings : Fin s → Digest
  salts : Fin m → Digest
  cells : Fin (m*r) → F

variable {s m : ℕ}
def encode (a : Segment s m r) := digests a.siblings ++ (digests a.salts ++ payload a.cells)

def decode (s m r : ℕ) (bs : List Bool) : Option (Segment s m r) := do
  let siblings ← block s (bs.take (s*512))
  let rest := bs.drop (s*512)
  let salts ← block m (rest.take (m*512))
  let cells ← parse (m*r) (rest.drop (m*512))
  return ⟨siblings,salts,cells⟩

theorem partition {a : Segment s m r} {bs : List Bool} :
    decode s m r bs = some a ↔ bs = encode a := by
  constructor
  · intro ok
    simp only [decode,Option.bind_eq_bind,Option.bind_eq_some_iff,Option.pure_def,Option.some.injEq,
      block_ok,parsed] at ok
    obtain ⟨siblings,left,salts,middle,cells,right,rfl⟩ := ok
    unfold encode
    dsimp only
    rw [← left,← middle,← right,List.take_append_drop,List.take_append_drop]
  · rintro rfl
    unfold decode encode
    have h := digest_size a.siblings
    have k := digest_size a.salts
    rw [← h,List.take_left,List.drop_left,block_ok.mpr rfl]
    simp only [Option.bind_eq_bind,Option.bind_some]
    rw [← k,List.take_left,List.drop_left,block_ok.mpr rfl,parsed.mpr rfl]
    rfl

theorem footprint {bs : List Bool} {a : Segment s m r} (ok : decode s m r bs = some a) :
    bs.length = (s + m)*512 + 8*((m*r*31+7)/8) := by
  rw [partition.mp ok,encode,List.length_append,List.length_append,
    digest_size,digest_size,bytes]
  omega

theorem canonical {a b : Segment s m r} (same : encode a = encode b) : a = b :=
  Option.some.inj ((partition.mpr rfl : decode s m r (encode a) = some a).symm.trans
    (partition.mpr same))

end
end CompactCells
