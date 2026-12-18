import Expansion
import TranscriptHistory

/-! Masked little-endian indices and disjoint counters in Transcript512. -/

namespace ExpansionMasks
open scoped BigOperators
open HashDependencies Expansion IndexSampling Finset
noncomputable section

variable {X : Type}

private def number {n : ℕ} (w : Fin n → Bool) : Fin (2^n) :=
  ⟨(BitVec.ofBoolListLE (List.ofFn w)).toNat,
    BitVec.toNat_lt_twoPow_of_le (Nat.le_of_eq (List.length_ofFn (f := w)))⟩

private theorem bit {n : ℕ} (w : Fin n → Bool) (i : Fin n) :
    (number w).val.testBit i.val = w i := by
  unfold number
  rw [BitVec.testBit_toNat, BitVec.getLsbD_ofBoolListLE, List.getD_eq_getElem?_getD]
  rw [List.getElem?_eq_getElem (by simp), List.getElem_ofFn]
  rfl

def encode (n : ℕ) : (Fin n → Bool) ≃ Fin (2^n) :=
  Equiv.ofBijective number ((Fintype.bijective_iff_injective_and_card _).mpr
    ⟨by
      intro a b eq
      funext i
      rw [← bit a i, ← bit b i, eq],
     by rw [Fintype.card_fun, Fintype.card_bool, Fintype.card_fin, Fintype.card_fin]⟩)

variable {d l : ℕ}

def offset (hd : d ≤ 8) (hl : l ≤ 64) (a : Fin d × Fin l) : Fin 512 :=
  ⟨64 * a.1.val + a.2.val, by omega⟩

theorem separate (hd : d ≤ 8) (hl : l ≤ 64) : Function.Injective (offset hd hl) := by
  intro a b eq
  have h := congrArg Fin.val eq
  simp only [offset] at h
  exact Prod.ext (Fin.ext (by omega)) (Fin.ext (by omega))

def words (hd : d ≤ 8) (hl : l ≤ 64) (h : Digest) (i : Fin d) : Fin (2^l) :=
  encode l (fun j => h (offset hd hl (i,j)))

/-- The mask on the little-endian 64-bit chunk takes precisely these bits. -/
theorem masked (hd : d ≤ 8) (hl : l ≤ 64) (h : Digest) (i : Fin d) :
    (words hd hl h i).val = (words hd (le_refl 64) h i).val &&& (2^l - 1) := by
  rw [Nat.and_two_pow_sub_one_eq_mod]
  apply Nat.eq_of_testBit_eq
  intro j
  rw [Nat.testBit_mod_two_pow]
  by_cases hj : j < l
  · rw [decide_eq_true hj, Bool.true_and]
    exact (bit (fun k => h (offset hd hl (i,k))) ⟨j,hj⟩).trans
      (bit (fun k => h (offset hd (le_refl 64) (i,k))) ⟨j,by omega⟩).symm
  · rw [decide_eq_false hj, Bool.false_and]
    exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (words hd hl h i).isLt
      (Nat.pow_le_pow_right (by decide) (by omega)))

def put (hd : d ≤ 8) (hl : l ≤ 64) (v : Fin d → Fin (2^l)) (h : Digest) : Digest :=
  Function.extend (offset hd hl) (fun a => (encode l).symm (v a.1) a.2) h

private theorem read_put (hd : d ≤ 8) (hl : l ≤ 64) (v : Fin d → Fin (2^l)) (h : Digest) :
    words hd hl (put hd hl v h) = v := by
  funext i
  simp only [words, put, (separate hd hl).extend_apply, Equiv.apply_symm_apply]

private theorem put_back (hd : d ≤ 8) (hl : l ≤ 64) (v : Fin d → Fin (2^l)) (h : Digest) :
    put hd hl (words hd hl h) (put hd hl v h) = h := by
  funext b
  by_cases mem : ∃ a, offset hd hl a = b
  · obtain ⟨a,rfl⟩ := mem
    rw [put, (separate hd hl).extend_apply, words, Equiv.symm_apply_apply]
  · rw [put, Function.extend_apply' _ _ _ mem, put, Function.extend_apply' _ _ _ mem]

def pass (hd : d ≤ 8) (hl : l ≤ 64) (ok : Finset (Fin (2^l))) (h : Digest) : Bool :=
  decide (∀ i, words hd hl h i ∈ ok)

private def exchange (hd : d ≤ 8) (hl : l ≤ 64) (ok : Finset (Fin (2^l))) :
    ({h // pass hd hl ok h = true} × (Fin d → Fin (2^l))) ≃
      (Digest × (Fin d → ↥ok)) where
  toFun := fun (h,v) => (put hd hl v h.val, fun i =>
    ⟨words hd hl h.val i, of_decide_eq_true h.property i⟩)
  invFun := fun (h,v) => (⟨put hd hl (fun i => (v i).val) h, by
    unfold pass
    rw [read_put]
    exact decide_eq_true (fun i => (v i).property)⟩, words hd hl h)
  left_inv := by
    rintro ⟨⟨h,hh⟩,v⟩
    exact Prod.ext (Subtype.ext (put_back hd hl v h)) (read_put hd hl v h)
  right_inv := by
    rintro ⟨h,v⟩
    exact Prod.ext (put_back hd hl (fun i => (v i).val) h)
      (funext fun i => Subtype.ext (congrFun (read_put hd hl (fun j => (v j).val) h) i))

set_option exponentiation.threshold 512

/-- All other digest bits are free. The allowed set of columns need not
have any special structure. -/
theorem count (hd : d ≤ 8) (hl : l ≤ 64) (ok : Finset (Fin (2^l))) :
    ((all Digest).filter (pass hd hl ok)).length = 2^512 * ok.card^d / (2^l)^d := by
  apply Eq.symm
  apply Nat.div_eq_of_eq_mul_left (by positivity)
  have h := Fintype.card_congr (exchange hd hl ok)
  rw [Fintype.card_prod, Fintype.card_prod, Cslib.BitString.card, Fintype.card_fun,
      Fintype.card_fun, Fintype.card_fin, Fintype.card_fin, Fintype.card_coe,
      Fintype.card_subtype] at h
  have one : (all Digest).Nodup := nodup_toList _
  rw [← List.toFinset_card_of_nodup (one.filter _), List.toFinset_filter]
  unfold all
  rw [toList_toFinset]
  exact h.symm

/-- Width of one index in bits, code dimension, number of whole
eight-index blocks preceding the last one and size of the last block. -/
structure Shape where
  width : ℕ
  code : ℕ
  whole : ℕ
  tail : ℕ
  fits : width ≤ 19
  rounds : whole + 1 ≤ 188
  finalSize : tail ≤ 8
  cutoff : publicCutoff (2^width) code (whole+1) tail ≤ 2^118

def shape : Fin 4 → Shape
  | 0 => ⟨19, 262144,187,4, by decide, by decide, by decide, public_counts.1⟩
  | 1 => ⟨16, 16384,124,8, by decide, by decide, by decide,
      Nat.le_trans public_counts.2.1 (by decide)⟩
  | 2 => ⟨12, 1024,124,8, by decide, by decide, by decide,
      Nat.le_trans public_counts.2.2.1 (by decide)⟩
  | 3 => ⟨8, 64,124,8, by decide, by decide, by decide,
      Nat.le_trans public_counts.2.2.2 (by decide)⟩

def Shape.allowed (s : Shape) :=
  let n := 2^s.width
  n - ((n - s.code - 1) / 3) - 1

theorem Shape.word (s : Shape) : s.width ≤ 64 := s.fits.trans (by decide)

def stages (s : Shape) (ok : Finset (Fin (2^s.width))) :=
  (fun _ : Digest => true) :: List.replicate s.whole (pass (le_refl 8) s.word ok)

def ending (s : Shape) (ok : Finset (Fin (2^s.width))) :=
  (all Digest).filter (pass s.finalSize s.word ok)

theorem sizes (s : Shape) (ok : Finset (Fin (2^s.width))) (mass : ok.card = s.allowed) :
    cutoff (2^512) (2^33) (2^21) (ending s ok).length
      ((stages s ok).map fun d => ((all Digest).filter d).length) ≤ 2^118 := by
  have full : (all Digest).filter (fun _ => true) = all Digest :=
    List.filter_eq_self.mpr fun _ _ => rfl
  rw [ending, count, stages, List.map_cons, List.map_replicate, full, size,
    Cslib.BitString.card, count, mass]
  exact s.cutoff

def pattern (a : ℕ → Digest → X) (s : Shape) (ok : Finset (Fin (2^s.width)))
    (mass : ok.card = s.allowed) (fresh : Separate a (s.whole+1)) : Pattern X where
  addr := a
  last := ending s ok
  ms := stages s ok
  fresh := by simpa only [stages, List.length_cons, List.length_replicate] using fresh
  blocks := by simpa only [stages, List.length_cons, List.length_replicate] using s.rounds
  cut := sizes s ok mass

open TranscriptHistory

/-- A start is the counter of the seed event. Include every prefix
length, including the empty one. -/
abbrev Raw := Fin (2^64) × Fin 4 × Fin 256 × Fin 189
abbrev Key := { k : Raw // k.1.val + k.2.2.2.val < 2^64 }
def blocks (k : Key) := k.val.2.2.2.val

def byte (b : ℕ) := List.ofFn (fun j : Fin 8 => b.testBit j.val)
def octets (bs : List ℕ) := bs.flatMap byte

def label : Fin 4 → List Bool
  | 0 => octets ("predecessor-symbols".toList.map Char.toNat)
  | 1 => octets ("terminal-predecessor".toList.map Char.toNat)
  | 2 => octets ("batched-l0-symbols".toList.map Char.toNat)
  | 3 => octets ("batched-tail-symbols".toList.map Char.toNat)

def event (k : Key) (i : ℕ) (h : Digest) : Event where
  previous := h
  seq := k.val.1.val + blocks k - i
  tag := octets ("indices".toList.map Char.toNat)
  label := label k.val.2.1
  data := byte k.val.2.2.1.val

theorem valid (k : Key) (i : ℕ) (h : Digest) : (event k i h).valid := by
  have lab (n : Fin 4) : Valid (label n) := by
    unfold Valid
    fin_cases n <;> decide +kernel
  refine ⟨Nat.lt_of_le_of_lt (Nat.sub_le _ _) k.property, ?_, lab _, ?_⟩
  · change Valid (octets ("indices".toList.map Char.toNat))
    unfold Valid
    decide +kernel
  · simp [Valid,event,byte]

structure Codec (X : Type) where
  wire : X → List Bool
  addr : Key → ℕ → Digest → X
  frame : ∀ k i, i < blocks k → ∀ h, wire (addr k i h) = (event k i h).wire

theorem distinct (c : Codec X) (k : Key) : Separate (c.addr k) (blocks k) := by
  intro i hi j hj x y eq
  have same := congrArg c.wire eq
  rw [c.frame _ _ hi, c.frame _ _ hj] at same
  have e := TranscriptHistory.injective (valid _ _ _) (valid _ _ _) same
  have diff := congrArg Event.seq e
  simp only [event] at diff
  exact ⟨by omega, congrArg Event.previous e⟩

def route (c : Codec X) (k : Key) : Route X where
  addr := c.addr k
  blocks := blocks k
  cap := Nat.le_of_lt_succ k.val.2.2.2.isLt
  fresh := distinct c k

abbrev Permit (q : Key × Fin 4) :=
  {ok : Finset (Fin (2^(shape q.2).width)) //
     blocks q.1 = (shape q.2).whole + 1 ∧ ok.card = (shape q.2).allowed}

abbrev Test := Σ q, Permit q

def test (c : Codec X) (j : Test) : Pattern X :=
  pattern (c.addr j.1.1) (shape j.1.2) j.2.val j.2.property.2
    (by rw [← j.2.property.1]; exact distinct _ _)

theorem keys : Fintype.card Key ≤ 2^84 := by
  refine (Fintype.card_subtype_le _).trans ?_
  simp only [Raw, Fintype.card_prod, Fintype.card_fin]
  decide

private theorem cases_bound {I : Type} [Fintype I] (B : I → Type) [∀ i, Fintype (B i)]
    (a b : ℕ) (sizeI : Fintype.card I ≤ 2^a)
    (sizeB : ∀ i, Fintype.card (B i) ≤ 2^b) :
    Fintype.card (Σ i, B i) ≤ 2^(a+b) := by
  rw [Fintype.card_sigma, pow_add]
  refine (sum_le_card_nsmul _ _ _ (fun i _ => sizeB i)).trans ?_
  rw [smul_eq_mul, card_univ]
  exact Nat.mul_le_mul_right _ sizeI

private theorem possibilities {n m : ℕ} (h : 2^n ≤ m)
    (p : Finset (Fin (2^n)) → Prop) [Fintype {x // p x}] :
    Fintype.card {x // p x} ≤ 2^m := by
  refine (Fintype.card_subtype_le _).trans ?_
  rw [Fintype.card_finset, Fintype.card_fin]
  exact Nat.pow_le_pow_right (by decide : 0 < 2) h

theorem tests : Fintype.card Test ≤ 2^(88+524288 : ℕ) := by
  have small : Fintype.card (Key × Fin 4) ≤ 2^88 := by
    rw [Fintype.card_prod, Fintype.card_fin]
    exact (Nat.mul_le_mul_right _ keys).trans (by decide)
  exact cases_bound Permit 88 524288 small fun q =>
    possibilities (n := (shape q.2).width) (m := 524288)
      (Nat.pow_le_pow_right (by decide : 0 < 2) (shape q.2).fits) (fun s =>
      blocks q.1 = (shape q.2).whole + 1 ∧ s.card = (shape q.2).allowed)

def GoodTable (c : Codec X) := Good (route c) (test c)

theorem exceptional [Fintype X] [DecidableEq X] (c : Codec X) :
    (𝔼 t, Expose.failure (GoodTable c) t) ≤ 1 / 2^415 :=
  Expansion.exceptional _ _ (keys.trans (by decide)) tests

variable (a : ℕ → Digest → X) (t : X → Digest)

def endpoint : ℕ → Digest → Digest
  | 0, y => y
  | b+1, y => endpoint b (t (a b y))

def preimages (b : ℕ) (z : Digest) :=
  seeds a t [z] (List.replicate b (fun _ => true))

theorem ends (b : ℕ) (y z : Digest) : y ∈ preimages a t b z ↔ endpoint a t b y = z := by
  rw [preimages, membership]
  induction b generalizing y with
  | zero => simp [follows, endpoint]
  | succ b ih =>
    rw [List.replicate_succ, follows, List.length_replicate, endpoint, ih]
    simp

def collect (s : Shape) : ℕ → Digest → List (Fin (2^s.width))
  | 0, z => List.ofFn (words s.finalSize s.word z)
  | b+1, z => List.ofFn (words (le_refl 8) s.word z) ++ collect s b (t (a b z))

def draws (s : Shape) (y : Digest) : List (Fin (2^s.width)) :=
  collect a t s s.whole (t (a s.whole y))

theorem length (s : Shape) (y : Digest) :
    (draws a t s y).length = 8 * s.whole + s.tail := by
  have rest (n : ℕ) (z : Digest) : (collect a t s n z).length = 8 * n + s.tail := by
    induction n generalizing z with
    | zero => simp [collect]
    | succ n ih =>
      rw [collect, List.length_append, List.length_ofFn, ih]
      omega
  exact rest _ _

private theorem next (s : Shape) (ok : Finset (Fin (2^s.width))) (n : ℕ) (z : Digest) :
    follows a t (ending s ok) (List.replicate n (pass (le_refl 8) s.word ok)) z ↔
      ∀ i ∈ collect a t s n z, i ∈ ok := by
  induction n generalizing z with
  | zero => simp [collect, follows, ending, all, pass, List.mem_ofFn]
  | succ n ih =>
    rw [List.replicate_succ, follows, List.length_replicate, ih, collect]
    simp only [pass, decide_eq_true_eq, List.mem_append, List.mem_ofFn, or_imp, forall_and]
    simp

theorem survives (s : Shape) (ok : Finset (Fin (2^s.width))) (y : Digest) :
    y ∈ seeds a t (ending s ok) (stages s ok) ↔ ∀ i ∈ draws a t s y, i ∈ ok := by
  rw [membership, stages, follows, List.length_replicate, next, draws]
  simp

variable {c : Codec X} {t : X → Digest}

def Shape.radius (s : Shape) := (2^s.width - s.code - 1) / 3

/-- This supplies the entire sampling premise of CheckpointCovers.seed. -/
theorem miss (good : GoodTable c t) (k : Key) (m : Fin 4)
    (len : blocks k = (shape m).whole + 1)
    (g : Finset (Fin (2^(shape m).width)))
    (bad : g.card + (shape m).radius < Fintype.card (Fin (2^(shape m).width))) :
    ∃ ys : Finset Digest, ys.card ≤ 2^118 ∧
      ∀ y, (∀ i ∈ draws (c.addr k) t (shape m) y, i ∈ g) → y ∈ ys := by
  let s := shape m
  have within : g.card ≤ s.allowed := by
    rw [Fintype.card_fin] at bad
    change g.card + s.radius < 2^s.width at bad
    change g.card ≤ 2^s.width - s.radius - 1
    omega
  have cap : s.allowed ≤ Fintype.card (Fin (2^s.width)) := by
    rw [Fintype.card_fin]
    exact Nat.le_trans (Nat.sub_le _ _) (Nat.sub_le _ _)
  obtain ⟨ok,sub,mass⟩ := Finset.exists_superset_card_eq within cap
  let j : Test := ⟨(k,m),ok,len,mass⟩
  let live := seeds (c.addr k) t (ending s ok) (stages s ok)
  have size : live.length < 2^118 := good.2 j
  refine ⟨live.toFinset, le_trans (List.toFinset_card_le live) (Nat.le_of_lt size), ?_⟩
  intro y hit
  apply List.mem_toFinset.mpr
  rw [survives]
  exact fun i hi => sub (hit i hi)

def expand (c : Codec X) (t : X → Digest) (seed : X → Option Key) (x : X) (y : Digest) :=
  match seed x with
  | none => y
  | some k => endpoint (c.addr k) t (blocks k) y

def fiber (c : Codec X) (t : X → Digest) (seed : X → Option Key) (x : X) (z : Digest) :=
  match seed x with
  | none => [z]
  | some k => preimages (c.addr k) t (blocks k) z

private def assemble (c : Codec X) (t : X → Digest) (seed : X → Option Key)
    (raw : X → List Digest) : Layout X Digest where
  chain := expand c t seed
  inputs := raw
  previous x := ReachableColumns.get (c.wire x) 0
  fiber := fiber c t seed
  contains x y := by
    unfold expand fiber
    cases seed x with
    | none => simp
    | some k => exact (ends _ _ _ _ _).mpr rfl

def layout (c : Codec X) (t : X → Digest) (seed : X → Option Key) :=
  assemble c t seed (fun x => ReachableColumns.pointers (c.wire x))

theorem inputs (seed : X → Option Key) (x : X) :
    (layout c t seed).inputs x = ReachableColumns.pointers (c.wire x) := by
  have raw (f : X → List Digest) : (assemble c t seed f).inputs x = f x := rfl
  exact raw (fun y => ReachableColumns.pointers (c.wire y))

theorem fibers (good : GoodTable c t) (seed : X → Option Key) (x : X) (z : Digest) :
    ((layout c t seed).fiber x z).length ≤ 1024 * 189^2 := by
  change (fiber c t seed x z).length ≤ _
  unfold fiber
  cases seed x with
  | none => simp
  | some k => exact Nat.le_of_lt (good.1 (k,z))

def announce (k : Key) (m : Fin 4) (v : Digest) : Event where
  previous := v
  seq := k.val.1.val
  tag := octets ("pcs-queries".toList.map Char.toNat)
  label := label k.val.2.1
  data := u64 (2^(shape m).width) ++ u64 (8 * (shape m).whole + (shape m).tail)

private theorem legal (k : Key) (m : Fin 4) (v : Digest) : (announce k m v).valid := by
  refine ⟨k.val.1.isLt, ?_, (valid k 0 v).2.2.1, ?_⟩
  · change Valid (octets ("pcs-queries".toList.map Char.toNat))
    unfold Valid
    decide +kernel
  · simp [Valid,announce,u64]

private theorem label_one : Function.Injective label := by
  intro i j
  fin_cases i <;> fin_cases j <;> decide +kernel

private theorem domain_one : Function.Injective (fun i => 2^(shape i).width : Fin 4 → ℕ) := by
  intro i j
  fin_cases i <;> fin_cases j <;> decide +kernel

def publicKey (k : Key) (m : Fin 4) :=
  k.val.2.2.1.val = m.val ∧ blocks k = (shape m).whole+1

def signal (c : Codec X) (x : X) (k : Key) : Prop :=
  ∃ m v, publicKey k m ∧ c.wire x = (announce k m v).wire

theorem single {x : X} {k k' : Key} (left : signal c x k) (right : signal c x k') :
    k = k' := by
  obtain ⟨m, v, ⟨lk, bk⟩, h⟩ := left
  obtain ⟨n, w, ⟨ln, bn⟩, e⟩ := right
  have eq := TranscriptHistory.injective (legal _ _ _) (legal _ _ _) (h.symm.trans e)
  have both := congrArg Event.data eq
  have left := List.append_inj_left both (by simp [u64])
  have fit (i : Fin 4) : 2^(shape i).width < 2^64 :=
    Nat.pow_lt_pow_right (by decide) (Nat.lt_of_le_of_lt (shape i).fits (by decide))
  have mn : m = n := domain_one (counter (fit _) (fit _) left)
  subst n
  exact Subtype.ext (Prod.ext (Fin.ext (congrArg Event.seq eq))
    (Prod.ext (label_one (congrArg Event.label eq))
      (Prod.ext (Fin.ext (lk.trans ln.symm)) (Fin.ext (bk.trans bn.symm)))))

open Classical in
def classify (c : Codec X) (x : X) : Option Key :=
  if h : ∃ k, signal c x k then some h.choose else none

theorem found {x : X} {k : Key} (h : signal c x k) : classify c x = some k := by
  have exists_k : ∃ k, signal c x k := ⟨k,h⟩
  unfold classify
  rw [dite_eq_left exists_k, single exists_k.choose_spec h]

def exposed (c : Codec X) (x : X) := ∃ k i v, i < blocks k ∧ c.addr k i v = x

theorem ordinary {x : X} {k : Key} (h : signal c x k) : ¬ exposed c x := by
  obtain ⟨m, v, _, eq⟩ := h
  rintro ⟨r,i,w,lt,rfl⟩
  have same := TranscriptHistory.injective (valid r i w) (legal k m v)
    ((c.frame _ _ lt _).symm.trans eq)
  have bad := congrArg Event.tag same
  exact (by decide +kernel : octets ("indices".toList.map Char.toNat) ≠
    octets ("pcs-queries".toList.map Char.toNat)) bad

open CheckpointCovers Cslib.Crypto.QROM Cslib.Quantum
set_option maxRecDepth 8192
set_option maxHeartbeats 900000

abbrev scheme (c : Codec X) (t : X → Digest) := layout c t (classify c)

theorem chained {x : X} {k : Key} (sig : signal c x k) (v : Digest) :
    (scheme c t).chain x v = endpoint (c.addr k) t (blocks k) v := by
  have e : ∀ seed : X → Option Key, seed x = some k →
      (layout c t seed).chain x v = endpoint (c.addr k) t (blocks k) v := by
    intro seed value
    change expand c t seed x v = _
    rw [expand, value]
  exact e (classify c) (found sig)

variable [DecidablePred (exposed c)]

theorem same_endpoint (k : Key) (h : X → Digest) (y : Digest) :
    endpoint (c.addr k) (Expose.patch (exposed c) t h) (blocks k) y =
      endpoint (c.addr k) t (blocks k) y := by
  suffices ∀ n ≤ blocks k, ∀ z, endpoint (c.addr k) (Expose.patch (exposed c) t h) n z =
      endpoint (c.addr k) t n z from this _ (le_refl _) _
  intro n hn
  induction n with
  | zero => intro; rfl
  | succ n ih =>
    intro z
    have e : exposed c (c.addr k n z) := ⟨k,n,z,hn,rfl⟩
    rw [endpoint, endpoint, Expose.patch, ite_eq_left e]
    exact ih (by omega) _

theorem same_draws (k : Key) (s : Shape) (len : blocks k = s.whole + 1)
    (h : X → Digest) (y : Digest) :
    draws (c.addr k) (Expose.patch (exposed c) t h) s y = draws (c.addr k) t s y := by
  have rest (n : ℕ) (hn : n < blocks k) (z : Digest) :
      collect (c.addr k) (Expose.patch (exposed c) t h) s n z = collect (c.addr k) t s n z := by
    induction n generalizing z with
    | zero => rfl
    | succ n ih =>
      have e : exposed c (c.addr k n z) := ⟨k,n,z,by omega,rfl⟩
      simp only [collect, Expose.patch, ite_eq_left e]
      exact congrArg (_ ++ ·) (ih (by omega) _)
  have e : exposed c (c.addr k s.whole y) := ⟨k,_,y,by omega,rfl⟩
  simp only [draws, Expose.patch, ite_eq_left e]
  exact rest _ (by omega) _

omit [DecidablePred (exposed c)] in
private theorem slots (seed : X → Option Key) (x : X) :
    ((layout c t seed).inputs x).length ≤ 2^16 := by
  have slot (raw : X → List Digest) (n : (raw x).length = 2^16) :
      ((assemble c t seed raw).inputs x).length ≤ 2^16 := Nat.le_of_eq n
  exact slot (fun a => ReachableColumns.pointers (c.wire a))
    (ReachableColumns.pointer_count (c.wire x))

variable [Fintype X] [DecidableEq X]

/-- On good tables the remaining obligations concern the replay interpreter,
its evidence and the authentic log of the algorithm. -/
theorem joint {W : Type} [Fintype W] (B : Expose.Trial X W)
    (saved : Expose.Log X W) (j : Fin Calls) (win : X × Digest × W → Prop)
    (init : ‖B.init‖ ≤ 1) (auth : Authentic B Calls saved)
    (setup : ∀ h a, (B.runAt addStep h Calls).ofLp a ≠ 0 → ¬ exposed c (saved j a).1)
    (interpret : ∀ t, GoodTable c t → ∃ parse : Parser (scheme c t),
      (∀ (D : OracleDB X Digest) (x : X), D x = none →
       ¬ (scheme c t).Bad (mark (scheme c t) (program parse)) (entries D) →
       ∀ i r, Runs (scheme c t) (slice (scheme c t) (entries D) x) (parse i x) r →
        Replay parse (entries D) (r.pre (entries D))) ∧
      ∀ h a, (B.runAt addStep (Expose.patch (exposed c) t h) Calls).ofLp a ≠ 0 →
       win a → ¬ Expose.collision saved a →
       let d := List.ofFn fun i => Expose.trimmed (exposed c) saved j i a
       (scheme c t).Collides d ∨ Replay parse d False) :
    (𝔼 h : X → Digest, Expose.chance B win h) < 1 / 2^179 := by
  refine Expose.joint512 (exposed c) B saved j win init auth setup (GoodTable c) (exceptional c) ?_
  intro k good
  obtain ⟨parse, prefixes, finish⟩ := interpret k good
  exact ⟨⟨scheme c k, parse, slots (c := c) (t := k) (classify c),
     fibers good (classify c), prefixes⟩, finish⟩

end
end ExpansionMasks
